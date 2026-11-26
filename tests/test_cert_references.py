from copy import deepcopy
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from cert_model_variants import ENDPOINT_SCORE, WINDOW_SCORE
from cert_reference_data import DaySpan, HistoryProof
from cert_references import (ReferencePool, ReferenceWindow, endpoint_comparison,
                             feature_groups, residual_summary)
from datasets.cert_experiments import CAUSAL_POLICY, GLOBAL_POLICY
from run_frozen_diagnostics import no_training
from run_cert_references import check_preparation, verify_pool_training
from inference import batch_from_frame
from experiment_tracking import file_sha256


def window(item, group, tokens=None, members=None):
    members = tuple(members or [item+str(i) for i in range(4)] + [item])
    return ReferenceWindow(item, group, members, frozenset(tokens or members))


class ExactReferenceTests(unittest.TestCase):
    def test_exhaustive_oracle_ties_duplicates_source_overlap_and_disjoint_results(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(44, 5, 3)).astype(np.float32)
        x[1] = x[0]
        x[3] = x[2]
        rows = [window(f'w{i:03d}', f'g{i%5}') for i in range(len(x))]
        rows[2] = window('w002', 'g2', tokens=['shared-event'])
        rows[4] = window('w004', 'g4', members=['s0', 's1', 's2', 's3', 'w004'])
        rows[5] = window('w005', 'g0', members=['s0', 't1', 't2', 't3', 'w005'])
        query = window('w000', 'query', tokens=['shared-event'])
        pool = ReferencePool('prep', ['a', 'b', 'c'], x, rows)
        oracle = np.sqrt(((x.astype(np.float64)-x[0].astype(np.float64))**2).mean(axis=(1, 2)))
        np.testing.assert_allclose(pool.distances(x[0]), oracle, rtol=1e-14, atol=1e-14)
        used, selected = set(), []
        for i in sorted(range(len(x)), key=lambda i: (oracle[i], rows[i].item_id)):
            if (rows[i].item_id == query.item_id or rows[i].source_tokens & query.source_tokens
                    or np.array_equal(x[i], x[0]) or used.intersection(rows[i].members)
                    or any(np.array_equal(x[i], x[j]) for j in selected)):
                continue
            selected.append(i); used.update(rows[i].members)
            if len(selected) == 5:
                break
        calibration = dict(status='supported', cutoff=100., preparation_id='prep', feature_columns=['a', 'b', 'c'])
        result = pool.search(query, x[0], preparation_id='prep', feature_columns=['a', 'b', 'c'], calibration=calibration)
        self.assertEqual([r['index'] for r in result['references']], selected)
        self.assertNotIn(2, selected)
        # Equal-distance ordering is item ID, independent of pool row order.
        tie = ReferencePool('p', ['a'], np.ones((2, 5, 1), np.float32), [window('z', 'g'), window('a', 'h')])
        self.assertEqual(next(tie.ranked(window('q', 'x'), np.zeros((5, 1), np.float32)))[0], 1)

    def test_cutoff_is_train_cross_group_only_deterministic_and_unsupported_is_explicit(self):
        x = np.arange(60*5*2, dtype=np.float32).reshape(60, 5, 2)/100
        rows = [window(f'w{i:03d}', f'g{i%3}') for i in range(60)]
        pool = ReferencePool('prep', ['a', 'b'], x, rows)
        calibration = pool.calibrate(maximum=40, minimum=32)
        distances = []
        by_id = {w.item_id: i for i, w in enumerate(rows)}
        for a in calibration['anchors']:
            i = by_id[a['item_id']]
            candidates = [j for j, w in enumerate(rows) if w.group != rows[i].group]
            oracle = min(np.sqrt(np.mean((x[i].astype(float)-x[j].astype(float))**2)) for j in candidates)
            self.assertAlmostEqual(a['distance'], oracle, places=13)
            distances.append(a['distance'])
        self.assertEqual(calibration['cutoff'], float(np.percentile(distances, 95, method='linear')))
        order = np.arange(len(x))[::-1]
        other = ReferencePool('prep', ['a', 'b'], x[order], [rows[i] for i in order]).calibrate(maximum=40)
        self.assertEqual(calibration, other)
        before = deepcopy(calibration)
        query = window('assessment', 'unseen')
        no = pool.search(query, np.full((5, 2), 1e6, np.float32), preparation_id='prep',
            feature_columns=['a', 'b'], calibration=calibration)
        self.assertEqual(no['status'], 'no_reliable_reference')
        self.assertEqual(calibration, before)
        duplicate = ReferencePool('p', ['a'], np.zeros((40, 5, 1), np.float32), rows[:40])
        unsupported = duplicate.calibrate()
        self.assertIsNone(unsupported['cutoff'])
        self.assertEqual(unsupported['valid_anchors'], 0)
        no = duplicate.search(query, np.ones((5, 1), np.float32), preparation_id='p',
            feature_columns=['a'], calibration=unsupported)
        self.assertEqual(no['reason'], 'insufficient_train_support')

    def test_preparation_order_dtype_and_support_cannot_be_substituted(self):
        pool = ReferencePool('p', ['a', 'b'], np.ones((1, 5, 2), np.float32), [window('w', 'g')])
        cal = pool.calibrate()
        for preparation, columns, values in [('other', ['a', 'b'], pool.values[0]),
                ('p', ['b', 'a'], pool.values[0]), ('p', ['a', 'b'], pool.values[0].astype(float))]:
            with self.assertRaises(ValueError):
                pool.search(window('q', 'h'), values, preparation_id=preparation, feature_columns=columns, calibration=cal)
        with self.assertRaisesRegex(ValueError, 'Cutoff'):
            pool.search(window('q', 'h'), pool.values[0], preparation_id='p', feature_columns=['a', 'b'],
                calibration={**cal, 'preparation_id': 'other'})
        with self.assertRaises(ValueError):
            pool.calibrate(maximum=10, minimum=32)


class HistoryAndResidualTests(unittest.TestCase):
    def metadata(self):
        return pd.DataFrame(dict(item_id=[f'a{i}' for i in range(12)], account_id='a', group='g',
            date=pd.date_range('2020-01-01', periods=12).strftime('%Y-%m-%d'), split='train',
            label=[0, 1]+[0]*10))

    def test_all_personal_history_is_background_and_future_labels_cannot_change_past(self):
        metadata = self.metadata()
        causal, global_only = HistoryProof(metadata, CAUSAL_POLICY), HistoryProof(metadata, GLOBAL_POLICY)
        members = [f'a{i}' for i in range(6, 11)]
        self.assertFalse(causal.details(members)['all_dependency_labels_background'])
        self.assertTrue(global_only.details(members)['all_dependency_labels_background'])
        self.assertEqual(causal.details(members)['personal_dependencies_outside_window'], [f'a{i}' for i in range(6)])
        self.assertEqual(global_only.details(members)['personal_dependencies_outside_window'], ['a5'])
        changed = metadata.copy(); changed.loc[11, 'label'] = 1
        self.assertEqual(causal.details(members), HistoryProof(changed, CAUSAL_POLICY).details(members))
        self.assertTrue(DaySpan('a', 0, 4) & DaySpan('a', 3, 8))
        self.assertFalse(DaySpan('a', 0, 4) & DaySpan('b', 0, 4))
        self.assertFalse(DaySpan('a', 0, 4) & DaySpan('a', 5, 8))
        with self.assertRaises(ValueError):
            HistoryProof(metadata.assign(split='assessment'), CAUSAL_POLICY)

    def test_saved_dependency_lists_and_expanding_chain_are_verified_without_fit(self):
        from test_cert_file_usb import CertFileUSBTests
        with tempfile.TemporaryDirectory() as tmp:
            _, folded, _, preparations = CertFileUSBTests().trio(Path(tmp))
            metadata = folded.assign(split='train')
            for path in preparations.values():
                state = json.loads((path/'feature_state.json').read_text())
                proof = HistoryProof(metadata, state['policy'])
                with no_training(), patch('datasets.cert_file_usb.fit_global', side_effect=AssertionError('fit')):
                    result = proof.verify(path)
                self.assertEqual(result['history_rows'], len(metadata))
            path = next(iter(preparations.values()))
            with gzip.open(path/'history_dependencies.jsonl.gz', 'rt') as f:
                records = list(map(json.loads, f))
            records[-1]['previous_active_item_id'] = records[-1]['item_id']
            with gzip.open(path/'history_dependencies.jsonl.gz', 'wt') as f:
                f.writelines(json.dumps(r)+'\n' for r in records)
            with self.assertRaisesRegex(ValueError, 'predecessor'):
                HistoryProof(metadata, CAUSAL_POLICY).verify(path)

    def test_fit_role_and_original_training_values_bound_before_assessment_use(self):
        from test_cert_file_usb import CertFileUSBTests
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, folded, _, preparations = CertFileUSBTests().trio(root)
            path = preparations['causal_all_v3']
            folds = json.loads((path/'development.json').read_text())
            primary = folded.assign(split='train')
            with no_training(), patch('datasets.cert_file_usb.fit_global', side_effect=AssertionError('fit')):
                contract, state, files, train = check_preparation(path, file_sha256(path/'complete.json'), folds, primary, {})
                proof = HistoryProof(primary, state['policy'])
                batch = batch_from_frame(train, contract=contract, model='lstm_autoencoder',
                    preparation_manifest_sha256=file_sha256(path/'complete.json'), feature_state_sha256=files['feature_state.json'])
                selected = np.flatnonzero([all(proof.normal[m] for m in members) for members in batch.member_ids])
                changed = primary.copy()
                changed.loc[changed.account_id.map(folds['account_roles']).ne('train'), 'label'] ^= 1
                other = HistoryProof(changed, state['policy'])
                self.assertEqual(selected.tolist(), np.flatnonzero([all(other.normal[m] for m in members) for members in batch.member_ids]).tolist())
                model = root/'fake_model'; model.mkdir()
                arrays = dict(X=batch.X[selected], item_ids=batch.item_ids[selected], member_ids=batch.member_ids[selected], y=np.zeros(len(selected), np.int64))
                np.savez(model/'train_inputs.npz', **arrays)
                verify_pool_training(SimpleNamespace(artifact_path=model), batch, selected)
                arrays['X'][0, 0, 0] += 1
                np.savez(model/'train_inputs.npz', **arrays)
                with self.assertRaisesRegex(ValueError, 'training X'):
                    verify_pool_training(SimpleNamespace(artifact_path=model), batch, selected)
                leaking = primary.copy()
                fit = train.user_id.iloc[0]
                held = next(a for a, r in folds['account_roles'].items() if r=='assessment')
                leaking.loc[leaking.account_id.eq(fit), 'group'] = leaking.loc[leaking.account_id.eq(held), 'group'].iloc[0]
                with self.assertRaisesRegex(ValueError, 'group leakage'):
                    check_preparation(path, file_sha256(path/'complete.json'), folds, leaking, {})

    def test_squared_residuals_reproduce_window_endpoint_scores_and_partition_every_feature(self):
        columns = ['total_events', 'logon_count', 'connect_count', 'file_events', 'http_events',
                   'email_events', 'prior30_days_log1p', 'file_events_personal_deviation']
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 5, len(columns))).astype(np.float32)
        reconstruction = rng.normal(size=x.shape).astype(np.float32)
        cells = (torch.from_numpy(reconstruction)-torch.from_numpy(x)).square()
        self.assertEqual(sorted(sum(feature_groups(columns).values(), [])), list(range(len(columns))))
        for policy, expected in [(WINDOW_SCORE, cells.mean(dim=(1, 2)).numpy()),
                                 (ENDPOINT_SCORE, cells[:, -1, :].mean(dim=1).numpy())]:
            squared, summaries = residual_summary(x, reconstruction, columns, policy, expected)
            np.testing.assert_array_equal(squared, cells.numpy())
            for row in summaries:
                self.assertAlmostEqual(sum(r['score_contribution'] for r in row['groups'].values()), row['score'], places=6)
                if policy == ENDPOINT_SCORE:
                    self.assertEqual(row['contribution_by_time'][:4], [0.]*4)
            with self.assertRaisesRegex(ValueError, 'frozen score'):
                residual_summary(x, reconstruction, columns, policy, expected+np.float32(.1))
        comparison = endpoint_comparison(x[0, -1].astype(float), reconstruction[0, -1].astype(float), columns)
        self.assertEqual(comparison[2]['difference'], float(x[0, -1, 2])-float(reconstruction[0, -1, 2]))


if __name__ == '__main__':
    unittest.main()
