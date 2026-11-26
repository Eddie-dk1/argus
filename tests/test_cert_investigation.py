from copy import deepcopy
import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from cert_investigation import (case_contexts, feature_diagnostics, pairwise_decisions,
                                quantile_priority, reconstruct_features, select_cases)
from cert_investigation_sources import reaggregate_accounts, verify_saved_context, verify_saved_membership
from datasets.cert_days import Day, HEADERS, SOURCES
from experiment_tracking import file_sha256
from run_frozen_diagnostics import no_training


class CaseSelectionTests(unittest.TestCase):
    def predictions(self):
        rows = []
        for kind, label, values in [('FP', 0, [.9, .8, .7, .6, .5, .4]),
                                    ('FN', 1, [.01, .02, .03, .04, .05, .06]),
                                    ('TP', 1, np.linspace(.31, .95, 21)),
                                    ('TN', 0, [.29, .28, .27, .26, .25, .24])]:
            for i, score in enumerate(values):
                item = kind + str(i).zfill(2)
                rows.append(dict(item_id=item, account_id=item, day_key=item, date='2020-01-01',
                    group='same' if kind == 'FP' and i < 3 else item, fold=1,
                    label=label, score=float(score), threshold=.3, scenario_3=kind == 'FN' and i < 2))
        return pd.DataFrame(rows)

    def test_frozen_ranks_group_priority_scenario_dedup_and_shuffle_invariance(self):
        frame = self.predictions()
        cases, coverage = select_cases(frame, scenario_3_expected=2)
        self.assertEqual(quantile_priority(21, 5)[:5], [0, 5, 10, 15, 20])
        fp = [r['item_id'] for r in cases if r['type'] == 'FP']
        self.assertEqual(fp, ['FP00', 'FP03', 'FP04', 'FP05', 'FP01'])
        tp = [r['item_id'] for r in cases if r['type'] == 'TP']
        self.assertEqual(tp, ['TP00', 'TP05', 'TP10', 'TP15', 'TP20'])
        self.assertEqual([r['item_id'] for r in cases if r['type'] == 'TN'][0], 'TN00')
        self.assertEqual(len(cases), 20)
        self.assertEqual(len(next(r for r in cases if r['item_id'] == 'FN00')['selection_reasons']), 2)
        other, _ = select_cases(frame.sample(frac=1, random_state=9), scenario_3_expected=2)
        self.assertEqual(cases, other)
        self.assertEqual(sum(r['selected'] for r in coverage), 20)
        self.assertEqual(quantile_priority(0, 5), [])
        self.assertEqual(quantile_priority(1, 5), [0])

    def test_missing_support_duplicate_ids_bad_scores_and_budget_are_explicit_failures(self):
        frame = self.predictions()
        for modified in (frame.assign(score=np.nan), pd.concat([frame, frame.iloc[:1]])):
            with self.assertRaises(ValueError):
                select_cases(modified, scenario_3_expected=2)
        with self.assertRaisesRegex(ValueError, 'Scenario3'):
            select_cases(frame, scenario_3_expected=3)
        with self.assertRaisesRegex(ValueError, 'budget'):
            select_cases(frame, scenario_3_expected=2, maximum=10)
        with self.assertRaises(ValueError):
            select_cases(frame, limit=0)

    def test_context_separates_actual_window_additional_history_and_future(self):
        days = pd.DataFrame(dict(item_id=[f'a{i}' for i in range(10)] + ['other'],
            account_id=['a'] * 10 + ['b'], split='train',
            date=pd.date_range('2020-01-01', periods=11).strftime('%Y-%m-%d')))
        cases = [dict(item_id='a6', account_id='a')]
        context = case_contexts(days.sample(frac=1, random_state=5), cases)['a6']
        self.assertEqual(context['model_window'], ['a2', 'a3', 'a4', 'a5', 'a6'])
        self.assertEqual(context['history_outside_window'], ['a0', 'a1'])
        self.assertEqual(context['subsequent_context'], ['a7', 'a8', 'a9'])
        self.assertFalse(context['subsequent_used_in_input'])
        with self.assertRaises(ValueError):
            case_contexts(days.assign(split='test'), cases)

    def test_full_population_contrasts_and_pairwise_complementarity_keep_denominators(self):
        features = pd.DataFrame(dict(feature=[2., 1., 10., 0.]))
        labels, a, b = np.array([0, 1, 1, 0]), np.array([1, 0, 1, 0]), np.array([1, 1, 0, 0])
        report = feature_diagnostics(features, labels, a, [0, .25, .5, .75, .9, 1])
        self.assertEqual(report['contrasts']['TP_minus_FN'][0]['standardized_median_difference'], 9.)
        row = pairwise_decisions(labels, dict(a=a, b=b))[0]
        self.assertEqual(row['positive_left_only'], 1)
        self.assertEqual(row['positive_right_only'], 1)
        self.assertEqual(row['background_both_alarm'], 1)
        with self.assertRaises(ValueError):
            pairwise_decisions(labels, dict(a=a, b=b[:2]))
        empty = feature_diagnostics(features, np.zeros(4), np.zeros(4), [0, .5, 1])
        self.assertIsNone(empty['groups']['TP']['features']['feature'])
        self.assertEqual(empty['contrasts']['TP_minus_FN'], [])


class SourceTraceTests(unittest.TestCase):
    def fixture(self, root):
        raw, saved = root / 'raw', root / 'saved'
        raw.mkdir(); saved.mkdir()
        rows = {
            'logon': [['l1', '01/01/2020 08:00:00', 'A', 'P', 'Logon'],
                      ['l2', '01/01/2020 08:05:00', 'A', 'P', 'Logoff'],
                      ['outside', '01/01/2020 08:06:00', 'OUT', 'P', 'Logon']],
            'device': [['d1', '01/01/2020 08:01:00', 'A', 'P', 'Connect'],
                       ['d2', '01/01/2020 08:02:00', 'A', 'P', 'Disconnect']],
            'file': [['f1', '01/01/2020 08:02:00', 'A', 'P', 'file.pdf', 'multiline\ncontent']],
            'http': [['h1', '01/01/2020 08:02:00', 'A', 'P', 'https://example.test/a', 'irrelevant']],
            'email': [['e1', '01/01/2020 08:03:00', 'A', 'P', 'x@example.test;y@dtaa.com', '', '',
                       'sender@dtaa.com', '100', '1', 'omitted content']]}
        ordered = [('logon', 0), ('device', 0), ('device', 1), ('file', 0), ('http', 0), ('email', 0), ('logon', 1)]
        accumulator = Day()
        for source, i in ordered:
            row = rows[source][i]
            second = int(row[1][11:13])*3600+int(row[1][14:16])*60+int(row[1][17:19])
            accumulator.add(source, row, second, int(source == 'email'))
        expected = pd.DataFrame([dict(item_id='snapshot:A:2020-01-01', day_key='A:2020-01-01',
            account_id='A', date='2020-01-01', split='train', group='g', label=1,
            **accumulator.features('2020-01-01'))])
        # Reproduce the original account_days CSV parsing boundary independently.
        expected.to_csv(saved / 'account_days.csv', index=False)
        expected = pd.read_csv(saved / 'account_days.csv')
        specs = {}
        for source in SOURCES:
            path = raw / (source + '.csv')
            with path.open('w', newline='') as f:
                writer = csv.writer(f);writer.writerow(HEADERS[source]);writer.writerows(rows[source])
            specs[source] = dict(sha256=file_sha256(path), size_bytes=path.stat().st_size, rows=len(rows[source]))
            with gzip.open(saved / (source + '_membership.csv.gz'), 'wt', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['day_key', 'event_id', 'raw_record_index', 'second', 'label'])
                for i, row in enumerate(rows[source], 1):
                    second = int(row[1][11:13])*3600+int(row[1][14:16])*60+int(row[1][17:19])
                    writer.writerow([row[2]+':2020-01-01', row[0], i, second, int(source == 'email')])
        with gzip.open(saved / 'day_context.jsonl.gz', 'wt') as f:
            f.write(json.dumps(dict(day_key='A:2020-01-01', **accumulator.context()))+'\n')
        return raw, saved, expected, specs

    def test_raw_order_membership_multiline_records_labels_and_selected_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, saved, expected, specs = self.fixture(root)
            rebuilt, contexts, catalog, checks = reaggregate_accounts(raw, specs, expected,
                {('email', 'e1'): 'A:2020-01-01'}, root / 'trace')
            self.assertEqual(rebuilt.total_events.tolist(), [7])
            self.assertEqual(rebuilt.device_paired_seconds.tolist(), [60])
            self.assertEqual(rebuilt.email_external_recipient_count.tolist(), [1])
            self.assertEqual(sum(r['retained_records'] for r in checks.values()), 7)
            self.assertEqual(checks['logon']['rows'], 3)
            self.assertEqual(checks['logon']['retained_records'], 2)
            verify_saved_membership(saved, expected, catalog)
            verify_saved_context(saved, expected, contexts)
            with gzip.open(root / 'trace/file_records.jsonl.gz', 'rt') as f:
                row = json.loads(next(f))
            self.assertEqual(row['raw_record_index'], 1)
            self.assertNotIn('content', row['fields'])
            with gzip.open(saved / 'file_membership.csv.gz', 'at') as f:
                f.write('A:2020-01-01,wrong,2,29000,0\n')
            with self.assertRaisesRegex(ValueError, 'membership'):
                verify_saved_membership(saved, expected, catalog)

    def test_wrong_observable_day_raw_hash_and_primary_test_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw, _, expected, specs = self.fixture(root)
            with self.assertRaisesRegex(ValueError, 'different account-day'):
                reaggregate_accounts(raw, specs, expected, {('email', 'e1'): 'different'}, root / 'wrong-label')
            bad = deepcopy(specs)
            bad['file']['sha256'] = '0' * 64
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                reaggregate_accounts(raw, bad, expected, {('email', 'e1'): 'A:2020-01-01'}, root / 'wrong-hash')
            with self.assertRaisesRegex(ValueError, 'primary-train'):
                reaggregate_accounts(raw, specs, expected.assign(split='test'), {}, root / 'test')


class FrozenFeatureBridgeTests(unittest.TestCase):
    def test_raw_to_csv_inputs_preserves_saved_state_history_and_causality_for_three_policies(self):
        from test_cert_file_usb import CertFileUSBTests
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, folded, context, preparations = CertFileUSBTests().trio(root)
            with gzip.open(context, 'rt') as f:
                contexts = {r['day_key']: {k: v for k, v in r.items() if k != 'day_key'}
                    for r in map(json.loads, f)}
            for policy, preparation in preparations.items():
                state = json.loads((preparation / 'feature_state.json').read_text())
                before = deepcopy(state)
                saved = pd.read_csv(preparation / 'assessment.csv')
                account = saved.user_id.iloc[0]
                raw = folded.loc[folded.account_id.eq(account)].copy()
                with no_training(), patch('datasets.cert_file_usb.fit_global', side_effect=AssertionError('fit forbidden')):
                    rebuilt, dependencies = reconstruct_features(raw, contexts, state, root / (policy + '-bridge'))
                    expected = saved.loc[saved.user_id.eq(account)].set_index('event_id')[state['columns']]
                    np.testing.assert_array_equal(rebuilt.loc[expected.index].to_numpy(), expected.to_numpy())
                    changed = raw.copy()
                    changed.loc[changed.index[-1], 'file_events'] += 1000
                    changed['label'] = 1 - changed['label']
                    future, _ = reconstruct_features(changed, contexts, state, root / (policy + '-future'))
                    np.testing.assert_array_equal(rebuilt.iloc[:-1].to_numpy(), future.iloc[:-1].to_numpy())
                    flipped, _ = reconstruct_features(raw.assign(label=1-raw.label), contexts, state, root / (policy + '-labels'))
                    np.testing.assert_array_equal(rebuilt.to_numpy(), flipped.to_numpy())
                self.assertEqual(state, before)
                with gzip.open(dependencies['history'], 'rt') as f:
                    records = list(map(json.loads, f))
                for record in records:
                    self.assertNotIn(record['item_id'], record['rolling30_members'])
                    self.assertNotIn(record['item_id'], record['rolling7_members'])
