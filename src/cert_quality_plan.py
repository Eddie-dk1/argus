"""Frozen S4 matrix, nested roles and selection; no training or outer ranking."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from cert_operating_point import PROFILES, PRIMARY_PROFILE, check_operating_point
from experiment_tracking import file_sha256, payload_sha256
from utils import load_json


PROJECT = Path(__file__).resolve().parents[1]
ENGINE_SHA256 = '1bc1798ba9e6488739777b45cede782856cb8939138b79cbe7b729248e66a915'
CATEGORIES = {'H_inner': 54, 'H_final': 15, 'R_inner': 18, 'R_final': 15, 'L_control': 6, 'L_variant': 9}


def read_protocol(config):
    config = Path(config)
    if file_sha256(config) != ENGINE_SHA256:
        raise ValueError('Changed step-4 implementation protocol')
    engine = load_json(config)
    for key in ('quality_protocol', 'control_bindings'):
        spec = engine[key]
        if file_sha256(PROJECT/spec['path']) != spec['sha256']:
            raise ValueError('Frozen quality protocol/control bindings changed')
    return engine, load_json(PROJECT/engine['quality_protocol']['path']), load_json(PROJECT/engine['control_bindings']['path'])


def role_support(frame, endpoints):
    eligible = frame.loc[frame.item_id.isin(endpoints)]
    return dict(days=len(frame), accounts=int(frame.account_id.nunique()), groups=int(frame.group.nunique()),
        positive_days=int(frame.label.sum()), endpoints=len(eligible), positive_endpoints=int(eligible.label.sum()),
        ordered_day_ids_sha256=payload_sha256(frame.item_id.tolist()),
        ordered_endpoint_ids_sha256=payload_sha256(eligible.item_id.tolist()))


def inner_roles(primary, outer, *, seed, parts=5, rotations=3):
    """Discard outer accounts before partitioning, preserving source row order."""
    if (not primary.split.eq('train').all() or primary.item_id.duplicated().any()
            or primary.groupby('account_id').group.nunique().max() != 1
            or primary.groupby('account_id').split.nunique().max() != 1):
        raise ValueError('Original primary train with unique entities required')
    mapping = primary.account_id.map(outer['account_roles'])
    if mapping.isna().any() or set(mapping) != {'train', 'validation', 'assessment'}:
        raise ValueError('Unknown saved outer role')
    pool = primary.loc[mapping.ne('assessment')]
    if primary.assign(role=mapping).groupby('group').role.nunique().max() != 1:
        raise ValueError('Outer incident group leakage')
    assignments = np.full(len(pool), -1, np.int64)
    splitter = StratifiedGroupKFold(n_splits=parts, shuffle=True, random_state=seed)
    for i, (_, selected) in enumerate(splitter.split(np.zeros(len(pool)), pool.label, pool.group)):
        assignments[selected] = i
    groups = dict(sorted(zip(pool.group, assignments.tolist())))
    if any(len(set(assignments[pool.group.to_numpy()==g])) != 1 for g in groups):
        raise ValueError('Inner incident group leakage')
    ordered = primary.sort_values(['account_id', 'date', 'item_id'])
    endpoints = set(ordered.loc[ordered.groupby('account_id').cumcount().ge(4), 'item_id'])
    result = []
    for i in range(rotations):
        roles = np.where(assignments==i, 'selection', np.where(assignments==(i+1)%parts, 'calibration', 'fit'))
        support = {role: role_support(pool.iloc[np.flatnonzero(roles==role)], endpoints) for role in ('fit', 'calibration', 'selection')}
        if any(not 0 < s['positive_endpoints'] < s['endpoints'] for s in support.values()):
            raise ValueError('An inner endpoint role lacks both classes')
        result.append(dict(rotation=i+1, selection_part=i, calibration_part=(i+1)%parts,
            fit_parts=[p for p in range(parts) if p not in (i, (i+1)%parts)], support=support,
            account_roles=dict(sorted(zip(pool.account_id, roles)))))
    return dict(group_parts=groups, account_parts=dict(sorted(zip(pool.account_id, assignments.tolist()))),
                pool=role_support(pool, endpoints), rotations=result)


def select_variant(reports, variant_order, *, rotations=3):
    """Three complete selection reports; no outer arguments or pooled ranks."""
    candidates = []
    for index, variant in enumerate(variant_order):
        rows = [r for r in reports if r['variant']==variant]
        valid = (len(rows)==rotations and {r['rotation'] for r in rows}==set(range(1, rotations+1))
            and all(r['status']=='complete' and r['evidence_scope']=='inner_selection' for r in rows))
        values = [r.get('metrics', {}) for r in rows]
        fields = ('recall', 'pr_auc', 'fp_per_1000_background')
        valid = valid and all(isinstance(m,dict) and all(m.get(k) is not None and np.isfinite(m[k]) for k in fields) for m in values)
        key = None
        if valid:
            checks = [check_operating_point(m, PROFILES[PRIMARY_PROFILE]) for m in values]
            key = [-sum(c['both_met'] for c in checks), -sum(c['budget_met'] for c in checks),
                max(m['fp_per_1000_background'] for m in values),
                -float(np.mean([m['recall'] for m in values])), -float(np.mean([m['pr_auc'] for m in values])), index]
        candidates.append(dict(variant=variant, rankable=bool(valid), rank_key=key, reports=rows))
    rankable = [c for c in candidates if c['rankable']]
    return dict(schema_version='argus.cert_quality_selection.v1',
        status='selected' if rankable else 'incomplete', selected_variant=min(rankable, key=lambda r:r['rank_key'])['variant'] if rankable else None,
        candidates=candidates, evidence_scope='inner_selection_only', outer_used_for_choice=False)


def job_matrix(protocol):
    jobs = []
    for fold in range(1, protocol['cross_validation']['outer_folds']+1):
        for prefix, key, cycle in [('H','cycle_a_hgb','A'), ('R','cycle_b_rf','B')]:
            spec = protocol[key]
            for variant in spec['variant_order']:
                for rotation in range(1,4):
                    jobs.append(dict(job_id=f'{prefix}{fold}_{variant}_inner{rotation}', cycle=cycle, category=prefix+'_inner',
                        family=prefix, fold=fold, stage='inner', variant=variant, rotation=rotation, seed=42))
            for seed in spec['final_model_seeds']:
                jobs.append(dict(job_id=f'{prefix}{fold}_selected_seed{seed}', cycle=cycle, category=prefix+'_final',
                    family=prefix, fold=fold, stage='final', variant='selected_by_inner', rotation=None, seed=seed))
        for variant in protocol['cycle_b_lstm']['variant_order']:
            for seed in protocol['cycle_b_lstm']['model_seeds']:
                jobs.append(dict(job_id=f'L{fold}_{variant}_seed{seed}', cycle='B',
                    category='L_control' if variant=='L0' else 'L_variant', family='L', fold=fold,
                    stage='final', variant=variant, rotation=None, seed=seed,
                    expected_reuse=variant=='L0' and seed==42))
    return jobs


def model_config(protocol, family, variant, seed):
    paths = dict(H='cert_r4_2_file_usb_rolling_v4_hist_gradient_boosting_v5.json',
                 R='cert_r4_2_file_usb_frozen_v4.json', L='cert_r4_2_file_usb_rolling_v4_lstm_endpoint_v5.json')
    path = PROJECT/'configs'/paths[family]
    if file_sha256(path) != protocol['sources']['existing_config_sha256'][path.name]:
        raise ValueError('Historical base model configuration changed')
    config = deepcopy(load_json(path)); config['seed'] = seed
    key = dict(H='cycle_a_hgb', R='cycle_b_rf', L='cycle_b_lstm')[family]
    changes = deepcopy(protocol[key]['variants'][variant])
    if changes.pop('add_context_ratios', False):
        from datasets.cert_context import VARIANT
        config['features']['context_variant'] = VARIANT
    if family=='L':
        config['lstm_autoencoder'].update(changes)
        name = 'lstm_autoencoder'
    else:
        name = 'hist_gradient_boosting' if family=='H' else 'random_forest'
        config['baseline'][name].update(changes)
    return config, name
