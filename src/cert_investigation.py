"""Deterministic case selection and descriptive CERT investigation primitives.

Labels are reporting provenance. These functions neither fit state/models nor
choose a threshold, and they do not provide causal feature attribution.
"""
from __future__ import annotations

from io import StringIO
import gzip
import json

import numpy as np
import pandas as pd

from datasets.cert_experiments import feature_values


TYPES = ('FP', 'FN', 'TP', 'TN')


def native(value):
    """JSON-compatible scalars without silently converting undefined to NaN."""
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [native(v) for v in value]
    return value.item() if isinstance(value, np.generic) else value


def quantile_priority(size, limit):
    if size < 0 or limit < 1:
        raise ValueError('Nonnegative population and positive limit required')
    count = min(size, limit)
    if not count:
        return []
    order = [0] if count == 1 else [i * (size - 1) // (count - 1) for i in range(count)]
    remaining = set(range(size)) - set(order)
    while remaining:
        index = min(remaining, key=lambda i: (-min(abs(i - j) for j in order), i))
        order.append(index)
        remaining.remove(index)
    return order


def select_cases(frame, *, limit=5, scenario_3_expected=32, maximum=92):
    if limit < 1 or maximum < 1:
        raise ValueError('Positive case limits required')
    required = {'item_id', 'account_id', 'day_key', 'date', 'group', 'fold', 'label', 'score', 'threshold', 'scenario_3'}
    if (not required.issubset(frame) or frame.item_id.duplicated().any()
            or not frame.label.isin([0, 1]).all()
            or not np.isfinite(frame[['score', 'threshold']].to_numpy()).all()):
        raise ValueError('Unique, finite, aligned primary predictions required')
    frame = frame.copy()
    predicted = frame.score.ge(frame.threshold)
    frame['prediction'] = predicted.astype(int)
    frame['type'] = np.where(frame.label.eq(1), np.where(predicted, 'TP', 'FN'), np.where(predicted, 'FP', 'TN'))
    frame['margin_absolute'] = (frame.score - frame.threshold).abs()
    cases, by_id = [], {}

    def add(row, reason):
        item = row['item_id']
        if item not in by_id:
            value = native({k: row[k] for k in sorted(required | {'prediction', 'type'})})
            value['selection_reasons'] = []
            by_id[item] = value
            cases.append(value)
        by_id[item]['selection_reasons'].append(reason)

    coverage = []
    for fold, part in frame.groupby('fold', sort=True):
        if part.threshold.nunique() != 1:
            raise ValueError('One frozen primary threshold per fold required')
        for kind in TYPES:
            pool = part.loc[part.type.eq(kind)]
            key = 'margin_absolute' if kind == 'TN' else 'score'
            pool = pool.sort_values([key, 'item_id'], ascending=[kind != 'FP', True])
            if kind == 'TP':
                pool = pool.iloc[quantile_priority(len(pool), limit)]
            records = pool.to_dict('records')
            chosen, groups = [], set()
            for row in records:
                if row['group'] not in groups:
                    chosen.append(row)
                    groups.add(row['group'])
                    if len(chosen) == limit:
                        break
            selected_ids = {r['item_id'] for r in chosen}
            for row in records:
                if len(chosen) >= limit:
                    break
                if row['item_id'] not in selected_ids:
                    chosen.append(row)
                    selected_ids.add(row['item_id'])
            for rank, row in enumerate(chosen, 1):
                add(row, dict(kind=kind, fold=int(fold), rank=rank, rule='group-first frozen ranking'))
            coverage.append(dict(fold=int(fold), kind=kind, available=len(pool), selected=len(chosen), groups=len(groups)))
    scenario = frame.loc[frame.scenario_3 & frame.label.eq(1)].sort_values(['fold', 'item_id'])
    if len(scenario) != scenario_3_expected:
        raise ValueError('Scenario3 support differs from declared protocol')
    for row in scenario.to_dict('records'):
        add(row, dict(kind='all_scenario_3_positive', fold=int(row['fold'])))
    if len(cases) > maximum:
        raise ValueError('Detailed-case budget exceeded')
    return cases, coverage


def case_contexts(primary, cases, *, length=5, following=5):
    if primary.item_id.duplicated().any() or not primary.split.eq('train').all():
        raise ValueError('Context requires unique original primary-train days')
    accounts = {r['account_id'] for r in cases}
    ordered = primary.loc[primary.account_id.isin(accounts)].sort_values(['account_id', 'date', 'item_id'])
    result = {}
    for account, rows in ordered.groupby('account_id', sort=False):
        ids = rows.item_id.tolist()
        if rows.date.duplicated().any():
            raise ValueError('Duplicate account date')
        positions = {item: i for i, item in enumerate(ids)}
        for case in (r for r in cases if r['account_id'] == account):
            end = positions[case['item_id']]
            if end < length - 1:
                raise ValueError('Selected endpoint lacks full model window')
            result[case['item_id']] = dict(model_window=ids[end - length + 1:end + 1],
                history_outside_window=ids[:end - length + 1],
                subsequent_context=ids[end + 1:end + 1 + following],
                subsequent_used_in_input=False)
    if len(result) != len(cases):
        raise ValueError('A selected account/day is missing')
    return result


def feature_diagnostics(values, labels, predictions, quantiles):
    x = values.to_numpy(float)
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    if (x.shape[0] != len(labels) or labels.shape != predictions.shape or not np.isfinite(x).all()
            or not np.isin(labels, [0, 1]).all() or not np.isin(predictions, [0, 1]).all()):
        raise ValueError('Aligned finite population features and binary decisions required')
    summaries = {}
    for kind, positive, alarm in (('FP', 0, 1), ('FN', 1, 0), ('TP', 1, 1), ('TN', 0, 0)):
        subset = x[(labels == positive) & (predictions == alarm)]
        summaries[kind] = dict(count=len(subset),
            features={name: np.quantile(subset[:, j], quantiles).tolist() if len(subset) else None
                      for j, name in enumerate(values.columns)})
    contrasts = {}
    median = quantiles.index(.5)
    for left, right in (('FP', 'TN'), ('TP', 'FN')):
        deltas = []
        if summaries[left]['count'] and summaries[right]['count']:
            for name in values.columns:
                l, r = (summaries[k]['features'][name][median] for k in (left, right))
                deltas.append(dict(feature=name, left_median=l, right_median=r, standardized_median_difference=l-r))
        contrasts[left + '_minus_' + right] = sorted(deltas, key=lambda r: (-abs(r['standardized_median_difference']), r['feature']))
    return dict(quantiles=quantiles, groups=summaries, contrasts=contrasts,
                interpretation='Within-fold value associations, not causal attribution or model feature importance.')


def pairwise_decisions(labels, decisions):
    y = np.asarray(labels)
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Binary paired labels required')
    rows = []
    for i, left in enumerate(decisions):
        a = np.asarray(decisions[left])
        if a.shape != y.shape or not np.isin(a, [0, 1]).all():
            raise ValueError('Paired endpoint/decision mismatch')
        for right in list(decisions)[i+1:]:
            b = np.asarray(decisions[right])
            if b.shape != y.shape or not np.isin(b, [0, 1]).all():
                raise ValueError('Paired endpoint/decision mismatch')
            counts = {f'{name}_{pattern}': int(((y == truth) & mask).sum())
                for name, truth in (('positive', 1), ('background', 0))
                for pattern, mask in (('both_alarm', (a == 1) & (b == 1)),
                    ('left_only', (a == 1) & (b == 0)), ('right_only', (a == 0) & (b == 1)),
                    ('neither', (a == 0) & (b == 0)))}
            rows.append(dict(left=left, right=right, **counts))
    return rows


def reconstruct_features(frame, contexts, state, output):
    """Recreate float32 + CSV parsing boundaries with frozen state only."""
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'context.jsonl.gz'
    with gzip.open(path, 'wt') as stream:
        for key in frame.day_key:
            stream.write(json.dumps(dict(day_key=key, **contexts[key])) + '\n')
    history = output / 'history_dependencies.jsonl.gz'
    usb = output / 'file_usb_dependencies.jsonl.gz'
    values = feature_values(frame, path, state, history, usb)
    if list(values.columns) != state['columns']:
        raise ValueError('Reconstructed feature order differs')
    standardized = (values.to_numpy(float) - np.asarray(state['mean'])) / np.asarray(state['scale'])
    if not np.isfinite(standardized).all():
        raise ValueError('Nonfinite reconstructed input')
    buffer = StringIO()
    pd.DataFrame(standardized.astype(np.float32), columns=state['columns']).to_csv(buffer, index=False)
    buffer.seek(0)
    parsed = pd.read_csv(buffer)
    parsed.index = frame.item_id.to_numpy()
    return parsed, {'history': history, 'file_usb': usb if usb.exists() else None}
