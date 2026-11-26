"""Four declared end-of-day ratios layered on an immutable rolling preparation."""
from __future__ import annotations

from copy import deepcopy
import csv
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from datasets.cert_file_usb import ROLLING_POLICY
from experiment_tracking import file_sha256, payload_sha256
from utils import load_json, save_json


VARIANT = 'cert_s4_file_usb_rolling_context_v1'
RATIOS = (
    ('file_off_hours_ratio', 'file_off_hours_events', ('file_events',)),
    ('device_off_hours_ratio', 'device_off_hours_events', ('device_events',)),
    ('email_external_message_ratio', 'email_external_message_count', ('email_events',)),
    ('email_external_recipient_ratio', 'email_external_recipient_count',
     ('email_internal_recipient_count', 'email_external_recipient_count')),
)
COLUMNS = [row[0] for row in RATIOS]


def ratio_values(frame):
    result = {}
    for name, numerator, denominators in RATIOS:
        n = frame[numerator].to_numpy(float)
        parts = frame[list(denominators)].to_numpy(float)
        if not np.isfinite(n).all() or not np.isfinite(parts).all() or (n < 0).any() or (parts < 0).any():
            raise ValueError('Finite nonnegative context counts required')
        d = parts.sum(axis=1)
        if not np.isfinite(d).all():
            raise ValueError('Nonfinite context denominator')
        if (n > d).any():
            raise ValueError('Composition numerator exceeds its source total')
        result[name] = np.divide(n, d, out=np.zeros_like(n), where=d != 0)
    return pd.DataFrame(result, index=frame.index)


def validate_variant(contract, config, state):
    declared = (contract.get('feature_variant'), config['features'].get('context_variant'),
                state.get('context_ratios', {}).get('variant'))
    if all(v is None for v in declared):
        return
    if (declared != (VARIANT,)*3 or contract['history_policy'] != ROLLING_POLICY
            or state['columns'][-4:] != COLUMNS or len(state['columns']) != 79
            or state['context_ratios']['columns'] != COLUMNS
            or state['context_ratios']['formulas'] != [dict(name=n, numerator=a, denominator=list(d)) for n,a,d in RATIOS]
            or state['context_ratios']['fit_scope'] != 'permitted fit only'):
        raise ValueError('Unsupported or inconsistent context feature variant')


def augment_preparation(base, raw, root):
    """Fit only four new scaler columns. Original CSV fields stay byte literals."""
    from experiment import allocate, finish, verify
    base = Path(base)
    files = verify(base, ['contract.json', 'config.json', 'feature_state.json', 'development.json',
                          'train.csv', 'validation.csv', 'assessment.csv'])
    contract, state, config = [load_json(base/n) for n in ('contract.json', 'feature_state.json', 'config.json')]
    if (contract['scope'] != 'development_group_cv' or contract['history_policy'] != ROLLING_POLICY
            or contract.get('feature_variant') or len(state['columns']) != 75
            or raw.item_id.duplicated().any() or not raw.label.isin([0, 1]).all()
            or set(raw.split) != {'train', 'validation', 'assessment'}
            or raw.groupby('account_id').split.nunique().max() != 1
            or raw.groupby('group').split.nunique().max() != 1):
        raise ValueError('Matching isolated rolling fit/calibration/assessment preparation required')
    roles = load_json(base/'development.json')['account_roles']
    if not raw.account_id.map(roles).eq(raw.split).all():
        raise ValueError('Context rows differ from saved role assignments')
    values = ratio_values(raw)
    fitted = values.loc[raw.split.eq('train')].to_numpy(float)
    if not len(fitted):
        raise ValueError('Context scaler needs permitted fit rows')
    mean, std = fitted.mean(axis=0), fitted.std(axis=0)
    scale = np.where(std > 1e-12, std, 1.)
    scaled = pd.DataFrame(((values.to_numpy()-mean)/scale).astype(np.float32), columns=COLUMNS, index=raw.item_id)
    path = allocate(root, 'cert_context_preparation')
    try:
        for role in ('train', 'validation', 'assessment'):
            frame = pd.read_csv(base/(role+'.csv'))
            expected = raw.loc[raw.split.eq(role)].sort_values(['account_id', 'date', 'item_id'])
            if (frame.event_id.tolist() != expected.item_id.tolist() or frame.user_id.tolist() != expected.account_id.tolist()
                    or frame.label.tolist() != expected.label.tolist()
                    or not np.array_equal(pd.to_datetime(frame.timestamp).to_numpy(), pd.to_datetime(expected.date).to_numpy())):
                raise ValueError('Base preparation metadata differs from raw context rows')
            # Parsing/re-writing floats with pandas could change the existing
            # float32-to-CSV boundary. Keep every original field literal.
            with (base/(role+'.csv')).open(newline='') as src, (path/(role+'.csv')).open('w', newline='') as dst:
                reader, writer = csv.reader(src), csv.writer(dst)
                writer.writerow(next(reader)+COLUMNS)
                for row in reader:
                    writer.writerow(row+[str(v) for v in scaled.loc[row[0]].to_numpy(np.float32)])
            actual = pd.read_csv(path/(role+'.csv'))
            if not np.array_equal(actual[state['columns']].to_numpy(), frame[state['columns']].to_numpy()):
                raise ValueError('Context augmentation changed common numeric values')
        updated = deepcopy(state)
        updated.update(columns=state['columns']+COLUMNS, mean=state['mean']+mean.tolist(), scale=state['scale']+scale.tolist(),
            context_ratios=dict(variant=VARIANT, columns=COLUMNS, fit_scope='permitted fit only',
                formulas=[dict(name=n, numerator=a, denominator=list(d)) for n,a,d in RATIOS],
                ordered_fit_ids_sha256=payload_sha256(raw.loc[raw.split.eq('train'), 'item_id'].tolist()),
                base_state_sha256=files['feature_state.json']))
        config['features']['context_variant'] = VARIANT
        contract.update(preparation_id=path.name, tabular_columns=updated['columns'], sequence_columns=updated['columns'], feature_variant=VARIANT)
        validate_variant(contract, config, updated)
        save_json(updated, path/'feature_state.json'); save_json(config, path/'config.json'); save_json(contract, path/'contract.json')
        for name in ('development.json', 'history_dependencies.jsonl.gz', 'file_usb_dependencies.jsonl.gz', 'cohort_report.json', 'environment.json'):
            verify(base, [name]); shutil.copy2(base/name, path/name)
        save_json(dict(base_preparation=str(base), base_manifest_sha256=file_sha256(base/'complete.json'),
            base_state_sha256=files['feature_state.json'], common_values_exact=True,
            context_scaler_fit_only=True, implementation_sha256=file_sha256(Path(__file__))), path/'lineage.json')
        finish(path)
        return path
    except BaseException as error:
        save_json(dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', reason=str(error)), path/'status.json')
        raise
