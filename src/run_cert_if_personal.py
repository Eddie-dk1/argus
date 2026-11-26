"""Execute the locked, single-use CERT Isolation Forest comparison."""
import argparse
import resource
import signal
import sys
import time
from pathlib import Path
from shutil import disk_usage

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from threadpoolctl import threadpool_limits

from cert_operating_point import PRIMARY_PROFILE, PROFILES, select_operating_points
from run_cert_rf_personal import gate, require
from run_cert_s6 import (LOCK, PROJECT, check, context, extra, file_sha256, inputs,
                         locations, matrix, read, write)
from utils import compute_classification_metrics

PROTOCOL = PROJECT / 'configs/cert_s6_if_protocol_v1.json'
SEAL = PROJECT / 'configs/cert_if_personal_runtime_v1.json'


def calibration(scores, labels):
    profiles, _ = select_operating_points(scores, labels, {PRIMARY_PROFILE: PROFILES[PRIMARY_PROFILE]})
    profile = profiles[PRIMARY_PROFILE]
    if not np.any(scores >= profile['threshold']):
        profile['calibration_metrics']['precision'] = None
    return profile


def saved_scores(path, ids, labels):
    frame = pd.read_csv(path, float_precision='round_trip')
    require(np.array_equal(ids, frame.item_id) and np.array_equal(labels, frame.y_true)
            and frame.item_id.is_unique and np.isfinite(frame.score).all(), 'Calibration rows differ')
    return frame.score.to_numpy()


def background_fit(model, x, labels):
    require(len(x) == len(labels) and set(np.unique(labels)) == {0, 1}, 'Invalid fit population')
    return model.fit(x[labels == 0])


def inventory(processed):
    protocol = read(PROTOCOL)
    for name, digest in protocol['sources'].items():
        check(PROJECT/name, digest)
    lock = read(LOCK)
    cache = PROJECT/'results/experiments'/lock['study_id']/lock['directory']
    runtime = context(cache)
    prior = read(PROJECT/'configs/cert_s6_personal_context_v2.json')
    study = PROJECT/'results/experiments'/prior['fit_population']['s4_study']/'plan'
    runs = read(PROJECT/'configs/cert_s4_control_bindings_v1.json')['runs']
    controls = {}
    for fold in range(1, 4):
        for subdir, role in [('inner', 'inner'), ('folds', 'outer')]:
            name = f'fold_{fold}'
            check(study/subdir/(name+'.json'), prior['roles'][role+'_roles_sha256'][name])
        final = f'hgb_rolling_seed42_fold{fold}'
        for rotation in (1, 2, 3, 0):
            key = f'H{fold}_H0_inner{rotation}' if rotation else final
            record = runtime['controls'][key]
            train, _, assessment, _ = locations(cache, processed, key, prior)
            entry = dict(fold=fold, rotation=rotation, train=str(train), assessment=str(assessment))
            controls[key] = entry
            for role, directory in [('train', train), ('validation', train), ('assessment', assessment)]:
                check(directory/(role+'_inputs.npz'), record['roles'][role]['input_sha256'])
            for name, digest in record['files'].items():
                check(cache/key/name, digest)
            if rotation:
                continue
            row, = [r for r in runs if r['job_id'] == f'cv_{fold}_file_usb_rolling_v4_isolation_forest']
            bundle = row['trained']
            folder = processed/bundle['path']
            check(folder/'complete.json', bundle['manifest_sha256'])
            for name in ('config.json', 'model.joblib', 'train_inputs.npz',
                         'validation_inputs.npz', 'predictions_validation.csv'):
                check(folder/name, bundle['files'][name])
            model = joblib.load(folder/'model.joblib')
            expected = IsolationForest(n_estimators=200, n_jobs=1, random_state=42)
            require(type(model) is IsolationForest and model.get_params() == expected.get_params(),
                    'Historical estimator mismatch')
            require(row['score_policy'] == 'negative_score_samples_v1'
                    and bundle['files']['validation_inputs.npz'] == record['roles']['validation']['input_sha256']
                    and row['assessment']['files']['assessment_inputs.npz'] == record['roles']['assessment']['input_sha256'],
                    'Historical input or score contract differs')
            with inputs(train, record, 'train') as base, np.load(folder/'train_inputs.npz') as old:
                mask = base['y'] == 0
                require(all(np.array_equal(old[n], base[n][mask]) for n in ('X','y','item_ids')),
                        'Historical fit rows differ')
            with inputs(train, record, 'validation') as z:
                saved_scores(folder/'predictions_validation.csv', z['item_ids'], z['y'])
            entry['reuse'] = bundle
    return cache, runtime['controls'], controls


def prepare(root, processed, cache, record, entry, key, variant):
    folder = root/'jobs'/(key+'_'+variant)
    folder.mkdir()
    policy = 'Q1' if variant == 'B' else 'Q0'
    train = Path(entry['train'])
    reuse = not entry['rotation'] and variant == 'A'
    if reuse:
        bundle = entry['reuse']
        source = processed/bundle['path']
        model_path = check(source/'model.joblib', bundle['files']['model.joblib'])
    else:
        with inputs(train, record, 'train') as z:
            x = matrix(policy, z['X'], extra(cache/key, record, 'train', policy))
            model = background_fit(IsolationForest(n_estimators=200, random_state=42, n_jobs=1), x, z['y'])
        model_path = folder/'model.joblib'
        joblib.dump(model, model_path)
    with inputs(train, record, 'validation') as z:
        if reuse:
            name = 'predictions_validation.csv'
            scores = saved_scores(check(source/name, bundle['files'][name]), z['item_ids'], z['y'])
        else:
            scores = -model.score_samples(matrix(policy, z['X'], extra(cache/key, record, 'validation', policy)))
        profile = calibration(scores, z['y'])
        np.savez_compressed(folder/'calibration.npz', item_ids=z['item_ids'], y=z['y'], scores=scores)
    write(folder/'frozen.json', dict(model=str(model_path), sha256=file_sha256(model_path), profile=profile))
    return file_sha256(folder/'frozen.json')


def assess(root, cache, record, entry, key, variant, digest):
    folder = root/'jobs'/(key+'_'+variant)
    frozen = read(check(folder/'frozen.json', digest))
    model = joblib.load(check(Path(frozen['model']), frozen['sha256']))
    policy = 'Q1' if variant == 'B' else 'Q0'
    with inputs(Path(entry['assessment']), record, 'assessment') as z:
        x = matrix(policy, z['X'], extra(cache/key, record, 'assessment', policy))
        started = time.monotonic()
        scores = -model.score_samples(x)
        seconds = time.monotonic() - started
        labels = z['y']
        require(set(np.unique(labels)) == {0, 1} and np.isfinite(scores).all(), 'Undefined assessment')
        flags = scores >= frozen['profile']['threshold']
        metrics = compute_classification_metrics(labels, flags, scores)
        if not flags.any():
            metrics['precision'] = None
        np.savez_compressed(folder/'decisions.npz', item_ids=z['item_ids'], y=labels, scores=scores, flags=flags)
    tn, fp = metrics['confusion_matrix'][0]
    metrics['fp_per_1000_background'] = 1000*fp/(tn+fp)
    write(folder/'result.json', dict(metrics=metrics, inference_seconds=seconds,
                                    eligible_on_calibration=frozen['profile']['eligible_on_calibration']))
    return metrics['recall'], metrics['fp_per_1000_background'], metrics['pr_auc']


def dispatch(root, controls, ledger, freeze, evaluate):
    """Reserve each fit before execution. All six final freezes precede assessment."""
    current = None
    finals = {}
    rows = {}
    def persist():
        write(root/'ledger.json', ledger)

    def reserve(key, variant):
        nonlocal current
        current = key+'_'+variant
        require(ledger['jobs'][current] == 'pending', 'Slot already consumed')
        if variant == 'B' or controls[key]['rotation']:
            ledger['attempts'] += 1
        ledger['calibration_reservations'] += 1
        require(ledger['attempts'] <= 21 and ledger['calibration_reservations'] <= 24, 'Budget exhausted')
        ledger['jobs'][current] = 'running'
        persist()
        started = time.monotonic()
        digest = freeze(key, variant)
        write(root/'jobs'/current/'cost.json', dict(freeze_seconds=time.monotonic()-started,
              process_peak_rss_bytes=peak_bytes()))
        ledger['jobs'][current] = 'frozen'
        persist()
        return digest

    (root/'jobs').mkdir()
    try:
        ledger['status'] = 'running'
        persist()
        for key, entry in controls.items():
            if entry['rotation']:
                for variant in 'AB':
                    digest = reserve(key, variant)
                    rows[entry['fold'], entry['rotation'], variant] = evaluate(key, variant, digest)
                    ledger['jobs'][current] = 'complete'
                    persist()
        passed, details = gate(rows)
        write(root/'gate.json', dict(passed=passed, metrics=details))
        for key, entry in controls.items():
            if not entry['rotation']:
                for variant in 'AB':
                    if passed:
                        finals[key+'_'+variant] = reserve(key, variant)
                    else:
                        ledger['jobs'][key+'_'+variant] = 'skipped_by_gate'
        if passed:
            require(len(finals) == 6, 'Incomplete outer freeze')
            write(root/'outer_barrier.json', finals)
            ledger['outer_barrier_sha256'] = file_sha256(root/'outer_barrier.json')
            persist()
            for current, digest in read(check(root/'outer_barrier.json', ledger['outer_barrier_sha256'])).items():
                evaluate(*current.rsplit('_', 1), digest)
                ledger['jobs'][current] = 'complete'
                persist()
        ledger['status'] = 'complete' if passed else 'stopped_at_gate'
    except BaseException:
        if current and ledger['jobs'][current] != 'complete':
            ledger['jobs'][current] = 'failed_or_interrupted'
        ledger['status'] = 'incomplete'
        raise
    finally:
        persist()


def peak_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def run(processed):
    seal = read(SEAL)
    root = PROJECT/'results/experiments'/seal['study']
    for name, digest in seal['sources'].items():
        check(PROJECT/name, digest)
    ledger = read(check(root/'ledger.json', seal['initial_ledger_sha256']))
    plan = read(check(root/'plan.json', seal['plan_sha256']))
    started = time.monotonic()
    def limits(*_):
        require(time.monotonic()-started < 14400 and peak_bytes() <= 8*1024**3
                and disk_usage(root).free >= 30*1024**3, 'Resource ceiling reached')
    limits()
    previous = signal.signal(signal.SIGALRM, limits)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1, 1)
        cache, records, controls = inventory(processed)
        require(plan['controls'] == controls, 'Runtime differs from registered controls')
        with threadpool_limits(limits=1):
            dispatch(root, controls, ledger,
                     lambda k,v: prepare(root, processed, cache, records[k], controls[k], k, v),
                     lambda k,v,d: assess(root, cache, records[k], controls[k], k, v, d))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, required=True)
    run(parser.parse_args().processed.resolve())
