"""Read sealed view metadata without importing models or deserializing checkpoints."""
import hashlib
import json
import math
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REGISTRY = PROJECT / 'configs/cert_s6_hgb_threshold_protocol_v1.json'


def catalog(root, runs):
    root = root.expanduser().resolve()
    if runs:
        entries = [(p.name, p.expanduser().resolve(), None) for p in runs]
    else:
        rotations = json.loads(REGISTRY.read_text())['rotations']
        entries = []
        for row in rotations:
            ref = row['roles']['calibration']
            relative = Path(ref['bundle']).relative_to('results/experiments')
            entries.append((row['job'], root / relative, ref['manifest_sha256']))
    if any(not p.resolve().is_relative_to(root) for _, p, _ in entries):
        raise ValueError('Run outside the declared artifact root')
    return entries


def sealed_files(root, entry):
    name, folder, expected = entry
    folder = folder.resolve()
    if not folder.is_relative_to(root.resolve()):
        raise ValueError('Source outside artifact root')

    def read(name, limit=4 * 1024 * 1024):
        path = folder / name
        if path.is_symlink() or path.stat().st_size > limit:
            raise ValueError('Unsupported metadata file')
        return path.read_bytes()

    seal = read('complete.json')
    digest = hashlib.sha256(seal).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError('Different run manifest')
    files = json.loads(seal)['files']

    def verified(name, limit=4 * 1024 * 1024):
        raw = read(name, limit)
        if hashlib.sha256(raw).hexdigest() != files[name]:
            raise ValueError('Changed metadata')
        return raw

    return digest, files, verified


def overview(root, entry):
    name, folder, _ = entry
    digest, files, verified = sealed_files(root, entry)

    def record(name):
        return json.loads(verified(name))

    if record('status.json')['status'] != 'complete':
        raise ValueError('Incomplete run')
    contract = record('contract.json')
    operating = 'operating_points.json' in files
    if operating == ('selection.json' in files):
        raise ValueError('Ambiguous run format')
    source = record('lineage.json' if operating else 'selection.json')
    if operating:
        if source['no_refit'] is not True or source['calibration_only'] is not True:
            raise ValueError('Unsupported operating bundle')
        raw_profiles = record('operating_points.json')
        evidence = 'operating_points.json'
    else:
        if source['test_accessed'] is not False:
            raise ValueError('Unsupported candidate')
        evidence = 'metrics_validation.json'
        raw_profiles = {'legacy_f1': {**source, 'calibration_metrics': record(evidence)}}
    profiles = {}
    for key, profile in raw_profiles.items():
        threshold = profile['threshold']
        if type(threshold) not in (int, float) or not math.isfinite(threshold):
            raise ValueError('Invalid cutoff')
        m = profile['calibration_metrics']
        (tn, fp), (fn, tp) = m['confusion_matrix']
        support = m['support']
        if (any(type(v) is not int or v < 0 for v in (tn,fp,fn,tp))
                or (support['normal'],support['anomaly'],support['total']) != (tn+fp,fn+tp,tn+fp+fn+tp)):
            raise ValueError('Inconsistent saved support')
        for meta in (contract, source, profile):
            if meta.get('decision_operator', '>=') != '>=' or meta.get('score_direction', 'higher_is_more_anomalous') != 'higher_is_more_anomalous':
                raise ValueError('Unsupported decision semantics')
        for field in ('precision', 'recall', 'f1_score', 'pr_auc'):
            value = m[field]
            if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
                raise ValueError('Invalid saved metric')
        if profile.get('eligible_on_calibration') is not None and type(profile['eligible_on_calibration']) is not bool:
            raise ValueError('Invalid eligibility')
        profiles[key] = dict(threshold=threshold, eligible=profile.get('eligible_on_calibration'),
            limit=profile.get('max_fp_per_1000'), minimumRecall=profile.get('minimum_recall'),
            precision=m['precision'] if tp+fp else None, recall=m['recall'], f1=m['f1_score'], ap=m['pr_auc'],
            fp1000=1000*fp/(tn+fp) if tn+fp else None, tn=tn, fp=fp, fn=fn, tp=tp)
    if not profiles:
        raise ValueError('No saved profiles')
    return dict(name=name, bundle=folder.name, manifest=digest, model=source['model'], scenario=contract['scenario'],
        preparation=contract['preparation_id'], role='calibration' if operating else 'validation',
        source=evidence, profiles=profiles)
