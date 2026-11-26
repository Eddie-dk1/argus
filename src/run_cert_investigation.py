"""S4 step 2: frozen CERT error investigation, without training/calibration."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import gzip
from itertools import groupby
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[variable] = '1'

import numpy as np
import pandas as pd

from cert_investigation import (case_contexts, feature_diagnostics, native, pairwise_decisions,
                                reconstruct_features, select_cases)
from cert_investigation_sources import reaggregate_accounts, verify_saved_context, verify_saved_membership
from datasets.cert_days import FEATURES, SOURCES
from experiment import allocate, finish
from experiment_tracking import environment_metadata, file_sha256, payload_sha256
from frozen_diagnostics import cohort_diagnostics, descriptive_metrics
from inference import load_frozen_run
from run_frozen_diagnostics import (PreparationContext, bound_inputs, checked_artifact, exact,
                                   no_training, read_catalog, read_primary_metadata, TEST_FILES)
from utils import compute_classification_metrics, load_json, save_json


PROJECT = Path(__file__).resolve().parents[1]


def json_save(value, path):
    path.write_text(json.dumps(native(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_selected_jsonl(path, wanted):
    rows = {}
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            if row['item_id'] in wanted:
                if row['item_id'] in rows:
                    raise ValueError('Duplicate dependency record')
                rows[row['item_id']] = row
    if set(rows) != set(wanted):
        raise ValueError('Missing selected history dependency')
    return rows


def load_primary(days, digest):
    metadata, evidence = read_primary_metadata(days, digest)
    # Filter original primary train before any data join or account selection.
    parts = [chunk.loc[chunk.split.eq('train')].copy() for chunk in pd.read_csv(days / 'account_days.csv', chunksize=50000)]
    primary = pd.concat(parts, ignore_index=True)
    exact(primary.item_id.to_numpy(), metadata.item_id.to_numpy(), 'primary day order')
    return primary, evidence


def primary_predictions(series, primary, evidence):
    rows = []
    metadata = primary.set_index('item_id')
    for row in series['operating_points']['summary']['results']:
        if row['name'] != 'hgb_rolling' or row['seed'] != 42:
            continue
        path = Path(row['assessment'])
        checked_artifact(path, row['assessment_manifest_sha256'], ['predictions_assessment.npz'])
        with np.load(path / 'predictions_assessment.npz', allow_pickle=False) as a:
            frame = metadata.loc[a['item_ids'], ['account_id', 'day_key', 'date', 'group', 'label']].reset_index()
            exact(frame.label.to_numpy(), a['y'], 'primary prediction labels')
            frame['score'] = a['scores']
            frame['threshold'] = row['operating_points']['fp1_per_1000']['threshold']
            exact(a['scores'] >= frame.threshold.to_numpy(), a['fp1_per_1000'], 'primary threshold rule')
        frame['fold'] = row['fold']
        frame['scenario_3'] = frame.day_key.map(lambda k: '3' in evidence.get(k, {}).get('scenarios', set()))
        rows.append(frame)
    frame = pd.concat(rows, ignore_index=True)
    ordered = primary.sort_values(['account_id', 'date', 'item_id'])
    eligible = ordered.loc[ordered.groupby('account_id').cumcount().ge(4)]
    exact(np.sort(frame.item_id.to_numpy()), np.sort(eligible.item_id.to_numpy()), 'primary endpoints exactly once')
    return frame


def source_specs(days):
    manifest = load_json(days / 'raw_manifest.json')
    counts = load_json(days / 'quality_report.json')['sources']
    result = {}
    for source in SOURCES:
        matching = [r for r in manifest['files'] if r['path'] == f'raw/r4.2/r4.2/{source}.csv']
        if len(matching) != 1 or matching[0]['sha256'] != counts[source]['sha256']:
            raise ValueError('Ambiguous/unbound publisher source')
        result[source] = dict(matching[0], rows=counts[source]['rows'])
    return result


def paired_name(series, row, profile):
    if row['seed'] != 42:
        return None
    if series == 'operating_points':
        names = {('hgb_rolling', 'fp1_per_1000'): 'hgb_primary', ('hgb_rolling', 'legacy_f1'): 'hgb_legacy',
            ('rf_rolling', 'fp1_per_1000'): 'rf_rolling_fp1', ('rf_frozen', 'fp1_per_1000'): 'rf_frozen_fp1',
            ('rf_rolling', 'legacy_f1'): 'rf_rolling_legacy', ('rf_frozen', 'legacy_f1'): 'rf_frozen_legacy'}
        return names.get((row['name'], profile))
    if row['policy'] == 'file_usb_rolling_v4':
        return {'isolation_forest': 'if_rolling', 'lstm_autoencoder': 'lstm_window_rolling',
                'lstm_endpoint': 'lstm_endpoint_rolling'}.get(row['model'])
    return None


def trace_models(catalog, primary, evidence, cases, contexts, rebuilt, raw_contexts, output, protocol, bindings):
    wanted_cases = {r['item_id']: r for r in cases}
    comparisons, inputs, histories = defaultdict(list), defaultdict(dict), defaultdict(dict)
    reports, primary_reports, account_reports, paired = [], [], [], defaultdict(dict)
    registry = {(r['series'], r['job_id']): r for r in bindings['runs']}
    ordered = sorted(catalog, key=lambda r: (r['row']['preparation'], r['series'], r['row']['job_id']))
    checked_models = 0
    for path, entries in groupby(ordered, key=lambda r: r['row']['preparation']):
        entries = list(entries)
        first = entries[0]
        row, fold = first['row'], first['row']['fold']
        fold_cases = [r for r in cases if r['fold'] == fold]
        case_ids = {r['item_id'] for r in fold_cases}
        accounts = {r['account_id'] for r in fold_cases}
        folds = load_json(first['source'] / f'folds/fold_{fold}.json')
        context = PreparationContext(path, row['preparation_manifest_sha256'], primary, folds)
        if any(folds['account_roles'][r['account_id']] != 'assessment' for r in fold_cases):
            raise ValueError('Selected case is outside its assessment fold')
        raw = rebuilt.loc[rebuilt.account_id.isin(accounts)].copy()
        raw['split'] = raw.account_id.map(folds['account_roles'])
        reconstructed, dependencies = reconstruct_features(raw, raw_contexts, context.state,
            output / 'reconstruction' / context.path.name)
        saved = context.frames['assessment']
        selected_frame = saved.loc[saved.user_id.isin(accounts)]
        exact(reconstructed.loc[selected_frame.event_id].to_numpy(),
              selected_frame[context.state['columns']].to_numpy(), 'source to frozen prepared features', dtype=True)
        dependency_rows = {}
        for kind, new_path in dependencies.items():
            if new_path is None:
                continue
            wanted = set(raw.item_id)
            new = read_selected_jsonl(new_path, wanted)
            old_name = 'history_dependencies.jsonl.gz' if kind == 'history' else 'file_usb_dependencies.jsonl.gz'
            checked_artifact(context.path, context.digest, [old_name])
            old = read_selected_jsonl(context.path / old_name, wanted)
            if new != old:
                raise ValueError('Reconstructed history dependencies differ from saved preparation')
            dependency_rows[kind] = new
        policy = row['policy']
        for item in case_ids:
            members = contexts[item]['model_window']
            history = dict(preparation_id=context.path.name, preparation_manifest_sha256=context.digest,
                state_sha256=context.files['feature_state.json'],
                members={m: {kind: values[m] for kind, values in dependency_rows.items()} for m in members},
                global_reference='Saved fit-only state, no refit; source preparation train.csv/contract hashes in bindings.')
            references = set()
            for values in history['members'].values():
                h = values['history']
                references.update(h['rolling30_members'])
                references.update(h['rolling7_members'])
                if h.get('previous_active_item_id'):
                    references.add(h['previous_active_item_id'])
                if 'file_usb' in values:
                    references.update(values['file_usb']['profile_members'])
            history['explicit_members_outside_model_window'] = sorted(references - set(members))
            history['expanding_novelty_predecessor_chain'] = (contexts[item]['history_outside_window']
                if context.state['policy'] != 'cert_frozen_global_only_v2' else [])
            histories[item][policy] = history
        for entry in entries:
            row, series = entry['row'], entry['series']
            binding = registry[series, row['job_id']]
            if row['fold'] != fold or row['policy'] != policy:
                raise ValueError('Preparation crosses fold/policy')
            artifact = Path(row.get('frozen_candidate', row['candidate']))
            digest = row.get('frozen_candidate_manifest_sha256', row['candidate_manifest_sha256'])
            runtime = load_frozen_run(artifact, profile='legacy_f1', expected_manifest_sha256=digest)
            assessment = Path(row['assessment'])
            files = checked_artifact(assessment, row['assessment_manifest_sha256'])
            outer, yo = bound_inputs(assessment, 'assessment_inputs.npz', files, runtime, context, 'assessment')
            calibration, yc = bound_inputs(artifact, 'validation_inputs.npz', runtime.artifact_hashes, runtime, context, 'calibration')
            with np.load(assessment / 'predictions_assessment.npz', allow_pickle=False) as a:
                stored = {k: a[k] for k in a.files}
            scores = runtime.score(outer)  # Full original batches, including CPU LSTM batch128.
            exact(scores, stored['scores'], 'full-batch frozen assessment scores', dtype=True)
            exact(outer.item_ids, stored['item_ids'], 'assessment prediction IDs')
            exact(yo, stored['y'], 'assessment prediction labels')
            if series == 'operating_points':
                choices = load_json(artifact / 'operating_points.json')
                with np.load(artifact / 'predictions_calibration.npz', allow_pickle=False) as a:
                    cal = {k: a[k] for k in a.files}
            else:
                choices = {'legacy_f1': dict(threshold=runtime.spec.threshold,
                    calibration_metrics=row['validation_metrics'])}
                data = pd.read_csv(artifact / 'predictions_validation.csv', float_precision='round_trip')
                cal = dict(item_ids=data.item_id.to_numpy(str), y=data.y_true.to_numpy(),
                    scores=data.score.to_numpy(dtype=scores.dtype), predictions=data.prediction.to_numpy())
            exact(cal['item_ids'], calibration.item_ids, 'calibration prediction IDs')
            exact(cal['y'], yc, 'calibration prediction labels')
            if set(choices) != set(binding['profiles']) or runtime.spec.score_policy != binding['score_policy']:
                raise ValueError('Score/profile policy differs from frozen step1 binding')
            positions = {item: i for i, item in enumerate(outer.item_ids)}
            input_kind = 'sequence' if runtime.spec.model == 'lstm_autoencoder' else 'tabular'
            for item in case_ids:
                i = positions[item]
                exact(outer.member_ids[i], np.asarray(contexts[item]['model_window']), 'selected case window order')
                key = policy + ':' + input_kind
                value = dict(feature_columns=list(outer.feature_columns), dtype=str(outer.X.dtype),
                    values=outer.X[i].tolist(), ordered_member_ids=outer.member_ids[i].tolist(),
                    preparation_id=outer.preparation_id, preparation_manifest_sha256=outer.preparation_manifest_sha256,
                    feature_state_sha256=outer.feature_state_sha256, input_source=str(assessment),
                    input_source_sha256=files['assessment_inputs.npz'])
                if key in inputs[item]:
                    old = inputs[item][key]
                    exact(np.asarray(old['values'], dtype=old['dtype']), outer.X[i], 'shared exact numerical input', dtype=True)
                else:
                    inputs[item][key] = value
            for profile, choice in choices.items():
                threshold = choice['threshold']
                if threshold != binding['profiles'][profile]['threshold']:
                    raise ValueError('Numeric threshold differs from step1 binding')
                decision_key = profile if series == 'operating_points' else 'predictions'
                predicted = (scores >= threshold).astype(np.int64)
                cp = (cal['scores'] >= threshold).astype(np.int64)
                exact(predicted, stored[decision_key], 'frozen assessment decisions', dtype=True)
                exact(cp, cal[decision_key], 'frozen calibration decisions', dtype=True)
                name = paired_name(series, row, profile)
                if name:
                    if name in paired[fold]:
                        raise ValueError('Duplicate paired control')
                    paired[fold][name] = dict(ids=outer.item_ids, y=yo, prediction=predicted)
                for role, batch, y, s, p in (('calibration', calibration, yc, cal['scores'], cp),
                                            ('assessment', outer, yo, scores, predicted)):
                    metrics = compute_classification_metrics(y, p, s)
                    expected = choice['calibration_metrics'] if role == 'calibration' else (
                        row['assessment_metrics'][profile] if series == 'operating_points' else row['assessment_metrics'])
                    if metrics != expected:
                        raise ValueError('Full-population saved metrics do not reproduce')
                    descriptive, undefined = descriptive_metrics(y, p, s)
                    reports.append(dict(series=series, job_id=row['job_id'], method=row['model'], policy=policy,
                        seed=row['seed'], fold=fold, profile=profile, role=role, threshold=threshold,
                        metrics=descriptive, undefined=undefined))
                    if name == 'hgb_primary':
                        diagnostic = cohort_diagnostics(batch.item_ids, y, s, p, primary, evidence,
                            history=context.history[role], flags=context.flags[role])
                        values = context.frames[role].set_index('event_id').loc[batch.item_ids, list(batch.feature_columns)]
                        diagnostic.update(fold=fold, role=role,
                            feature_values=feature_diagnostics(values, y, p, protocol['population_diagnostics']['feature_quantiles']))
                        raw_background = primary.set_index('item_id').loc[batch.item_ids[y == 0]]
                        diagnostic['background_raw_feature_means'] = raw_background[
                            protocol['population_diagnostics']['account_raw_features']].mean().to_dict()
                        primary_reports.append(diagnostic)
                        if role == 'assessment':
                            metadata = primary.set_index('item_id').loc[batch.item_ids]
                            background = metadata.loc[y == 0]
                            fp_counts = metadata.loc[(y == 0) & (p == 1)].groupby('account_id').size()
                            selected_raw = protocol['population_diagnostics']['account_raw_features']
                            means = background.groupby('account_id')[selected_raw].mean()
                            support = background.groupby('account_id').size()
                            for account, number in fp_counts.sort_values(ascending=False).items():
                                account_reports.append(dict(account_id=account, fold=fold, fp=int(number),
                                    background_endpoints=int(support.loc[account]),
                                    fp_per_1000=1000 * number / support.loc[account],
                                    background_raw_feature_means=means.loc[account].to_dict()))
                for item in case_ids:
                    i = positions[item]
                    comparisons[item].append(dict(series=series, job_id=row['job_id'], method=row['model'],
                        feature_policy=policy, seed=row['seed'], profile=profile, score=float(scores[i]),
                        score_dtype=str(scores.dtype), threshold=threshold, decision=int(predicted[i]),
                        score_policy=runtime.spec.score_policy, direction=runtime.spec.score_direction,
                        operator=runtime.spec.decision_operator, eligible_on_calibration=choice.get('eligible_on_calibration'),
                        input_key=policy + ':' + input_kind, model_manifest_sha256=digest,
                        model_source=str(artifact), assessment_manifest_sha256=row['assessment_manifest_sha256']))
            checked_models += 1
            print(json.dumps(dict(models_replayed=checked_models, job=row['job_id'], source_to_input_exact=True)), flush=True)
    if checked_models != len(catalog) or len(reports) != 390:
        raise ValueError('Missing frozen model/profile role coverage')
    for case in cases:
        if len(comparisons[case['item_id']]) != 65 or len(inputs[case['item_id']]) != 8:
            raise ValueError('Missing per-case frozen comparison/input')
    return dict(comparisons=comparisons, inputs=inputs, histories=histories, role_reports=reports,
                primary_reports=primary_reports, account_reports=account_reports, paired=paired)


def run(processed, raw_root, root, config_path):
    config = load_json(config_path)
    protocol_path = PROJECT / config['quality_protocol']['path']
    if (config['plan_id'] != 'cert_s4_investigation_v1' or config['budget']['research_fits'] != 0
            or config['budget']['new_threshold_selections'] != 0
            or file_sha256(protocol_path) != config['quality_protocol']['sha256']):
        raise ValueError('Unsupported or changed investigation protocol')
    protocol = load_json(protocol_path)
    binding_path = PROJECT / config['control_bindings']['path']
    if file_sha256(binding_path) != config['control_bindings']['sha256']:
        raise ValueError('Step1 control bindings changed')
    bindings = load_json(binding_path)
    if shutil.disk_usage(processed).free < config['budget']['minimum_free_gib'] * 2**30:
        raise ValueError('Insufficient source-volume free space')
    s3_plan = load_json(PROJECT / 'configs/s3_frozen_diagnostics_v1.json')
    catalog, series = read_catalog(processed / protocol['sources']['model_variants']['id'],
                                   processed / protocol['sources']['operating_points']['id'], s3_plan)
    if {(e['series'], e['row']['job_id']) for e in catalog} != {(r['series'], r['job_id']) for r in bindings['runs']}:
        raise ValueError('Control registry coverage changed')
    output = allocate(root, 'cert_investigation')
    print('OUTPUT ' + str(output), flush=True)
    try:
        json_save(config, output / 'plan.json')
        json_save(environment_metadata(), output / 'environment.json')
        source_files = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', 'src'], cwd=PROJECT).decode().split('\0')
        implementation = {}
        for name in sorted(set(filter(None, source_files))):
            if not name.endswith('.py'):
                continue
            source = PROJECT / name
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            implementation[name] = file_sha256(source)
        json_save(implementation, output / 'implementation_sha256.json')
        days = processed / protocol['sources']['daily']['id']
        digest = protocol['sources']['daily']['manifest_sha256']
        checked_artifact(days, digest, ['quality_report.json', 'raw_manifest.json', 'day_context.jsonl.gz',
            *[s + '_membership.csv.gz' for s in SOURCES]])
        primary, evidence = load_primary(days, digest)
        predictions = primary_predictions(series, primary, evidence)
        selection = config['selection']
        cases, coverage = select_cases(predictions, limit=selection['maximum_per_type_per_fold'],
            scenario_3_expected=selection['scenario_3_expected_positive_endpoints'], maximum=selection['maximum_cases'])
        contexts = case_contexts(primary, cases, length=5, following=config['context']['subsequent_active_days'])
        json_save(dict(schema_version='argus.cert_case_selection.v1', cases=cases, coverage=coverage,
            protocol_sha256=file_sha256(config_path)), output / 'selection.json')
        accounts = {r['account_id'] for r in cases}
        selected = primary.loc[primary.account_id.isin(accounts)].copy()
        positives, attributions = {}, defaultdict(list)
        allowed = set(selected.day_key)
        with (days / 'positive_evidence.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['day_key'] in allowed:
                    positives[row['source'], row['event_id']] = row['day_key']
                    attributions[row['day_key']].append(row)
        with no_training(), patch('datasets.cert_file_usb.fit_global', side_effect=AssertionError('Refit forbidden')):
            rebuilt, raw_contexts, day_catalog, raw_checks = reaggregate_accounts(raw_root, source_specs(days),
                selected, positives, output / 'raw')
            membership = verify_saved_membership(days, selected, day_catalog)
            context_checks = verify_saved_context(days, selected, raw_contexts)
            json_save(day_catalog, output / 'day_catalog.json')
            json_save(raw_contexts, output / 'raw_contexts.json')
            json_save(dict(raw_sources=raw_checks, membership=membership, contexts=context_checks,
                reaggregated_days=len(rebuilt), selected_accounts=len(accounts),
                protocol_sha256=file_sha256(config_path), selected_day_ids_sha256=payload_sha256(selected.item_id.tolist())),
                output / 'source_checks.json')
            finish(output / 'raw')
            trace = trace_models(catalog, primary, evidence, cases, contexts, rebuilt, raw_contexts, output, config, bindings)
        case_dir = output / 'cases'
        case_dir.mkdir()
        case_index = []
        primary_lookup = primary.set_index('item_id')
        for number, case in enumerate(cases, 1):
            item = case['item_id']
            ctx = contexts[item]
            window = [day_catalog[primary_lookup.loc[m, 'day_key']] for m in ctx['model_window']]
            subsequent = [day_catalog[primary_lookup.loc[m, 'day_key']] for m in ctx['subsequent_context']]
            primary_prediction = next(r for r in trace['comparisons'][item] if r['series'] == 'operating_points'
                and r['method'] == 'hist_gradient_boosting' and r['seed'] == 42 and r['profile'] == 'fp1_per_1000')
            detail = dict(schema_version='argus.cert_investigated_case.v1', item_id=item,
                selection=case['selection_reasons'], fold=case['fold'], account_id=case['account_id'],
                source_label=dict(label=case['label'], definition='Existing observable account-day label; background is no observed positive.',
                    evidence=attributions.get(case['day_key'], [])), primary_prediction=primary_prediction,
                model_window=window, additional_history=ctx['history_outside_window'],
                history_by_preparation=trace['histories'][item], subsequent_context=subsequent,
                subsequent_context_used_in_input=False, numeric_inputs=trace['inputs'][item],
                model_comparisons=trace['comparisons'][item],
                research_commentary=dict(observed_facts=[f"Frozen HGB decision is {case['prediction']} with observed label {case['label']}.",
                    f"Five active-day members are exact; {len(ctx['history_outside_window'])} earlier active days support the primary expanding-vocabulary history.",
                    f"Endpoint has {window[-1]['raw_features']['total_events']} events, {window[-1]['raw_features']['file_events']} file events and {window[-1]['raw_features']['connect_count']} USB connects."],
                    possible_explanations=['Value/history patterns and model disagreement are descriptive evidence; this trace does not identify a cause of the incident or error.'],
                    hypotheses=['Use fixed full-population feature contrasts to assess the already declared regularization/context hypotheses; do not add trials from this case.']))
            filename = f'case_{number:03d}.json'
            json_save(detail, case_dir / filename)
            case_index.append(dict(number=number, item_id=item, file='cases/' + filename, kind=case['type'],
                fold=case['fold'], account_id=case['account_id'], date=case['date'], selection=case['selection_reasons']))
        decisions, labels = {}, []
        for fold in sorted(trace['paired']):
            paired = trace['paired'][fold]
            if set(paired) != set(config['population_diagnostics']['pairwise_controls']):
                raise ValueError('Missing named full-population paired control')
            reference = paired['hgb_primary']
            labels.append(reference['y'])
            for name in config['population_diagnostics']['pairwise_controls']:
                exact(paired[name]['ids'], reference['ids'], 'paired full-population endpoints')
                exact(paired[name]['y'], reference['y'], 'paired full-population labels')
                decisions.setdefault(name, []).append(paired[name]['prediction'])
        pairs = pairwise_decisions(np.concatenate(labels), {k: np.concatenate(v) for k, v in decisions.items()})
        full = dict(schema_version='argus.cert_investigation_population.v1',
            population=series['model_variants']['summary']['population'], primary_role_reports=trace['primary_reports'],
            all_model_role_reports=trace['role_reports'], false_alarm_accounts=trace['account_reports'],
            paired_decision_complementarity=pairs, diagnostic_sample_used_for_population_metrics=False,
            pooled_rank_metrics=False, independent_confirmation=False)
        json_save(full, output / 'population_diagnostics.json')
        json_save(case_index, output / 'case_index.json')
        metric_rows = []
        for row in trace['role_reports']:
            metric_rows.append({**{k: row[k] for k in ('series', 'job_id', 'method', 'policy', 'seed', 'fold', 'profile', 'role', 'threshold')},
                **{k: row['metrics'][k] for k in ('precision', 'recall', 'f1_score', 'pr_auc', 'tp', 'fp', 'fn', 'tn', 'fp_per_1000_background')}})
        pd.DataFrame(metric_rows).to_csv(output / 'population_metrics.csv', index=False)
        summary = dict(schema_version='argus.cert_investigation.v1', case_count=len(cases),
            scenario_3_positive_cases=sum(bool(r['scenario_3']) for r in cases), selection_coverage=coverage,
            models_replayed=len(catalog), decision_profiles=195, case_model_answers=65 * len(cases),
            exact_source_to_inputs=True, exact_membership=True, role_reports=len(trace['role_reports']),
            research_fits=0, new_threshold_selections=0, independent_confirmation=False,
            source_manifest_sha256={k: v['manifest_sha256'] for k, v in s3_plan['sources'].items()},
            protocol_sha256=file_sha256(config_path), quality_protocol_sha256=file_sha256(protocol_path),
            limits=config['limits'])
        from cert_investigation_report import write_report
        write_report(output, summary, full, case_index)
        json_save(summary, output / 'summary.json')
        for name, digest in implementation.items():
            if file_sha256(PROJECT / name) != digest:
                raise ValueError('Investigation implementation changed while running')
        if file_sha256(config_path) != summary['protocol_sha256']:
            raise ValueError('Investigation protocol changed while running')
        finish(output)
        return output
    except BaseException as error:
        save_json(dict(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed', reason=str(error)), output / 'status.json')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=PROJECT / 'configs/cert_s4_investigation_v1.json')
    args = parser.parse_args()
    protected = args.processed.resolve().parent
    if args.root.resolve().is_relative_to(protected) or args.root.resolve().is_relative_to(args.raw_root.resolve()):
        raise ValueError('Use an existing output root outside immutable source trees')
    blocked = []

    def guard(event, arguments):
        if event != 'open' or not isinstance(arguments[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.fsdecode(arguments[0])).resolve()
        mode, flags = arguments[1:3]
        writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or bool(
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        if path.name in TEST_FILES or writing and (path.is_relative_to(protected) or path.is_relative_to(args.raw_root.resolve())):
            blocked.append(str(path))
            raise RuntimeError('Investigation cannot access prepared primary test or overwrite sources')

    sys.addaudithook(guard)
    output = run(args.processed, args.raw_root, args.root, args.config)
    json_save(dict(protected_sources=True, prepared_test_guard=True, blocked_attempts=blocked), output / 'access_guard.json')
    if blocked:
        raise RuntimeError('Investigate blocked source/test access attempts')
    finish(output)
    print(output)


if __name__ == '__main__':
    main()
