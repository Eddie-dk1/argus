"""Expose sealed CERT investigation/reference results without rerunning them."""
from pathlib import Path

from experiment import allocate,finish,verify
from experiment_tracking import file_sha256
from utils import load_json,save_json


def view(artifact,root,kind,*,expected_manifest=None):
    artifact,root=Path(artifact).resolve(),Path(root).resolve()
    if root.is_relative_to(artifact):
        raise ValueError('View output must be outside immutable source artifact')
    digest=file_sha256(artifact/'complete.json')
    if expected_manifest is not None and digest!=expected_manifest:
        raise ValueError('Evidence artifact manifest differs')
    verify(artifact)
    summary=load_json(artifact/'summary.json')
    expected={'investigate':'argus.cert_investigation.v1','references':'argus.cert_references.v1'}
    if kind not in expected or summary.get('schema_version')!=expected[kind]:
        raise ValueError('Evidence artifact has a different schema/kind')
    models,preparations,cases={},{},[]
    for path in sorted((artifact/'cases').glob('*.json')):
        case=load_json(path)
        cases.append(dict(item_id=case.get('item_id',case.get('case',{}).get('item_id')),file=str(path),sha256=file_sha256(path)))
        if kind=='investigate':
            for row in case['model_comparisons']:
                key=(row['series'],row['job_id'],row['profile'])
                models[':'.join(key)]={k:row[k] for k in ('model_manifest_sha256','score_policy','threshold','feature_policy','seed','profile')}
            rows=case['numeric_inputs'].values()
        else:
            for row in case['residuals']:
                models[row['job_id']]={k:row[k] for k in ('model_manifest_sha256','score_policy','threshold','policy')}
            rows=case['references'].values()
        for row in rows:
            preparations[row['preparation_id']]={k:row[k] for k in ('preparation_manifest_sha256','feature_state_sha256','feature_columns')}
    output=allocate(root,'cert_evidence_view')
    save_json(dict(schema_version='argus.cert_evidence_view.v1',kind=kind,source=str(artifact),source_id=artifact.name,
        source_manifest_sha256=digest,evidence_scope='reused_primary_train_development_diagnostics',
        source_summary=summary,research_fits=0,new_threshold_selections=0,model_replays=0,
        model_bindings=models,preparation_bindings=preparations,cases=cases,
        independent_confirmation=False,active_model_changed=False),output/'summary.json')
    (output/'report.md').write_text(f'# CERT {kind}\n\n[Исходный отчёт]({artifact}/report.md).\n\nПросмотр sealed diagnostics, без обучения или повторного scoring.\n')
    if file_sha256(artifact/'complete.json')!=digest:
        raise ValueError('Evidence source changed during view')
    finish(output);return output
