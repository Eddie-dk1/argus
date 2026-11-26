"""Readable step-3 evidence; sampled cases never become population metrics."""
from __future__ import annotations

from collections import Counter
import os
from pathlib import Path


def relative_link(path, directory):
    return os.path.relpath(path, directory)


def write_case(output, case):
    entry = case['case']
    filename = output/f"cases/case_{entry['number']:03d}.md"
    lines = [f"# Случай {entry['number']:03d}: {entry['kind']}", '',
        f"Fold {entry['fold']}, account `{entry['account_id']}`, дата {entry['date']}. "
        f"Observable label: {case['source_label']['label']}. "
        f"[Исходный разбор]({relative_link(Path(case['source_case']).with_suffix('.md'), filename.parent)}), "
        f"[JSON](case_{entry['number']:03d}.json).", '',
        'References — наблюдаемый background из разрешённого fit. Сходство и residuals не доказывают причину решения или инцидента.', '']
    for policy, result in sorted(case['references'].items()):
        lines += [f'## Ориентиры: {policy}', '',
            f"Статус: **{result['status']}**; причина: {result['reason']}; "
            f"найдено {len(result['references'])} из максимум 5. "
            f"[Train-only cutoff]({relative_link(output/result['similarity_file'], filename.parent)}).", '']
        if not result['references']:
            lines += ['Надёжного нормального ориентира нет; ближайший далёкий пример не подставляется.', '']
        for i, ref in enumerate(result['references'], 1):
            lines += [f"### Ориентир {i}: RMS {ref['distance']:.6g}", '',
                f"Account `{ref['account_id']}`, endpoint `{ref['item_id']}`; "
                f"5 members, {len(ref['personal_dependencies_outside_window'])} дополнительных historical dependencies. "
                'У всех observable label=0. Exact members, исходные membership files и полный перечень зависимостей находятся в JSON.', '',
                'Крупнейшие абсолютные различия endpoint values HGB/RF в прежних standardized units:', '',
                '| Feature | Query | Reference | Difference |', '|---|---:|---:|---:|']
            for v in sorted(ref['endpoint_feature_comparison'], key=lambda v: (-abs(v['difference']), v['feature']))[:8]:
                lines.append(f"| {v['feature']} | {v['query']:.6g} | {v['reference']:.6g} | {v['difference']:.6g} |")
            lines.append('')
    lines += ['## Ошибки восстановления LSTM', '',
        'В каждом NPZ сохранены exact input, reconstruction и squared residuals для всех пяти дней и каждого признака. '
        'Full-batch reduction совпадает с сохранённым score точно. Для endpoint policy первые четыре дня имеют нулевой вклад в score.', '']
    for r in case['residuals']:
        lines += [f"### {r['policy']} / {r['method']}", '',
            f"Score **{r['score']:.9g}**, threshold {r['threshold']:.9g}, decision {r['decision']}. "
            f"[Численные массивы]({relative_link(output/r['array_file'], filename.parent)}).", '',
            '| День окна | Mean squared residual | Вклад в named score |', '|---|---:|---:|']
        for member, mean, contribution in zip(r['ordered_member_ids'], r['mean_by_time'], r['contribution_by_time'], strict=True):
            lines.append(f'| {member.rsplit(":", 1)[-1]} | {mean:.7g} | {contribution:.7g} |')
        lines += ['', '| Группа признаков | Вклад в named score |', '|---|---:|']
        for name, group in sorted(r['groups'].items(), key=lambda x: (-x[1]['score_contribution'], x[0])):
            lines.append(f"| {name} | {group['score_contribution']:.7g} |")
        lines.append('')
    filename.write_text('\n'.join(lines)+'\n')


def write_report(output, summary, cases):
    lines = ['# S4, пункт 3: нормальные ориентиры и residuals', '',
        'Вклад в качество — диагностика. Новых обучений, выбора decision thresholds, изменения признаков или активной модели нет. '
        'Это прежние development данные, не независимое подтверждение.', '',
        f"Разобраны **{summary['case_count']}** фиксированных случаев: **{summary['query_count']}** поисков "
        f"внутри одинаковой preparation/schema, **{summary['reference_count']}** допустимых references; "
        f"**{summary['lstm_controls']}** LSTM controls, **{summary['residual_case_reports']}** подробных residual reports. "
        'Все полные frozen scores совпали точно.', '',
        '## Разрешённый reference pool', '',
        'Только исходный fit каждого fold. У всех пяти members и actual personal-history dependencies observable label=0. '
        'Это отсутствие наблюдаемого positive, а не гарантия безвредности. Исторические inputs моделей не очищаются и не переобучаются.', '',
        '| Fold / Policy | Fit windows | Eligible | Positive window excluded | Background with positive history excluded | Train cutoff | Anchors |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in summary['preparations']:
        cutoff = 'нет' if r['similarity_cutoff'] is None else f"{r['similarity_cutoff']:.7g}"
        lines.append(f"| {r['fold']} / {r['policy']} | {r['fit_windows']} | {r['eligible_windows']} | "
            f"{r['excluded_positive_window']} | {r['excluded_background_window_with_positive_history']} | {cutoff} | {r['valid_anchors']} |")
    lines += ['', '## Поиск и границы сходства', '',
        'Полный RMS search по flattened float32 standardized five-active-day windows с float64 accumulation. '
        'Cutoff — 95-й percentile nearest cross-group train distances, максимум 256 SHA256-ordered anchors, '
        'минимум 32 valid anchors и две группы. Cutoff заморожен до assessment input access; это граница объяснительного сходства, не decision threshold.', '',
        'Self, numeric duplicates и source overlap с query исключены; возвращаемые окна не пересекаются по members и не повторяют numeric values. '
        'Hash-bound source-qualified unique event IDs позволяют проверить source overlap через exact day dependencies. '
        'Слишком далёкий пример не становится ориентиром.', '',
        '| Тип исходного случая | Найден ориентир | Нет надёжного ориентира |', '|---|---:|---:|']
    for kind in ('FP', 'FN', 'TP', 'TN'):
        counts = Counter(r['status'] for c in cases if c['case']['kind']==kind for r in c['references'].values())
        lines.append(f"| {kind} | {counts['matched']} | {counts['no_reliable_reference']} |")
    lines += ['', 'Это счётчики фиксированной diagnostic sample × четырёх policies, не оценки качества на полной популяции.', '',
        '## Случаи', '', '| № | Fold | Тип | Дата | Reference sets с совпадением / 4 |', '|---:|---:|---|---|---:|']
    for case in cases:
        entry = case['case']; number = entry['number']; write_case(output, case)
        matches = sum(r['status']=='matched' for r in case['references'].values())
        lines.append(f"| [{number:03d}](cases/case_{number:03d}.md) | {entry['fold']} | {entry['kind']} | {entry['date']} | {matches} |")
    lines += ['', 'Полные time/group residuals, reconstruction, сравнения всех endpoint features и зависимости каждого reference сохраняются в JSON/NPZ. '
        'Идентификаторы, labels и source evidence отделены от numerical input. '
        'Пересчёт score и пояснение reconstruction не устанавливают причину инцидента. CERT test здесь не читался и не пересчитывался.', '']
    (output/'report.md').write_text('\n'.join(lines))
