"""Readable local reports for frozen CERT source-level investigations."""
import json


def number(value, digits=3):
    return 'не определено' if value is None else f'{value:.{digits}f}'


def day_table(days):
    lines = ['| Дата | Observable label | Events | File | USB connects | Email | Off-hours |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for day in days:
        f = day['raw_features']
        lines.append(f"| {day['date']} | {day['source_label']} | {f['total_events']} | {f['file_events']} | {f['connect_count']} | {f['email_events']} | {f['off_hours_events']} |")
    return '\n'.join(lines)


def write_case(output, entry):
    case = json.loads((output / entry['file']).read_text())
    primary = case['primary_prediction']
    lines = [f"# Случай {entry['number']}: {entry['kind']}, {entry['account_id']}, {entry['date']}", '',
        f"Outer fold {entry['fold']}. Item ID: `{entry['item_id']}`.", '',
        f"[Полный JSON: inputs, источники, история, все ответы]({(output / entry['file']).name})", '',
        '## Исходная разметка', '',
        f"Observable label = **{case['source_label']['label']}**. Background означает отсутствие официального observable, а не доказанную безвредность активности.",
        'Официальные attributions хранятся отдельно от численных inputs в JSON.', '',
        '## Замороженное решение', '',
        f"HGB rolling / FP1 / seed42: score **{primary['score']:.17g}**, threshold **{primary['threshold']:.17g}**, оператор `>=`, решение **{primary['decision']}**.", '',
        '## Пять дней модельного окна', '', day_table(case['model_window']), '',
        'Источник каждой строки: day_catalog.json и raw/day_members.jsonl.gz; там точный порядок source events и CSV record indices. Поля content не входят в признаки и остаются в исходных hash-bound CSV.', '',
        '## Дополнительная история', '',
        f"До первого дня окна доступны {len(case['additional_history'])} активных дней того же аккаунта. Полный ordered prefix и зависимости каждого member сохранены в JSON.", '',
        '| День окна | Rolling7 members | Rolling30 members | Volume reference | USB reference / members |',
        '|---|---:|---:|---|---|']
    h = case['history_by_preparation']['file_usb_rolling_v4']['members']
    for day in case['model_window']:
        member = h[day['item_id']]
        history, usb = member['history'], member.get('file_usb', {})
        lines.append(f"| {day['date']} | {len(history['rolling7_members'])} | {len(history['rolling30_members'])} | {history['profile_reference']} | {usb.get('reference')} / {len(usb.get('profile_members', []))} |")
    lines += ['', 'Expanding novelty использует цепочку предыдущих наблюдений; frozen RF дополнительно сохраняет first5 reference. Global fallback связан с неизменным fit-only state, без повторного fit.', '',
        '## Последующий контекст', '',
        'Следующие до пяти активных дней показаны только post-hoc. Их не было в численном входе рассматриваемого решения.', '',
        day_table(case['subsequent_context']) if case['subsequent_context'] else 'Последующие дни в сохранённом аккаунте отсутствуют.', '',
        '## Ответы сохранённых моделей', '',
        'Повторы checkpoints/политик и model seeds не являются независимыми голосами. Профили не ранжируются и не переназначаются.', '',
        '| Method | Feature policy | Seed | Profile | Score | Threshold | Alarm | Calibration eligible |',
        '|---|---|---:|---|---:|---:|---:|---|']
    for row in case['model_comparisons']:
        lines.append(f"| {row['method']} | {row['feature_policy']} | {row['seed']} | {row['profile']} | {row['score']:.9g} | {row['threshold']:.9g} | {row['decision']} | {row['eligible_on_calibration']} |")
    lines += ['', '## Исследовательский комментарий', '', 'Наблюдаемые факты:', '']
    lines += ['- ' + s for s in case['research_commentary']['observed_facts']]
    lines += ['', 'Возможные объяснения (не причинный вывод):', '']
    lines += ['- ' + s for s in case['research_commentary']['possible_explanations']]
    lines += ['', 'Гипотезы для отдельного протокола:', '']
    lines += ['- ' + s for s in case['research_commentary']['hypotheses']]
    (output / entry['file']).with_suffix('.md').write_text('\n'.join(lines) + '\n')


def write_report(output, summary, full, cases):
    assessment = sorted([r for r in full['primary_role_reports'] if r['role'] == 'assessment'], key=lambda r: r['fold'])
    calibration = {r['fold']: r for r in full['primary_role_reports'] if r['role'] == 'calibration'}
    metrics = [r['metrics'] for r in assessment]
    fp, fn, tp = (sum(m[k] for m in metrics) for k in ('fp', 'fn', 'tp'))
    accounts = sorted(full['false_alarm_accounts'], key=lambda r: (-r['fp'], r['account_id']))
    sufficient = sum(r['history']['observed_prior30_days']['buckets'][bucket]['metrics']['fp']
        for r in assessment for bucket in ('5-9', '10+'))
    lines = ['# S4, пункт 2: разбор ошибок сохранённых моделей', '',
        'Вклад в качество — диагностика. Использованы прежние primary-train development folds; новых обучений, выбора порогов и независимого подтверждения нет.', '',
        f"Подробных случаев: **{summary['case_count']}**, включая все **32** положительных дня scenario3. В каждом — 65 model/profile ответов, восемь точных численных inputs и полная проверяемая история. Выборка случаев не используется для подсчёта общей статистики.", '',
        '## Полная популяция', '',
        f"Всего 196765 endpoints, 646 observable positives. HGB FP1: TP={tp}, FP={fp}, FN={fn}. Precision={100*tp/(tp+fp):.2f}%, recall={100*tp/(tp+fn):.2f}%, F1={2*tp/(2*tp+fp+fn):.6f}.", '',
        f"Из {fp} ложных тревог **{sufficient}** имеют не менее пяти прежних активных дней в 30-дневной истории. Значит, для этих случаев одного объяснения через нехватку истории недостаточно.", '',
        f"Аккаунтов с FP: {len(accounts)}. Доли FP в top1/top3/top10: " + ', '.join(f'{100*sum(r["fp"] for r in accounts[:k])/fp:.2f}%' for k in (1, 3, 10)) + '.', '',
        '## Calibration и assessment', '',
        '| Fold | Calibration endpoints / positives | Assessment endpoints / positives | Calibration recall | Assessment recall | Assessment FP | Scenario3 cal / assessment |',
        '|---|---|---|---:|---:|---:|---|']
    for a in assessment:
        c = calibration[a['fold']]
        cm, am = c['metrics'], a['metrics']
        lines.append(f"| {a['fold']} | {cm['support']['total']} / {cm['support']['anomaly']} | {am['support']['total']} / {am['support']['anomaly']} | {100*cm['recall']:.2f}% | {100*am['recall']:.2f}% | {am['fp']} | {c['scenarios']['3']['positive_days']} / {a['scenarios']['3']['positive_days']} |")
    lines += ['', 'Части содержат разные аккаунты/connected groups и разный scenario support. Точные population/history/score distributions находятся в population_diagnostics.json; перенос FP-бюджета не является гарантией.', '',
        '## Аккаунты с наибольшим количеством FP', '',
        'Средние признаки ниже рассчитаны по всем background endpoints соответствующего аккаунта, не по подробной выборке.', '',
        '| Account | Fold | FP | Background days | FP/1000 | Mean file events | Mean USB connects | Mean external email messages |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in accounts[:10]:
        raw = row['background_raw_feature_means']
        lines.append(f"| {row['account_id']} | {row['fold']} | {row['fp']} | {row['background_endpoints']} | {row['fp_per_1000']:.3f} | {raw['file_events']:.2f} | {raw['connect_count']:.2f} | {raw['email_external_message_count']:.2f} |")
    lines += ['', '## Найденные и пропущенные положительные дни', '',
        'Крупнейшие различия медиан сохранённых standardized feature values внутри каждого fold. Это сравнение значений, а не feature importance или причина решения.', '']
    for row in assessment:
        lines += [f"### Fold {row['fold']}", '', '| Feature | TP median | FN median | TP−FN |', '|---|---:|---:|---:|']
        for contrast in row['feature_values']['contrasts']['TP_minus_FN'][:8]:
            lines.append(f"| {contrast['feature']} | {number(contrast['left_median'])} | {number(contrast['right_median'])} | {number(contrast['standardized_median_difference'])} |")
    lines += ['', '## Дополнение моделей на всей популяции', '',
        'Seed42, одинаковые endpoints. Right-only positives показывают дополнительно найденные моделью дни; right-only background — сопутствующие дополнительные FP. Это диагностика перекрытия, без подбора ансамбля.', '',
        '| Left | Right | Both TP | Left-only TP | Right-only TP | Both FP | Left-only FP | Right-only FP |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in full['paired_decision_complementarity']:
        if row['left'] == 'hgb_primary':
            lines.append(f"| {row['left']} | {row['right']} | {row['positive_both_alarm']} | {row['positive_left_only']} | {row['positive_right_only']} | {row['background_both_alarm']} | {row['background_left_only']} | {row['background_right_only']} |")
    lines += ['', '## Зафиксированные случаи', '',
        '| № | Type | Fold | Account | Date | Разбор |', '|---:|---|---:|---|---|---|']
    for row in cases:
        write_case(output, row)
        lines.append(f"| {row['number']} | {row['kind']} | {row['fold']} | {row['account_id']} | {row['date']} | [JSON]({row['file']}) / [Отчёт]({row['file'].replace('.json','.md')}) |")
    lines += ['', '## Факты, объяснения и гипотезы', '',
        'Факты: существующие labels, membership, значения inputs, scores, thresholds и решения сверены. Высокая концентрация FP и ошибки при доступной истории наблюдаются на полной популяции.', '',
        'Возможные объяснения: различия поведения аккаунтов, состава calibration/assessment и распределения признаков могут влиять на перенос порога. Представленные ассоциации не позволяют отделить эти механизмы причинно.', '',
        'Гипотезы: уже зафиксированные L2/leaf/context сравнения проверят часть этих объяснений в пунктах 5–6. Матрица не расширяется по увиденным случаям. Нормальные references и LSTM residuals — отдельный пункт 3.', '',
        'Нельзя объединять score ranks разных fitted folds в PR-AUC; seed variation не заменяет независимые группы. Все32 positives scenario3 связаны с одной connected group. CERT test использован 2026-11-13 и здесь не пересчитывался.', '',
        '[Полная статистика JSON](population_diagnostics.json), [390 role-метрик CSV](population_metrics.csv), [выбор случаев](selection.json), [проверка source/membership](source_checks.json).']
    (output / 'report.md').write_text('\n'.join(lines) + '\n')
