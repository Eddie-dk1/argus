# S4 — разбор ошибок и первые улучшения моделей

Согласованный план, 14 ноября 2026 года. Обновление 17 ноября: **пункты 1–7
выполнены — [протокол/контроли](s4-protocol-and-controls.md),
[разбор ошибок](s4-error-investigation.md),
[нормальные ориентиры и residuals](s4-normal-references.md),
[контекстные признаки и механизм сравнения](s4-comparison-engine.md),
[HGB cycle A](s4-hgb-cycle-a.md), [RF/LSTM cycle B](s4-rf-lstm-cycle-b.md),
[сводка и повторный разбор случаев](s4-quality-synthesis.md)**.
[S3 завершён](s3-synthetic-scenarios.md). Завершены112 новых fits и8 exact reuse;
S4 завершён, primary operational цель не подтверждена. Следующий quality cycle
объявлен [отдельным протоколом S6](s6-personal-context-plan.md), без запуска fits.
Этот документ сохраняет утверждённые границы работы.

## Цель и границы

Приоритет — качество данных, признаков и моделей. S4 включает диагностику и
два последовательных ограниченных цикла улучшения. UI остаётся S5; более
широкий поиск/сравнение стратегий — S6. CERT raw what-if требует отдельного
reaggregation contract.

Контроль CERT: HGB rolling / primary FP1, precision52,23%, recall59,91%,
F1 0,558039, TP387/FP354/FN259 на196 765 primary-train development endpoints,
646 observable positives. Цель — FP≤1/1000 background account-days и recall≥50%.
Legacy F1-control сохраняется отдельно: precision59,34%, recall60,99%,
F1 0,601527, FP270/FN252. Профили не переназначаются по assessment.

Работа делится на семь пунктов, по одному за запрос. Перед каждым — snapshot,
после — отчёт, проверки и отдельный patch. Общий commit прежних изменений не
создаётся. Данные, weights, полные predictions и локальные review остаются вне Git.

## 1. Протокол и контрольные результаты

- Создать `configs/cert_s4_quality_v1.json` с hypotheses, источниками/hashes,
  populations, матрицей, seeds, budgets и selection rules до новых fits.
- Заморозить bindings существующих HGB/RF/IF/LSTM, признаков, inputs, thresholds
  и метрик. Сохранить RF rolling/frozen и обе LSTM score policies как controls.
- Новые эксперименты используют original primary train. Primary validation и
  уже использованный CERT test исключаются.
- Приёмка: controls воспроизводятся, sources сохранены, весь budget однозначен.

Выполнено 15 ноября 2026 года:
[машинный протокол](../configs/cert_s4_quality_v1.json),
[105 control bindings / 195 decision profiles](../configs/cert_s4_control_bindings_v1.json)
и [отчёт пункта 1](s4-protocol-and-controls.md).

## 2. Разбор FP, FN и расхождений моделей

- Реализовать маршрут source events→account-day→history→features→exact model
  input→score/threshold/decision; отдельно model window и дополнительный context.
- Не смешивать source label, prediction и исследовательский комментарий.
- На каждом outer fold выбрать до5 FP с наибольшим score,5 FN с наименьшим,
  5 TP равномерно по упорядоченным scores и5 TN ближе всего к threshold.
  Сначала брать разные incident-connected groups, затем детерминированно
  заполнять остаток; ties — item ID. Добавить все32 positives scenario3,
  deduplicate: максимум92 подробных случая.
- Полные metrics считать на всей популяции, отдельно от diagnostic sample.
  Сопоставлять сохранённые модели на exact одинаковых items.
- Проверить концентрацию FP, sufficient-history cases, различия calibration/
  assessment и признаки найденных/пропущенных аномалий.
- Приёмка: JSON/читаемый отчёт, exact inputs/membership, проверяемые source links;
  факты, возможные объяснения и hypotheses разделены.

Выполнено 15 ноября: [протокол пункта 2](../configs/cert_s4_investigation_v1.json),
[runner](../src/run_cert_investigation.py), 90 подробных случаев и отдельная
статистика по полной популяции. [Отчёт](s4-error-investigation.md).
Нормальные ориентиры и residuals добавлены отдельным пунктом 3 ниже.

## 3. Нормальные ориентиры и residuals

- Reference pool — только permitted train соответствующей preparation;
  background у всех window members и персональных historical dependencies.
  CERT background означает отсутствие observable positive по текущей policy.
- Exact search по flattened standardized windows длины5, только внутри одной
  schema/preparation. RMS distance; максимум5 результатов. Исключить self,
  точные numeric duplicates, overlap source events с query и overlap members
  между возвращаемыми references.
- Similarity cutoff:95-й percentile межгрупповых train nearest distances на
  максимум256 детерминированных anchors. При недостаточной поддержке — явное
  отсутствие надёжного reference.
- LSTM: reconstruction, squared residuals по времени/группам features;
  aggregation соответствует window/endpoint score. Для HGB/RF показываются
  различия feature values с references, без заявления о причине инцидента.
- Приёмка: отсутствие train/assessment leakage, exact search oracle, корректный
  no-match, score/residual agreement.

Выполнено 15 ноября: [протокол пункта 3](../configs/cert_s4_references_v1.json),
[runner](../src/run_cert_references.py), 360 reference queries и 720 residual
reports для тех же 90 случаев. 191 query имеет допустимый reference set,
169 — явное no-match; 909 references. Full-batch scores всех 24 LSTM controls
совпали точно. [Отчёт и контракт](s4-normal-references.md).
Механизм сравнения добавлен отдельным пунктом 4 ниже; новых research fits нет.

## 4. Признаки контекста и механизм сравнения

Отдельный feature variant HGB добавляет четыре end-of-day отношения:

1. `file_off_hours_events / file_events`;
2. `device_off_hours_events / device_events`;
3. `email_external_message_count / email_events`;
4. `email_external_recipient_count / (email_internal_recipient_count + email_external_recipient_count)`.

Нулевой знаменатель даёт0. Scaling fit-only; прежние common features совпадают
точно. Идентификаторы/labels не становятся inputs.

Реализовать fit→calibration→inner selection→outer assessment, immutable
selections, failure/cost accounting и frozen operating profiles для LSTM.
Preprocessing reuse допустим только при identical fit population/feature policy.
CLI additions: `investigate`, `references`, `quality-study`; versioned JSON,
source/model/state hashes, IDs, policies и evidence scope. Поведение S3 сохраняется.

Приёмка — formula/schema/leakage tests на малых fabricated fixtures до research fits.

Выполнено 16 ноября: [протокол реализации](../configs/cert_s4_comparison_engine_v1.json),
[четыре ratio features](../src/datasets/cert_context.py), [study runner](../src/run_cert_quality_study.py)
и общий CLI. На CERT проверены planning/status и exact девять inner rotations;
120 dispatch slots включают3 обязательных reuse, максимум117 новых fits.
Новых CERT preprocessing/model fits и decision thresholds нет.
[Контракт и отчёт](s4-comparison-engine.md). ЦиклA выполнен отдельным пунктом5 ниже.

## 5. Цикл A: HGB

| ID | Вариант |
|---|---|
| H0 | Существующий HGB rolling |
| H1 | H0 с L2=10 вместо1 |
| H2 | H0 с L2=100 |
| H3 | H0 с min_samples_leaf=100 вместо20 |
| H4 | H0 + четыре context ratios |
| H5 | H1 + четыре context ratios |

Остальные параметры: learning_rate0,05, max_iter200, depth4,15 leaves,
class_weight=balanced, early_stopping=false. Внутреннее сравнение — seed42;
конфигурация выбирается отдельно в каждом outer fold по inner selection.
Итоговые seeds:7/21/42/84/168. Exact прежние fits переиспользуются по hashes.

Budget: максимум54 inner fits +15 final fits =69 новых обучений; до4 часов
вычислительного запуска. Сохранять отрицательные эффекты и совпавшие scores.

Выполнено16 ноября: все69 fits за1516,0с, без failures/retries; inner choices
H5/H3/H3 зафиксированы до final jobs. Primary FP1: P54,06%/R50,46%/
F1 0,522018, TP326/FP277/FN320. FP снизились354→277, но recall/F1
регрессировали; совместная operational цель не выполнена ни в одном fold.
Отдельный legacy F1 улучшился до0,681818, без promotion. Все пять seeds
имеют exact одинаковые scores внутри fold; независимого подтверждения нет.
[Результаты, tradeoffs и проверка](s4-hgb-cycle-a.md). ЦиклB выполнен пунктом6 ниже.

## 6. Цикл B: RF и LSTM

**RF:** frozen file/USB policy; baseline против min_samples_leaf20, остальные
параметры сохранены. Inner selection и пять final seeds как у HGB.
Максимум18 inner +15 final =33 новых обучения.

**LSTM:** endpoint hidden32 против hidden16; length5, Adam0,001, batch128,
max10epochs/patience5, full-window training MSE и прежний F1 checkpoint rule.
Seeds7/21/42; прежние hidden32/seed42 reuse. Максимум6 недостающих controls
+9 новых variants =15 обучений. Старый window score остаётся comparison.

После freeze checkpoint — общий FP1 profile; legacy F1/FP2 отдельно.
Budget: максимум48 новых fits при согласованном потолке51; до8 часов запуска.
Матрица циклаB фиксируется до просмотра новых outer results циклаA.

Выполнено16 ноября: все51 jobs,43 новых fits и8 exact reuse, ошибок0.
RF inner choices R1/R1/R0; mean primary recall21,27%→17,15%,
F1 0,290223→0,244053 по5 seeds. LSTM hidden16:primary TP0 на каждом
seed7/21/42; hidden32:TP0/0/2. Совместная цель не достигнута ни в одном
primary fold/seed, модели/профили не переназначены. Сохранены legacy/FP2,
все seeds и отрицательные результаты. LedgerB1347,79с, wrapper wall40,43мин,
оба времени в8h. Добавлен отдельный read-only live observer по запросу владельца;
research runtime и обе frozen матрицы сохранены. [Отчёт](s4-rf-lstm-cycle-b.md).
Итог выполнен пунктом7 ниже.

## 7. Итог и следующий quality cycle

- Paired таблицы control→variant→delta на одинаковых endpoints: P/R/F1,
  within-fold PR-AUC, TP/FP/FN/TN, FP/1000, support/accounts/groups/scenarios.
- Раздельные seed/fold variation; train/feature/inference time и peak RSS.
- Повторный разбор fixed cases: исправленные и новые ошибки. Итог каждого
  варианта — улучшение, компромисс, отсутствие эффекта или incomplete.
- Следующий bounded quality protocol S6 основан на результатах; S5 UI не
  является условием начала quality experiments.

Выполнено17 ноября:153 saved result entries,339 fold/profile reports,
113 pooled-decision reports и39 пар control→variant. Exact cohort/labels
сохранены;79 предыдущих pooled reports воспроизведены. Для тех же90 случаев
сохранены3510 парных ответов и90 source/reference-linked карточек. HGB primary
в sample исправил5 FP, создал4 FP и4 FN, прежние FN не восстановил.
Качество primary не выросло; отдельный legacy HGB F1 вырос, но не promoted.
Новых fits/scoring/thresholds нет; все139 tests и isolated synthetic regression
прошли. [Полный итог](s4-quality-synthesis.md).

Выбран [следующий ограниченный S6 цикл](s6-personal-context-plan.md): HGB,
personal27 для почты/HTTP/off-hours и group/class-balanced fit weights,
четыре factorial варианта,39 slots/максимум30 новых fits. Сначала отдельный
пункт реализации/проверки/freeze, затем отдельный запуск. Цели P≥70%, R≥65%,
F1≥0,65 относятся к будущему primary FP1 эксперименту; они не достигнуты
этим диагностическим пунктом. S5 UI не является зависимостью.

## Общий протокол и приёмка

Сохранить3 outer folds. Внутри train+calibration каждого —5 incident-group
parts, seeds343/344/345. Три rotations: selection часть i, calibration следующая,
fit остальные3. Предварительно проверено: все9 combinations имеют оба класса.
Все fitted state/model используют только fit.

Calibration: maximum recall под integer FP1 budget, ties lower FP/higher
threshold. Minimum recall infeasible сохраняется без fallback. Inner ranking:
число parts с обоими условиями; число parts в budget; lower max FP/1000;
higher mean recall; higher mean PR-AUC; fixed variant order. Outer не выбирает
параметры, threshold или дополнительный trial.

Матрица — максимум117 новых research fits при общем потолке120; дополнительные
попытки не планируются. Failed/interrupted входят в budget. До12 часов
вычислений суммарно, один CPU worker/thread1, без GPU; минимум30GiB свободно.
Исчерпание лимита означает явный incomplete без самовольного расширения.

Приёмка: provenance/group/causality/reference/residual tests, полный suite,
compileall/shell/whitespace, synthetic regression во временной копии и
сохранность historical artifacts. Оба operational условия должны выполняться
во всех3 outer folds; частичный успех и tradeoffs отображаются отдельно.

Не рассчитывать pooled cross-fold PR-AUC. Model seeds не создают независимых
данных; scenario3 имеет одну независимую group. S4 использует уже исследованные
development данные и не является независимым подтверждением. Для него нужен
отдельно принятый compatible source с entity/duplicate/episode audit.
