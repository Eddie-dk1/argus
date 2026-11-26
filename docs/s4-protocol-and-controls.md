# S4, пункт 1: протокол и сохранённые контроли

15 ноября 2026 года. Пункт 1 [плана S4](s4-model-quality-plan.md).
Вклад в качество — проверка сохранности результата и фиксация сравнения до
новых экспериментов. Новых исследовательских обучений и выбора порогов нет.
Пункты 2–7 пока не выполнялись.

## Что зафиксировано

[Протокол](../configs/cert_s4_quality_v1.json) содержит hypotheses, populations,
параметры, seeds, роли, ranking, budgets и правила неполного результата.
[Реестр контролей](../configs/cert_s4_control_bindings_v1.json) сохраняет
численные thresholds и SHA-256 моделей, feature state, порядка признаков,
train/calibration/assessment inputs, scores, решений и метрик. Пути относительны
логическому корню данных; записей CERT и персональных mount paths в нём нет.
Протокол связывает сам реестр его SHA-256.

- 60 результатов model-variants v5: четыре feature policies, RF/IF/HGB и обе
  LSTM score policies, три folds, seed42.
- 45 operating bundles v6: HGB rolling, RF rolling/frozen, пять seeds,
  три folds, каждый с legacy F1, FP1 и FP2.
- Всего 105 сохранённых runs/bundles, 195 decision profiles и 12 preparations.

Это связанные результаты прежних экспериментов, а не 105 независимых моделей.
Повторно используемые checkpoints и совпадающие HGB scores сохраняются явно.
Legacy F1 и FP2 не заменяют основной FP1 после просмотра assessment.

## Исходная таблица качества

Общая популяция оценки: 196 765 endpoints исходной primary train, 646 observable
positives, 196 119 background account-days, seed42. Полная primary train:
199 165 active days, 600 аккаунтов, 592 incident-connected groups. Первые четыре
дня каждого аккаунта не входят в общую endpoint-оценку.

| Контроль | Профиль | Precision | Recall | F1 | TP | FP | FN | FP/1000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HGB rolling | **FP1, основной** | **52,23%** | **59,91%** | **0,5580** | **387** | **354** | **259** | **1,805** |
| HGB rolling | legacy F1 | 59,34% | 60,99% | 0,6015 | 394 | 270 | 252 | 1,377 |
| RF rolling | FP1 | 42,28% | 16,10% | 0,2332 | 104 | 142 | 542 | 0,724 |
| RF frozen | FP1 | 42,30% | 19,97% | 0,2713 | 129 | 176 | 517 | 0,897 |
| RF rolling | legacy F1 | 17,87% | 46,90% | 0,2588 | 303 | 1393 | 343 | 7,103 |
| RF frozen | legacy F1 | 22,05% | 39,63% | 0,2833 | 256 | 905 | 390 | 4,615 |
| IF rolling | legacy F1 | 2,53% | 4,33% | 0,0319 | 28 | 1079 | 618 | 5,502 |
| LSTM rolling, window score | legacy F1 | 2,48% | 12,54% | 0,0415 | 81 | 3180 | 565 | 16,215 |
| LSTM rolling, endpoint score | legacy F1 | 4,14% | 6,35% | 0,0501 | 41 | 949 | 605 | 4,839 |

Объединяются только решения. Средняя внутри-fold PR-AUC HGB — 0,705642;
cross-fold PR-AUC не рассчитывается. Полные таблицы всех policies/profiles/seeds
сохраняются локально. Остальные контроли не исключены из-за слабых результатов.

Основной рабочий критерий HGB не выполнен ни на одном из трёх folds:

| Fold | Сохранённый FP1 threshold | Calibration recall | Assessment recall | Assessment FP | Совместный критерий |
|---|---:|---:|---:|---:|---|
| 1 | 0,7611905656723893 | 89,61% | 66,22% | 71 | FP-бюджет превышен |
| 2 | 0,9814413526697272 | 16,48% | 48,87% | 8 | Recall ниже 50% |
| 3 | 0,6170977458147527 | 61,96% | 65,02% | 275 | FP-бюджет превышен |

Calibration recall второго fold сохраняется как ineligible; threshold,
численный бюджет и основная модель не переназначаются.

## Закрытая матрица следующих экспериментов

HGB: H0 без изменений; H1 L2=10; H2 L2=100; H3 min_samples_leaf=100;
H4 H0 с четырьмя context ratios; H5 H1 с этими ratios. Остальные параметры
взяты из сохранённого HGB rolling, включая early_stopping=false и 200 iterations.
RF: сохранённый frozen file/USB контроль с min_samples_leaf=1 против leaf=20.
Неявные sklearn defaults также записаны в JSON.

LSTM: endpoint hidden32 против hidden16 на сохранённой rolling preparation.
Одна feature policy даёт согласованный бюджет 15 fits и сравнение с rolling
HGB/RF и обеими прежними LSTM policies. Этот выбор зафиксирован до новых HGB
outer results. Hidden32/seed42 переиспользуется на трёх folds; новые seeds —
7/21, для hidden16 — 7/21/42. Старый window score остаётся контролем.

| Цикл | Внутренние fits | Итоговые / недостающие fits | Максимум новых fits | Время |
|---|---:|---:|---:|---:|
| HGB | 54 | 15 | 69 | 4 часа |
| RF | 18 | 15 | 33 | Вместе с LSTM — 8 часов |
| LSTM | Нет поиска архитектуры | 6 hidden32 + 9 hidden16 | 15 | Входит в RF/LSTM |
| Всего | 72 | 45 | **117** | **12 часов** |

Общий потолок — 120, для RF/LSTM — 51; дополнительные три attempts не назначены
и не разрешают retries или новые варианты. Failed/interrupted fits расходуют
бюджет. Время учитывается суммарно по последовательному выполнению цикла,
включая preparation/calibration/inference. Один worker, CPU threads=1, без GPU,
перед запуском минимум 30 GiB свободно. В пункте 1 потрачено 0 research fits.

## Внутренние роли и выбор

Сохранены три outer assignment manifests. В объединении их train/calibration
создаются пять частей StratifiedGroupKFold с seeds343/344/345. Порядок строк —
исходный account_days.csv после фильтрации permitted accounts; версии
зависимостей закреплены. Части нумеруются с нуля. Для i=0,1,2: selection=i,
calibration=i+1, fit — остальные три части.

Проверены все девять ротаций. Число положительных endpoints:

| Fold | Rotation | Fit | Calibration | Selection |
|---|---:|---:|---:|---:|
| 1 | 1 | 265 | 83 | 76 |
| 1 | 2 | 248 | 93 | 83 |
| 1 | 3 | 234 | 97 | 93 |
| 2 | 1 | 255 | 79 | 91 |
| 2 | 2 | 275 | 71 | 79 |
| 2 | 3 | 266 | 88 | 71 |
| 3 | 1 | 250 | 101 | 92 |
| 3 | 2 | 267 | 75 | 101 |
| 3 | 3 | 281 | 87 | 75 |

Каждая роль также содержит background. Группы не пересекаются между ролями,
outer assessment исключён. В JSON записаны hashes ordered memberships и
групповых назначений; сами IDs остаются локальными.

HGB/RF сравниваются внутри каждого outer fold при seed42. Threshold выбирается
на calibration: максимальный TP при целочисленном FP1-бюджете, затем меньший FP,
затем больший threshold. Ranking вариантов использует только selection:
число частей с обоими условиями, число частей в FP-бюджете, меньший maximum
FP/1000, больший mean recall, больший mean внутри-part PR-AUC, фиксированный
порядок вариантов. Неполные варианты сохраняются, но не выигрывают ranking;
если ни один не завершён, fold остаётся incomplete без дополнительных fits.

После фиксации конфигурации итоговый fit использует ровно прежние outer train
accounts, calibration — прежние validation accounts. Это позволяет reuse
точных preparations/checkpoints. Все пять seeds сохраняются, лучший не
выбирается. Для LSTM остаётся прежний checkpoint rule по calibration F1;
FP1/FP2 добавляются после freeze checkpoint.

## Границы доказательности и продолжение

Исходные primary validation и использованный 13 ноября CERT test не участвуют
в новых экспериментах. Co-located reporting metadata фильтруется до primary
train перед объединениями. Повторные development folds не становятся
независимым подтверждением; final calibration accounts могли участвовать во
внутренних ротациях. Scenario3 имеет одну независимую connected group.
Fold variation и model-seed variation показываются раздельно.

Следующий запрос выполняет только пункт 2: проверяемый разбор FP/FN/TP/TN
и всех 32 positive endpoints scenario3. Context features, новые CLI и research
fits остаются в последующих пунктах плана.

## Проверки пункта 1

Все 105 runs/bundles воспроизведены через frozen runtime: 195 decision profiles,
точные scores/decisions, прежние численные inputs, порядок features и window
members. Основной S3 runner повторяет 69 моделей / 87 профилей, дополнительная
проверка остальных seeds — ещё 36 / 108. Calibration и assessment metrics
сверены для всех 195 профилей: 390 role reports. Нового threshold selection нет.

Все 1854 уникальных связанных исходных файла сохранили SHA-256. Подготовленные
primary test inputs не открывались, source trees защищены от записи. Все
104 unittest tests прошли; compileall, bash syntax, whitespace и 264 локальные
Markdown links/anchors проверены.

Полный synthetic pipeline и build_reference_snapshot выполнены только во
временной копии. Обе таблицы metrics, feature columns и feature config точно
совпали с прежним reference. Публичный reference не перезаписан. Эти functional
fits проверяют сохранность, не являются новыми исследовательскими trial S4
и не доказывают улучшение качества.

Сохранены исходный snapshot и отдельный incremental patch; применение patch
проверено на копии snapshot с последующим сравнением файлов по SHA-256.
