# Argus: подробный отчёт по S1–S4 и дальнейшая работа

**Состояние на 17 ноября 2026 года.**

Документ объединяет выполненную инженерную и исследовательскую работу,
результаты моделей, отрицательные эксперименты, принятые решения и оставшиеся
задачи. Основание — код, конфигурации, отчёты, сохранённые агрегаты экспериментов
и доступные истории восьми чатов проекта в Codex Desktop. Составление этого
отчёта не запускает обучение и не меняет данные, веса, признаки или пороги.

## Содержание

1. [Текущее состояние и главный результат](#1-текущее-состояние-и-главный-результат)
2. [Как читать этапы, метрики и доказательства](#2-как-читать-этапы-метрики-и-доказательства)
3. [Что было подготовлено до S1](#3-что-было-подготовлено-до-s1)
4. [S1: контракты и независимые эксперименты](#4-s1-контракты-и-независимые-эксперименты)
5. [S2: CERT, baseline и первые улучшения](#5-s2-cert-baseline-и-первые-улучшения)
6. [S3: frozen inference, диагностика и сценарии](#6-s3-frozen-inference-диагностика-и-сценарии)
7. [S4: все семь пунктов](#7-s4-все-семь-пунктов)
8. [Что действительно улучшилось и что не сработало](#8-что-действительно-улучшилось-и-что-не-сработало)
9. [Архитектура и доступные возможности](#9-архитектура-и-доступные-возможности)
10. [Проверки, сохранность и Git](#10-проверки-сохранность-и-git)
11. [Ограничения и незакрытые вопросы](#11-ограничения-и-незакрытые-вопросы)
12. [Что предстоит в S5–S8](#12-что-предстоит-в-s5s8)
13. [Ближайший эксперимент качества](#13-ближайший-эксперимент-качества)
14. [Источники и реестр результатов](#14-источники-и-реестр-результатов)

## 1. Текущее состояние и главный результат

**S1, S2, S3 и все семь пунктов S4 завершены в пределах своих протоколов.**
Сейчас Argus — исследовательское ядро с проверяемыми данными, обучением,
сохранёнными моделями, повторным применением, разбором ошибок и ограниченными
экспериментами. Единого готового пользовательского приложения Spectra Lab пока нет.

| Область | Что есть к концу S4 |
|---|---|
| Данные | Принят и проверен CERT r4.2; зафиксированы observable labels, связанные группы, дневные агрегаты и происхождение записей |
| Эксперименты | Раздельные preparation, candidate, calibration, frozen assessment/final; состояния, конфигурации, массивы и hashes |
| Модели | RF, IF, LSTM-AE с двумя score policies, HGB; воспроизводимые сравнения на одинаковых endpoints |
| Лучший исследовательский кандидат CERT | HGB с rolling file/USB-признаками; лидерство относится к проверенным development-сравнениям |
| Основная рабочая цель | FP≤1/1000 background account-days и recall≥50% вместе в каждом outer fold — **не достигнута** |
| Разбор | Связь raw→день→история→input→score→threshold→decision; 90 фиксированных случаев, normal references и LSTM residuals |
| Исследования S4 | 120 dispatches:112 новых обучений и 8 точных переиспользований; все результаты сохранены |
| Проверки | К окончанию S4 проходят 139 тестов; synthetic reference сохраняется; snapshots и incremental patches проверяются |
| Следующее качество | Протокол personal context/group weights подготовлен; реализация и новые обучения ещё не выполнены |

Главный положительный результат исследования — переход от слабых CERT
baselines к обоснованному кандидату HGB. На тех же rolling inputs и том же
development cohort HGB дал F1 **0,6015** против **0,2588** у RF в отдельном
F1-профиле. Это существенный измеренный выигрыш при смене model family.

При этом S4 не дал устойчивого улучшения основного FP1-профиля: у выбранной
процедуры HGB F1 снизился **0,5580→0,5220**, recall **59,91%→50,46%**.
Ложных тревог меньше, но пропусков больше. Активный кандидат/профиль сохранён.
Отдельный F1-профиль улучшился до **0,6818**, однако рабочие ограничения по
всем folds и сценариям не выполнены; основным его не назначали.

Независимое подтверждение улучшенного HGB не получено. Первый CERT test
использован 13 ноября 2026 года; дальнейшие результаты относятся к повторно
изученным development-данным. Ни завершение этапа, ни число fits не означают,
что модель уже пригодна для практического обнаружения угроз.

## 2. Как читать этапы, метрики и доказательства

### 2.1. Нумерация

S1–S8 — этапы общего [плана проекта](spectra-lab-implementation-plan.md#10-порядок-реализации-и-приёмка).
Внутри них есть собственные пункты: первая CERT-серия состояла из четырёх,
последующий quality-план — из пяти, S3 — из трёх, S4 — из семи.
**«Пункт 7 S4» не означает завершение этапа S7.** Старые файлы с названиями
`final_report_stage_*` относятся к прежней нумерации и не являются текущим
подтверждением готовности S5–S8.

В этот отчёт включены пять quality increments после первой CERT final:
они относятся к исследовательскому продолжению S2 до S3. Их нельзя потерять
при чтении краткого названия «S2 — первый baseline».

### 2.2. Основные понятия

| Понятие | Что означает в текущем CERT-эксперименте |
|---|---|
| Account-day | Один активный календарный день учётной записи; день без событий не добавляется |
| Endpoint | Последний день окна из пяти активных дней; первые четыре дня аккаунта не входят в общий оценочный cohort |
| Positive | В дне есть событие, точно совпавшее с официальным observable по принятой label policy |
| Background | Официальный observable не найден; это не независимое доказательство безопасности дня |
| Connected group | Связанные учётные записи одного эпизода, которые нельзя разносить между выборками |
| Fit | Данные для обучения модели и разрешённых preprocessing state |
| Calibration | Отдельная часть для выбора epoch/численного threshold |
| Inner selection | Выбор конфигурации по внутренним проверкам; в S4 отделён от calibration |
| Outer assessment | Оценка уже выбранной процедуры на других группах без новой настройки |
| Seed | Параметр воспроизводимости; повтор seed не создаёт новых пользователей или инцидентов |
| Frozen inference | Применение сохранённых weights/state/score policy/threshold без обучения или выбора |

Названия моделей:

| Сокращение | Простое объяснение |
|---|---|
| RF — Random Forest | Множество деревьев решений, обученных различать background и positive по размеченным примерам |
| IF — Isolation Forest | Ищет наблюдения, которые легче изолировать от фонового поведения; score сам по себе не равен вероятности угрозы |
| LSTM-AE — LSTM Autoencoder | Восстанавливает последовательность поведения и использует ошибку восстановления как score аномальности |
| HGB — Histogram Gradient Boosting | Последовательно обучает деревья, исправляющие ошибки ансамбля; в CERT используется как supervised-классификатор |

Обучение модели и выбор порога — разные операции. Модель сначала получает
разрешённые примеры для fit, затем отдельная calibration определяет,
начиная с какого score выдавать тревогу. После freeze качество проверяется
на других группах; в этой фазе модель и порог уже не меняются.

### 2.3. Как оценивали качество

- **Precision:** какая доля тревог приходится на observable-positive дни.
- **Recall:** какую долю observable-positive дней удалось обнаружить.
- **F1:** гармоническое среднее precision и recall.
- **PR-AUC:** в отчётах используется average precision; для CV считается
  внутри каждого fitted fold, а не по склеенным scores разных моделей.
- **TP/FP/FN/TN:** найденные positives, ложные тревоги, пропуски и корректный background.
- **FP/1000:** число ложных тревог на 1000 background account-days.

Accuracy — вспомогательная величина. На текущем development cohort всегда
предсказывающий background классификатор имел бы accuracy около 99,67% и
recall0%. Поэтому отдельные «99% accuracy» не означают хорошую детекцию.

Суммировать бинарные решения трёх folds на непересекающихся endpoints можно.
Среднее fold F1 и F1 по суммарным TP/FP/FN — разные показатели; оба явно названы.
Объединённый cross-fold PR-AUC не рассчитывается. Variation model seed при
fixed fold и variation folds при fixed seed показываются раздельно.

## 3. Что было подготовлено до S1

Этот контекст важен для понимания, от чего начинались последующие этапы.

### 3.1. Воспроизводимый synthetic baseline

В `argus-v0.2.0` стабилизированы генерация, chronological60/20/20 split,
causal features, сравнение RF/IF/LSTM на одинаковых endpoints, выбор по
validation и компактный reference. Удалены старые sweep-скрипты, использовавшие
test для выбора конфигураций. Подготовлены dataset contracts, schema fixtures,
политика хранения, экспериментальный протокол и обзор литературы.

Reference:30000 synthetic events,18000/6000/6000 по split,5600 test endpoints,
361 positive. Это искусственный benchmark для воспроизводимости и проверки
pipeline; его результаты не переносятся на CERT или production.

| Synthetic test / модель | Precision | Recall | F1 | PR-AUC | FPR |
|---|---|---|---|---|---|
| Random Forest | 100,00% | 88,92% | 0,9413 | 1,0000 | 0,00% |
| Isolation Forest | 39,34% | 49,58% | 0,4387 | 0,4027 | 5,27% |
| LSTM-Autoencoder | 44,31% | 39,89% | 0,4198 | 0,3506 | 3,45% |

В старых чатах обсуждалось изменение LSTM F1 примерно 0,154→0,420.
Одновременно менялись генератор и методика оценки, поэтому это не парное
доказательство улучшения на неизменной популяции. Надёжной точкой отсчёта
служит сохранённый v0.2.0 reference, который далее не переписывали.

Источник: [release v0.2.0](releases/argus-v0.2.0.md),
[reference JSON](../results/baseline_reference/reference_snapshot.json).

### 3.2. SSD и принятие CERT — контекст S0

По сохранённому отчёту чата `choice ssd`, подключённый Kingston XS2000
прошёл запись/чтение почти всего доступного объёма, SHA-256 совпали,
ошибок I/O и файловой системы не обнаружено. Это историческая проверка
накопителя, а не новый тест диска при составлении документа.

На внешнем хранилище организованы raw/interim/processed/manifests,
скачаны CERT r4.2 и answers, сверены размеры и контрольные суммы.
Если заданный внешний root отсутствует, код останавливается, не создавая
незаметно замену на внутреннем диске.

Технический аудит CERT охватил все пять журналов:

| Источник | Событий | Совпавших официальных observables |
|---|---:|---:|
| logon | 854859 | 198 |
| device | 405380 | 2785 |
| file | 445581 | 10 |
| http | 28434423 | 3860 |
| email | 2629979 | 470 |
| **Всего** | **32770222** | **7323** |

Проверены обязательные поля, timestamps, дубликаты IDs внутри источника,
пользователи, численные значения и полное совпадение observable-строк с raw.
Блокирующих нарушений не выявлено; автоматического удаления или исправления
записей не было. Near-duplicate content этим аудитом не доказанно исключён.
Источник: [приёмка CERT](cert-r4.2-acceptance.md).

### 3.3. Важные решения из чатов

- Argus остаётся одним приложением и репозиторием; Spectra Lab — единая
  исследовательская оболочка. EventLens стал названием функции «Разбор событий».
- Дизайн-концепты, статические preview и демонстрационные метрики не являются
  реализованным интерфейсом или результатами моделей.
- Ранняя идея обязательной основной LSTM пересмотрена после экспериментов:
  модель выбирается по качеству, устойчивости и затратам.
- CatBoost/XGBoost и другие архитектуры обсуждались как возможные кандидаты,
  но не обучались в описанных S1–S4. Фактически проверенным boosting стал HGB.
- Текущий приоритет владельца — качество моделей перед большим UI; работать
  последовательно небольшими проверяемыми пунктами, показывать ход долгих запусков.

## 4. S1: контракты и независимые эксперименты

**Статус: выполнен. Вклад — воспроизводимость, изоляция и сохранность результата.**

### 4.1. Исходная проблема

Legacy-команды использовали общие result files, сохраняли не все необходимые
weights/inputs и могли обращаться к test при каждом запуске. Для одной
reference-серии это было ограниченно пригодно, но не обеспечивало безопасный
подбор моделей, параллельное хранение вариантов и точное расследование.

### 4.2. Что реализовали

1. Сначала добавили per-run сохранение RF/IF/LSTM: weights, полные predictions,
   feature state, порядок колонок, численный threshold, decision rule и hashes.
   Это был промежуточный шаг; общие legacy outputs ещё сохранялись.
2. Затем создали независимый workflow
   **preparation→candidate→final evaluation→comparison** в [experiment.py](../src/experiment.py).
3. Каждый запуск получает отдельный UUID-каталог в явно указанном существующем
   root; выбор «последнего» или «лучшего» каталога автоматически не производится.
4. Synthetic event IDs формируются из raw hash и исходного CSV record index
   до сортировки. При равных timestamps действует детерминированный tie-break.
5. Сохраняются точные `item_ids`, ordered `member_ids`, фактические X/y,
   feature schema/state, configs, environment, модели, scores и decisions.
6. Candidate использует train/validation. Отдельный final применяет уже
   выбранные weights и threshold; candidate не открывает prepared test.
7. Compare требует совпадения target, snapshot, endpoints и labels.
   Другая preparation допускается только явно и не отменяет эти проверки.
8. `status.json` фиксирует running/complete/failed/interrupted;
   `complete.json` связывает hashes готового результата. Неполный или
   изменённый artifact отклоняется.

### 4.3. Что проверили

На маленьких generated fixtures проверены независимость запусков, reload,
равные timestamps, exact memberships, отсутствие test-файла во время candidate,
отказ при изменённых inputs и несовместимых cohort. Эти обучения служили
функциональным тестам и не объявлялись улучшением моделей.

Legacy `run_all.sh` оставлен как reference workflow. Он по-прежнему способен
обновлять общие outputs и не используется как исследовательский search runner.
Для CERT LSTM model fit использует окна, все участники которых background;
исторический synthetic reference сохраняет собственный endpoint-normal filter.
Эти политики не переименовывались в одинаковое «обучение на чистых окнах».
Общий многопользовательский scheduler/job manager в S1 не реализован.
Hashes обнаруживают изменения; это не цифровая подпись издателя и не защита
от злонамеренной подмены локальных доверенных model files.

Источник: [изолированные эксперименты](isolated-experiments.md).

## 5. S2: CERT, baseline и первые улучшения

**Статус: выполнен. Включает подготовку CERT, первую final и пять последующих
development quality increments.**

### 5.1. Разметка и связанные аккаунты

Зафиксирована label policy `observable account-day v1`:

- positive event — точное совпадение официального observable с raw;
- positive day — день logged account, содержащий такое событие;
- incident user, logged account и scenario attribution хранятся отдельно;
- все дни участника инцидента автоматически positive не становятся;
- 50 cross-account observables scenario3 сохранены:20 logon и 30 email;
- получены 986 positive days у 72 accounts;
- связанные аккаунты образуют две группы размером 3 и 9, остальные 988 — singleton.

Connected groups не разрываются между train/validation/test. Зафиксировано
600/200/200 accounts. Scenario3 имеет только две независимые группы в исходном
snapshot: его validation support отсутствует, test содержит одну группу.
Источник: [label policy](cert-r4.2-label-policy.md).

### 5.2. Raw→active account-days→model inputs

Из 32770222 событий построены 330452 active account-days и 59 raw numeric
aggregates. Для каждого дня сохраняется exact source membership: источник,
event ID, логический CSV record index и детерминированный порядок событий.

Признаки описывают объёмы источников, время/интервалы, off-hours, logon,
device-пары, file diversity/extensions, HTTP diversity, email size/attachments
и получателей. Не существующие в r4.2 поля вроде HTTP upload bytes или failed
logon не изобретались. Psychometric scores, identifiers и answer key не
попали в численные inputs. Полный день оценивается после окончания дня.

Из 59 агрегатов после log1p и sin/cos времени получен 61 базовый признак;
добавлены 10 признаков прошлого поведения, всего 71. Scaler, vocabulary и
global profiles обучаются только на разрешённой fit-части.

| Исходный split | Accounts | Active days | Endpoints после первых 4 дней | Positive endpoints |
|---|---:|---:|---:|---:|
| Train | 600 | 199165 | 196765 | 646 |
| Validation | 200 | 65054 | 64254 | 180 |
| Test | 200 | 66233 | 65433 | 160 |
| **Всего** | **1000** | **330452** | **326452** | **986** |

Окно LSTM — пять **активных**, не обязательно подряд календарных дней.
RF/IF/HGB оценивают последнюю табличную строку того же endpoint cohort.
Число model-fit строк зависит от семейства и контракта, а общий cohort выше
определяет сопоставимость оценки, не универсальный размер обучения.

В первой history policy train накапливал личную историю, held-out использовал
frozen global fallback. Это позже оказалось важным недостатком согласованности
входов. Технический smoke IF с 8 деревьями проверял интеграцию; в полноценный
benchmark он не включался.

Источники: [дневная подготовка](cert-r4.2-day-preparation.md),
[подключение к экспериментам](cert-r4.2-experiments.md).

### 5.3. Первые RF/IF/LSTM и диагностика LSTM

Фиксированная первая серия: RF200/depth10/balanced, IF200, LSTM hidden32,
Adam0,001, batch128, максимум 10 epochs/patience5. Epoch и threshold выбирались
только на validation, лучший seed не выбирался.

| Первая validation, seed42; N=64254, positives180 | Precision | Recall | F1 | PR-AUC | TP | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| RF | 16,02% | 57,22% | 0,250304 | 0,108431 | 103 | 540 | 77 |
| IF | 0,64% | 22,78% | 0,012413 | 0,007239 | 41 | 6385 | 139 |
| LSTM-AE | 0,42% | 15,00% | 0,008174 | 0,006389 | 27 | 6399 | 153 |

LSTM обучалась на 195756 окнах, где все пять дней background. Лучшей стала
эпоха 1; после эпохи 6 сработала ранняя остановка. Train MSE снижалась,
validation detection не улучшалась. Около 87,53% squared reconstruction error
фоновых validation-окон приходилось на пять history-признаков, включая
`cold_start`. Зафиксирован сильный сдвиг доступности истории train/held-out.

Это не доказывало, что причина только переобучение. Дополнительные epochs,
dropout или увеличение сети не добавляли без отдельного обоснования.
Диагностическое scoring сохраняло RNG; тест подтвердил неизменность весов
и predictions при включённой/выключенной диагностике.

Источники: [первый benchmark](cert-r4.2-benchmark.md),
[диагностика LSTM](cert-r4.2-lstm-baseline.md).

### 5.4. Global-only контроль, пять seeds и первая frozen final

Сравнили исходную history policy и global-only v2 с одинаковым frozen
global reference для train/held-out. Матрица:2 policy×3 модели×5 seeds
7/21/42/84/168,30 frozen candidates; дополнительно 6 LSTM group-CV records
внутри primary train с отдельной calibration и refit state внутри folds.

В технической части были два остановленных запуска: один до обучения из-за
типа пути, второй на проверке ID после fit RF. Каталоги и логи сохранены.
После проверки переиспользованы законченные CV results, preparation и RF
seed7. Исправлена сериализация IDs в явный Unicode NPZ, без изменения X,
labels, модели или настройки по outer результату.

13 ноября 2026 года выполнена frozen final всех 30 candidates на 65433 test
endpoints:160 positive/65273 background. Weights, scaler, epochs и numeric
thresholds были зафиксированы заранее; новых fit/recalibration не было.
Первый доступ к prepared test записан в exposure ledger.

| Первая final: средние по 5 seeds | Mean precision | Mean recall | Mean F1 | Mean test PR-AUC |
|---|---:|---:|---:|---:|
| RF, исходная history v1 | 4,07% | 15,88% | 0,064751 | 0,039826 |
| RF, global-only v2 | 24,33% | 16,50% | 0,186320 | 0,149731 |
| IF, исходная history v1 | 0,54% | 18,00% | 0,010343 | 0,007554 |
| IF, global-only v2 | 0,50% | 16,25% | 0,009694 | 0,007778 |
| LSTM, исходная history v1 | 0,47% | 18,13% | 0,009068 | 0,005881 |
| LSTM, global-only v2 | 0,72% | 6,13% | 0,012889 | 0,008350 |

RF global-only существенно сократил FP, но пропускал около 83,5% positive
дней. LSTM global-only почти полностью пропускала scenario2:mean recall
около 0,43% при 139 из 160 test positives этого сценария. Рост F1 не означал
одновременного роста recall. IF значимого улучшения не показала.

Эти test-метрики относятся только к первой серии. Их нельзя напрямую
сравнивать с будущим development F1 HGB как процент общего улучшения:
популяция, роль данных и модель отличаются. **Test с этого момента использован.**

Источники: [устойчивость/global-only](cert-r4.2-robustness.md),
[первая final](cert-r4.2-final-evaluation.md).

### 5.5. Пять quality increments после первой final

Следующий [план улучшений](cert-r4.2-improvement-plan.md) выполнялся отдельными
пунктами на development. Использованный test заново для настройки не открывался.

| Пункт | Что проверили | Объём и результат |
|---|---|---|
| 1. Causal-all v3 | Одинаковая доступность личного прошлого во всех ролях: сначала features, затем наблюдение текущего дня | Подготовка без model fits;264219 train+validation days проверены;71 признак, прежние базовые входы сохранены |
| 2. Парная group-CV | Global-only v2 против causal v3 для RF/IF/LSTM,3 outer folds, model seed42 | 18 candidates; RF получил умеренный выигрыш recall/AP с дополнительными FP; IF регрессировала; LSTM почти без улучшения |
| 3. File/USB v4 | Deviations file events, USB connects, paired device duration и missing-profile flag; rolling30 против first5 frozen | 27 assessments:18 новых fit+9 reuse; RF frozen улучшился; LSTM существенного роста не дала |
| 4. Model/score v5 | Endpoint MSE LSTM и supervised HGB на 4 feature policies | 24 новых fit+36 frozen controls=60 records; HGB существенно сильнее RF на сопоставимых inputs; endpoint score LSTM не решил задачу |
| 5. Рабочая точка v6 | HGB rolling, RF rolling/frozen,5 seeds, FP1/FP2/legacy F1 | 45 jobs:36 новых fit+9 reuse;135 decision profiles; совместная цель FP1 и recall50% не подтвердилась |

**Causal history.** Персональные references используют только более ранние
наблюдения аккаунта. Текущий день добавляется после расчёта features.
Labels не очищают history: прошлые positive days тоже остаются в ней.
Global state fit-only; внутри CV он переобучается только на inner fit.
Это offline account holdout, а не доказательство прогноза будущего периода.

**File/USB.** К 71 признаку добавлены три robust deviations и indicator,
получилось 75. Rolling reference — предыдущие 30 календарных дней, минимум 5
active days; frozen reference — первые 5 уже наблюдавшихся дней. Fallback
обучается только на fit, без исправления held-out истории по labels.

Результаты RF на одинаковых 196765 development endpoints:

| RF seed42 / policy | Precision | Recall | Pooled F1 | TP | FP | FN | Mean fold AP |
|---|---|---|---|---|---|---|---|
| Global-only v2 | 16,85% | 34,67% | 0,226835 | 224 | 1105 | 422 | 0,231314 |
| Causal v3 | 16,56% | 38,54% | 0,231628 | 249 | 1255 | 397 | 0,274137 |
| Rolling file/USB v4 | 17,87% | 46,90% | 0,258753 | 303 | 1393 | 343 | 0,289437 |
| Frozen file/USB v4 | 22,05% | 39,63% | 0,283343 | 256 | 905 | 390 | 0,304638 |

RF frozen лучше по precision/F1, но его recall остаётся 39,63%, scenario3
не обнаружен. У rolling RF recall выше, но FP1393. Одного универсального
победителя feature policy для всех моделей не назначали.

**HGB.** На тех же rolling inputs и в отдельном legacy F1-профиле:

| Model, seed42 / legacy F1 | Precision | Recall | Pooled F1 | TP | FP | FN | Mean fold AP |
|---|---|---|---|---|---|---|---|
| RF rolling75 | 17,87% | 46,90% | 0,258753 | 303 | 1393 | 343 | 0,289437 |
| HGB rolling75 | 59,34% | 60,99% | 0,601527 | 394 | 270 | 252 | 0,705642 |

При смене только model family HGB нашёл на 91 positive day больше и дал
на 1123 FP меньше. Mean fold F1 HGB0,621700, mean within-fold PR-AUC0,705642.
Pooled-decision F1 ниже macro mean и равен 0,601527: определения различаются.
На каждой из четырёх feature policies HGB превосходил RF по mean F1/AP;
неудачные folds и policies при этом сохранены.

**LSTM endpoint score.** Оценка ошибки только последнего дня согласована
с endpoint target, но training loss остался full-window MSE. На rolling v4
TP81→41, FP3180→949, recall12,54%→6,35%; F1 вырос лишь 0,0415→0,0501.
То есть уменьшение FP сопровождалось потерей примерно половины TP. Такой
результат не дал основания назначить LSTM ведущей моделью или утверждать,
что все последовательные нейросети непригодны.

**Рабочая точка.** Зафиксированы primary FP1 и minimum recall50%, отдельные
FP2 и legacy F1. Для FP1 выбирается maximum recall на calibration под
целочисленным бюджетом `floor(N_background/1000)`, ties — меньше FP,
выше threshold. Ineligible calibration сохраняется без fallback.

До S4 primary HGB давал P52,23%/R59,91%/F1 0,558039,
TP387/FP354/FN259 и 1,805 FP/1000. Joint target не выполнен ни в одном
из трёх unique outer folds. Все пять HGB seeds имели exact одинаковые
scores внутри fold;15 records не являются 15 независимыми проверками.

Источники: [causal history](cert-r4.2-causal-history.md),
[парная CV](cert-r4.2-group-cv-v3.md), [file/USB](cert-r4.2-file-usb-v4.md),
[HGB/endpoint score](cert-r4.2-model-variants-v5.md),
[рабочие профили](cert-r4.2-operating-point-v6.md).

## 6. S3: frozen inference, диагностика и сценарии

**Статус: все 3 пункта выполнены. Новых research fits или калибровки в S3 нет.**

### 6.1. Общий frozen runtime и постоянные правила

Созданы `load_frozen_run`, label-free `PreparedBatch`, `score`, `predict`
и LSTM `reconstruct`. Поддержаны RF, IF, HGB, window/endpoint LSTM scores.
Operating bundle требует явного сохранённого профиля; runtime не выбирает
порог автоматически. Сохраняются feature order, dtype, длина и состав окон,
score direction и inclusive `>=`.

Loaded batch проверяется на schema, dimension, unique IDs, ordered membership
и preparation/state hashes. Labels не передаются в inference. Полная
provenance-проверка источника выполняется вызывающим workflow: совпадение
заявленных hashes само по себе не доказывает происхождение численных inputs.
Tabular путь не импортирует PyTorch; bundle можно переносить целиком.

Проверена загрузка 60 candidates и 45 operating bundles. На этом пункте
было 87 tests;1321 связанных исходных SSD files сохранили hashes.

### 6.2. Exact replay и диагностика

Полностью повторены 69 моделей/87 decision profiles на сохранённых inputs.
Диагностика охватила 105 runs/bundles,195 model/profile/fold/seed случаев
и 390 calibration/assessment reports. Inputs, scores, decisions, IDs и
memberships совпали точно; численные thresholds не пересчитывались.

Отдельно показаны calibration feasibility, outer FP budget, recall,
score distributions, FP concentration, доступная history, scenarios и
seed/fold variation. Неопределённые величины имеют явную причину;
отсутствующие обязательные artifacts не исключаются из среднего незаметно.

Установлено:353/354 primary HGB FP имели достаточную прошлую history,
81,64% FP сосредоточены в 10 accounts, scenario3 обнаружен 6/32 при одной
independent group. Эти факты не изменили модель или профиль. Прошли 95 tests.

### 6.3. Synthetic raw scenarios и единый CLI

Реализовано изменение `bytes_sent` в копии synthetic raw event:
no-op, удвоение и ноль, отдельно endpoint и более ранний window member.
Пересчитываются все зависимые события затронутого пользователя в split
через прежний builder и frozen state. Оптимизированный пересчёт сверяется
с независимым full-split oracle; другие пользователи неизменны.

Воспроизведены и прежние CSV writer/reader boundaries: прямое расширение
float32 в float64 не подменяет историческую запись/чтение CSV. Заранее заданы
no-op допуски float32 rtol1e-6/atol1e-7 и float64 rtol1e-12/atol1e-12;
decisions проверяются точно. Фактические сохранённые no-op совпали точно.

Сохраняются base/variant lineage, raw patch, changed features, inputs,
scores и decisions. Исходный label остаётся отдельным provenance;
ground truth изменённого примера неизвестен и в benchmark не подставляется.

Результат:30/30 functional scenarios,10 точных no-op, full-split oracle
совпал во всех случаях. Восемь CERT CLI replays на 65579 endpoints каждый
совпали точно. Итоговый suite —104 tests; synthetic reference сохранён.
Fixture fits использовали маленькие synthetic модели и не являются
исследовательским улучшением детекции.

CERT raw what-if в S3 не реализован: поддерживаются inspect/replay готовых
inputs. Для реальных CERT raw patches нужен отдельный reaggregation contract.

Источники: [S3 контракт](s3-frozen-inference.md),
[S3 диагностика](s3-frozen-diagnostics.md), [сценарии и CLI](s3-synthetic-scenarios.md).

## 7. S4: все семь пунктов

**Статус: выполнены 1–7.** Это расширенный quality-этап с диагностикой,
references, механизмом сравнения и двумя ограниченными циклами обучения.
Его [исходная матрица](../configs/cert_s4_quality_v1.json) зафиксирована
до новых outer результатов; после результата не расширялась.

### 7.1. Пункт 1 — протокол и контрольные результаты

Зафиксированы гипотезы, источники/hashes, популяция, seeds, inner selection,
бюджеты,135 operating и 60 legacy control profiles:всего 195 profiles,
105 runs/bundles и 12 preparations. Полный replay подтвердил прежние
результаты;1854 связанных исходных files сохранены. Прошли 104 tests.
Новых model fits не было.

Источники: [отчёт](s4-protocol-and-controls.md),
[control bindings](../configs/cert_s4_control_bindings_v1.json).

### 7.2. Пункт 2 — source-level разбор FP/FN и расхождений

Построена проверяемая цепочка:

```text
Исходный CSV record и source hash
  → exact event membership и хронология
  → account-day aggregates
  → доступная history и frozen feature state
  → точный tabular/sequence input
  → сохранённые score, threshold и decision
```

Выбор случаев объявлен заранее: до 5 FP/FN/TP/TN на fold по фиксированным
правилам с приоритетом разных groups, плюс все 32 positives scenario3.
После deduplication получилось 90 случаев:15 FP,40 FN,20 TP,15 TN;
46 accounts. Новые удобные случаи после просмотра не подбирали.

Прочитаны все 32770222 raw records; для выбранных аккаунтов сохранены
1271133 relevant events,11613 active days и exact reconstruction.
Для 90 cases получены 5850 model/profile answers и 720 numeric input packs.
Source labels, prediction и commentary разделены. Дополнительная история
и subsequent context показаны отдельно от actual model window.

Главные полнопопуляционные наблюдения:353/354 FP возникают при достаточной
history; top10 accounts дают 81,64% FP; модели находят разные пропуски,
но простое объединение тревог резко добавляет FP. Прошли 111 tests.

Источник: [разбор ошибок](s4-error-investigation.md).

### 7.3. Пункт 3 — normal references и residuals

Reference pool строится только из разрешённого fit той же preparation/schema.
Все window members и actual history dependencies должны быть observable-background.
Это очистка диагностического pool, а не изменение прежних training inputs
или удаление positives из causal history модели.

Использован полный exact поиск RMS по flattened standardized пятидневным
окнам; максимум 5 references. Исключены self, exact duplicates, source overlap
с query и overlap members возвращаемых references. Similarity cutoff
получен только по train cross-group nearest distances до assessment.

Для 90 cases×4 policies выполнены 360 queries:191 matched,169 explicit
no-match,909 admissible references. Дальние examples для заполнения списка
не добавляли. Reference не объявляется доказанно безопасным аналогом.

Сохранены 720 residual case reports с full reconstruction, squared error
по времени и группам features. Все 24 LSTM controls пересчитаны на прежнем
полном batch, CPU float32/batch128; named score reductions совпали точно.
Групповые residuals описывают error, не устанавливают причину инцидента.
Прошли 118 tests. Диагностика заняла 218,7 с, peak RSS около 2,91GiB.

Источник: [normal references](s4-normal-references.md).

### 7.4. Пункт 4 — context ratios и bounded comparison engine

К rolling75 добавлен отдельный вариант из четырёх end-of-day отношений:

1. file off-hours events / file events;
2. device off-hours events / device events;
3. external email messages / email events;
4. external recipients / all internal+external recipients.

Нулевой знаменатель даёт 0, scaler новых features fit-only, прежние 75 inputs
сохраняются точно. Получилось 79 features, исходная preparation не заменена.

Реализованы раздельные fit→calibration→inner selection→outer assessment,
immutable per-fold selections, exact config/state/input reuse и durable
ledger попыток/ошибок/затрат. Failed/interrupted attempts входят в бюджет,
автоматических retries нет. Продолжение второй части не меняет sealed отчёт
первой. LSTM checkpoint frozen до выбора FP1/FP2 thresholds на calibration.

Добавлены `investigate`, `references`, `quality-study` в общий CLI.
Сначала проверены формулы, schemas, causality и budget enforcement;
research fits в пункте 4 ещё не выполнялись. Прошли 134 tests и exact
preservation replay прежних 69 моделей/87 profiles.

Источники: [engine/контракт](s4-comparison-engine.md),
[context features](../src/datasets/cert_context.py),
[реализация ledger](../src/cert_quality_ledger.py).

### 7.5. Пункт 5 — цикл A: HGB

| ID | Проверенное изменение |
|---|---|
| H0 | Контроль rolling75, L2=1, minimum leaf20 |
| H1 | L2=10 |
| H2 | L2=100 |
| H3 | Minimum leaf100 |
| H4 | H0+четыре context ratios |
| H5 | H1+четыре context ratios |

Остальное фиксировано:learning_rate0,05,200 iterations,depth4,15 leaves,
balanced classes,early_stopping=false. Inner model seed42; final seeds
7/21/42/84/168. Выполнены 54 inner+15 final=69 новых fits без ошибок/retries.
Inner choices **H5/H3/H3** сохранены до final jobs соответствующих folds.

Seed42;196765 endpoints,646 positives/196119 background; суммируются решения трёх folds.

| HGB / профиль | P | R | F1 | TP | FP | FN | TN | FP/1000 |
|---|---|---|---|---|---|---|---|---|
| Primary FP1 / контроль | 52,23% | 59,91% | 0,558039 | 387 | 354 | 259 | 195765 | 1,805 |
| Primary FP1 / S4 selection | 54,06% | 50,46% | 0,522018 | 326 | 277 | 320 | 195842 | 1,412 |
| Отдельный legacy F1 / контроль | 59,34% | 60,99% | 0,601527 | 394 | 270 | 252 | 195849 | 1,377 |
| Отдельный legacy F1 / S4 selection | 71,67% | 65,02% | 0,681818 | 420 | 166 | 226 | 195953 | 0,846 |
| Отдельный FP2 / контроль | 38,92% | 66,10% | 0,489960 | 427 | 670 | 219 | 195449 | 3,416 |
| Отдельный FP2 / S4 selection | 43,67% | 55,57% | 0,489101 | 359 | 463 | 287 | 195656 | 2,361 |

Primary FP1:152 прежних FP исправлены,75 новых появились;8 positives
восстановлены,69 дополнительно пропущены. Итог —77 FP меньше и 61 TP меньше.
Mean within-fold AP снизилась 0,705642→0,692083. Joint target не выполнен.

Отдельный legacy F1-профиль дал измеренный выигрыш:P59,34%→71,67%,
R60,99%→65,02%,F1 0,601527→0,681818,FP270→166. Но fold3 recall47,78%,
а scenario1 TP34/58→32/58. Профиль сохраняется отдельно без promotion.

Все пять HGB seeds внутри fold совпали по scores, thresholds и decisions.
Неудачные H1–H5 inner reports сохранены; невыпавшие в selection варианты
не дообучались на outer постфактум. Это результат per-fold процедуры,
а не единственная выбранная deployment-модель.

Источник: [HGB cycle A](s4-hgb-cycle-a.md).

### 7.6. Пункт 6 — цикл B: RF/LSTM и живое наблюдение

RF:контроль frozen file/USB с minimum leaf1 против leaf20, прочие параметры
сохранены.18 inner+15 final jobs; choices **R1/R1/R0** frozen до final.
Получилось 28 новых fits и 5 exact reuse.

LSTM:rolling75 endpoint MSE, hidden32 против hidden16, seeds7/21/42,
length5,Adam0,001,batch128,max10/patience5,прежний full-window loss и
calibration F1 checkpoint rule.18 jobs:15 новых fits и 3 exact seed42 reuse.
Всего B:51 jobs,43 новых обучения,8 reuse,без ошибок/retries.

| Primary FP1 | Seeds | Mean P | Mean R | Mean F1 | Mean TP | Mean FP | Mean FN |
|---|---|---|---|---|---|---|---|
| RF контроль | 5 | 46,09% | 21,27% | 0,290223 | 137,4 | 163,4 | 508,6 |
| RF S4 selection | 5 | 42,36% | 17,15% | 0,244053 | 110,8 | 151,4 | 535,2 |
| LSTM32 | 3 | 0,87% | 0,10% | 0,001844 | 0,7 | 64,7 | 645,3 |
| LSTM16 | 3 | 0,00% | 0,00% | 0,000000 | 0,0 | 38,7 | 646,0 |

Это mean отдельных per-seed pooled-decision metrics:RF —5 seeds,
LSTM —3. Hidden16 даёт 0/646 TP на каждом seed; hidden32 —0/0/2 TP.
У RF mean within-fold AP выросла 0,302821→0,316570, но primary recall/F1
регрессировали. У LSTM AP снизилась 0,017004→0,015441. Joint target
не выполнен ни в одном primary fold/seed.

Более выгодный отдельный RF seed42/FP2 не скрывает отрицательный mean по
всем seeds. Legacy/FP2 profiles и старый window-score baseline сохранены.

По запросу владельца добавлен лёгкий read-only live observer: фактические
completed/failed/reused jobs, текущие модель/fold/seed, время и этап.
Наблюдатель не обучает, не меняет пороги/ledger, не повторяет попытки и
не рисует несуществующие epochs. Этот интерфейс прогресса не означает,
что большой Spectra UI S5 уже реализован.

Источник: [RF/LSTM cycle B](s4-rf-lstm-cycle-b.md),
[observer](../tools/cert_quality_progress.py).

### 7.7. Пункт 7 — сводка и повторный разбор fixed cases

Сопоставлены 153 saved result entries:105 historical и 48 final S4 jobs,
включая reuse. Это не 153 независимые модели. Проверены 339 fold/profile
reports,113 pooled-decision reports и 39 пар control→variant;79 прежних
pooled reports воспроизвелись точно.

Для прежних 90 cases сохранены 3510 парных case/seed/profile ответов и 90
новых source/reference-linked карточек. Состав sample и labels не менялись.
У HGB primary,seed42:исправлены 5 FP,созданы 4 FP и 4 FN,прежние FN
в этом sample не восстановлены. У новых ошибок есть 19–22 предыдущих
active days в 30-дневной истории; одним cold start их не объяснить.

На полной популяции top10 accounts содержат 81,64% старых HGB FP и 77,62%
новых; accounts с FP42→35. Primary покрытие positive groups хотя бы одним
TP снизилось 34/38→32/38. Поддержка scenario3 остаётся одной independent group.

| Scenario,seed42 | Positive days | Accounts | Groups | HGB FP1 old TP | HGB FP1 S4 TP | HGB F1 old TP | HGB F1 S4 TP |
|---|---|---|---|---|---|---|---|
| 1 | 58 | 18 | 18 | 35 | 29 | 34 | 32 |
| 2 | 556 | 19 | 19 | 346 | 292 | 356 | 383 |
| 3 | 32 | 9 | 1 | 6 | 5 | 4 | 5 |

Качество primary признано недостаточным. Выбран следующий ограниченный
эксперимент с richer personal context и group/class training weights;
он описан в разделе 13. Новых fits, model scoring, preprocessing fitting
или threshold selection в самом пункте 7 не было.

Первый offline reporting script остановился из-за неверного имени поля;
частичный artifact и traceback сохранены. Исправленный saved-array анализ
завершился за 45,00 с. Это ошибка отчётного анализа, а не незаявленный model
trial.139 tests и isolated synthetic regression прошли;10481 ранее связанных
source/artifact files сохранили hashes.

Источник: [итог S4](s4-quality-synthesis.md).

## 8. Что действительно улучшилось и что не сработало

### 8.1. Измеренные положительные эффекты

1. Согласование history v1→global-only существенно снизило FP первой RF на
   первом frozen test; mean F1 вырос 0,064751→0,186320, но recall остался низким.
2. Causal history v3 дала RF умеренный development рост recall/AP с ростом FP.
3. File/USB personal deviations, особенно frozen reference, улучшили RF
   относительно v3 по precision/F1 и уменьшили FP.
4. Смена RF на HGB на одинаковых rolling inputs дала самый сильный парный
   model-quality эффект описанной CERT development-серии.
5. S4 HGB дал выигрыш отдельного legacy F1-профиля, сохранив слабые сценарии
   и folds в отчёте; этот выигрыш не переносится автоматически на FP1.

### 8.2. Неудачи и компромиссы

- Global-only LSTM уменьшила FP ценой recall и почти полностью потеряла scenario2.
- Causal v3 ухудшила IF; LSTM не получила существенного прироста recall.
- Endpoint-only MSE уменьшил LSTM FP, но потерял значительную часть TP.
- S4 HGB regularization/ratios не улучшили основной FP1 result.
- RF leaf20 в выбранной процедуре S4 ухудшил mean primary recall/F1.
- LSTM hidden16 оказался дешевле, но на FP1 не нашёл ни одного positive
  на каждом seed; это не улучшение качества детекции.
- FP1 calibration не обеспечила перенос FP-бюджета и recall на outer groups.
- Одни и те же HGB scores на разных seeds не дали новой независимой evidence.
- Frozen model replay, explanation cards, tests и UI progression сами по себе
  не изменили precision/recall/F1.

**Оценка темпа работы:** число 112 fits S4 не равно 112 новым исследовательским
идеям. Значительная часть — необходимые повторения узкой матрицы на folds и
seeds. Инфраструктура и диагностика стали существенно сильнее; основной
operational quality goal остался открытым. Поэтому ближайший приоритет —
содержательные изменения признаков/обучения с измерением эффекта.

### 8.3. Текущие роли моделей

| Модель | Роль после S4 | Чего не утверждаем |
|---|---|---|
| HGB | Основной исследовательский кандидат CERT | Не универсальный победитель всех датасетов, не production-ready, не независимо подтверждённый detector |
| RF | Воспроизводимый supervised comparator | Его лучший feature/profile/seed нельзя автоматически перенести на другой сценарий |
| IF | Background-fit anomaly baseline | Не полностью label-free workflow: thresholds калибруются по labels |
| LSTM-AE | Reconstruction/sequence baseline с window и endpoint score | Неудача этой реализации не доказывает непригодность всех LSTM, supervised sequence classifiers или нейросетей |

## 9. Архитектура и доступные возможности

### 9.1. Реализованное исследовательское ядро

```text
Принятые raw + manifests + label/split contracts
                 ↓
Дневные агрегаты + source membership + evidence отдельно
                 ↓
Versioned preparation: fit-only state/schema + causal history + windows
                 ↓
Candidate fit → calibration → frozen model/threshold bundle
                 ↓
Development assessment / отдельная frozen final по своему протоколу
                 ↓
Metrics, errors, exact replay, case investigation, normal references
```

В S4 над этим workflow работает bounded study: заранее известные jobs,
раздельная inner selection, central ledger, frozen choices, budgets и exact
reuse. Часть кода общая, feature/training contracts и веса разделяются по
сценариям. Source labels/answer key используются в разрешённом обучении и
оценке, но не кодируются в численные inference inputs.

| Возможность | Реализация |
|---|---|
| Storage/root checks | [data_paths.py](../src/data_paths.py), [check_data_storage.py](../src/check_data_storage.py) |
| CERT labels/daily data | [cert_labels.py](../src/datasets/cert_labels.py), [cert_days.py](../src/datasets/cert_days.py) |
| Features/history/context | [cert_experiments.py](../src/datasets/cert_experiments.py), [cert_file_usb.py](../src/datasets/cert_file_usb.py), [cert_context.py](../src/datasets/cert_context.py) |
| Isolated training/final | [experiment.py](../src/experiment.py), [run_cert_final.py](../src/run_cert_final.py) |
| Frozen inference | [inference.py](../src/inference.py), [frozen_runtime.py](../src/frozen_runtime.py) |
| Investigation/references | [run_cert_investigation.py](../src/run_cert_investigation.py), [run_cert_references.py](../src/run_cert_references.py) |
| Study plan/worker/ledger | [cert_quality_plan.py](../src/cert_quality_plan.py), [cert_quality_worker.py](../src/cert_quality_worker.py), [cert_quality_ledger.py](../src/cert_quality_ledger.py) |
| CLI | [argus.py](../src/argus.py) |
| Live observer | [cert_quality_progress.py](../tools/cert_quality_progress.py) |

### 9.2. Доступные команды и их границы

`inspect` показывает saved model/contract; `replay` повторяет сохранённый
cohort; `diagnose` выполняет frozen diagnostics; `scenario` создаёт
поддерживаемый synthetic raw variant; `investigate` связывает CERT events и
inputs; `references` строит fit-only normal comparisons; `quality-study`
управляет объявленной S4 matrix. Перечень и параметры проверяются через:

```bash
python3 src/argus.py --help
python3 src/argus.py quality-study --help
```

Эти CLI — реальная реализованная функциональность. Большой frontend,
универсальная загрузка новых datasets, общая AutoML-система и постоянный
онлайн-сервис с состоянием между запросами в этот результат не входят.
Новый JSON S6 не поддерживается старым S4 runner автоматически.

### 9.3. Измеренные затраты S4

| Семейство | Jobs | New fits | Reuse | Feature s | Candidate s | Operating s | Inference s | Peak RSS GiB |
|---|---|---|---|---|---|---|---|---|
| HGB | 69 | 69 | 0 | 651,10 | 509,71 | 122,18 | 0,1631 | 1,70 |
| RF | 33 | 28 | 5 | 232,78 | 347,61 | 58,50 | 0,1605 | 1,48 |
| LSTM | 18 | 15 | 3 | 21,52 | 335,85 | 97,84 | 0,3347 | 2,41 |

Feature и candidate columns — суммы сохранённых job timings с cache/reuse.
Candidate time включает model fit, calibration и I/O; чистое fit-время
отдельно в этой сводке не измерено. Inference — median final-job medians
на примерно 65,6k готовых endpoints,1 warmup/5 measured runs, один CPU thread;
LSTM batch128. Это не single-item latency и не raw→alert benchmark.

Ledger A1516,00 с и B1347,79 с, всего 2863,79 с. Для B внешний wrapper wall
40,43 мин отличается от ledger22,46 мин; причина не установлена. Эту разницу
не интерпретировали как ускорение. Исследовательские лимиты не расширяли.

## 10. Проверки, сохранность и Git

### 10.1. Что проверялось

- Train-only fitting, group isolation, causal cutoffs и label independence features.
- Exact IDs, input values, feature order, window/history memberships и finite values.
- Numerical scores, `>=` threshold ties, predictions и восстановление weights.
- Manifest/config/state/lineage agreement, отказ при изменённых или неполных artifacts.
- Невозможность fit, recalibration или выбора профиля внутри frozen inference.
- Candidate без доступа к prepared test; assessment только после freeze.
- Normal-reference source overlap, duplicates, train-only cutoff и честный no-match.
- Residual/score agreement и full-batch LSTM semantics.
- Synthetic raw formulas, no-op, dependency recompute и independent full-split oracle.
- Durable attempts, budgets, failure accounting, exact reuse и отсутствие automatic retry.
- Read-only progress и корректное различение running/unfinished/failed jobs.

В технических проверках также исправлялись конкретные несогласованности:

- IDs в новых табличных NPZ стали явным Unicode вместо object dtype pandas;
  численные inputs и уже обученные weights не менялись.
- CSV scores читаются round-trip с исходным dtype; это устраняет ложные
  расхождения replay, не пересчитывает прежний score другим алгоритмом.
- Для exact одинаковых чисел исправлен вычислительный roundoff sample SD
  в диагностике S3; исходные per-run metrics и predictions сохранены.
- В тексте раннего отчёта исправлено scenario1 FN24 вместо ошибочного 28;
  исходные TP34/support58, labels, weights и JSON не изменялись.
- При упаковке S4.5 обнаружено дописывание лога после первоначального seal.
  Packaging evidence сохранена, порядок flush/seal исправлен, итоговый
  artifact перепроверен; это не новый fit и не удаление слабого результата.

### 10.2. Рост набора тестов

Числа ниже — размер прошедшего suite на соответствующей контрольной точке,
а не сумма независимых tests или число исследовательских fits.

| Контрольная точка | Тестов |
|---|---:|
| Synthetic reference v0.2.0 | 15 |
| CERT label policy | 26 |
| CERT daily preparation | 38 |
| CERT model integration / первые RF/IF | 41 |
| Первая LSTM | 42 |
| Global-only и robustness | 45 |
| Первая frozen final | 49 |
| Causal history v3 | 56 |
| RF/IF/LSTM group-CV v2/v3 | 61 |
| File/USB v4 | 67 |
| HGB/endpoint score v5 | 72 |
| Operating points v6 | 77 |
| S3: runtime / diagnostics / scenarios | 87 / 95 / 104 |
| S4: пункты 1 / 2 / 3 / 4 | 104 / 111 / 118 / 134 |
| S4: пункты 5 / 6 / 7 | 134 / 139 / 139 |

Synthetic pipeline и reference builder при этапных regression checks
запускались в отдельных временных копиях. Публичные reference metrics/schema
сохранялись. Compileall, shell syntax, Markdown links/anchors и whitespace
проверялись по требованиям [CONTRIBUTING](../CONTRIBUTING.md).

При подготовке **этого документа** research training и полный synthetic
pipeline не повторяются: это documentation-only изменение. Проверяются
источники цифр, ссылки, согласованность, snapshot и отдельный patch.

### 10.3. Snapshot, patches и хранение

Перед отдельными пунктами сохранялось текущее состояние, включая предыдущие
незакоммиченные изменения. После пункта — отчёт, проверки и incremental patch
относительно именно этого snapshot. Применение patch проверялось на отдельной
копии с последующим сравнением hashes. Исторические источники, weights,
thresholds и неудачные результаты не перезаписывались.

CERT raw и ранние research artifacts находятся на SSD. Полные S4 artifacts
создавались также в локальном игнорируемом `results/experiments/` проекта.
Поэтому «вне Git» не означает, что абсолютно все крупные outputs уже перенесены
на SSD. Размещение, резервные копии и export требуют отдельного учёта.

Датасеты, weights, full predictions, identifiers, private previews и временные
outputs в Git не добавляются. В репозитории — код, tests, configs, documentation
и разрешённый компактный synthetic reference.

### 10.4. Что опубликовано и что осталось локально

Код S1–S3 и сопутствующие CERT исследования собраны в семь отдельных коммитов
и объединены в local `main` через merge `aee11d0` до начала S4. Git log и чат
`S3 Argus` подтверждают эту историю. Старые промежуточные branch-описания
в датированных отчётах не описывают текущее состояние рабочей копии.

На момент отчёта изменения S4 и новый S6 protocol остаются незакоммиченными
в рабочем дереве. Они не объявляются опубликованными или включёнными в новый
релиз. Публикация и release gate — отдельная задача с проверкой состава файлов.
Сам этот запрос создаёт документацию и не выполняет commit/push.

## 11. Ограничения и незакрытые вопросы

1. **Рабочее качество CERT.** Primary HGB FP1 всё ещё не обеспечивает требуемое
   сочетание FP и recall на всех folds. Профиль с хорошим общим F1 не решает
   автоматически задачу переноса ограничения.
2. **Повторное использование данных.** Старый test уже просмотрен;
   development folds многократно исследованы. Новое разбиение или seed
   не превращает знакомые объекты в независимое подтверждение.
3. **Мало independent positive groups.**646 positive days принадлежат 38
   groups;scenario3 содержит только одну. Число days намного больше числа
   независимых эпизодов, поэтому day-level метрики требуют этой оговорки.
4. **Разный уровень supervision.**RF/HGB обучаются по labels;IF/LSTM fit
   background-only, но их thresholds тоже используют calibration labels.
   Сравнение не является соревнованием при полностью одинаковой supervision.
5. **Семантика labels.**Background — отсутствие official observable.
   Возможная неполнота observables не исправляется переименованием неудобных FP.
6. **Время и причинность.**Признаки дня доступны после его завершения.
   Personal history past-only, но global fit может включать более поздние даты
   других train accounts. Это offline account transfer, не доказанный forecast.
7. **Адаптация.**Длительный инцидент может постепенно входить в личный baseline;
   удалять его по истинным held-out labels нельзя. Frozen profile, в свою очередь,
   способен устаревать или включать ранние positive наблюдения.
8. **Интерпретация.**Residual, nearest reference и реакция на raw patch показывают
   свойства inputs/модели, не устанавливают причинность реальной угрозы.
9. **Ресурсы.**Текущие CPU timings измерены на конкретных готовых cohorts;
   production throughput, stream latency и многопользовательская нагрузка не проверены.
10. **Готовность продукта.**Нет завершённых S5 frontend, универсального scheduler,
    production-auth, deployment/release package и CERT raw what-if.
11. **Другие датасеты.**CICIDS2017 и CSE-CIC-IDS2018 ещё не приняты/не обучены;
    предварительные contracts и tiny fixtures не заменяют работу с их actual data.
12. **Независимая проверка.**Нужен отдельно принятый compatible behavioral source
    с audit entities/duplicates/episodes. Сетевые данные не подтверждают CERT
    detector, поскольку это другая популяция, признаки и задача.

## 12. Что предстоит в S5–S8

### S5 — единый пользовательский маршрут Spectra Lab

Объединить backend capabilities в одном интерфейсе: «Обзор», «Подбор моделей»,
«Разбор событий», «Проверка сценариев». Добавить выбор сохранённого run/profile,
таблицы и графики, историю jobs, честный live progress и обработку отсутствующего
SSD/неподдерживаемых возможностей. Пользователь должен пройти маршрут от
результата до raw/input/reference/scenario без редактирования файлов.

Read-only progress и дизайн-макеты уже есть, но не заменяют этот этап.
CERT raw modifications подключаются только после отдельного reaggregation
контракта; готовый synthetic `bytes_sent` не переносится автоматически.
Приёмка:S3/S4 contracts сохраняются, интерфейс показывает реальные
ограничения и не выдаёт UI-изменения за рост качества.

### S6 — целевые улучшения и ограниченный подбор моделей

Начать с подготовленного персонального контекста/весов обучения из раздела 13.
После ограниченного измеренного цикла решать, какая гипотеза действительно
получила поддержку. Более широкий random search и TPE сравнивать по заранее
фиксированным cohort, budget и objective; сохранять качество, время, память
и все failed/weak trials. Сравнение стратегий поиска и Pareto view пока
не реализованы завершённым продуктом.

Приёмка: выбор и thresholds frozen до assessment, все результаты retained,
рост P/R/F1/AP/FP имеет сопоставимый контроль и явно названный evidence scope.
Independent confirmation готовится отдельно; новый high development score
не объявляется подтверждённым качеством эксплуатации.

### S7 — поставка, воспроизводимая демонстрация и диплом

Подготовить offline bundle/view, install guide, smoke на clean checkout,
resource limits, компактный release snapshot и review Git/release history.
Собрать итоговые таблицы/рисунки, ограничения, эксперимент статьи и
пользовательскую демонстрацию. Проходящие unit tests — только часть этой приёмки.

В чатах предложена статья о сценарном анализе с согласованным пересчётом
зависимостей признаков; второе направление — сравнение random/TPE при
одинаковом бюджете. Это исследовательские направления, не готовая статья
и не доказанная научная новизна. Для первого уже есть S3 functional foundation,
но полноценное сравнительное исследование и оформление ещё нужны.

### S8 — сетевые сценарии

Последовательно принять CICIDS2017, затем CSE-CIC-IDS2018: проверить schemas,
labels,duplicates/non-finite values, source/capture-day leakage и split.
Сделать отдельные feature/training contracts, обучить кандидатов, оценить
ошибки по attack families и проверить совместимый перенос 2017→2018.

CERT weights и account-day features туда автоматически не переносятся.
Победитель определяется отдельно. Для sequence models нужен обоснованный
порядок flow events и exact membership; порядок CSV rows не считается
достаточным контрактом. Карта поведения/UMAP — последующая возможность,
не prerequisite основного исследования.

Первый работающий UI/пакет можно подготовить до окончания обоих сетевых
экспериментов. Полный дипломный scope оценивается отдельно; он не сокращён
этим отчётом. Подробности: [roadmap](roadmap.md),
[оценка этапов](cert-r4.2-stage-assessment.md).

## 13. Ближайший эксперимент качества

### 13.1. Приоритет и статус

С учётом результатов S4 и прямого приоритета владельца сначала идёт целевая
работа S6 над качеством. Большой UI S5 не является её prerequisite.
**Протокол объявлен; его реализация, runtime freeze и research execution ещё впереди.**

Не требуется объявлять HGB универсальной моделью проекта. Проверяем две
конкретные гипотезы для CERT:

1. Персональные изменения почты, HTTP и off-hours за 7/30 дней полезнее
   одних абсолютных значений для разделения устойчивого background и аномалий.
2. Равная масса group/class в fit уменьшит доминирование длинных эпизодов.
   Scenario2 содержит 556/646 positive days, но 19/38 positive groups.

### 13.2. Матрица

| ID | Features | Training weights | Назначение |
|---|---|---|---|
| Q0 | Прежние rolling75 | Прежний class balance | Exact primary control |
| Q1 | rolling75+personal27=102 | Прежний class balance | Изолировать эффект новых признаков |
| Q2 | Прежние rolling75 | Равная масса group/class | Изолировать эффект веса групп |
| Q3 | rolling75+personal27=102 | Равная масса group/class | Проверить совместный эффект |

Personal27:12 существующих count/size aggregates, для каждого deviation
текущего дня от прошлого 30 и contrast прошлых 7/30, плюс 3 support indicators.
Включены off-hours, logon/device off-hours, email count/external recipients/
bytes/attachments и HTTP count/diversity. History строго до текущего дня,
fallback/scaling fit-only, прежние 75 inputs сохраняются точно.

Веса Q2/Q3 вычисляются только по model-fit endpoints:

```text
w_i = N_fit_endpoints / (2 * M_c * n_g_c)
```

`M_c` — число fit groups с классом `c`, `n_g_c` — endpoint count ячейки
group/class. `class_weight=None`, чтобы не применять balance дважды.
Calibration/assessment и метрики остаются невзвешенными. IDs/groups нужны
для fit weights и provenance, не становятся численными inputs.

### 13.3. Бюджет и критерии успеха

- 36 inner slots, из них 9 обязательных exact reuse H0; максимум 27 новых inner fits.
- 3 final slots; максимум 3 новых final fits.
- Итого 39 dispatches, **не более 30 новых research fit attempts** и 12 новых
  personal preprocessing states; CPU worker/thread1,без GPU,до 4 часов wall time.
- Seed42,дополнительных seed trials нет. Seed variation новых вариантов
  этим не измеряется и не объявляется нулевой.
- Failed/interrupted входят в лимит, automatic retries и расширение отсутствуют.
- Прежние cohort/labels/outer roles сохраняются, primary validation/test закрыты.
- Threshold по-прежнему calibration FP1; иной профиль по outer не назначается.

Заранее объявленные цели **существенного улучшения**, а не обещанные результаты:

| Критерий | Требование |
|---|---|
| Каждый outer fold | Recall≥50% и FP≤1/1000 background вместе |
| Pooled decisions на том же cohort | Precision≥70%, recall≥65%, F1≥0,65 |
| Ранжирование | Mean within-fold AP не ниже control0,705642; pooled AP запрещён |
| Сценарии | Не ниже primary control:TP35/58,346/556,6/32 |
| Positive groups с хотя бы одним TP | Минимум 34/38 |

Если условия не выполнены, результат фиксируется как tradeoff/regression
или incomplete. Outer не выбирает другой вариант/seed/порог ради прохождения.
Даже успех будет reused development evidence до независимого подтверждения.

### 13.4. Следующие отдельные пункты

1. **Реализация без research fits:** новый versioned feature/weight worker,
   formula/oracle/causality/label-independence tests, audit common75/IDs/groups,
   exact control bindings, freeze runtime/config/roles и новый ledger.
2. **Один объявленный запуск:**39 slots/максимум 30 новых fits с живым
   прогрессом, frozen inner choices/thresholds до outer, полный отчёт и patch.
3. **Решение по измерениям:** проверить критерии, разложить изменения TP/FP/FN,
   показать слабые группы/сценарии и ресурсную цену. Любые последующие fits
   требуют нового заранее обозначенного ограниченного протокола.

Источники: [подробный S6 plan](s6-personal-context-plan.md),
[машинный протокол](../configs/cert_s6_personal_context_v1.json).

## 14. Источники и реестр результатов

### 14.1. Чаты Codex Desktop

При составлении просмотрены доступные истории всех восьми найденных чатов
Argus; через инструмент возвращены 116 turns. Архивных чатов проекта в
доступном списке не найдено. Численные выводы сверяются с reports/aggregates;
старые планы и chat estimates не подменяют факт выполненного эксперимента.

| Чат, название сохранено | Что учтено |
|---|---|
| `choice ssd` | Storage policy, подготовка synthetic v0.2, фактическая проверка/подключение SSD, загрузка и приёмка CERT; ранние hardware предложения не являются текущей конфигурацией |
| `doklad` | Исходная структура демонстрации, разделение кода/данных, ранние dashboard-концепты; старый отдельный Streamlit вариант заменён единой Spectra концепцией |
| `SpectraLab argus` | Объединение Argus/Spectra/EventLens, планы research workflow и статьи, обновление дизайна; макеты не считаются готовыми capabilities |
| `prep cert r4.2` | Observable labels, cross-account scenario3, изоляция, group split, daily preparation и model integration |
| `first-test cert r4.2` | Первая fixed series, LSTM history diagnosis,5 seeds, frozen final и факт использования test |
| `raise acc models + HGB adding` | Пять controlled increments, HGB, score policy, operating budget, постоянные правила честного улучшения |
| `S3 Argus` | Общий runtime, replay, scenarios/CLI, публикация S1–S3, согласование расширенного S4 и приоритета качества |
| `S4 Argus` | Семь выполненных пунктов, live progress, первичные и отдельные profile results, признание ограничений и следующий bounded quality protocol |

### 14.2. Ключевые сохранённые артефакты

Имена ниже — логические IDs, не новые команды запуска и не обещание наличия
данных в Git. Исходные CERT series ищутся внутри принятого processed root;
S4 review/results — в игнорируемом `results/experiments/`. Source hashes и
точные пути находятся в соответствующих manifests/configs.

| Слой | Artifact ID |
|---|---|
| CERT daily | `cert_days_2ccb63d841e14a84940cc01a16c1a9f2` |
| Первая preparation71 | `cert_preparation_8488758ce2e94ed8b57bbb9d10dc651a` |
| Первая robustness/frozen registry | `cert_robustness_31049d9b8e5745bf975f8f5619f621d9` |
| Первая frozen final | `cert_final_29c1c23a498a47818b8147fde9d6f700` |
| Causal development | `cert_history_development_356c71d43306477eb71dc1015df13c97` |
| Group-CV v2/v3 | `cert_group_cv_5a14d42129dd44c08deb8580964117ad` |
| File/USB ablation | `cert_file_usb_4920f98f5845472e8ae82796ae587727` |
| HGB/endpoint comparison | `cert_model_variants_dd1281e93f8940c591264affbc572a07` |
| Operating points | `cert_operating_point_1677f9343b73418ea6887db0b680d458` |
| S4 общий execution study | `cert_quality_study_b99ae5381cf84e07b4b4f3386f1e663a` |
| S4 fixed-case investigation | `cert_investigation_f2edecc1cd404527b7c5216fd0a67fb6` |
| S4 normal references | `cert_references_8962ab8a8d5d407b928b0474b4d48b7c` |
| S4 финальная сводка | `cert_s4_synthesis_6eb97020a94e4350a3f1136b20c4319e` |

Нельзя суммировать все assessment records разных серий как число уникальных
обучений: часть weights и preprocessing переиспользована. Точный отчёт S4 —
112 new fits/8 reuse,120 dispatches. Для ранних серий приведены собственные
declared counts и технические остановки, без придуманного общего total.

### 14.3. Основные документы для продолжения

- [Постоянные правила](../AGENTS.md), [CONTRIBUTING](../CONTRIBUTING.md),
  [экспериментальный протокол](experimental-protocol.md).
- [Архитектура](architecture.md), [roadmap](roadmap.md),
  [Spectra implementation plan](spectra-lab-implementation-plan.md).
- [S1 workflow](isolated-experiments.md), [CERT benchmark](cert-r4.2-benchmark.md),
  [первый final](cert-r4.2-final-evaluation.md),
  [пять quality increments](cert-r4.2-improvement-plan.md).
- [S3 plan/contract](s3-frozen-inference.md), [S3 diagnostics](s3-frozen-diagnostics.md),
  [S3 scenarios](s3-synthetic-scenarios.md).
- [Семь пунктов S4](s4-model-quality-plan.md), [итог S4](s4-quality-synthesis.md),
  [следующий quality cycle](s6-personal-context-plan.md).

Это сводка достигнутого состояния. Дальнейшая готовность проекта определяется
измеренными результатами, независимостью оценки и выполнением конкретных
приёмочных условий, а не наличием плана или количества созданных документов.
