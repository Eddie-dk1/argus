# S4, пункт 2: проверяемый разбор ошибок CERT

15 ноября 2026 года. Вклад в качество — диагностика сохранённых моделей на
использованных development folds. Новых research fits, обучения preprocessing,
выбора threshold и смены основной модели нет. Пункт 3 остаётся отдельной работой.

## Протокол и выбор случаев

[Протокол пункта 2](../configs/cert_s4_investigation_v1.json) зафиксирован до
извлечения случаев и связан SHA-256 с неизменными
[общим quality-протоколом](../configs/cert_s4_quality_v1.json) и
[контролями пункта 1](../configs/cert_s4_control_bindings_v1.json).

Исходный detector — HGB rolling / FP1 / seed42. На каждом outer fold выбираются
до пяти FP по убыванию score, FN по возрастанию score, TN по близости к threshold
и TP с равномерным покрытием score ranks. При ties используется item ID.
Для TP сначала берутся целочисленные равномерные anchor ranks, затем оставшиеся
по максимальному расстоянию до уже перечисленных ranks; ties — меньший rank.

В каждом типе первый проход выбирает разные incident-connected groups, второй
заполняет оставшиеся места в том же фиксированном порядке. Затем добавляются
все 32 observable-positive endpoints scenario3. Deduplication сохраняет причины
включения. Получилось **90 уникальных случаев**: 60 основных и 32 scenario3,
из которых два уже входили в основную выборку. Представлены **46 аккаунтов**.
Предел 92 не превышен; слабые случаи и исходная разметка сохранены.

## Проверяемая цепочка

[Runner](../src/run_cert_investigation.py) использует
[детерминированный выбор и frozen feature bridge](../src/cert_investigation.py),
[source/membership verification](../src/cert_investigation_sources.py) и
[читаемые отчёты](../src/cert_investigation_report.py):

1. Исходный CSV, его SHA-256, event ID и 1-based CSV record index. Индекс
   относится к записи, а не физической строке; multiline fields не сдвигают его.
2. Точный source membership и порядок `(date, second, source_order, record_index)`.
3. Пересобранные active account-days: 59 raw features, observable label отдельно,
   словари PC/domain/recipient для последующей истории.
4. Доступные прошлые наблюдения: rolling7/30, previous-active chain для expanding
   novelty и first5 frozen file/USB reference. Global fallback связан с прежним
   fit-only state; история не очищается по labels.
5. Прежние feature formulas, frozen mean/scale, float32 и сохранённая CSV parsing
   boundary. Нового fit нет. Порядок features и точные численные inputs сверяются
   с исходными preparation/assessment artifacts.
6. Frozen scores, named score policy, направление, численный threshold,
   оператор `>=` и решение. Полный исходный batch сохраняет CPU LSTM batch128
   semantics; score маленькой выборки не подменяет прежний full-batch score.

Пять дней — окно LSTM и общая endpoint membership для сравнения. **HGB/RF/IF
получают только последнюю табличную строку**, включая её historical features;
они не получают пять строк напрямую. Для каждого случая сохранены восемь
численных inputs: четыре preparations × tabular/sequence. У global/causal
policies 71 feature, у file/USB policies — 75.

В карточке отдельно показаны пять дней окна, более ранняя история и следующие
до пяти активных дней. Последующие дни — только post-hoc context, не вход модели.
Source label/official attributions, prediction и research commentary находятся
в отдельных полях JSON. Facts, possible explanations и hypotheses не смешиваются.
Поля content не входят в признаки; вместо их копирования сохраняется ссылка
на hash-bound исходный CSV и feature-relevant fields.

## Объём проверки

Один CSV stream каждого из пяти журналов охватил **32 770 222 записи**; SHA-256
проверен при чтении. До агрегации оставлялись только выбранные original-primary-train
аккаунты. На них восстановлены **1 271 133 события и 11 613 active days**.
Численные daily features, source membership/labels/order и все 11 613 contexts
совпали с сохранёнными.

Сопоставляются все 105 frozen runs/bundles, 195 decision profiles и 390
calibration/assessment role reports. Один случай принадлежит одному assessment
fold: в нём 35 runs / 65 profiles, всего **5850 model/profile ответов**.
Одинаковые checkpoints, HGB arrays и повторные seeds не считаются независимыми.

## Статистика на всей популяции

Полные статистики считаются по 196 765 endpoints, 646 observable positives,
не по 90 подробным случаям. Сохранены:

- precision/recall/F1, внутри-fold PR-AUC, TP/FP/FN/TN, FP/1000 и поддержка
  всех model/seed/profile/role;
- концентрация FP по аккаунтам и их средние raw features по всем background
  endpoints; доступная история отдельно от policy fallback;
- population/scenario/history/score distributions calibration и assessment;
- FP–TN и TP–FN distributions всех standardized features внутри fold;
- пересечение и уникальные TP/FP девяти заранее указанных seed42-контролей
  на одинаковых endpoints, без выбора ансамбля или нового threshold.

Прежний основной результат не изменился: HGB precision52,23%, recall59,91%,
F1 0,558039, TP387/FP354/FN259. Рабочая цель FP≤1/1000 и recall≥50% совместно
не выполнена ни на одном fold. Pooled cross-fold PR-AUC не рассчитывается.
Сравнение feature values — описательная связь, не feature importance и не
доказательство причины ошибки.

Основные наблюдения на полной популяции:

- **353 из 354 FP** возникают при наличии минимум пяти прошлых активных дней
  в rolling30. Нехватка доступной истории не объясняет большинство этих ошибок.
- FP затрагивают 42 аккаунта; **81,64%** сосредоточены в десяти аккаунтах,
  43,22% — в трёх. На fold3 приходятся 275 из 354 FP. Среди верхних аккаунтов
  есть как высокая, так и низкая средняя file/USB-нагрузка; один общий volume
  признак не описывает всю наблюдаемую группу ошибок.
- Состав calibration/assessment различается: в fold1 все 32 positives scenario3
  находятся в assessment при нулевой поддержке этого сценария в calibration;
  в folds2–3 они находятся в calibration. Это одна connected group.
- В fold3 медиана standardized `device_off_hours_events` у FN равна 11,953,
  у TP −0,076. Следовательно, большое значение ночной USB-активности само по
  себе не означает, что сохранённая модель обнаружит positive day. Причинный
  механизм этим сравнением не установлен.

Модели частично дополняют HGB FP1, но с дополнительными ложными тревогами:

| Сохранённый контроль, seed42 | Positive days, найденные только им | Background days, отмеченные только им |
|---|---:|---:|
| RF frozen, legacy F1 | 67 | 898 |
| IF rolling, legacy F1 | 15 | 1015 |
| LSTM rolling, window score | 47 | 3110 |
| LSTM rolling, endpoint score | 27 | 905 |

Это парное пересечение решений на одинаковых endpoints, а не эксперимент
по подбору ансамбля. По нему не выбирается новая активная модель или профиль.

## Запуск и локальные artifacts

```bash
python3 src/run_cert_investigation.py \
  --processed "$CERT_PROCESSED" \
  --raw-root "$CERT_RAW_LOGS" \
  --root results/experiments \
  --config configs/cert_s4_investigation_v1.json
```

Output root уже существует и находится вне read-only source tree. Runner
создаёт UUID-каталог, versioned JSON, source/code/config/model/state hashes,
selection, shared raw/day catalogs, reconstruction dependencies, отдельные
JSON/Markdown для каждого случая и population JSON/CSV. Данные/IDs/полные
inputs/predictions и локальные отчёты остаются вне Git. Общий `argus.py`
не менялся: команда investigate в нём относится к пункту 4.

Исходные primary validation и test не участвуют в эксперименте. Co-located
metadata/raw CSV фильтруются до разрешённой популяции перед joins/агрегацией.
Prepared primary-test inputs блокируются audit hook, source trees защищены
от записи, fit/calibration entry points в процессе запрещены.

## Проверки и границы вывода

Семь новых functional tests проверяют детерминизм/group priority/deduplication,
разделение window/history/future, population denominators, raw hashes и точные
membership/labels, multiline record indices, три frozen feature policies,
label independence и невозможность влияния будущего на прежние inputs.
Полный набор — **111 tests**. Compileall, shell/whitespace и Markdown checks
дополняют exact source/input/score verification. Synthetic regression выполнена
во временной копии; metrics и feature schema совпали, публичный reference сохранён.

Все данные уже изучались в development, CERT test использован 2026-11-13 и
здесь не пересчитывается. Scenario3 имеет одну connected group. Разбор указывает
на проверяемые ассоциации и сохраняет исходные ошибки; улучшение качества должны
измерить заранее объявленные циклы 5–6. Нормальные references и LSTM residuals
пока не добавлены — следующий отдельный пункт 3.
