# S4, пункт 3: нормальные ориентиры и ошибки восстановления

15 ноября 2026 года. Вклад в качество — диагностика прежних моделей на уже
использованных development folds. Новых research fits, scaler fit, выбора
decision threshold, смены признаков или основной модели нет.

## Контракт и архитектура

[Протокол пункта 3](../configs/cert_s4_references_v1.json) зафиксирован до
CERT-запуска и SHA-256 связан с [общим протоколом](../configs/cert_s4_quality_v1.json),
[control bindings](../configs/cert_s4_control_bindings_v1.json) и неизменным
artifact [90 случаев пункта 2](s4-error-investigation.md). Новые случаи не
отбираются, трудные ошибки не исключаются.

Ответственность разделена между четырьмя модулями:

- [HistoryProof](../src/cert_reference_data.py) проверяет личную
  хронологию и exact saved history dependencies; компактный DaySpan представляет
  их полную область без копирования всех прошлых IDs для каждого окна.
- [ReferencePool](../src/cert_references.py) выполняет exhaustive search внутри
  одной preparation/schema и раскладывает residuals. Он не обучает модель
  или preprocessing и не выбирает decision threshold.
- [Runner](../src/run_cert_references.py) проверяет fold roles и связывает frozen
  artifacts, разрешённый fit, fixed cases, exact inputs и исходный CPU batch128.
- [Отчёты](../src/cert_reference_report.py) сохраняют JSON/NPZ и читаемые карточки;
  source labels, prediction и descriptive commentary находятся отдельно.

Общий `argus.py` сохраняет поведение S3. Команда `references` в общем CLI
относится к отдельному пункту 4; здесь доступен специализированный runner.

## Какие примеры считаются нормальными

Pool строится только из `train.csv` **той же preparation**, с прежними fit-only
state/scaler, порядком features и окнами пяти активных дней. Train, calibration
и assessment не пересекаются по аккаунтам и incident-connected groups.
Окно reference должно точно присутствовать в сохранённых LSTM training inputs.

У каждого member и всех его actual personal-history dependencies требуется
observable label=0. Для causal policies expanding vocabulary использует все
предыдущие дни аккаунта, поэтому positive в далёком прошлом тоже исключает
такой reference. Проверяются exact rolling7/30 lists, predecessor chain и
rolling/first5 file/USB profiles. Для global-only policy личной vocabulary
нет; учитывается previous active day, определяющий признак временного разрыва.

Эта очистка относится только к диагностическим references. Исторические
численные inputs моделей и их личная история остаются прежними; background
не означает доказанную безвредность. Global state был обучен на разрешённых
fit days по прежней policy, включая positives; он не объявляется «чистым».

## Поиск и отсутствие совпадения

Search использует flattened standardized float32 windows длины5 с float64
накоплением RMS distance. Все кандидаты просматриваются точно, без approximate
index и без сокращения pool по assessment. Сравнение выполняется только при
совпадении preparation, state, schema и порядка features.

Исключаются self, exact numeric duplicates query и уже выбранных references,
source-event overlap с query и пересечение window members между возвращаемыми
references. Source overlap включает actual personal-history dependencies.
Hash-bound CERT quality report гарантирует source-qualified unique event IDs,
а active days непустые: пересечение source events эквивалентно пересечению
точных day dependencies. При отсутствии этого доказательства runner останавливается.
Generic search также поддерживает явные sets source-event tokens.

Максимум5 результатов, порядок `(distance, item_id)`. Cutoff рассчитывается
**до открытия assessment inputs**: 95-й percentile nearest cross-group train
distances, `linear` percentile, максимум256 SHA256-ordered anchors.
Self, exact duplicates и source overlap исключаются и при расчёте cutoff.
Требуются минимум32 valid anchors и две группы; иначе cutoff отсутствует.
Это ограничение объяснительного сходства, а не порог тревоги detector.

Если поддержки недостаточно или admissible windows дальше cutoff, результат
явно `no_reliable_reference`. Частичный набор не дополняется далёкими или
повторными окнами. Ближайший пример не объявляется нормой автоматически.

Для HGB/RF сравниваются все прежние **endpoint** feature values с references
в standardized units, с исходной float64 parsing boundary. Их model input —
одна табличная строка, хотя сходство references измеряется по пятидневному
окну. Разность feature values не является feature importance или причиной
инцидента/решения.

## LSTM residuals

Для всех window/endpoint controls reconstruction выполняется на полном
исходном assessment batch, CPU float32, batch128. Только затем выбираются
90 fixed cases: малый отдельный batch может дать другой float32 результат.
Сохраняются input, reconstruction и squared residual каждого time/feature cell.

Torch reduction squared residuals точно воспроизводит saved score: среднее
всех пяти дней для window policy или только последнего дня для endpoint policy.
Политика обучения LSTM — прежняя full-window MSE, новых epochs нет.

Residuals разделены по времени и семи непересекающимся группам: общая
активность/время, logon, device/USB, files, HTTP, email и history. Для каждой
сохранены mean и вклад в named score. У endpoint policy вклад первых четырёх
дней равен0. Полная float32 reduction совпадает точно; сумма групп в float64
сверяется с ней при фиксированных rtol1e-6/atol1e-7 и сохраняет разницу округления.
Reconstruction error описывает расхождение модели с входом, а не причину атаки.

## Запуск и сохранность

```bash
python3 src/run_cert_references.py \
  --processed "$CERT_PROCESSED" \
  --investigation "$CERT_STEP2_INVESTIGATION" \
  --root results/experiments \
  --config configs/cert_s4_references_v1.json
```

Output root уже существует и находится вне source tree. Runner создаёт новый
UUID artifact с protocol/code/environment hashes, pool membership/eligibility,
train-only anchors/cutoffs, source-event proof, JSON/Markdown для каждого случая,
residual NPZ и source-preservation manifest. Данные, IDs, веса и локальные
отчёты остаются вне Git. Исходные artifacts не перезаписываются.

Fit/calibration entry points запрещены в процессе. Audit hook блокирует
prepared test access и запись в source/investigation trees. Original primary
validation/test не используются; co-located daily metadata фильтруются до
primary train перед joins. CERT test использован 2026-11-13; независимого
подтверждения этот диагностический этап не даёт.

## Проверки

[Functional tests](../tests/test_cert_references.py) проверяют exhaustive oracle,
детерминизм/ties, duplicates, source overlap, disjoint returned members, train-only
cutoff, inadequate support и no-match, preparation/schema/dtype binding,
полноту predecessor/history records, contamination из далёкой истории,
невлияние held-out labels на train pool, original training values/group isolation
и точность window/endpoint residual reduction. Fixtures искусственные;
их метрики не являются исследовательским результатом.

Полный набор **118 tests** прошёл. Compileall, shell syntax, whitespace и
Markdown links/anchors проверены. Synthetic regression выполнена в отдельной
временной копии: metrics и feature schema совпали точно; public reference сохранён.
Отдельный verifier проверил12 eligibility masks, все360 результатов поиска
полным NumPy RMS oracle, по одному nearest train anchor на preparation,
все909 reference records и720 residual arrays без дополнительных model replays.
Для пункта сохранены snapshot, отчёт и отдельный проверяемый incremental patch.

## Результат диагностики CERT

Обработаны все **90 fixed cases**, **12 preparations**, **360 reference queries**
и **24 frozen LSTM controls**. Получены **909 допустимых references** для
**191 query**, в **169 query** явно указан `no_reliable_reference`. Каждый
train cutoff имеет256 valid cross-group anchors. Пограничных далёких references
для заполнения списка не добавляли.

Число fit windows составляет104 864–104 988 на fold. После проверки members
и actual personal history остаётся104 238–104 464 windows. Кроме507–545 окон
с positive member исключены17–20 background windows с positive historical
dependency для global-only policy и97–107 для causal policies. Эти исключения
относятся к diagnostic pool; исходные training inputs сохранены.

Для основной rolling policy достаточно близкий reference найден у9 из15
выбранных FP,21 из40 FN,9 из20 TP и9 из15 TN. Это **fixed diagnostic sample**,
а не полная популяция. Некоторые пропущенные positives близки к наблюдаемому
background в данном пространстве признаков; из этого не следует правило
переразметки или готовый способ улучшить detector.

Сохранены **720 residual case reports** и NPZ с полным reconstruction и squared
residuals. Named score reduction по всем исходным assessment endpoints точно
совпала с прежними scores для всех24 контролей. Веса, model state, threshold
и primary HGB result не изменились: P52,23% / R59,91% / F1 0,558039,
TP387/FP354/FN259. Нового измеренного роста качества этот пункт не заявляет.

CERT-диагностика завершилась за218,7 секунд, peak child RSS около2,91GiB;
один CPU worker/thread, без GPU. Проверены2160 связанных source/artifact файлов,
включая все прежние control bindings и полный artifact пункта2: hashes сохранены.
Original primary test не открывался; blocked access attempts отсутствуют.
