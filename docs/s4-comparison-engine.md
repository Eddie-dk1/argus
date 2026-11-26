# S4, пункт 4: контекстные признаки и механизм сравнения

16 ноября 2026 года. Вклад в качество — реализация и проверка процедуры
сравнения, сохранение прежних результатов. Новые исследовательские fits,
обучение preprocessing на CERT и новые CERT decision thresholds в этом пункте
не запускаются. Циклы HGB и RF/LSTM остаются отдельными пунктами5–6.

[Протокол реализации](../configs/cert_s4_comparison_engine_v1.json) связан SHA-256
с неизменными [quality-протоколом](../configs/cert_s4_quality_v1.json) и
[105 control bindings](../configs/cert_s4_control_bindings_v1.json).
Гипотезы, варианты, seeds, populations, ranking и бюджеты не расширены.

## Четыре отношения

[Отдельный вариант](../src/datasets/cert_context.py)
`cert_s4_file_usb_rolling_context_v1` добавляет к rolling preparation75→79 features:

| Признак | Числитель | Знаменатель |
|---|---|---|
| `file_off_hours_ratio` | `file_off_hours_events` | `file_events` |
| `device_off_hours_ratio` | `device_off_hours_events` | `device_events` |
| `email_external_message_ratio` | `email_external_message_count` | `email_events` |
| `email_external_recipient_ratio` | `email_external_recipient_count` | `email_internal_recipient_count + email_external_recipient_count` |

Нулевой знаменатель даёт0. Счётчики конечны, неотрицательны, numerator≤total;
формулы доступны в конце текущего дня. Labels, IDs и answer key не участвуют.
Mean и population standard deviation новых столбцов вычисляются только на fit;
std≤1e-12 заменяется1. Старые75 mean/scale и исходные CSV field literals
сохраняются; после чтения CSV прежние common numerical values совпадают точно.

Base preparation не перезаписывается. Новый artifact имеет отдельные ID,
manifest/state hashes и явный feature variant. Frozen inference проверяет
variant/formulas/schema; преобразование с сохранённым state поддерживает79
features и не обучает preprocessing. H4/H5 используют этот variant; H0–H3,
RF и LSTM сохраняют прежние feature policies.

## Разделение ролей

```mermaid
flowchart LR
    F[Fit: state и модель] --> C[Calibration: checkpoint и пороги]
    C --> I[Inner selection: frozen scores]
    I --> S[Неизменный выбор variant в fold]
    S --> R[Final fit и calibration по прежним ролям]
    R --> O[Outer assessment: frozen inference]
```

[Планировщик](../src/cert_quality_plan.py) воспроизводит три прежних outer folds
и девять inner rotations: пять group parts, seeds343/344/345, selection part i,
calibration i+1 и fit оставшихся трёх частей. Outer assessment аккаунты удаляются
до inner splitting; connected groups не пересекают роли. Source row order,
состав и class support каждой роли сверяются с hashes пункта1.

Внутри сохраняется прежнее именование файлов: `train`=fit,
`validation`=calibration, `assessment`=inner selection. В result JSON явно
назван evidence scope. Final jobs используют точно прежние outer train и
validation accounts; их assessment остаётся прежним. First4 active days/account
исключаются из общего endpoint cohort; LSTM использует exact five-day membership.

[Worker](../src/cert_quality_worker.py) обучает global/scaler/model только на
fit. Calibration выбирает numeric thresholds и прежний LSTM checkpoint; после
freeze выполняется inference на selection/assessment. Audit guard запрещает
prepared test, запись в исходный data tree и чтение assessment во время fit.
Исходные labels и positive history не очищаются ради метрик.

Каждый variant ранжируется по трём полным inner selection reports: сначала
число parts, удовлетворяющих FP1 и recall≥0,5, затем число parts в FP1 budget,
ниже maximum FP/1000, выше mean recall, выше mean within-part PR-AUC и fixed
variant order. Failed/undefined reports сохраняются; неполный variant не
ранжируется. При отсутствии полного варианта fold отмечается incomplete.
Outer не меняет выбор, threshold, seed или матрицу.

Выбор каждого fold — отдельный sealed artifact. Он существует до final jobs,
не перезаписывается при resume и не пересчитывается по outer metrics.
Pooled cross-fold PR-AUC не рассчитывается.

## Веса, preprocessing и LSTM profiles

Повторное использование модели требует exact config/seed/model semantics,
preparation/state, ordered train/calibration arrays, IDs и membership. Ошибка
проверки не запускает fit вместо reuse. H0/R0 final controls доступны для
пяти seeds; LSTM hidden32/seed42 endpoint controls — для трёх folds.

Preprocessing cache связан с source manifest, raw row order/values, fit/role IDs,
feature configuration/policy, preprocessing code и base state hashes. Model
seed не меняет детерминированную подготовку. Cached state и manifest проверяются
перед использованием. Совпадения только имён признаков недостаточно.

[Общий freeze/assessment adapter](../src/run_cert_operating_point.py) расширен
для LSTM. Прежняя full-window training MSE и legacy calibration F1 checkpoint
rule сохранены, включая endpoint score policy. Сначала фиксируются checkpoint
и его legacy threshold, затем только на calibration выбираются FP1/FP2 profiles.
Веса и legacy threshold остаются прежними. Frozen bundle требует явного
profile, CPU float32/batch128 и прежнего `score >= threshold`; ineligible
calibration profile сохраняется без fallback.

## Бюджеты и прерывания

[Ledger](../src/cert_quality_ledger.py) резервирует durable attempt до подготовки
и fit. Failed/interrupted attempts расходуют слот; повтор того же job ID не
перезапускается. Reuse записывается отдельно и не считается новым fit.
Записи создаются атомарно без перезаписи; один process lock обеспечивает serial
execution. Registry одного frozen protocol не позволяет обнулить budget новым study.

Matrix содержит120 dispatch slots, из них3 обязательных LSTM reuse, максимум117
новых fits: HGB54 inner+15 final, RF18 inner+15 final, LSTM6 controls+9 variants.
H0/R0 final reuse дополнительно уменьшает фактическое число fits. Unassigned3
из потолка120 не разрешены. Один worker/thread, без GPU, минимум30GiB свободно.

Суммарное serial wall time включает preprocessing, fit, calibration, inference
и IO: до4h для A, до8h для B, до12h всего. Активное время измеряется monotonic
clock; после аварии неизвестный интервал учитывается консервативно. Родитель
завершает worker по оставшемуся deadline. Partial artifacts и failure logs
сохраняются; budget exhaustion даёт incomplete без автоматического retry.

Plan — sealed artifact. Execution study с ledger/cache находится отдельно от
sealed отчётов отдельных пунктов, чтобы продолжение B не меняло snapshot/patch A.
Оба цикла фиксируются до новых outer results A; B возобновляет тот же study.

## CLI

[Общий CLI](../src/argus.py) сохраняет S3 `inspect/replay/diagnose/scenario`.
Новые команды используют lazy imports и прежние guarded diagnostic runners.
Просмотр уже сохранённых результатов не выполняет scoring:

```bash
python3 src/argus.py --root results/experiments investigate \
  --artifact "$CERT_STEP2_INVESTIGATION"
python3 src/argus.py --root results/experiments references \
  --artifact "$CERT_STEP3_REFERENCES"
```

JSON view содержит source/manifest, case links/IDs, model/state/preparation
hashes, named policies и evidence scope. При необходимости новая полная
диагностика вызывается через `--processed` и соответственно `--raw-root` или
`--investigation`; её протоколы пунктов2–3 и guards сохранены.

Планирование CERT без fit:

```bash
python3 src/argus.py --root results/experiments quality-study \
  --action plan --processed "$CERT_PROCESSED"
python3 src/argus.py --root results/experiments quality-study \
  --action status --plan "$QUALITY_PLAN"
```

[Study runner](../src/run_cert_quality_study.py) сохраняет versioned JSON,
источники, точные group/account roles, обе матрицы, environment и code hashes.
Изменение runtime после planning останавливает execution, не подменяет его молча.

Только для отдельно запрошенных пунктов5 и6:

```bash
python3 src/argus.py --root results/experiments quality-study \
  --action run --plan "$QUALITY_PLAN" --cycle A
python3 src/argus.py --root results/experiments quality-study \
  --action run --study "$QUALITY_STUDY" --cycle B
```

CLI явно разделяет planning/status и execution. Данные, IDs, weights,
полные inputs/predictions и mutable ledger остаются вне Git. CERT test,
использованный2026-11-13, остаётся закрытым; независимого подтверждения нет.

## Проверки и границы вывода

[Feature tests](../tests/test_cert_context.py) проверяют формулы/zero denominator,
fit-only scaler, exact common values, schema, label-independent frozen transform,
HGB replay и оба LSTM score/profile пути. [Engine tests](../tests/test_cert_quality.py)
проверяют nested group roles, ranking, incomplete rotations, immutable selection,
attempt/deadline/reuse accounting, запрет budget reset и pre-freeze assessment
access, preprocessing cache и tiny end-to-end worker. Fixtures искусственные;
их метрики не доказывают исследовательского роста качества.

Прежний primary HGB result остаётся P52,23% / R59,91% / F1 0,558039,
TP387/FP354/FN259. Измерение эффекта новых ratios/regularization выполняется
по заранее согласованной процедуре в пунктах5–6. Пункт4 сам по себе не
подтверждает улучшения precision/recall или выполнения рабочего FP budget.

Приёмка16 ноября: все **134 tests** прошли, включая16 новых functional tests.
Synthetic pipeline/build_reference_snapshot выполнены во временной копии;
metrics и feature schema совпали точно, public reference сохранён. Новый CLI
проверен на двух прежних diagnostic artifacts и CERT planning/status: девять
inner rotations совпали с frozen hashes, обе матрицы зафиксированы, fits0.
Preservation replay69 моделей/87 profiles подтвердил exact scores/decisions;
diagnostics195 profiles и390 calibration/assessment reports воспроизвелись.
Hashes4014 прежних source/artifact файлов сохранены. Compileall, shell syntax,
whitespace и Markdown links проверены; snapshot/report/incremental patch
отделены от прежних незакоммиченных изменений пунктов1–3.
