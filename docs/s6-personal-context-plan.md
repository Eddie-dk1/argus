# Следующий quality cycle: персональный контекст и веса групп

17 ноября 2026 года. Выбранное по [итогу S4](s4-quality-synthesis.md)
направление следующего ограниченного эксперимента. [Машинный протокол](../configs/cert_s6_personal_context_v1.json)
объявлен; реализация и research fits **ещё не выполнены**. Это первый целевой
цикл S6; общий random/TPE search остаётся отдельной работой. S5 UI не требуется
для начала этого цикла. Работа продолжается отдельными пунктами по запросу.

**Уточнение после сверки с сохранёнными входами H0.** Этот документ описывает исходное предложение v1. В нём веса заданы на fit endpoints, тогда как H0 обучался на всех активных fit-днях. 18 ноября S6.1 завершён. Действующая версия привязывает веса ко всем обучающим дням H0. [S6.2 завершён](s6-personal-runtime.md). [Результаты S6.3](s6-factorial-experiment.md) получены. Следующий пункт — S6.4. [Отчёт и протокол v2](s6-fit-population-amendment.md). Актуальная последовательность и условия приёмки приведены в [разборе и плане после S4](s6-quality-review-and-plan.md).

## Что меняем и зачем

Сохраняем supervised HGB как контроль CERT. Новые попытки обычного RF/IF tuning
и уменьшения LSTM не включены: в S4 они не решили задачу. Их результаты и
frozen inference остаются воспроизводимыми сравнениями.

Проверяем две конкретные гипотезы:

1. **Персональные отклонения почты, HTTP и работы вне обычных часов.**
   Сейчас специальные file/USB deviations покрывают три величины, а общий
   volume profile — суммарную активность. Добавляем контекст для 12 других
   счётчиков: необычно ли поведение для этого аккаунта и изменилось ли оно
   за последнюю неделю относительно месяца. Это гипотеза о более полезных
   признаках, а не обещание качества по отдельным карточкам.
2. **Балансировка вклада connected groups внутри каждого класса.**
   В оценочной популяции scenario2 содержит 556/646 positive days, но только
   19/38 positive groups. Нынешний class-balanced fit балансирует классы,
   сохраняя большой вклад длинных серий. Новый вариант даёт одинаковый вес
   каждой присутствующей group/class ячейке внутри fit. Пригодность такого
   изменения для исходных, невзвешенных day-метрик проверит эксперимент.

Отдельные вклады проверяются факторной матрицей, без одновременной смены
архитектуры, сетки гиперпараметров или правила FP1:

| Вариант | Вход | Веса обучения |
|---|---|---|
| Q0 — контроль | Прежние rolling75 | Прежний `class_weight=balanced` |
| Q1 — признаки | rolling75 + personal27 =102 | Прежний class balance |
| Q2 — веса | Прежние rolling75 | Равная масса group/class |
| Q3 — оба изменения | rolling75 + personal27 =102 | Равная масса group/class |

Четыре S4 context ratios сюда не добавляются: их отдельная гипотеза уже
проверена, а новая матрица должна различать personal context и training weights.

## Точный контракт personal27

Используются только существующие численные daily aggregates:

| Область | Счётчики |
|---|---|
| Вне обычных часов | `off_hours_events`, `logon_off_hours_events`, `device_off_hours_events` |
| Почта | `email_events`, `email_external_message_count`, `email_external_recipient_count`, `email_size_bytes_sum`, `email_attachment_count`, `email_with_attachment_count` |
| HTTP | `http_events`, `http_distinct_domains`, `http_distinct_urls` |

Для каждой величины `x` вычисляются два признака в пространстве `log1p(x)`:

- отклонение текущего дня от median предыдущих 30 календарных дней,
  делённое на `max(IQR(past30), 1)`;
- разность median предыдущих 7 и 30 дней, делённая на тот же масштаб.

Оба значения ограничиваются диапазоном [-20,20]. Нужны минимум 5 прежних
активных дней для личного месячного профиля и 2 для недельного. При нехватке
месяца отклонение использует frozen global median/IQR только разрешённого fit;
недоступный trend равен0. Добавляются три support-признака:
`behavior_profile_missing`, `behavior_trend_missing`, `behavior_prior7_days_log1p`.
Всего 12×2+3=27. Mean/std новых колонок обучаются без весов только на fit active
days; std≤1e-12 заменяется1. Общие75 численных inputs сохраняются точно.

История — тот же аккаунт и роль, интервалы `[date-30,date)` и `[date-7,date)`.
Сначала формируются признаки, затем наблюдается текущий input. Это правило
действует и на held-out аккаунтах; labels не очищают и не сбрасывают историю.
Сохраняются точные ordered dependency lists, state/scaler/formula hashes.
ID, group, label, scenario, answer key, URL/recipient identities, прежние
model scores/decisions и будущий контекст не становятся входами.

## Точные training weights

Для каждого fit endpoint класса `c` из группы `g`:

```text
w_i = N_fit_endpoints / (2 * M_c * n_g_c)
```

`M_c` — число fit groups с классом `c`; `n_g_c` — число fit endpoints этой
group/class ячейки. Каждый класс получает массу `N/2`, каждая присутствующая
ячейка внутри класса — одинаковую массу. `class_weight=None`: повторного
class balance поверх этих весов нет. Scikit-learn поддерживает `sample_weight`
и перемножает его с `class_weight`; это учитывается явно в
[контракте HGB 1.8](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).

Group/label нужны только для fit loss weights и остаются внешним provenance.
Calibration и assessment не получают ни training weights, ни взвешенные
метрики. Редкие группы получат больший вклад: возможные лишние FP и регрессы
сохраняются, неудобные группы не исключаются.

## Оценка, выбор и бюджет

Популяция и labels прежние: original primary train,196765 endpoints,
646 positives/196119 background,600 accounts/592 connected groups. Primary
validation и использованный test закрыты. Сохраняются все3 outer folds и
прежние9 inner rotations:5 group parts, partition seeds343/344/345, три роли
fit/calibration/selection, без outer assessment внутри обучения или выбора.
Их точные hashes записаны в JSON.

HGB сохраняет learning_rate0,05,200 iterations, depth4,15 leaves, leaf20,
L2=1 и отключённый early stopping. Model seed42 везде. Новых seed trials нет:
S4 показал exact совпадение пяти seeds, поэтому бюджет направлен на две
проверяемые гипотезы. **Seed variation новых вариантов этим не измеряется**;
она не объявляется нулевой. Fold variation показывается отдельно.

Каждый вариант имеет3 complete inner reports на outer fold. Ранжирование:
больше parts с FP1 и recall≥50% вместе; больше parts внутри FP1; выше худший
recall; выше mean within-part PR-AUC; выше mean recall; ниже худший FP/1000;
фиксированный порядок Q0/Q1/Q2/Q3. Неполный/неопределённый вариант не rankable.
Выбор в каждом fold сохраняется до final fit/assessment.

Primary threshold по-прежнему выбирается только на calibration: maximum recall
при `FP≤floor(N_background/1000)`, ties — меньше FP, выше threshold. Веса
модели frozen до этого шага; numeric threshold frozen до outer assessment.
Неудачный minimum recall даёт ineligible, без подмены на legacy/FP2. Отдельные
профили сохраняются как диагностика, active promotion по outer запрещён.

Бюджет:4×9=36 inner slots, из них9 — **обязательный exact reuse S4 H0**,
максимум27 новых inner fits. Затем3 final slots: максимум3 новых fit.
Всего39 dispatches, **не более30 новых research fit attempts**, максимум12
новых personal preprocessing states. Несовместимый reuse означает incomplete,
а не незаявленный fresh control fit. Ошибки/прерывания входят в лимит;
автоматических повторов и резервных trials нет. Один CPU worker/thread,
без GPU, до4 часов wall time, минимум30GiB свободного диска; peak worker RSS
выше8GiB останавливает цикл без расширения бюджета.

## Что будет считаться существенным улучшением

Это заранее объявленные **критерии успеха эксперимента, не обещанные значения**:

- FP1: recall≥50% и FP≤1/1000 background в каждом из трёх outer folds;
- на объединённых **решениях** того же cohort: precision≥70%, recall≥65%,
  F1≥0,65, вместо нынешних52,23%/59,91%/0,5580 у primary control;
- mean within-fold PR-AUC не ниже control0,705642; cross-fold AP не считается;
- без снижения TP по сценариям относительно primary control: минимум35/58,
  346/556 и6/32, минимум34/38 positive groups с хотя бы одним TP.

Если часть условий не выполнена, отчёт прямо указывает tradeoff/regression
или incomplete. Outer не выбирает другой вариант, профиль или дополнительный
trial для достижения этих чисел. Даже успешный результат останется reused
development evidence. Независимое подтверждение требует отдельно принятого
compatible behavioral source с audit entities/duplicates/episodes и frozen
моделью/порогом; новые seeds, новый split и сетевой датасет этого не заменяют.

## Следующие два отдельных пункта

1. Реализовать personal27 и fit weights в новом versioned worker; проверить
   formulas, causality, label independence, веса и сохранность общих inputs.
   Заморозить runtime/config/data/roles/reuse bindings и ledger до первого fit.
   На этом пункте research fits не запускаются.
2. Однократно выполнить объявленные39 slots, не более30 новых fits, с живым
   прогрессом и полным отчётом. Сохранить слабые folds/scenarios, все ошибки,
   выбор/численные thresholds до assessment и проверяемый incremental patch.

Протокол не является исполняемым config старого S4 runner. Поддержка новой
schema и её fail-closed проверки относятся к первому следующему пункту.
