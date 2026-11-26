# S4, пункт 6: RF и LSTM cycle B

16 ноября 2026 года. Вклад в качество — новый ограниченный эксперимент;
живой read-only монитор добавляет наблюдаемость, а не рост качества детекции.
Выполнен только пункт6 [согласованного плана](s4-model-quality-plan.md).

**Все51 запуска завершились:43 новых обучения и8 exact reuse, ошибок и
прерываний0.** RF выбрал min leaf20/20/1 по трём outer folds. LSTM hidden32
и hidden16 проверены на всех объявленных seeds без outer-driven выбора
архитектуры. Основной FP1 результат отрицательный: RF теряет recall/F1,
LSTM hidden16 не находит positives. HGB остаётся исследовательским кандидатом;
активные модели, профили и thresholds не переназначены.

## Протокол

[Quality config](../configs/cert_s4_quality_v1.json), bindings, обе матрицы и
research runtime зафиксированы до новых outer results cycleA и сохранены точно.
Продолжен тот же study/ledger, без сброса бюджета. ЦиклB: максимум48 новых fits,
51 dispatch slots,8h; unused slots не означают разрешение новых вариантов.
Исследовательский код61 Python files не менялся.

RF: frozen file/USB policy, baseline min_samples_leaf1 против20;200 trees,
depth10, balanced classes, остальные параметры прежние.18 inner fits,
seed42, девять rotations; выбор отдельно в каждом fold по прежнему ranking.
Final seeds7/21/42/84/168. Choices R1/R1/R0 sealed до final jobs;
28 новых RF fits и5 reused controls. Все18 inner reports сохранены.

LSTM: rolling file/USB policy, endpoint score, hidden32 против16; length5
активных дней,75 features, full-window training MSE, Adam0,001, batch128,
max10epochs/patience5. Seeds7/21/42.6 новых hidden32 controls,3 прежних
hidden32/seed42 checkpoints и9 hidden16 variants. Все пять window members
обучающих окон — observable background; личная история не фильтруется по labels.
Checkpoint выбирается прежним legacy calibration F1 rule, затем freeze,
затем calibration-only FP1/FP2. Старый window-score LSTM сохранён отдельно;
новые FP1/FP2 для него не выбирались.

Данные — original primary train CERT r4.2:199165 account-days,600 accounts,
592 incident-connected groups. Preprocessing и модель fit-only; calibration,
inner selection и outer assessment разделены. Original primary validation и
использованный test исключены. Outer accounts исключены из inner pool.
Внутренний ranking/численный threshold не меняются после outer результата.

Common assessment196765 endpoints:646 positives,196119 background. Первые
четыре активных дня/account исключены; порядок и five-day membership прежние.
RF использует endpoint-vector frozen policy; LSTM — rolling sequence.
Между семействами различаются policy/training objective; внутри каждого
парного сравнения exact inputs, labels, IDs и members совпадают.

## Основной результат по всем seeds

Ниже среднее **метрик объединённых решений** по5 RF или3 LSTM model seeds.
Каждый seed имеет все3 непересекающихся outer folds. Дробные TP/FP — средние,
а не число событий в одном запуске. Seeds не создают независимых данных.

| Pipeline | Seeds | Mean P | Mean R | Mean F1 | Mean TP | Mean FP | Mean FP/1000 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF control | 5 | 46,09% | 21,27% | 0,2902 | 137,4 | 163,4 | 0,833 |
| RF selected | 5 | 42,36% | 17,15% | 0,2441 | 110,8 | 151,4 | 0,772 |
| LSTM hidden32 | 3 | 0,87% | 0,10% | 0,0018 | 0,7 | 64,7 | 0,330 |
| LSTM hidden16 | 3 | 0,00% | 0,00% | 0,0000 | 0,0 | 38,7 | 0,197 |

RF: mean recall21,27%→17,15%, F1 0,290223→0,244053, precision46,09%→42,36%.
Mean FP163,4→151,4 при mean TP137,4→110,8. Более низкое число FP не компенсирует
потерю найденных positives. Mean within-fold PR-AUC по всем fixed seeds/folds
при этом **растёт0,302821→0,316570**: ranking улучшился, но итоговый FP1 threshold
не дал роста detection quality. Это отдельные наблюдения, а не доказанная причина.

LSTM hidden16: TP0 из646 на **каждом** seed7/21/42 в FP1 и FP2. Hidden32 FP1
находит0/0/2 positives для seeds7/21/42. Mean within-fold PR-AUC снижается
0,017004→0,015441. Уменьшение hidden size при прежнем objective/feature policy
не подтвердило гипотезу об улучшении детекции.

Ни один primary fold/seed обеих RF procedures и обеих LSTM capacities не
выполняет совместно FP≤1/1000 и recall≥50%. Уменьшение FP до очень низкого
уровня без найденных аномалий не является operational успехом.

## Fold variation: seed42, primary FP1

| Pipeline | Fold | R | F1 | PR-AUC | TP | FP | FP/1000 | Eligible calibration |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| RF control | 1 | 28,38% | 0,2979 | 0,1990 | 63 | 138 | 2,111 | нет |
| RF control | 2 | 10,86% | 0,1943 | 0,4168 | 24 | 2 | 0,031 | нет |
| RF control | 3 | 20,69% | 0,2989 | 0,2981 | 42 | 36 | 0,551 | нет |
| RF selected | 1 | 23,42% | 0,2646 | 0,2268 | 52 | 119 | 1,821 | нет |
| RF selected | 2 | 9,95% | 0,1811 | 0,4689 | 22 | 0 | 0,000 | нет |
| RF selected | 3 | 20,69% | 0,2989 | 0,2981 | 42 | 36 | 0,551 | нет |
| LSTM hidden32 | 1 | 0,90% | 0,0136 | 0,0108 | 2 | 70 | 1,071 | нет |
| LSTM hidden32 | 2 | 0,00% | 0,0000 | 0,0141 | 0 | 1 | 0,015 | нет |
| LSTM hidden32 | 3 | 0,00% | 0,0000 | 0,0259 | 0 | 4 | 0,061 | нет |
| LSTM hidden16 | 1 | 0,00% | 0,0000 | 0,0101 | 0 | 16 | 0,245 | нет |
| LSTM hidden16 | 2 | 0,00% | 0,0000 | 0,0129 | 0 | 1 | 0,015 | нет |
| LSTM hidden16 | 3 | 0,00% | 0,0000 | 0,0247 | 0 | 5 | 0,076 | нет |

В fold3 RF остаётся exact прежним контролем. Низкая calibration eligibility
сохранена без fallback. Полные numeric thresholds/score policies/operator>=
остались в отдельных frozen bundles до каждого outer inference.

## Все profiles: seed42

Объединяются только бинарные решения; pooled cross-fold PR-AUC не вычисляется.
Legacy F1 и FP2 показаны как заранее предусмотренные отдельные profiles.

| Pipeline | Profile | P | R | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RF control | fp1_per_1000 | 42,30% | 19,97% | 0,2713 | 129 | 176 | 517 |
| RF control | legacy_f1 | 22,05% | 39,63% | 0,2833 | 256 | 905 | 390 |
| RF control | fp2_per_1000 | 32,49% | 23,84% | 0,2750 | 154 | 320 | 492 |
| RF selected | fp1_per_1000 | 42,80% | 17,96% | 0,2530 | 116 | 155 | 530 |
| RF selected | legacy_f1 | 23,64% | 37,00% | 0,2885 | 239 | 772 | 407 |
| RF selected | fp2_per_1000 | 35,61% | 26,63% | 0,3047 | 172 | 311 | 474 |
| LSTM hidden32 | fp1_per_1000 | 2,60% | 0,31% | 0,0055 | 2 | 75 | 644 |
| LSTM hidden32 | legacy_f1 | 4,14% | 6,35% | 0,0501 | 41 | 949 | 605 |
| LSTM hidden32 | fp2_per_1000 | 4,72% | 0,77% | 0,0133 | 5 | 101 | 641 |
| LSTM hidden16 | fp1_per_1000 | 0,00% | 0,00% | 0,0000 | 0 | 22 | 646 |
| LSTM hidden16 | legacy_f1 | 3,88% | 6,81% | 0,0495 | 44 | 1089 | 602 |
| LSTM hidden16 | fp2_per_1000 | 0,00% | 0,00% | 0,0000 | 0 | 124 | 646 |
| LSTM window historical | legacy_f1 | 2,48% | 12,54% | 0,0415 | 81 | 3180 | 565 |

Один seed не описывает весь эксперимент. Например, seed42 RF FP2 F1 растёт
0,2750→0,3047, но среднее по пяти seeds падает0,297727→0,258612. Legacy RF
mean F1 слегка растёт0,271997→0,274994 при mean FP948,6→990,0. Эти слабые
положительные/отрицательные результаты сохранены без выбора удобного seed/profile.

## Seed variation и слабые scenarios

Диапазоны primary pooled-decision метрик между seeds:

| Pipeline | R range | F1 range | FP range |
| --- | --- | --- | --- |
| RF control | 19,97%–23,53% | 0,2713–0,3055 | 111–197 |
| RF selected | 15,63%–18,58% | 0,2205–0,2637 | 128–169 |
| LSTM hidden32 | 0,00%–0,31% | 0,0000–0,0055 | 58–75 |
| LSTM hidden16 | 0,00%–0,00% | 0,0000–0,0000 | 22–51 |

Разброс между seeds при фиксированном fold и между folds при фиксированном
seed сохранён раздельно; это не confidence intervals. PR-AUC считается только
внутри fold. Mean across-seed precision/recall не равны pooled cross-seed counts.

При seed42 RF primary находит129→116 positives scenario2 из556; scenarios1
(58 positives) и3(32) остаются0. LSTM hidden32 primary находит2 positives
scenario1, hidden16 —0 во всех scenarios. Полные сценарии всех seeds и profiles
сохранены. Scenario3 имеет одну independent connected group, а не32 независимых
инцидента. Неопределённые метрики представлены null с причинами.

## Стоимость и время

Ledger serial monotonic time **1347,79с
(22,46мин)**. Внешний wrapper
wall interval **40,43мин**. Часы различаются
на1078,09с; причина из этих logs не выводится.
Обе величины меньше8h. Активная панель показывает wall estimate, завершённая —
recorded elapsed. Нельзя выдавать это расхождение за ускорение модели.

Sum measured feature preparation254,31с, candidate fit/calibration/IO683,46с,
operating calibration156,34с; worker total1277,66с, остальное — parent/startup.
Peak RSS RF1,485GiB, LSTM2,407GiB. На6 парных новых fits seed7/21 по3 folds
median candidate stage hidden32=23,95с, hidden16=19,18с; median frozen inference
0,399→0,273с на примерно65,6тыс. endpoints,1warmup/5repeats, batch128.
Это локальная measured стоимость, а не production latency или независимый
speed benchmark. Меньшая стоимость hidden16 не означает более полезную детекцию.

## Живое наблюдение

Добавлены [observer](../tools/cert_quality_progress.py) и
[страница](../tools/cert_quality_progress.html), без новых dependencies:

```bash
python3 tools/cert_quality_progress.py --study "$QUALITY_STUDY" --cycle B
```

Localhost view обновляет ledger metadata каждые4с: current job/phase, queue,
completed/failed/reused attempts, session time и recent primary metrics.
Inner/outer подписаны отдельно; progress по реальным завершённым jobs,
без искусственного счётчика эпох. Только GET страницы/summary; raw данные,
weights и filesystem browser отсутствуют. Наблюдатель не меняет research
runtime, selection, thresholds, budgets или study. При отсутствии process
evidence незакрытый job остаётся unfinished, а не ложной failure.
Панель открыта в Codex и сохранена как deliverable. Предпочтение живого
наблюдения записано в CONTRIBUTING для следующих долгих research runs.

## Приёмка и границы

Проверены51 job config/seed, model/frozen/assessment seals, exact frozen weights;
33 final inputs/labels/orders/window memberships;15 preparations с group/role
isolation и3 all-members-background train-window checks. Все3 LSTM seed42
reuse сохранили old checkpoint scores, legacy thresholds и decisions точно.
Analysis использует saved arrays, без нового scoring/fit/threshold search.

Все139 unittest tests прошли, включая5 observer checks. Full synthetic
pipeline и build_reference_snapshot выполнены во временной копии; public
baseline/autoencoder metrics и feature schema совпали точно. Проверены compileall,
shell syntax, whitespace и Markdown links. Старые source
artifacts и весь cycleA сохранены по hashes. Snapshot198 files, отдельные
report/patch; прошлые незакоммиченные пункты1–5 исключены из нового patch.
Данные, IDs, weights, full inputs/predictions и местные артефакты вне Git.

ЦиклB завершён, общий S4 study имеет120 dispatches,112 новых fits и8 reuse.
Неиспользованный fit budget не расходуется на новые варианты. Primary гипотезы
этого цикла не подтвердились. Это reused development evidence, без независимого
подтверждения. CERT test использован2026-11-13 и здесь не открывался/не
пересчитывался. Следующий отдельный пункт7 — итоговая межмодельная сводка,
fixed-case reanalysis и обоснование следующего bounded quality protocol.
