# S4, пункт 5: ограниченный цикл HGB

16 ноября 2026 года. Вклад в качество — новый эксперимент по заранее
зафиксированному [протоколу](../configs/cert_s4_quality_v1.json).
Все **69 обучений** завершились: 54 внутренних и 15 итоговых, без ошибок,
прерываний и дополнительных trials. Вычислительный запуск занял1516,0с
(25,27мин) при лимите4ч. Выполнен только пункт5; RF/LSTM cycleB и итоговый
разбор fixed cases остаются пунктами6–7.

**Основной FP1-профиль дал компромисс с регрессом recall/F1.** Ложных тревог
меньше, но найденных аномалий тоже меньше. Совместная цель FP≤1/1000 и
recall≥50% по-прежнему не выполнена ни в одном из трёх outer folds.
Активная модель, профиль и пороги не заменены результатами этого assessment.

## Что сравнивалось

Контроль H0 — прежний HGB с rolling file/USB policy, L2=1 и min leaf20.
Гипотеза: регуляризация, более крупные листья или четыре end-of-day отношения
активности могут снизить ложные тревоги при приемлемом recall.

| Вариант | Изменение относительно H0 |
|---|---|
| H0 | Контроль |
| H1 | L2=10 |
| H2 | L2=100 |
| H3 | min_samples_leaf=100 |
| H4 | Четыре context ratios,75→79 features |
| H5 | L2=10 и те же четыре ratios |

Learning rate0,05,200 iterations, depth4,15 leaves, class balancing и отсутствие
early stopping сохранены. Внутренний model seed42; итоговые7/21/42/84/168.
Один CPU worker/thread, без GPU. Исполняемый код и frozen configs пункта4
сохранены точно; новых вариантов и дополнительных попыток после результатов нет.

Данные — только original primary train CERT r4.2:199165 активных account-days,
600 accounts,592 incident-connected groups. Common assessment cohort:
196765 endpoints,646 observable positives,196119 background days; первые
четыре активных дня каждого account исключены, five-day membership сохранён.
Original primary validation и использованный CERT test не участвовали.

Каждый из трёх прежних outer folds имеет три inner rotations по пяти group
parts, seeds343/344/345. Preprocessing/model обучаются только на fit;
calibration выбирает порог; selection ранжирует variant. Outer accounts
исключены из inner pool. Final fit/calibration сохраняют прежние роли.
Оба циклаA/B были зафиксированы до новых outer results A.

## Выбор внутри разбиений

Выбор H5 / H3 / H3 зафиксирован до final jobs соответствующего fold. Ranking
сохраняет прежний приоритет: больше parts с обоими operational условиями,
больше parts в FP1 budget, ниже maximum FP/1000, выше mean recall, выше mean
within-part PR-AUC, fixed variant order. Это выбор процедуры отдельно в каждом
fold, а не доказательство существования одной общей лучшей конфигурации.

Все54 inner reports и18 aggregate rankings сохранены, включая слабые варианты.
Например, в fold1 H2 проходит оба условия только в1/3 parts, остальные пять
вариантов — в3/3. Среди последних H5 имеет lowest maximum FP/1000=0,5742;
его mean recall0,6681 ниже H0=0,6882. Даже внутренний выбор содержит tradeoff.
Невыбранные варианты не получали дополнительные outer fits.

## Итог основного FP1-профиля

Seed42; пять model seeds дали одинаковые scores и решения в каждом fold.
Ниже P/R/F1 и PR-AUC вычислены внутри fold, FP — число ложных тревог.

| Fold | Модель | P | R | F1 | PR-AUC | TP | FP | FN | FP/1000 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | H0 control | 67,43% | 66,22% | 0,6682 | 0,7032 | 147 | 71 | 75 | 1,086 |
| 1 | H5 selected | 68,22% | 65,77% | 0,6697 | 0,7013 | 146 | 68 | 76 | 1,040 |
| 2 | H0 control | 93,10% | 48,87% | 0,6409 | 0,8292 | 108 | 8 | 113 | 0,122 |
| 2 | H3 selected | 95,00% | 25,79% | 0,4057 | 0,8091 | 57 | 3 | 164 | 0,046 |
| 3 | H0 control | 32,43% | 65,02% | 0,4328 | 0,5845 | 132 | 275 | 71 | 4,206 |
| 3 | H3 selected | 37,39% | 60,59% | 0,4624 | 0,5659 | 123 | 206 | 80 | 3,151 |

В folds1/3 нарушен FP budget; в fold2 не достигнут recall50%. Fold2 FP1
непригоден уже на calibration: recall5,49%, threshold0,9909704625727044.
Он сохранён без fallback. Для folds1/3 thresholds соответственно
0,8123009298768935 и0,7312672704282822. Outer результаты не меняли эти числа.

Объединены только решения на непересекающихся endpoints:

| Модель/профиль | P | R | F1 | TP | FP | FN | FP/1000 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H0 / primary FP1 | 52,23% | 59,91% | 0,5580 | 387 | 354 | 259 | 1,805 |
| Selected / primary FP1 | 54,06% | 50,46% | 0,5220 | 326 | 277 | 320 | 1,412 |
| H0 / legacy F1 | 59,34% | 60,99% | 0,6015 | 394 | 270 | 252 | 1,377 |
| Selected / legacy F1 | 71,67% | 65,02% | 0,6818 | 420 | 166 | 226 | 0,846 |
| H0 / FP2 | 38,92% | 66,10% | 0,4900 | 427 | 670 | 219 | 3,416 |
| Selected / FP2 | 43,67% | 55,57% | 0,4891 | 359 | 463 | 287 | 2,361 |

Primary delta: precision+1,84п.п., recall−9,44п.п., F1−0,0360, FP−77
(−21,75%), TP−61. На exact одинаковых items исправлены152 прежних FP,
появились75 новых; восстановлены8 positives, но69 прежних TP теперь пропущены.
Средняя within-fold PR-AUC снизилась0,705642→0,692083. Pooled cross-fold
PR-AUC не рассчитывается.

Legacy F1 — отдельный заранее сохранённый профиль: FP−104, TP+26,
F1+0,0803. Его pooled результат лучше, но recall в fold3=47,78% при
FP/1000=0,918. Поэтому и он не подтверждает совместную цель во всех folds.
Хороший assessment другого профиля не разрешает переназначить primary.

## Слабые сценарии и устойчивость

Primary FP1, положительные endpoints по scenario:

| Scenario | Support | H0 найдено | Selected найдено | Recall H0→selected |
|---|---:|---:|---:|---:|
| 1 | 58 | 35 | 29 | 60,34%→50,00% |
| 2 | 556 | 346 | 292 | 62,23%→52,52% |
| 3 | 32 | 6 | 5 | 18,75%→15,63% |

Scenario3 имеет только одну независимую connected group;32 endpoints не
являются32 независимыми инцидентами. Primary FP затрагивают35 accounts вместо42;
доля FP в top10 accounts снизилась81,64%→77,62%. Это описание концентрации,
а не доказательство причины ошибок.

Scores всех пяти seeds совпали точно внутри каждого fold; measured model-seed
variation метрик равна0. Это не пять независимых подтверждений. Fold variation
сохранена отдельно: например, selected primary recall25,79–65,77%,
PR-AUC0,5659–0,8091. Их разброс не является confidence interval.

## Стоимость и проверка

Ledger учитывает1516,0с serial execution, включая подготовку, обучение,
calibration, inference и IO. Сумма measured feature preparation651,1с;
candidate fit/calibration/IO509,7с; отдельная operating calibration122,2с.
Остаток включает worker startup, assessment IO и прочие накладные расходы.
Числа этапов не заменяют общий wall-time budget.

Peak worker RSS1,705GiB. Для15 final jobs median candidate stage8,77с,
median frozen inference0,163с на примерно65,6тыс. endpoints; inference имеет
один warmup и пять measured repeats. Это локальная стоимость на зафиксированном
CPU/environment, а не production latency или строгий cost speedup против
старых запусков.

Сверены configs/seeds, manifests и неизменные frozen weights всех69 jobs;
15 final cohorts имеют exact IDs, labels, window members и common feature
values относительно controls. Проверены21 используемые preparation и все9
пар75/79-feature inner schemas, изоляция групп и исключение outer из inner.
Источник, старые модели, thresholds, состояния и результаты не перезаписаны.
Данные, IDs, weights и полные predictions остаются вне Git.

Приёмка: все134 unittest tests прошли. Full synthetic regression и
build_reference_snapshot выполнены в отдельной временной копии; обе public
metrics и feature schema совпали точно. Проверены compileall, shell syntax,
whitespace и Markdown links. Snapshot, отчёт и независимо применяемый
incremental patch отделены от прежних незакоммиченных изменений пунктов1–4.

## Вывод и границы

ЦиклA выполнен полностью; primary FP1 улучшил precision/FP ценой существенного
регресса recall/F1 и небольшого снижения within-fold PR-AUC. Legacy F1 дал
исследовательский выигрыш, но не стал primary и не прошёл общий критерий во
всех folds. Это смешанный результат, а не подтверждённое общее улучшение.

Все данные — уже исследованные development groups. CERT test использован
2026-11-13 и здесь не открывался/не пересчитывался; независимого подтверждения
нет. Следующий отдельно запрошенный пункт6 — заранее фиксированный RF/LSTM
cycleB, максимум48 новых fits/8ч в том же study/ledger. Изменять его матрицу
или добавлять HGB trials по результатамA этот пункт не разрешает.
