# O9 sensitivity experiment (tree budget), measured facts

Seed 42, num_threads 4, variant (a) only (as the harness calls `fit_and_evaluate`), no MLflow. Source of every number: `runs/<variant>_<batch>.json`, `part1_existing_facts.json`, `snapshot_*.json`.

Memory is the Windows peak working set of the run process (including the loaded feature tables). Wall and CPU time are of `fit_and_evaluate` only (search, refit, evaluation). 'Limit reached' = the selected search configuration did not stop early (the code flag `stopped_early` is false, i.e. best iteration + 100 > max_trees); 'n_trees == limit' is stated separately.

## Batch 2023-12

| variant | MAE (a) | change vs V0 (%) | trees | limit reached | n_trees == limit | learning rate | num_leaves | wall (s) | CPU (s) | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 control (max_trees 3000) | 2.668716115371728 | 0.0000 | 2996 | yes | no | 0.022122477468539417 | 104 | 201.3 | 713.8 | 0.56 GiB |
| V1 max_trees 6000 | 2.665933608679675 | -0.1043 | 4924 | no | no | 0.022122477468539417 | 104 | 237.1 | 926.1 | 0.60 GiB |
| V2 max_trees 12000 | 2.665933608679675 | -0.1043 | 4924 | no | no | 0.022122477468539417 | 104 | 219.6 | 861.6 | 0.60 GiB |
| V3 lr low 0.05, max_trees 3000 | 2.6701058026426754 | +0.0521 | 1728 | no | no | 0.053130328263228575 | 104 | 107.2 | 416.0 | 0.42 GiB |

Additional per-run values (RMSE, B0 MAE, selected-config inner MAE, model text size):

| variant | RMSE (a) | B0 MAE | inner MAE (selected) | model text bytes | gate | behaviour passed |
|---|---|---|---|---|---|---|
| V0 | 4.312259049044433 | 4.113162097943934 | 2.73367439314571 | 33224634 | pass | True |
| V1 | 4.304171531916562 | 4.113162097943934 | 2.7307010668399974 | 53979442 | pass | True |
| V2 | 4.304171531916562 | 4.113162097943934 | 2.7307010668399974 | 53979442 | pass | True |
| V3 | 4.309114943043491 | 4.113162097943934 | 2.734784719251353 | 18876272 | pass | True |

Neutral note: values above are as measured; no interpretation is given.

## Batch 2023-08

| variant | MAE (a) | change vs V0 (%) | trees | limit reached | n_trees == limit | learning rate | num_leaves | wall (s) | CPU (s) | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 control (max_trees 3000) | 2.5568153666374243 | 0.0000 | 3000 | yes | yes | 0.022122477468539417 | 104 | 127.7 | 497.7 | 0.50 GiB |
| V1 max_trees 6000 | 2.556665379629316 | -0.0059 | 3070 | no | no | 0.022122477468539417 | 104 | 128.8 | 502.6 | 0.51 GiB |
| V2 max_trees 12000 | 2.556665379629316 | -0.0059 | 3070 | no | no | 0.022122477468539417 | 104 | 128.9 | 503.0 | 0.51 GiB |
| V3 lr low 0.05, max_trees 3000 | 2.5624480869615023 | +0.2203 | 1227 | no | no | 0.053130328263228575 | 104 | 77.2 | 297.5 | 0.41 GiB |

Additional per-run values (RMSE, B0 MAE, selected-config inner MAE, model text size):

| variant | RMSE (a) | B0 MAE | inner MAE (selected) | model text bytes | gate | behaviour passed |
|---|---|---|---|---|---|---|
| V0 | 4.036656323028535 | 3.875576967872566 | 2.607376300571161 | 33432667 | reject | False |
| V1 | 4.036655441284086 | 3.875576967872566 | 2.60730755074989 | 34182738 | reject | False |
| V2 | 4.036655441284086 | 3.875576967872566 | 2.60730755074989 | 34182738 | reject | False |
| V3 | 4.048746824471902 | 3.875576967872566 | 2.6134089740515853 | 13604362 | reject | False |

Neutral note: values above are as measured; no interpretation is given.

## Batch 2023-04

| variant | MAE (a) | change vs V0 (%) | trees | limit reached | n_trees == limit | learning rate | num_leaves | wall (s) | CPU (s) | peak memory |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 control (max_trees 3000) | 2.518743959008972 | 0.0000 | 3000 | yes | yes | 0.022122477468539417 | 104 | 186.3 | 730.3 | 0.56 GiB |
| V1 max_trees 6000 | 2.5132893750400696 | -0.2166 | 5999 | yes | no | 0.022122477468539417 | 104 | 287.5 | 1132.1 | 0.67 GiB |
| V2 max_trees 12000 | 2.512041026120445 | -0.2661 | 7746 | no | no | 0.022122477468539417 | 104 | 334.1 | 1315.7 | 0.76 GiB |
| V3 lr low 0.05, max_trees 3000 | 2.5159097851695607 | -0.1125 | 2938 | yes | no | 0.053130328263228575 | 104 | 162.8 | 636.9 | 0.50 GiB |

Additional per-run values (RMSE, B0 MAE, selected-config inner MAE, model text size):

| variant | RMSE (a) | B0 MAE | inner MAE (selected) | model text bytes | gate | behaviour passed |
|---|---|---|---|---|---|---|
| V0 | 4.08364366537188 | 3.9445981689541085 | 2.471841213057221 | 33393191 | pass | True |
| V1 | 4.070516530139479 | 3.9445981689541085 | 2.4641292387136597 | 65660902 | pass | True |
| V2 | 4.067259544229575 | 3.9445981689541085 | 2.4624615966576733 | 84454819 | pass | True |
| V3 | 4.0760394223990755 | 3.9445981689541085 | 2.470626785535719 | 31861519 | reject | False |

Neutral note: values above are as measured; no interpretation is given.

## Search configurations, batch 2023-12 (selected configuration marked *)

### V0 (max_trees 3000)

| # | learning rate | best iteration | limit reached | early-stopping MAE | fit seconds |
|---|---|---|---|---|---|
| 0 | 0.18908294038694876 | 378 | no (stopped early) | 2.7765056002224777 | 4.6 |
| 1 | 0.08808361210592505 | 964 | no (stopped early) | 2.7703588029631545 | 8.2 |
| 2 | 0.11458235281854848 | 449 | no (stopped early) | 2.7649021399060913 | 6.4 |
| 3* | 0.022122477468539417 | 2996 | yes | 2.73367439314571 | 21.1 |
| 4 | 0.030938649665106434 | 3000 | yes | 2.7444220932290313 | 18.4 |
| 5 | 0.1002986523381775 | 444 | no (stopped early) | 2.7566686104544713 | 6.8 |
| 6 | 0.031691164528679205 | 3000 | yes | 2.7341869972172015 | 34.0 |
| 7 | 0.07409197842932158 | 2998 | yes | 2.791865964965926 | 14.0 |
| 8 | 0.07154996016778342 | 2323 | no (stopped early) | 2.7733204879650333 | 12.9 |
| 9 | 0.1427029887249408 | 2530 | no (stopped early) | 2.801048550977971 | 12.6 |

### V2 (max_trees 12000)

| # | learning rate | best iteration | limit reached | early-stopping MAE | fit seconds |
|---|---|---|---|---|---|
| 0 | 0.18908294038694876 | 378 | no (stopped early) | 2.7765056002224777 | 4.1 |
| 1 | 0.08808361210592505 | 964 | no (stopped early) | 2.7703588029631545 | 6.9 |
| 2 | 0.11458235281854848 | 449 | no (stopped early) | 2.7649021399060913 | 5.5 |
| 3* | 0.022122477468539417 | 4924 | no (stopped early) | 2.7307010668399974 | 31.9 |
| 4 | 0.030938649665106434 | 5341 | no (stopped early) | 2.740410752745047 | 30.7 |
| 5 | 0.1002986523381775 | 444 | no (stopped early) | 2.7566686104544713 | 5.8 |
| 6 | 0.031691164528679205 | 3085 | no (stopped early) | 2.7340697021251033 | 31.4 |
| 7 | 0.07409197842932158 | 4182 | no (stopped early) | 2.7884082031170654 | 18.3 |
| 8 | 0.07154996016778342 | 2323 | no (stopped early) | 2.7733204879650333 | 12.2 |
| 9 | 0.1427029887249408 | 2530 | no (stopped early) | 2.801048550977971 | 11.6 |

Neutral note: the table lists the ten sampled configurations of each run as returned by `SearchResult.table()`.

## Part 1: existing results (rolling-origin validation 2023, nine folds)

Folds are batches 2023-04 .. 2023-12 as assumed. MAE and B0 MAE, tree count and `stopped_early`: `reports/robustness-20261207/V1.json`, JSON path in the column header (`results.folds[i].<field>`; i = 0 for 2023-04 .. 8 for 2023-12); `reports/robustness/V1.json` (12 Nov 2026 run) holds identical MAE, B0 MAE, tree counts and flags for all nine folds. Selected parameters are NOT in V1.json: they were read from the harness fit cache (read only) `mlops-framework/data/harness_cache/fits/<batch>_seed42_*/fit.json`, JSON path `theta`, the entry whose `metrics.mae` and `n_trees` equal the V1.json fold (two cache folders per month match; their theta is identical). For 2023-12 the same theta is also in `reports/robustness-20261207/M0.json` at `results.fit.theta`.

| batch | i | MAE (a) | B0 MAE | selected trees | == 3000 | stopped early | learning rate | num_leaves |
|---|---|---|---|---|---|---|---|---|
| 2023-04 | 0 | 2.518743959008972 | 3.9445981689541085 | 3000 | yes | False | 0.022122477468539417 | 104 |
| 2023-05 | 1 | 2.6580670671426563 | 4.135131963591237 | 3000 | yes | False | 0.022122477468539417 | 104 |
| 2023-06 | 2 | 2.6593786963678365 | 4.200648970711849 | 2996 | no | False | 0.022122477468539417 | 104 |
| 2023-07 | 3 | 2.5548892102431915 | 4.010529278283677 | 2997 | no | False | 0.022122477468539417 | 104 |
| 2023-08 | 4 | 2.5568153666374243 | 3.875576967872566 | 3000 | yes | False | 0.022122477468539417 | 104 |
| 2023-09 | 5 | 2.9843692307853513 | 4.473830300318219 | 2819 | no | True | 0.022122477468539417 | 104 |
| 2023-10 | 6 | 2.7996125966093444 | 4.209123668382761 | 3000 | yes | False | 0.022122477468539417 | 104 |
| 2023-11 | 7 | 2.7494722033884504 | 4.158532059224559 | 3000 | yes | False | 0.022122477468539417 | 104 |
| 2023-12 | 8 | 2.668716115371728 | 4.113162097943934 | 2996 | no | False | 0.022122477468539417 | 104 |

Neutral note: the tree count equals 3000 in 5 of 9 folds; 2996 and 2997 also count as 'not stopped early' by the code flag, and 2023-09 stopped early at 2819 (counts from the table above).

## Checks

- V0 reproduction on 2023-12: MAE (a) = 2.668716115371728; reference 2.668716115371728; exactly equal: True.
- git status --porcelain before: ''; HEAD 7e0231d.
- git status --porcelain after: ''; HEAD 7e0231d.
- data folder before: 499 files, 1086144587 bytes, newest mtime 2026-12-07T15:00:56.503133 (C:/Users/MSI/Desktop/Special Topics 1/mlops-framework/data\scenarios\manifest.json).
- data folder after: 499 files, 1086144587 bytes, newest mtime 2026-12-07T15:00:56.503133. Unchanged: True.

## Problems and things not obtained

- No run failed; no V0 mismatch; the series ran strictly sequentially (series.log) and was not interrupted.
- V0 on 2023-08 and 2023-04 reproduce the MAE of the stored V1.json folds exactly (2.5568153666374243 and 2.518743959008972).
- Selected parameters per fold are not in the kept result files under reports/ (V1.json has no theta columns). They were read from the harness fit cache under data/ (read only, never used for a run); this goes slightly beyond 'kept result files under reports/'.
- Variant (b) was not run: the call uses variants=('a',) as the harness does, so no variant (b) MAE exists.
- The framework's own 'limit reached' flag (stopped_early false) is true when best iteration + early_stopping_rounds > max_trees, so 2996 trees of 3000 count as limit reached; the strict 'trees == limit' column differs for some runs.
- Timing: the machine was not verified to be free of other workload (the project CLAUDE.md says earlier timings were taken on a shared machine); wall/CPU values are of fit_and_evaluate only. 2023-12 V1 and V2 give identical results (same selected model, 4924 trees), so their wall time differences are noise.
- Memory: Windows peak working set of the process, not isolated per phase; psutil peak values are also stored in each JSON.
- Search table 'early-stopping MAE' is the inner-validation MAE (month t-1) from SearchTrial.inner_mae.
- Gate verdict and behaviour verdict are stored per run in the JSON (gate, behaviour); with no champion only the no-champion conditions apply.
