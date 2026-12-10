# Analysis of a collected replay

Replay folder: `reports/replay/final-20261209`; collected folder: `reports/replay/final-20261209/collected-20261210T033927Z`; written 2026-12-10T04:37:54+00:00.

Definitions (report Section 5, Eq. (14) to (16), Table 21; M4 brief 7): `E` = MAE of the served, clipped predictions on the evaluation rows (rows of the month's labels that the framework's join pairs with a live prediction-log record) (Eq. 14); `E_B`, `E_b` = MAE of B0 and of variant (b) of the serving fit of each row; `E_0` = MAE of variant (a) of the reference fit L0 (batch 2023-12, seed 42); all with the serving clip. `rho_B = 1 - sum E / sum E_B`, `rho_L = 1 - sum E / sum E_0` (Eq. 15). Three one-sided Wilcoxon signed-rank tests with the Holm adjustment, family-wise level 0.05 (L739); fewer than 6 pairs: computed and marked "cannot reach significance".

Replayed months: 2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06, 2024-07, 2024-08, 2024-09, 2024-10, 2024-11, 2024-12, 2025-01, 2025-02, 2025-03, 2025-04, 2025-05, 2025-06, 2025-07, 2025-08, 2025-09, 2025-10, 2025-11, 2025-12, 2026-01, 2026-02, 2026-03, 2026-04, 2026-05, 2026-06, 2026-07, 2026-08. Cut off by the end of the replay (left out): none.

## Monthly values

| Month | Rows | Versions | E | E_B | E_b | E_0 | Report | Difference |
|---|---|---|---|---|---|---|---|---|
| 2024-01 | 52527 | ['1'] | 2.4665 | 3.72547 | 3.18359 | 2.4665 | 2.4665 | 0 |
| 2024-02 | 49655 | ['1'] | 2.43156 | 3.72585 | 3.13701 | 2.43156 | 2.43156 | 0 |
| 2024-03 | 53258 | ['2'] | 2.39876 | 3.668 | 3.08988 | 2.43672 | 2.39876 | 0 |
| 2024-04 | 52033 | ['2'] | 2.46516 | 3.7375 | 3.16089 | 2.49324 | 2.46516 | 0 |
| 2024-05 | 56326 | ['2'] | 2.71488 | 4.15957 | 3.42123 | 2.66002 | 2.71488 | 0 |
| 2024-06 | 50725 | ['2'] | 2.6709 | 4.02268 | 3.33753 | 2.65564 | 2.6709 | 0 |
| 2024-07 | 47697 | ['2'] | 2.56264 | 3.82083 | 3.20997 | 2.63772 | 2.56264 | 0 |
| 2024-08 | 47745 | ['2'] | 2.66872 | 4.14498 | 3.33058 | 2.71405 | 2.66872 | 0 |
| 2024-09 | 50128 | ['4'] | 2.80766 | 4.21303 | 3.49476 | 2.75617 | 2.80766 | 0 |
| 2024-10 | 52198 | ['4'] | 2.65832 | 3.94778 | 3.32289 | 2.61177 | 2.65832 | 0 |
| 2024-11 | 48198 | ['4'] | 2.67264 | 3.93644 | 3.32398 | 2.5891 | 2.67264 | 0 |
| 2024-12 | 49562 | ['4'] | 2.74093 | 3.95828 | 3.40511 | 2.6799 | 2.74093 | 0 |
| 2025-01 | 44585 | ['4'] | 2.41079 | 3.58591 | 3.06063 | 2.45395 | 2.41079 | 0 |
| 2025-02 | 42685 | ['4'] | 2.50105 | 3.72652 | 3.1516 | 2.52431 | 2.50105 | 0 |
| 2025-03 | 46641 | ['4'] | 2.70498 | 4.06979 | 3.34266 | 2.74987 | 2.70498 | 0 |
| 2025-04 | 47139 | ['4'] | 2.73455 | 4.07966 | 3.38676 | 2.77341 | 2.73455 | 0 |
| 2025-05 | 50461 | ['4'] | 2.87211 | 4.27591 | 3.54474 | 2.84546 | 2.87211 | 0 |
| 2025-06 | 45485 | ['4'] | 2.85338 | 4.32311 | 3.51815 | 2.88676 | 2.85338 | 0 |
| 2025-07 | 45187 | ['4'] | 2.87229 | 4.65169 | 3.53294 | 2.95721 | 2.87229 | 0 |
| 2025-08 | 43344 | ['4'] | 2.94684 | 4.74488 | 3.58691 | 3.03965 | 2.94684 | 0 |
| 2025-09 | 45708 | ['4'] | 3.15704 | 5.0216 | 3.81154 | 3.07178 | 3.15704 | 0 |
| 2025-10 | 46184 | ['5'] | 2.94557 | 4.54236 | 3.53615 | 2.89498 | 2.94557 | 0 |
| 2025-11 | 43681 | ['6'] | 2.95782 | 4.59333 | 3.57522 | 2.86575 | 2.95782 | 0 |
| 2025-12 | 44920 | ['7'] | 2.96781 | 4.58181 | 3.61004 | 2.96378 | 2.96781 | 0 |
| 2026-01 | 37513 | ['8'] | 3.13109 | 4.82507 | 3.77306 | 3.20499 | 3.13109 | 0 |
| 2026-02 | 34667 | ['8'] | 3.20034 | 4.87974 | 3.84624 | 3.27941 | 3.20034 | 0 |
| 2026-03 | 41069 | ['8'] | 2.89144 | 4.68153 | 3.58024 | 2.96866 | 2.89144 | 0 |
| 2026-04 | 41086 | ['8'] | 2.93111 | 4.63267 | 3.59672 | 2.97825 | 2.93111 | 0 |
| 2026-05 | 41712 | ['8'] | 3.00698 | 4.72925 | 3.65716 | 3.08929 | 3.00698 | 0 |
| 2026-06 | 40995 | ['8'] | 3.05939 | 4.84024 | 3.71395 | 3.11576 | 3.05939 | 0 |
| 2026-07 | 38189 | ['9'] | 2.95311 | 4.6488 | 3.53555 | 3.03886 | 2.95311 | 0 |
| 2026-08 | 37782 | ['9'] | 2.96878 | 4.63833 | 3.58573 | 3.05166 | 2.96878 | 0 |

## Effect sizes

| Name | Value | Target | Met | Months |
|---|---|---|---|---|
| rho_B | 0.348622 | >= 0.15 (PR9, H2a) | True | 2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06, 2024-07, 2024-08, 2024-09, 2024-10, 2024-11, 2024-12, 2025-01, 2025-02, 2025-03, 2025-04, 2025-05, 2025-06, 2025-07, 2025-08, 2025-09, 2025-10, 2025-11, 2025-12, 2026-01, 2026-02, 2026-03, 2026-04, 2026-05, 2026-06, 2026-07, 2026-08 |
| rho_L | 0.00624132 | > 0 (H3) | True | 2024-01, 2024-02, 2024-03, 2024-04, 2024-05, 2024-06, 2024-07, 2024-08, 2024-09, 2024-10, 2024-11, 2024-12, 2025-01, 2025-02, 2025-03, 2025-04, 2025-05, 2025-06, 2025-07, 2025-08, 2025-09, 2025-10, 2025-11, 2025-12, 2026-01, 2026-02, 2026-03, 2026-04, 2026-05, 2026-06, 2026-07, 2026-08 |

## Tests

| Test | Pairs | Zeros | Statistic | p | Method | p (Holm) | Significant | Note |
|---|---|---|---|---|---|---|---|---|
| E_m^b < E_m^B (H2b) | 32 | 0 | 0 | 2.32831e-10 | exact | 6.98492e-10 | True |  |
| E_m < E_m^b (H2b) | 32 | 0 | 0 | 2.32831e-10 | exact | 6.98492e-10 | True |  |
| E_m < E_m^0 (H3) | 32 | 2 | 163 | 0.0764303 | asymptotic | 0.0764303 | False |  |

## Requirements

| Requirement | Target | Result |
|---|---|---|
| PR4 | <= 30 minutes from the start of ingestion to the registered challenger (or the gate verdict) | 27 batches measured, max 7.54016 min, all met: True; ingestion runs by path of the training: deferred 5, direct 27, skipped 1 |
| PR5 | <= 30 minutes from the merge of the promotion pull request to the end of wait_rollout | 7 promotions, all met: True; promotion runs left out: none |
| PR6 | <= 300 seconds from the abort of the Rollout to only stable pods (abort_to_stable_seconds); git_revert_seconds is reported beside it | 0 rollbacks (abort_to_stable_seconds; git_revert_seconds beside it in requirements.json), all met: - |
| PR11 | >= 95% of the final runs finish without manual help | 1863 of 1864 (0.999464), met: True; of these, not in the driver's record: 0; runs left out: none |
| PR12 | 100 % of the training and monitoring runs carry CPU time, peak memory and energy | 1079 of 1079; CPU 28777.5 s, energy 0.0557513 kWh |

## Loop events

| Month | Event | Count |
|---|---|---|
| 2024-01 | retraining_decision | 23 |
| 2024-02 | gate_verdict | 2 |
| 2024-02 | promotion | 1 |
| 2024-02 | registered_challenger | 1 |
| 2024-02 | retraining_decision | 11 |
| 2024-02 | training | 2 |
| 2024-03 | retraining_decision | 1 |
| 2024-04 | gate_verdict | 2 |
| 2024-04 | retraining_decision | 6 |
| 2024-04 | training | 2 |
| 2024-05 | gate_verdict | 1 |
| 2024-05 | retraining_decision | 33 |
| 2024-05 | training | 1 |
| 2024-06 | gate_verdict | 1 |
| 2024-06 | promotion_run | 1 |
| 2024-06 | registered_challenger | 1 |
| 2024-06 | retraining_decision | 34 |
| 2024-06 | training | 1 |
| 2024-07 | gate_verdict | 1 |
| 2024-07 | retraining_decision | 33 |
| 2024-07 | training | 1 |
| 2024-08 | gate_verdict | 1 |
| 2024-08 | promotion | 1 |
| 2024-08 | registered_challenger | 1 |
| 2024-08 | retraining_decision | 33 |
| 2024-08 | training | 1 |
| 2024-09 | retraining_decision | 12 |
| 2024-10 | gate_verdict | 2 |
| 2024-10 | retraining_decision | 8 |
| 2024-10 | training | 2 |
| 2024-11 | gate_verdict | 1 |
| 2024-11 | retraining_decision | 32 |
| 2024-11 | training | 1 |
| 2024-12 | gate_verdict | 1 |
| 2024-12 | retraining_decision | 33 |
| 2024-12 | training | 1 |
| 2025-01 | gate_verdict | 1 |
| 2025-01 | retraining_decision | 33 |
| 2025-01 | training | 1 |
| 2025-02 | gate_verdict | 1 |
| 2025-02 | retraining_decision | 30 |
| 2025-02 | training | 1 |
| 2025-03 | gate_verdict | 1 |
| 2025-03 | retraining_decision | 33 |
| 2025-03 | training | 1 |
| 2025-04 | gate_verdict | 1 |
| 2025-04 | retraining_decision | 32 |
| 2025-04 | training | 1 |
| 2025-05 | gate_verdict | 1 |
| 2025-05 | retraining_decision | 24 |
| 2025-05 | training | 1 |
| 2025-06 | gate_verdict | 1 |
| 2025-06 | retraining_decision | 32 |
| 2025-06 | training | 1 |
| 2025-07 | gate_verdict | 1 |
| 2025-07 | retraining_decision | 33 |
| 2025-07 | training | 1 |
| 2025-08 | gate_verdict | 1 |
| 2025-08 | retraining_decision | 33 |
| 2025-08 | training | 1 |
| 2025-09 | gate_verdict | 1 |
| 2025-09 | promotion | 1 |
| 2025-09 | registered_challenger | 1 |
| 2025-09 | retraining_decision | 32 |
| 2025-09 | training | 1 |
| 2025-10 | gate_verdict | 1 |
| 2025-10 | promotion | 1 |
| 2025-10 | registered_challenger | 1 |
| 2025-10 | retraining_decision | 32 |
| 2025-10 | training | 1 |
| 2025-11 | gate_verdict | 1 |
| 2025-11 | promotion | 1 |
| 2025-11 | registered_challenger | 1 |
| 2025-11 | retraining_decision | 31 |
| 2025-11 | training | 1 |
| 2025-12 | gate_verdict | 1 |
| 2025-12 | promotion | 1 |
| 2025-12 | registered_challenger | 1 |
| 2025-12 | retraining_decision | 32 |
| 2025-12 | training | 1 |
| 2026-01 | gate_verdict | 1 |
| 2026-01 | retraining_decision | 25 |
| 2026-01 | training | 1 |
| 2026-02 | gate_verdict | 1 |
| 2026-02 | retraining_decision | 28 |
| 2026-02 | training | 1 |
| 2026-03 | retraining_decision | 18 |
| 2026-04 | gate_verdict | 1 |
| 2026-04 | retraining_decision | 7 |
| 2026-04 | training | 1 |
| 2026-05 | gate_verdict | 2 |
| 2026-05 | retraining_decision | 20 |
| 2026-05 | training | 2 |
| 2026-06 | gate_verdict | 1 |
| 2026-06 | promotion | 1 |
| 2026-06 | registered_challenger | 1 |
| 2026-06 | retraining_decision | 26 |
| 2026-06 | training | 1 |
| 2026-07 | gate_verdict | 1 |
| 2026-07 | retraining_decision | 30 |
| 2026-07 | training | 1 |
| 2026-08 | gate_verdict | 1 |
| 2026-08 | retraining_decision | 26 |
| 2026-08 | training | 1 |

## Serving fits

Reproduced exactly: 8; within a relative difference of 1e-12 (used): 0; not used: 0.

| Version | Result |
|---|---|
| 1 | reproduced exactly |
| 2 | reproduced exactly |
| 4 | reproduced exactly |
| 5 | reproduced exactly |
| 6 | reproduced exactly |
| 7 | reproduced exactly |
| 8 | reproduced exactly |
| 9 | reproduced exactly |

## Repeated trips in the prediction log

Repeated trips in the prediction log: `log_records_repeated_key` counts the live records whose trip key (the join key of `monitoring.performance`) occurs more than once in the month's log, `label_rows_repeated_key` the label rows with such a key, and `log_records_beyond_labels` the records left over when each label row is paired once. `E` is computed exactly as the framework's `online_error`: it pairs the n-th log record of a key (log order ts, request_id, trip_index) with the n-th label row of that key, so a trip sent twice is paired once (with its first record) and its second record is counted in `unmatched_log`; it does not enter `E`. A key served by more than one model version with more than one pair is left out of `E` by the framework (`excluded_keys`).

| Month | Repeated-key records | Label rows | Beyond labels | Unmatched log |
|---|---|---|---|---|
| 2024-01 | 210 | 114 | 1106 | 1106 |
| 2024-02 | 212 | 120 | 1045 | 1045 |
| 2024-03 | 248 | 152 | 1152 | 1152 |
| 2024-04 | 244 | 125 | 1225 | 1225 |
| 2024-05 | 292 | 166 | 1543 | 1543 |
| 2024-06 | 210 | 102 | 1266 | 1266 |
| 2024-07 | 218 | 130 | 1116 | 1116 |
| 2024-08 | 242 | 148 | 1302 | 1302 |
| 2024-09 | 186 | 124 | 1490 | 1490 |
| 2024-10 | 206 | 124 | 1333 | 1333 |
| 2024-11 | 174 | 106 | 1236 | 1236 |
| 2024-12 | 194 | 124 | 1398 | 1398 |
| 2025-01 | 178 | 96 | 1007 | 1007 |
| 2025-02 | 208 | 136 | 1522 | 1522 |
| 2025-03 | 216 | 116 | 2108 | 2108 |
| 2025-04 | 150 | 86 | 2041 | 2041 |
| 2025-05 | 226 | 116 | 2125 | 2125 |
| 2025-06 | 190 | 112 | 2065 | 2065 |
| 2025-07 | 142 | 94 | 1477 | 1477 |
| 2025-08 | 176 | 106 | 1468 | 1468 |
| 2025-09 | 128 | 72 | 1694 | 1694 |
| 2025-10 | 144 | 94 | 1590 | 1590 |
| 2025-11 | 172 | 88 | 1695 | 1695 |
| 2025-12 | 180 | 96 | 1692 | 1692 |
| 2026-01 | 138 | 80 | 1442 | 1442 |
| 2026-02 | 120 | 72 | 1298 | 1298 |
| 2026-03 | 152 | 88 | 1691 | 1691 |
| 2026-04 | 158 | 100 | 1536 | 1536 |
| 2026-05 | 120 | 68 | 1630 | 1630 |
| 2026-06 | 124 | 86 | 1653 | 1653 |
| 2026-07 | 136 | 84 | 1392 | 1392 |
| 2026-08 | 138 | 96 | 1091 | 1091 |

## Slices

Online slices computed by the analysis on the evaluation rows (loop: the served, clipped predictions; l0: variant (a) of version 1 with the serving clip), with the framework's slice definitions, minimum count and function (training.evaluation). They are not values of the stored performance reports, which hold no slices.

