# Analysis of a collected replay

Replay folder: `reports/replay/m3-loop-20261208`; collected folder: `reports/replay/m3-loop-20261208/collected-20261209T063658Z`; written 2026-12-09T06:39:40+00:00.

Definitions (report Section 5, Eq. (14) to (16), Table 21; M4 brief 7): `E` = MAE of the served, clipped predictions on the evaluation rows (rows of the month's labels that the framework's join pairs with a live prediction-log record) (Eq. 14); `E_B`, `E_b` = MAE of B0 and of variant (b) of the serving fit of each row; `E_0` = MAE of variant (a) of the reference fit L0 (batch 2023-12, seed 42); all with the serving clip. `rho_B = 1 - sum E / sum E_B`, `rho_L = 1 - sum E / sum E_0` (Eq. 15). Three one-sided Wilcoxon signed-rank tests with the Holm adjustment, family-wise level 0.05 (L739); fewer than 6 pairs: computed and marked "cannot reach significance".

Replayed months: 2024-01, 2024-02. Cut off by the end of the replay (left out): none.

## Monthly values

| Month | Rows | Versions | E | E_B | E_b | E_0 | Report | Difference |
|---|---|---|---|---|---|---|---|---|
| 2024-01 | 52527 | ['1'] | 2.4665 | 3.72547 | 3.18359 | 2.4665 | 2.4665 | 0 |
| 2024-02 | 49655 | ['1'] | 3.24071 | 3.72585 | 3.13701 | 3.24071 | 3.24071 | 0 |

## Effect sizes

| Name | Value | Target | Met | Months |
|---|---|---|---|---|
| rho_B | 0.234066 | >= 0.15 (PR9, H2a) | True | 2024-01, 2024-02 |
| rho_L | 0 | > 0 (H3) | False | 2024-01, 2024-02 |

## Tests

| Test | Pairs | Zeros | Statistic | p | Method | p (Holm) | Significant | Note |
|---|---|---|---|---|---|---|---|---|
| E_m^b < E_m^B (H2b) | 2 | 0 | 0 | 0.25 | exact | 0.5 | False | cannot reach significance |
| E_m < E_m^b (H2b) | 2 | 0 | 1 | 0.5 | exact | 0.5 | False | cannot reach significance |
| E_m < E_m^0 (H3) | 2 | 2 | - | - | - | - | False | cannot reach significance |

## Requirements

| Requirement | Target | Result |
|---|---|---|
| PR4 | <= 30 minutes from the start of ingestion to the registered challenger (or the gate verdict) | 1 batches measured, max 5.83148 min, all met: True |
| PR5 | <= 30 minutes from the merge of the promotion pull request to the end of wait_rollout | 2 promotions, all met: True |
| PR6 | <= 300 seconds from the abort of the Rollout to only stable pods (abort_to_stable_seconds); git_revert_seconds is reported beside it | 1 rollbacks (abort_to_stable_seconds; git_revert_seconds beside it in requirements.json), all met: - |
| PR11 | >= 95% of the final runs finish without manual help | 106 of 108 (0.981481), met: True |
| PR12 | 100 % of the training and monitoring runs carry CPU time, peak memory and energy | 69 of 69; CPU 2301.08 s, energy 0.00461645 kWh |

## Loop events

| Month | Event | Count |
|---|---|---|
| 2024-01 | retraining_decision | 23 |
| 2024-02 | gate_verdict | 2 |
| 2024-02 | promotion_run | 1 |
| 2024-02 | registered_challenger | 1 |
| 2024-02 | retraining_decision | 14 |
| 2024-02 | training | 2 |

## Serving fits

| Version | Result |
|---|---|
| 1 | reproduced exactly |

## Repeated trips in the prediction log

Repeated trips in the prediction log: `log_records_repeated_key` counts the live records whose trip key (the join key of `monitoring.performance`) occurs more than once in the month's log, `label_rows_repeated_key` the label rows with such a key, and `log_records_beyond_labels` the records left over when each label row is paired once. `E` is computed exactly as the framework's `online_error`: it pairs the n-th log record of a key (log order ts, request_id, trip_index) with the n-th label row of that key, so a trip sent twice is paired once (with its first record) and its second record is counted in `unmatched_log`; it does not enter `E`. A key served by more than one model version with more than one pair is left out of `E` by the framework (`excluded_keys`).

| Month | Repeated-key records | Label rows | Beyond labels | Unmatched log |
|---|---|---|---|---|
| 2024-01 | 408 | 211 | 1205 | 1205 |
| 2024-02 | 212 | 120 | 1044 | 1044 |

## Slices

Online slices computed by the analysis on the evaluation rows (loop: the served, clipped predictions; l0: variant (a) of version 1 with the serving clip), with the framework's slice definitions, minimum count and function (training.evaluation). They are not values of the stored performance reports, which hold no slices.

