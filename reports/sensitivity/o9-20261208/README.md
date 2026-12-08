# O9 sensitivity experiment (tree budget), 2026-12-08

Run on 2026-12-08 on commit `7e0231d` (clean working tree, checked before and after in `snapshot_before.json` and `snapshot_after.json`). Design: seed 42, 4 threads, variant (a) only, no MLflow; four variants (V0 control with `max_trees` 3000, V1 6000, V2 12000, V3 learning-rate floor 0.05) on batches 2023-12, 2023-08 and 2023-04, run one after the other (`series.log`). The V0 run on 2023-12 reproduces the reference MAE 2.668716115371728 exactly.

`summary.md` holds the measured facts, `runs/` the raw result of each run, `part1_existing_facts.json` the facts taken from earlier result files, and `changed_config_keys.txt` the keys that differ between the variant configurations. The analysis scripts and the full variant configurations are kept in the project workspace under `report_build/m3/o9_sensitivity_20261208/`.
