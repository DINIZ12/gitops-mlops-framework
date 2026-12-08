# Training run: one command or six stages

A training batch `t` fits on the window `t-3..t-1` and is evaluated on month `t` (report
Sections 3.1 and 5.6). It can run in two ways, which give the same numbers:

- `mlops training run --batch t [--seed N] [--no-register] [--no-energy] [--output f.json]`:
  the whole batch in one process.
- six stage commands on one MLflow run, each in its own process (one Kubernetes pod per stage
  in the training DAG, decision D11 of the M3 brief):

| Stage | Command | Needs | Writes to the run |
|---|---|---|---|
| split | `mlops training split --batch t [--seed N] [--no-energy]` | - | the parent run `batch-<t>-seed<s>` with the lineage tags, `role=challenger`, `champion_version`; parameters; `plan.json`, `config/training.json` |
| baseline | `mlops training baseline --run-id R` | split | `b0_val_*`, `b0_pair_coverage_validation`, `b0/b0_table.parquet`, `b0/b0_summary.json` |
| fit | `mlops training fit --run-id R` | split | `rows_*`, the four dataset inputs, variant (a) parameters, `inner_val_mae`, `search/`, `model_state/` and the logged model `model`; the same for variant (b) in the nested run `...-variant-b` |
| evaluate-challenger | `mlops training evaluate-challenger --run-id R` | baseline, fit | `val_*`, `behaviour_*`, `champion_val_*`, `variant_b_val_*`, `evaluation/` (and `val_*`, `behaviour_*`, `b0_val_*` in the variant (b) run) |
| gate | `mlops training gate --run-id R` | evaluate-challenger | tag `gate_verdict`, metric `gate_passed`, `gate/gate_report.json` |
| register | `mlops training register --run-id R` | gate | version of variant (a) with `@challenger` (gate passed) or tag `rejection_reasons`; totals `cost_*`, `cost/cost_report.json`; ends the runs FINISHED |

`baseline` and `fit` may run at the same time, in either order. Each command prints one JSON
document on stdout: `split` prints the plan with `run_id`, `months` and `champion_version`
(`null` without a champion); `gate` prints the gate report; `register` prints the same
summary document as `mlops training run`; the other stages print their stage record. A
refusal prints `error: <reason>` on stderr and exits with code 1.

Example (Compose stack or the local SQLite store of `CLAUDE.md`):

```sh
RUN=$(uv run mlops training split --batch 2023-12 --seed 42 | python -c "import json,sys; print(json.load(sys.stdin)['run_id'])")
uv run mlops training baseline --run-id "$RUN" & uv run mlops training fit --run-id "$RUN"; wait
uv run mlops training evaluate-challenger --run-id "$RUN"
uv run mlops training gate --run-id "$RUN"
uv run mlops training register --run-id "$RUN"
```

## Same numbers on both paths

`mlops training run` calls the same stage functions in one process on one run, and both
paths use the same compute functions as `fit_and_evaluate` (`training/pipeline.py`). The
stages pass nothing through local files: the champion version is fixed at `split` (the run
scores that version even if `@champion` moves meanwhile), the models are loaded back from
the run for the evaluation (a LightGBM model saved as text predicts bit-identically), and
B0 and the evaluation results are read back from the stage records. For the same commit,
data, configuration and seed, the metrics, gate report, tree counts, selected parameters,
row counts, lineage tags and `booster_sha256` are identical
(`tests/training/test_stages.py`).

Every later stage checks that the run was created by `split`, that the stages it needs have
completed, that the training configuration has the hash recorded at `split`, and that the
raw -> validated -> features chain of each month it reads still has the hashes recorded at
`split` (a month re-published in between stops the stage).

## Stage state and run status

- Tag `stage.<name>` of the parent run: `running`, then `completed` or `failed`; a failed
  attempt also writes `stage.<name>.error`. The stage record `stages/<name>.json` holds the
  outputs and the cost of the stage and is written before the tag becomes `completed`.
- The parent run and the variant (b) run stay RUNNING between the stages. Only `register`
  ends them FINISHED, so a FINISHED `role=challenger` run is always a complete run (the
  cool-down rule, D19, relies on this).
- A stage that fails leaves the run RUNNING with `stage.<name>=failed`. Running the same
  stage again on the same run retries it: values already logged are logged again with the
  same values, a `fit` retry reuses the variant (b) run and deletes the logged models of the
  failed attempt, and a `register` retry reuses a version that the failed attempt already
  registered. Airflow's task retry therefore needs no clean-up step.
- A stage that has completed does nothing when it is run again and prints its stored
  record.
- Exceptions: a `split` that fails after creating its run marks that run FAILED (no run id
  was returned, so nothing can retry it). `mlops training run` marks its run FAILED when a
  stage fails, because nothing retries it either.

## Cost (FR14)

Each stage measures itself with `training/cost.py::CostTracker` (wall and CPU time, peak
memory, CodeCarbon energy) and logs `cost_<stage>_*`, for example
`cost_evaluate_challenger_cpu_time_s`. `register` logs the totals under the M2 names
(`cost_wall_time_s`, `cost_cpu_time_s`, `cost_energy_kwh`, ... : sums of wall time, CPU
time, energy and emissions, maximum of peak memory) and writes `cost/cost_report.json` with
the totals and the report of every stage. `--no-energy` given to `split` applies to every
stage of the run.

`mlops training run` keeps one measurement, from reading the feature tables to the gate;
since the M3 change it also covers the MLflow logging of those stages and the reload of
the two models for the evaluation.
