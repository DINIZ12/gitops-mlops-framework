# O11 zone facts for the scenario S2, 2026-12-08

Computed on 2026-12-08 on commit `7e0231d` (clean working tree) from the stored feature tables of the 44 months 2023-01 to 2026-08, read only. Design: the facts of the old S2 definition (airport zones 1, 132, 138, weight 50), the pick-up share per borough and month, and, for four months, the Jensen-Shannon distance of pick-up and drop-off zones between a reference of the three previous months and the first 7 days of the month, for several candidate groups and weights (seed 42, one seed only).

`summary.md` holds the tables and the limits of the analysis; `facts.json` holds the same values in machine-readable form. The analysis script is kept in the project workspace under `report_build/m3/o11_zone_facts_20261208/`.
