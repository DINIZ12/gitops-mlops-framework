# Issue log — features (shared feature library, zone reference)

### The TLC shapefile has one record per zone, but 23 zones are multi-part polygons
- Stage: data / scripts.build_zone_reference
- Detected: inspecting `misc/taxi_zones.zip` from the mirror with pyshp: 263 records, LocationIDs 1-263 each exactly once (no zone with several records, which the brief expected), but 23 records are MultiPolygons (e.g. 2 Jamaica Bay with 33 parts, 184 Pelham Bay Park with 15). For 46 City Island the shapely centroid of the multi-part shape lies outside the shape.
- Cause: islands and detached pieces of a zone are stored as parts of one record in this release; older releases of the file had repeated LocationIDs instead.
- Resolution: `build_zone_reference.py` groups all records by LocationID, merges them with `shapely.union_all` and uses the area-weighted centroid of the union. This handles both layouts the same way. A centroid outside its zone is accepted, because it is only used as a distance proxy. The script also records `n_records` and `n_polygons` per zone and the multi-part list in `zone_reference.json`.
- Verification: `tests/features/test_zone_reference_script.py` checks the area-weighted centroid on a synthetic shapefile with a two-record zone and a two-part zone. `test_shipped_centroids_are_reproducible` (integration, mirror) rebuilds the shipped `zone_centroids.csv` from the mirror zip and finds it identical. JFK (132) to Times Sq (230) gives 12.98 miles.

### `Shape_Area` in the shapefile attributes does not match the geometry units
- Stage: data / scripts.build_zone_reference
- Detected: comparing `shape.area` with the DBF field `Shape_Area` for every zone. For example, zone 1 has a geometry area of 79,039,526 sq ft but `Shape_Area` = 0.000782, so all 263 zones differ.
- Cause: the attribute was computed in geographic degrees, while the geometry is in NY State Plane Long Island feet, as `.prj` says (`..._FIPS_3104_Feet`).
- Resolution: the script ignores the area and length attributes, computes everything from the geometry, and checks that the `.prj` names the NY State Plane feet projection (otherwise it raises).
- Verification: `test_rejects_unexpected_projection` passes; centroid distances between neighbouring zones are below 1.5 miles (`test_centroid_distance_is_in_miles`).

### pandas 3 deprecation warnings in the feature code
- Stage: implementation / features
- Detected: the first `uv run pytest -q tests/features` run gave 124 warnings, including `Pandas4Warning: Series.dt.dayofweek is deprecated ... Use Series.dt.day_of_week instead` and `Pandas4Warning: The 'verify_integrity' keyword in DataFrame.set_index is deprecated`.
- Cause: pandas 3.x deprecates these spellings, and they will be removed in pandas 4.
- Resolution: switched to `Series.dt.day_of_week`. The zone loaders now check `index.is_unique` explicitly instead of passing `verify_integrity=True`.
- Verification: `uv run pytest -q tests/features` gives 73 passed with no warnings summary.

### Serving cannot see the full joint missing block (possible training/serving skew)
- Stage: implementation / features
- Detected: while designing `missing_block`, I found that the training indicator is defined on five raw columns (passenger_count, RatecodeID, payment_type, store_and_fwd_flag, congestion_surcharge). A prediction request carries only passenger_count and RatecodeID; the other three are not known before the trip.
- Cause: three of the five block columns are post-trip or back-office fields and are not request inputs.
- Resolution: both entry points call one function, `joint_missing_indicator(frame, columns)`. Training passes the contract's five columns and serving passes the two request columns (`SERVING_MISSING_BLOCK`). The two indicators differ only for a record where passenger_count and RatecodeID are both null but the rest of the block is not. `test_partial_block_is_the_documented_parity_gap` pins this behaviour.
- Verification: on the real mirror, I counted retained records with that partial pattern in all 44 months (2023-01 … 2026-08): 0 (the block columns are always null together; 158,286 retained records are in the full block). `test_real_month_parity` (integration) confirms that training and serving give identical model inputs on 2023-01, 2025-07 and 2026-08.
