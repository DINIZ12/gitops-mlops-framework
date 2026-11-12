"""``scripts/build_zone_reference.py`` on a tiny synthetic shapefile."""

from __future__ import annotations

import importlib.util
import io
import zipfile
from pathlib import Path
from types import ModuleType

import pytest
import shapefile

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "build_zone_reference.py"
PRJ = (
    'PROJCS["NAD_1983_StatePlane_New_York_Long_Island_FIPS_3104_Feet",'
    'GEOGCS["GCS_North_American_1983"],UNIT["Foot_US",0.3048006096012192]]'
)


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_zone_reference", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _square(x0: float, y0: float, side: float) -> list[list[float]]:
    # Clockwise outer ring (shapefile convention).
    return [[x0, y0], [x0, y0 + side], [x0 + side, y0 + side], [x0 + side, y0], [x0, y0]]


def _zipped_shapefile(records: list[tuple[int, list[list[list[float]]]]], prj: str) -> bytes:
    shp, shx, dbf = io.BytesIO(), io.BytesIO(), io.BytesIO()
    with shapefile.Writer(shp=shp, shx=shx, dbf=dbf, shapeType=shapefile.POLYGON) as writer:
        writer.field("LocationID", "N", size=9)
        for location_id, parts in records:
            writer.poly(parts)
            writer.record(location_id)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        for suffix, buffer in ((".shp", shp), (".shx", shx), (".dbf", dbf)):
            zf.writestr(f"taxi_zones/taxi_zones{suffix}", buffer.getvalue())
        zf.writestr("taxi_zones/taxi_zones.prj", prj)
    return archive.getvalue()


def test_multi_record_zone_uses_area_weighted_centroid_of_union(script: ModuleType) -> None:
    data = _zipped_shapefile(
        [
            (1, [_square(0, 0, 10)]),
            # zone 2: two records, a 10x10 square at x=100 and a 20x20 square at x=200
            (2, [_square(100, 0, 10)]),
            (2, [_square(200, 0, 20)]),
            # zone 3: one multi-part record of two equal squares
            (3, [_square(0, 100, 10), _square(20, 100, 10)]),
        ],
        PRJ,
    )
    rows = {r["LocationID"]: r for r in script.zone_centroid_rows(data)}
    assert sorted(rows) == [1, 2, 3]
    assert (rows[1]["centroid_x_ft"], rows[1]["centroid_y_ft"]) == (5.0, 5.0)
    # Area-weighted: (100 * 105 + 400 * 210) / 500 = 189, (100 * 5 + 400 * 10) / 500 = 9.
    assert rows[2]["centroid_x_ft"] == pytest.approx(189.0)
    assert rows[2]["centroid_y_ft"] == pytest.approx(9.0)
    assert (rows[2]["n_records"], rows[2]["n_polygons"]) == (2, 2)
    assert rows[3]["centroid_x_ft"] == pytest.approx(15.0)
    assert (rows[3]["n_records"], rows[3]["n_polygons"]) == (1, 2)


def test_rejects_unexpected_projection(script: ModuleType) -> None:
    data = _zipped_shapefile([(1, [_square(0, 0, 1)])], 'GEOGCS["GCS_WGS_1984"]')
    with pytest.raises(ValueError, match="projection"):
        script.zone_centroid_rows(data)
