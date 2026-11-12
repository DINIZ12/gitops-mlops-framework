"""Build the zone reference shipped as package data of ``mlops_framework.features``.

Writes two CSV files into ``src/mlops_framework/features/data/``:

* ``taxi_zone_lookup.csv`` -- the TLC zone lookup, copied byte for byte
  (``LocationID,Borough,Zone,service_zone``; 265 rows, 264 = Unknown, 265 = outside NYC).
* ``zone_centroids.csv`` -- one row per LocationID that has geometry
  (``LocationID,centroid_x_ft,centroid_y_ft,n_records,n_polygons``).

Centroids are computed from the TLC taxi-zone shapefile (``misc/taxi_zones.zip``), which is
in NY State Plane Long Island (EPSG:2263, US survey feet). Distances between centroids are
therefore planar distances in feet; the feature library divides by 5,280 to get miles.

Zones with more than one polygon: all shapefile records that carry the same LocationID are
merged, and the centroid is the area-weighted centroid of the union of all their polygons
(``shapely.union_all(...).centroid``). The release used here has one record per LocationID,
but 23 records are multi-part polygons (islands, e.g. 2 Jamaica Bay with 33 parts); for
those the centroid can lie outside the zone itself (46 City Island), which is acceptable for
a distance proxy. Zones 264 and 265 have no geometry and get no centroid row.

Usage (dev dependencies pyshp and shapely are needed)::

    uv run python scripts/build_zone_reference.py --mirror PATH_TO_TLC_MIRROR
    uv run python scripts/build_zone_reference.py            # download from the TLC site
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import shapefile
import shapely
from shapely.geometry import shape

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "src" / "mlops_framework" / "features" / "data"
LOOKUP_PATH = "misc/taxi_zone_lookup.csv"
SHAPES_PATH = "misc/taxi_zones.zip"
DEFAULT_BASE_URL = "https://d37ci6vzurychx.cloudfront.net"
EXPECTED_CRS = "StatePlane_New_York_Long_Island"


def _fetch(relative: str, mirror: Path | None, base_url: str) -> bytes:
    if mirror is not None:
        return (mirror / relative).read_bytes()
    with urllib.request.urlopen(f"{base_url}/{relative}", timeout=120) as response:
        return response.read()


def _reader(zip_bytes: bytes) -> tuple[shapefile.Reader, str]:
    archive = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = {Path(n).suffix.lower(): n for n in archive.namelist() if not n.endswith("/")}
    missing = {".shp", ".shx", ".dbf", ".prj"} - set(names)
    if missing:
        raise ValueError(f"shapefile archive lacks {sorted(missing)}")
    prj = archive.read(names[".prj"]).decode("ascii", errors="replace")
    reader = shapefile.Reader(
        shp=io.BytesIO(archive.read(names[".shp"])),
        shx=io.BytesIO(archive.read(names[".shx"])),
        dbf=io.BytesIO(archive.read(names[".dbf"])),
    )
    return reader, prj


def zone_centroid_rows(zip_bytes: bytes) -> list[dict[str, float | int]]:
    """Centroid rows (sorted by LocationID) from the zipped TLC shapefile."""
    reader, prj = _reader(zip_bytes)
    if EXPECTED_CRS not in prj or "Feet" not in prj:
        raise ValueError(f"unexpected projection (expected NY State Plane feet): {prj[:120]}")
    geoms: dict[int, list] = defaultdict(list)
    for item in reader.iterShapeRecords():
        location_id = int(item.record["LocationID"])
        geoms[location_id].append(shape(item.shape.__geo_interface__))
    rows = []
    for location_id in sorted(geoms):
        parts = geoms[location_id]
        merged = shapely.union_all(parts)
        centroid = merged.centroid
        n_polygons = len(getattr(merged, "geoms", [merged]))
        rows.append(
            {
                "LocationID": location_id,
                "centroid_x_ft": round(centroid.x, 3),
                "centroid_y_ft": round(centroid.y, 3),
                "n_records": len(parts),
                "n_polygons": n_polygons,
            }
        )
    return rows


def _write_csv(rows: list[dict[str, float | int]], path: Path) -> None:
    header = list(rows[0])
    lines = [",".join(header)]
    lines += [
        ",".join(f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c]) for c in header)
        for row in rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mirror", type=Path, help="local TLC mirror root (misc/... inside)")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="TLC download base URL")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory")
    args = parser.parse_args(argv)

    lookup = _fetch(LOOKUP_PATH, args.mirror, args.base_url)
    shapes = _fetch(SHAPES_PATH, args.mirror, args.base_url)
    rows = zone_centroid_rows(shapes)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "taxi_zone_lookup.csv").write_bytes(lookup)
    _write_csv(rows, args.out / "zone_centroids.csv")
    provenance = {
        "sources": {
            LOOKUP_PATH: hashlib.sha256(lookup).hexdigest(),
            SHAPES_PATH: hashlib.sha256(shapes).hexdigest(),
        },
        "crs": "NAD83 / New York Long Island (ftUS), EPSG:2263",
        "centroid": "area-weighted centroid of the union of all polygons per LocationID",
        "zones_with_centroid": len(rows),
        "multi_polygon_zones": [r["LocationID"] for r in rows if int(r["n_polygons"]) > 1],
        "multi_record_zones": [r["LocationID"] for r in rows if int(r["n_records"]) > 1],
    }
    (args.out / "zone_reference.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {len(rows)} centroids and the lookup to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
