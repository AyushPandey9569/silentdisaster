"""
ee_pipeline.py — Google Earth Engine NDVI Pipeline
SilentDisaster Detector | Real satellite data fetcher

Setup:
    pip install earthengine-api
    python ee_pipeline.py --authenticate   (first time only)
    python ee_pipeline.py --region horn_of_africa --year 2021

Earth Engine free signup: https://earthengine.google.com/signup/
"""

import argparse
import json
import os
from datetime import datetime, timedelta


# ─── REGION DEFINITIONS ────────────────────────────────────────────────────────

REGIONS = {
    "horn_of_africa": {
        "name": "Horn of Africa",
        "bbox": [40, 4, 52, 12],      # [west, south, east, north]
        "lat": 8.0, "lon": 46.0,
    },
    "maharashtra": {
        "name": "Maharashtra, India",
        "bbox": [72, 15, 81, 23],
        "lat": 19.5, "lon": 75.5,
    },
    "amazon": {
        "name": "Amazon Basin",
        "bbox": [-75, -15, -45, 5],
        "lat": -3.5, "lon": -60.0,
    },
    "sahel": {
        "name": "Sahel Region",
        "bbox": [-18, 10, 40, 20],
        "lat": 15.0, "lon": 10.0,
    },
}


# ─── EARTH ENGINE FUNCTIONS ─────────────────────────────────────────────────────

def authenticate(project: str | None = None, auth_mode: str | None = None):
    """Run once to authenticate with Earth Engine."""
    import ee
    kwargs = {}
    if auth_mode:
        kwargs["auth_mode"] = auth_mode
    if project:
        kwargs["project"] = project
    ee.Authenticate(**kwargs)
    print("✅ Authentication complete.")


def initialize(project: str | None = None):
    """
    Initialize Earth Engine with your Cloud project.

    Project resolution order:
      1) explicit --project value
      2) EARTHENGINE_PROJECT environment variable
      3) GOOGLE_CLOUD_PROJECT environment variable
    """
    import ee
    resolved_project = (
        project
        or os.environ.get("EARTHENGINE_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
    )
    if not resolved_project:
        raise RuntimeError(
            "No Earth Engine project configured. Pass --project, or set "
            "EARTHENGINE_PROJECT / GOOGLE_CLOUD_PROJECT."
        )
    ee.Initialize(project=resolved_project)
    return resolved_project


def fetch_ndvi_timeseries(region_key: str, start_year: int = 2015,
                           end_year: int = 2024, project: str | None = None):
    """
    Fetch monthly MODIS NDVI anomaly time series for a region.

    Returns list of dicts: [{date, ndvi_mean, ndvi_anomaly}, ...]

    MODIS MOD13Q1 — 250m resolution, 16-day composites, aggregated monthly.
    Baseline: 2010–2014 mean per calendar month.
    """
    import ee
    resolved_project = initialize(project)

    region = REGIONS[region_key]
    geom   = ee.Geometry.Rectangle(region["bbox"])

    collection = (
        ee.ImageCollection("MODIS/061/MOD13Q1")
        .select("NDVI")
        .filterBounds(geom)
    )

    # ── Baseline: 2010–2014 monthly mean ──
    baseline = (
        collection
        .filterDate("2010-01-01", "2015-01-01")
        .map(lambda img: img.set("month", img.date().get("month")))
    )

    baseline_by_month = {}
    for m in range(1, 13):
        monthly = (
            baseline
            .filter(ee.Filter.eq("month", m))
            .mean()
            .reduceRegion(ee.Reducer.mean(), geom, scale=5000)
            .get("NDVI")
        )
        baseline_by_month[m] = monthly.getInfo() or 0

    # ── Main time series ──
    results = []
    current = datetime(start_year, 1, 1)
    end     = datetime(end_year, 12, 31)

    while current <= end:
        month_start = current.strftime("%Y-%m-%d")
        if current.month == 12:
            month_end = datetime(current.year + 1, 1, 1).strftime("%Y-%m-%d")
        else:
            month_end = datetime(current.year, current.month + 1, 1).strftime("%Y-%m-%d")

        monthly_img = (
            collection
            .filterDate(month_start, month_end)
            .mean()
        )

        ndvi_raw = (
            monthly_img
            .reduceRegion(ee.Reducer.mean(), geom, scale=5000)
            .get("NDVI")
            .getInfo()
        )

        if ndvi_raw is not None:
            ndvi_mean     = ndvi_raw * 0.0001          # MODIS scale factor
            baseline_mean = baseline_by_month.get(current.month, 0) * 0.0001
            baseline_std  = 0.05                        # approx ±0.05 for arid regions
            ndvi_anomaly  = (ndvi_mean - baseline_mean) / baseline_std if baseline_std else 0

            results.append({
                "date":         current.strftime("%Y-%m"),
                "ndvi_mean":    round(ndvi_mean, 4),
                "ndvi_anomaly": round(ndvi_anomaly, 4),
                "region":       region["name"],
            })
            print(f"  {current.strftime('%Y-%m')}  NDVI={ndvi_mean:.3f}  anomaly={ndvi_anomaly:+.2f}")

        # Advance one month
        if current.month == 12:
            current = datetime(current.year + 1, 1, 1)
        else:
            current = datetime(current.year, current.month + 1, 1)

    if not results:
        raise RuntimeError(
            "Earth Engine query returned no data. Verify region bounds, date range, "
            f"and project permissions ({resolved_project})."
        )

    return results


def save_results(results: list, region_key: str):
    out = f"ndvi_{region_key}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✅ Saved {len(results)} records → {out}")
    return out


# ─── DEMO MODE (no Earth Engine needed) ────────────────────────────────────────

def demo_fetch(region_key: str = "horn_of_africa", start_year: int = 2015,
               end_year: int = 2024):
    """
    Simulates what Earth Engine would return — useful for testing
    without an API key.  Replace with fetch_ndvi_timeseries() in production.
    """
    import numpy as np

    region   = REGIONS[region_key]
    dates    = []
    current  = datetime(start_year, 1, 1)
    end      = datetime(end_year, 12, 31)
    while current <= end:
        dates.append(current)
        current = datetime(current.year + (current.month == 12),
                           current.month % 12 + 1, 1)

    np.random.seed(42)
    ndvi_anomaly = np.random.normal(0, 0.8, len(dates))

    # Inject real disaster patterns
    DISASTER_PERIODS = {
        "horn_of_africa": [
            ("2016-08", "2017-05", -1.9),
            ("2021-07", "2022-04", -2.5),
        ],
        "maharashtra":    [("2018-09", "2019-06", -2.0)],
        "amazon":         [("2020-08", "2021-04", -1.6)],
        "sahel":          [("2017-01", "2017-09", -1.8)],
    }
    for s, e, mu in DISASTER_PERIODS.get(region_key, []):
        for i, d in enumerate(dates):
            if s <= d.strftime("%Y-%m") <= e:
                ndvi_anomaly[i] = np.random.normal(mu, 0.3)

    results = []
    for i, d in enumerate(dates):
        ndvi_mean = max(-0.2, min(0.8, 0.35 + ndvi_anomaly[i] * 0.05))
        results.append({
            "date":         d.strftime("%Y-%m"),
            "ndvi_mean":    round(float(ndvi_mean), 4),
            "ndvi_anomaly": round(float(ndvi_anomaly[i]), 4),
            "region":       region["name"],
        })
    return results


# ─── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SilentDisaster — Earth Engine NDVI fetcher")
    parser.add_argument("--region",        default="horn_of_africa",
                        choices=list(REGIONS.keys()))
    parser.add_argument("--start",         type=int, default=2015)
    parser.add_argument("--end",           type=int, default=2024)
    parser.add_argument("--project",       default=None,
                        help="Google Cloud project linked to Earth Engine")
    parser.add_argument("--auth-mode",     default=None,
                        choices=["localhost", "notebook", "gcloud", "appdefault"],
                        help="Authentication flow for ee.Authenticate")
    parser.add_argument("--authenticate",  action="store_true",
                        help="Run Earth Engine authentication (first time only)")
    parser.add_argument("--demo",          action="store_true",
                        help="Run without Earth Engine (simulated data)")
    args = parser.parse_args()

    if args.authenticate:
        authenticate(project=args.project, auth_mode=args.auth_mode)
    elif args.demo:
        print(f"🔬 Demo mode — {REGIONS[args.region]['name']}")
        results = demo_fetch(args.region, args.start, args.end)
        save_results(results, args.region)
    else:
        print(f"🛰️  Fetching real NDVI — {REGIONS[args.region]['name']}")
        try:
            results = fetch_ndvi_timeseries(args.region, args.start, args.end, args.project)
            save_results(results, args.region)
        except Exception as exc:
            print("❌ Earth Engine connection failed.")
            print(f"   Reason: {exc}")
            print("\nFix checklist:")
            print("  1) Authenticate once: python ee_pipeline.py --authenticate --auth-mode localhost")
            print("  2) Provide a valid project: python ee_pipeline.py --project <your-gcp-project>")
            print("  3) Ensure Earth Engine API is enabled for that project")
            print("  4) Ensure your account is approved for Earth Engine")
            raise SystemExit(1)
