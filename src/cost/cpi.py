"""Live FRED CPI fetcher for per-class inflation adjustment in cost_v1.

Public API:
  get_class_multipliers(as_of_date, today, class_to_series, fallback_annual_pct)
    -> {class_name: (multiplier, source_tag, meta)}

Per-class fallback chain (in order):
  1. Live FRED API           (source_tag: "fred_live")
  2. Cached FRED < 30 days   (source_tag: "fred_cache")
  3. Hardcoded compound rate (source_tag: "hardcoded_fallback")

Reads FRED_API_KEY from environment. If a .env file is present at repo root,
it is loaded automatically at import time (no external dependency).
"""

import datetime as dt
import json
import os
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_PATH = REPO_ROOT / "configs" / "cpi_cache.json"

CACHE_TTL_DAYS = 30
FRED_URL = "https://api.stlouisfed.org/fred/series/observations"


def _load_dotenv():
    env_path = REPO_ROOT / ".env"
    if not env_path.exists():
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _fetch_range(api_key, series_id, start_date, end_date):
    params = (
        f"?series_id={series_id}&api_key={api_key}&file_type=json"
        f"&observation_start={start_date}&observation_end={end_date}"
    )
    with urllib.request.urlopen(FRED_URL + params, timeout=15) as resp:
        data = json.loads(resp.read())
    return [
        (o["date"], float(o["value"]))
        for o in data.get("observations", [])
        if o.get("value") not in (None, ".", "")
    ]


def _load_cache():
    if not CACHE_PATH.exists():
        return None
    try:
        with open(CACHE_PATH) as f:
            return json.load(f)
    except Exception:
        return None


def _save_cache(entry):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(entry, f, indent=2)


def _hardcoded_multiplier(as_of_date, today, fallback_annual_pct):
    years = (today - as_of_date).days / 365.25
    return (1.0 + fallback_annual_pct / 100.0) ** years


def _series_from_cache(cache, series_id, as_of_str, today):
    if not cache or cache.get("as_of_date") != as_of_str:
        return None
    if "series" not in cache or series_id not in cache["series"]:
        return None
    try:
        fetched = dt.date.fromisoformat(cache["fetched_on"])
    except Exception:
        return None
    if (today - fetched).days > CACHE_TTL_DAYS:
        return None
    return cache["series"][series_id], (today - fetched).days, cache["fetched_on"]


def _series_from_fred(api_key, series_id, as_of_date, today):
    fetch_start = (as_of_date - dt.timedelta(days=60)).isoformat()
    as_of_str = as_of_date.isoformat()
    obs = _fetch_range(api_key, series_id, fetch_start, today.isoformat())
    if not obs:
        return None
    as_of_pairs = [o for o in obs if o[0] <= as_of_str]
    if not as_of_pairs:
        return None
    as_of_actual_date, as_of_cpi = as_of_pairs[-1]
    latest_actual_date, latest_cpi = obs[-1]
    return {
        "as_of_cpi": as_of_cpi,
        "as_of_cpi_actual_date": as_of_actual_date,
        "latest_date": latest_actual_date,
        "latest_cpi": latest_cpi,
    }


def get_class_multipliers(as_of_date, today, class_to_series, fallback_annual_pct):
    """Return {class_name: (multiplier, source_tag, meta)}.

    Each class is resolved independently: cache hit → live FRED → hardcoded.
    """
    as_of_str = as_of_date.isoformat()
    unique_series = sorted(set(class_to_series.values()))

    cache = _load_cache()
    api_key = os.getenv("FRED_API_KEY")

    series_results = {}  # series_id -> (data_dict, source_tag, cache_age, cache_fetched_on)

    for series_id in unique_series:
        cache_hit = _series_from_cache(cache, series_id, as_of_str, today)
        if cache_hit:
            data, age, fetched_on = cache_hit
            series_results[series_id] = (data, "fred_cache", age, fetched_on)
            continue

        if api_key:
            try:
                data = _series_from_fred(api_key, series_id, as_of_date, today)
                if data:
                    series_results[series_id] = (data, "fred_live", 0, today.isoformat())
                    continue
            except Exception:
                pass

        series_results[series_id] = (None, "hardcoded_fallback", None, None)

    # Persist any newly-fetched series into cache (merge with existing)
    live_series = {sid: r[0] for sid, r in series_results.items()
                   if r[1] == "fred_live" and r[0]}
    if live_series:
        merged_series = {}
        if cache and cache.get("as_of_date") == as_of_str and "series" in cache:
            merged_series.update(cache["series"])
        merged_series.update(live_series)
        _save_cache({
            "fetched_on": today.isoformat(),
            "as_of_date": as_of_str,
            "series": merged_series,
        })

    result = {}
    for cls, series_id in class_to_series.items():
        data, source, age, fetched_on = series_results[series_id]
        if data:
            multiplier = data["latest_cpi"] / data["as_of_cpi"]
            meta = {
                "series_id": series_id,
                "as_of_date": as_of_str,
                "as_of_cpi": data["as_of_cpi"],
                "as_of_cpi_actual_date": data.get("as_of_cpi_actual_date"),
                "latest_cpi_date": data["latest_date"],
                "latest_cpi": data["latest_cpi"],
            }
            if source == "fred_cache":
                meta["cache_fetched_on"] = fetched_on
                meta["cache_age_days"] = age
            result[cls] = (multiplier, source, meta)
        else:
            multiplier = _hardcoded_multiplier(as_of_date, today, fallback_annual_pct)
            meta = {
                "series_id": series_id,
                "as_of_date": as_of_str,
                "fallback_annual_pct": fallback_annual_pct,
                "years_elapsed": round((today - as_of_date).days / 365.25, 3),
            }
            result[cls] = (multiplier, "hardcoded_fallback", meta)

    return result
