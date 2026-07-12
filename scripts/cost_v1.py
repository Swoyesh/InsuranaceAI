"""Stage 5 cost v1 — post-processing pass on severity_v1.py output.

For each pipeline JSON in the given directory:
  - Load rates from configs/cost_rates.json
  - Apply inflation adjustment (as_of_date -> today, annual_pct compounded)
  - Apply region multiplier
  - For each instance, compute estimated_cost_usd = base_rate[class] * severity_multiplier[severity] * inflation_factor * region_factor
  - Aggregate total_estimated_cost_usd per image
  - Write JSON back in place (or to --out-dir), with a cost_meta block documenting sources
"""

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cost.cpi import get_class_multipliers


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--json-dir",
        default="outputs/pipeline_demo",
        help="directory of *_instances.json from severity_v1.py",
    )
    p.add_argument("--rates", default="configs/cost_rates.json")
    p.add_argument(
        "--region",
        default="us_average",
        help="key into region_multipliers in the rates config",
    )
    p.add_argument(
        "--out-dir", default=None, help="if omitted, JSON files are updated in place"
    )
    return p.parse_args()


def build_rate_table(cfg, region, today):
    as_of = dt.date.fromisoformat(cfg["as_of_date"])
    region_factor = cfg["region_multipliers"][region]
    class_multipliers = get_class_multipliers(
        as_of, today, cfg["class_to_fred_series"], cfg["inflation_annual_pct"]
    )

    adjusted_base = {}
    class_inflation = {}
    for cls, base_rate in cfg["base_rates_usd"].items():
        mult, source, m = class_multipliers[cls]
        class_total = mult * region_factor
        adjusted_base[cls] = round(base_rate * class_total, 2)
        class_inflation[cls] = {
            "inflation_source": source,
            "inflation_factor": round(mult, 4),
            "total_factor": round(class_total, 4),
            "meta": m,
        }

    meta = {
        "fallback_annual_pct": cfg["inflation_annual_pct"],
        "as_of_date": cfg["as_of_date"],
        "computed_on": today.isoformat(),
        "years_elapsed": round((today - as_of).days / 365.25, 3),
        "region": region,
        "region_factor": region_factor,
        "class_inflation": class_inflation,
        "adjusted_base_rates_usd": adjusted_base,
    }
    return adjusted_base, cfg["severity_multipliers"], meta


def cost_for_instance(inst, adjusted_base, sev_multipliers):
    cls = inst.get("yolo_class")
    sev = inst.get("severity")
    base = adjusted_base.get(cls)
    if base is None:
        return None, True  # unknown class → uncertain
    sev_key = "null" if sev is None else str(int(sev))
    mult = sev_multipliers.get(sev_key)
    if mult is None:
        return None, True
    return round(base * mult, 2), sev is None


def main():
    args = parse_args()
    json_dir = Path(args.json_dir)
    out_dir = Path(args.out_dir) if args.out_dir else json_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.rates) as f:
        cfg = json.load(f)

    today = dt.date.today()
    adjusted_base, sev_multipliers, cost_meta = build_rate_table(
        cfg, args.region, today
    )

    json_files = sorted(json_dir.glob("*_instances.json"))
    print(f"found {len(json_files)} pipeline JSON files")
    print(f"region={args.region} ({cost_meta['region_factor']})  per-class inflation:")
    for cls, ci in cost_meta["class_inflation"].items():
        series_id = ci["meta"].get("series_id", "-")
        print(
            f"  {cls:14s} factor={ci['inflation_factor']} [{ci['inflation_source']}] series={series_id}"
        )
    print()

    for jp in json_files:
        with open(jp) as f:
            data = json.load(f)

        image_total = 0.0
        image_uncertain = False
        for inst in data["instances"]:
            cost, uncertain = cost_for_instance(inst, adjusted_base, sev_multipliers)
            inst["estimated_cost_usd"] = cost
            inst["cost_uncertain"] = uncertain
            if cost is not None:
                image_total += cost
            if uncertain:
                image_uncertain = True

        data["total_estimated_cost_usd"] = round(image_total, 2)
        data["cost_uncertain"] = image_uncertain
        data["cost_meta"] = cost_meta

        out_path = out_dir / jp.name
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)

        flag = " [UNCERTAIN]" if image_uncertain else ""
        n = data["instance_count"]
        print(
            f"  {jp.name}: {n} instances -> ${data['total_estimated_cost_usd']:,.2f}{flag}"
        )


if __name__ == "__main__":
    main()
