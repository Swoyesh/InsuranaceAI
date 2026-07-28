"""Stage 5 cost v1.3 — post-processing pass on severity_v1.py output.

For each pipeline JSON in the given directory:
  - Load rates from configs/cost_rates.json
  - Apply inflation adjustment (as_of_date -> today, annual_pct compounded)
  - Apply region multiplier
  - For each instance, compute estimated_cost_usd = base_rate[class] * severity_multiplier[severity] * inflation_factor * region_factor
  - Aggregate total_estimated_cost_usd per image
  - v1.3: attach ±k confidence band scaled by pipeline uncertainty signals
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
    p.add_argument(
        "--combined-json", default=None,
        help="if set, process a single combined multi-photo JSON at this path "
             "(dedup by (panel_group_id, yolo_class) naturally spans images)",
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


def stage4_dedup(instances):
    """Give Stage 4 a causal role in cost: within each panel_group, if the same
    yolo_class is detected more than once, treat the redundant detections as the
    same underlying damage and keep only the highest-confidence one. Detections
    with different classes on the same panel remain (distinct damage types on
    one panel — e.g., dent + paint scratch + broken lamp — are separately priced
    by real body shops).

    This also generalises to the multi-photo case (same damage photographed from
    multiple angles produces high-cosine embeddings → Stage 4 clusters them →
    dedup keeps a single representative cost instead of N-times-counting).

    Returns a set of active instance indices (kept for cost) and a log of
    dropped indices with reason.
    """
    best_by_key = {}  # (panel_group_id, yolo_class) -> instance index
    drop_log = []

    for i, inst in enumerate(instances):
        pg = inst.get("panel_group_id")
        cls = inst.get("yolo_class")
        conf = inst.get("yolo_conf", 0.0) or 0.0
        if pg is None or cls is None:
            best_by_key[("__solo__", i)] = i  # keep as-is if no grouping info
            continue
        key = (pg, cls)
        if key not in best_by_key:
            best_by_key[key] = i
            continue
        prev_idx = best_by_key[key]
        prev_conf = instances[prev_idx].get("yolo_conf", 0.0) or 0.0
        if conf > prev_conf:
            drop_log.append({
                "dropped_index": prev_idx,
                "dropped_class": cls,
                "kept_index": i,
                "panel_group_id": pg,
                "reason": f"lower yolo_conf ({prev_conf:.2f}) than detection {i} ({conf:.2f}) on same panel and class",
            })
            best_by_key[key] = i
        else:
            drop_log.append({
                "dropped_index": i,
                "dropped_class": cls,
                "kept_index": prev_idx,
                "panel_group_id": pg,
                "reason": f"lower yolo_conf ({conf:.2f}) than detection {prev_idx} ({prev_conf:.2f}) on same panel and class",
            })

    active_indices = set(best_by_key.values())
    return active_indices, drop_log


def compute_compound_multiplier(instances):
    """Body-shop reality: severe damage on 2+ panels costs more than the sum of parts.

    Extra work not captured by per-instance rates: paint blending into adjacent
    panels, frame/structural alignment, hidden damage supplements, ADAS recalibration.
    We count unique panel groups (not raw detections) containing at least one
    severity-4 instance, so duplicate/split detections on the same panel don't
    inflate the trigger.

    Magnitudes are conservative gut estimates; real-world multipliers for
    catastrophic multi-panel damage can go higher.
    """
    severe_panel_groups = set()
    for inst in instances:
        sev = inst.get("severity")
        try:
            sev_int = int(sev) if sev is not None else None
        except (TypeError, ValueError):
            sev_int = None
        if sev_int == 4:
            pg = inst.get("panel_group_id")
            if pg is not None:
                severe_panel_groups.add(pg)

    n = len(severe_panel_groups)
    if n >= 3:
        multiplier = 1.5
    elif n == 2:
        multiplier = 1.2
    else:
        multiplier = 1.0

    return multiplier, {
        "multiplier": multiplier,
        "severe_panel_group_count": n,
        "severe_panel_group_ids": sorted(severe_panel_groups),
        "rule": "2 severe panel groups -> x1.2, 3+ -> x1.5, else x1.0",
        "trigger_severity": 4,
    }


def compute_uncertainty_k(data, cost_meta):
    """k in [0.05, 0.40]. Bands = total * (1 ± k)."""
    instances = data.get("instances", [])
    n = len(instances)
    if n == 0:
        return 0.05, {"k_final": 0.05, "note": "no instances"}

    frac_image_area = 1.0 if data.get("severity_denominator") == "image_area" else 0.0

    probs = [inst.get("stage1_prob", 1.0) for inst in instances]
    avg_prob = sum(probs) / len(probs)

    def _disagrees(inst):
        s, y = inst.get("stage1_class"), inst.get("yolo_class")
        return s is not None and y is not None and s != y

    disagree_rate = sum(_disagrees(i) for i in instances) / n

    class_infl = cost_meta.get("class_inflation", {})
    non_live = sum(
        1
        for inst in instances
        if class_infl.get(inst.get("yolo_class"), {}).get("inflation_source")
        != "fred_live"
    )
    non_live_rate = non_live / n

    k_raw = (
        0.05
        + 0.15 * frac_image_area
        + 0.10 * (1.0 - avg_prob)
        + 0.10 * disagree_rate
        + 0.05 * non_live_rate
    )
    k = min(k_raw, 0.40)

    breakdown = {
        "k_final": round(k, 4),
        "k_raw": round(k_raw, 4),
        "capped_at": 0.40,
        "terms": {
            "baseline": 0.05,
            "image_area_fraction": round(frac_image_area, 4),
            "avg_stage1_uncertainty": round(1.0 - avg_prob, 4),
            "yolo_stage1_disagreement_rate": round(disagree_rate, 4),
            "non_fred_live_inflation_rate": round(non_live_rate, 4),
        },
    }
    return k, breakdown


def process_data(data, adjusted_base, sev_multipliers, cost_meta):
    """Cost + dedup + compound multiplier on one JSON payload (single-image or
    combined multi-photo). Mutates and returns `data`."""
    active_indices, drop_log = stage4_dedup(data["instances"])

    image_total = 0.0
    image_uncertain = False
    for i, inst in enumerate(data["instances"]):
        cost, uncertain = cost_for_instance(inst, adjusted_base, sev_multipliers)
        inst["estimated_cost_usd"] = cost
        inst["cost_uncertain"] = uncertain
        counted = i in active_indices
        inst["counted_in_total"] = counted
        if counted and cost is not None:
            image_total += cost
        if counted and uncertain:
            image_uncertain = True

    # Compound multiplier ignores dropped duplicates
    active_instances = [data["instances"][i] for i in active_indices]
    compound_mult, compound_meta = compute_compound_multiplier(active_instances)
    adjusted_total = image_total * compound_mult

    data["stage4_dedup"] = {
        "kept_count": len(active_indices),
        "dropped_count": len(drop_log),
        "dropped": drop_log,
        "rule": "within each panel_group, keep highest-confidence detection per yolo_class",
    }
    data["base_estimated_cost_usd"] = round(image_total, 2)
    data["compound_damage"] = compound_meta
    data["total_estimated_cost_usd"] = round(adjusted_total, 2)
    data["cost_uncertain"] = image_uncertain
    data["cost_meta"] = cost_meta

    k, uncertainty = compute_uncertainty_k(data, cost_meta)
    data["total_cost_low_usd"] = round(adjusted_total * (1 - k), 2)
    data["total_cost_high_usd"] = round(adjusted_total * (1 + k), 2)
    data["cost_uncertainty"] = uncertainty

    return data, k, compound_mult, compound_meta, image_uncertain


def main():
    args = parse_args()

    with open(args.rates) as f:
        cfg = json.load(f)

    today = dt.date.today()
    adjusted_base, sev_multipliers, cost_meta = build_rate_table(
        cfg, args.region, today
    )

    print(f"region={args.region} ({cost_meta['region_factor']})  per-class inflation:")
    for cls, ci in cost_meta["class_inflation"].items():
        series_id = ci["meta"].get("series_id", "-")
        print(
            f"  {cls:14s} factor={ci['inflation_factor']} [{ci['inflation_source']}] series={series_id}"
        )
    print()

    if args.combined_json is not None:
        combined_path = Path(args.combined_json)
        with open(combined_path) as f:
            data = json.load(f)

        data, k, compound_mult, compound_meta, image_uncertain = process_data(
            data, adjusted_base, sev_multipliers, cost_meta
        )

        with open(combined_path, "w") as f:
            json.dump(data, f, indent=2)

        flag = " [UNCERTAIN]" if image_uncertain else ""
        mult_tag = (
            f" [compound x{compound_mult} on {compound_meta['severe_panel_group_count']} panels]"
            if compound_mult > 1.0
            else ""
        )
        dedup = data.get("stage4_dedup", {})
        dedup_tag = f" [dedup dropped {dedup.get('dropped_count', 0)}]" if dedup.get("dropped_count") else ""
        n = data.get("instance_count", 0)
        n_img = data.get("image_count", 1)
        print(
            f"  combined ({n_img} img, {n} instances) -> ${data['total_estimated_cost_usd']:,.2f} "
            f"(±{k*100:.1f}%: ${data['total_cost_low_usd']:,.2f} - ${data['total_cost_high_usd']:,.2f})"
            f"{flag}{mult_tag}{dedup_tag}"
        )
        return

    json_dir = Path(args.json_dir)
    out_dir = Path(args.out_dir) if args.out_dir else json_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(json_dir.glob("*_instances.json"))
    print(f"found {len(json_files)} pipeline JSON files")

    for jp in json_files:
        with open(jp) as f:
            data = json.load(f)

        data, k, compound_mult, compound_meta, image_uncertain = process_data(
            data, adjusted_base, sev_multipliers, cost_meta
        )

        out_path = out_dir / jp.name
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)

        flag = " [UNCERTAIN]" if image_uncertain else ""
        mult_tag = (
            f" [compound x{compound_mult} on {compound_meta['severe_panel_group_count']} panels]"
            if compound_mult > 1.0
            else ""
        )
        dedup = data.get("stage4_dedup", {})
        dedup_tag = f" [dedup dropped {dedup.get('dropped_count', 0)}]" if dedup.get("dropped_count") else ""
        n = data["instance_count"]
        print(
            f"  {jp.name}: {n} instances -> ${data['total_estimated_cost_usd']:,.2f} "
            f"(±{k*100:.1f}%: ${data['total_cost_low_usd']:,.2f} - ${data['total_cost_high_usd']:,.2f})"
            f"{flag}{mult_tag}{dedup_tag}"
        )


if __name__ == "__main__":
    main()
