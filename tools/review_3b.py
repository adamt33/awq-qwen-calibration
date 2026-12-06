"""Check the rounded 3B report. Optionally compare it with the original Colab JSON."""
import argparse
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/qwen_3b_search_budget_console.json"
LABELS = {"active_minutes": "Active minutes", "wikitext_ppl": "WikiText PPL",
          "biomedical_ppl": "Biomedical PPL", "piqa_norm_percent": "PIQA normalized (%)",
          "piqa_raw_percent": "PIQA raw (%)"}


def equal(a, b, tolerance, label):
    if not math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance + 1e-10):
        raise ValueError(f"{label}: {a} differs from {b}.")


def check_original(original, z):
    """Compare at the published precision, without assuming raw value = rounded value."""
    core, piqa = original["core"], original["piqa"]
    if (core["protocol"]["revision"] != "3aab1f1954e9cc14eb9509a215f9e5ca08227a9b"
            or set(core["per_seed"]) != set(z["per_seed"])):
        raise ValueError("Wrong checkpoint or seeds in the original report.")
    for arm, row in z["means_and_sample_sds"].items():
        for key, corpus in (("active_minutes","active_seconds"), ("wikitext_ppl","wikitext"),
                            ("biomedical_ppl","biomedical")):
            for i, stat in enumerate(["mean","sample_sd"]):
                raw = core["mean_and_sample_sd"][arm][corpus][stat]
                equal(raw / (60 if key == "active_minutes" else 1), row[key][i], .00005, arm + " " + key)
        for name, metric in (("piqa_norm_percent","acc_norm"), ("piqa_raw_percent","acc")):
            for i, stat in enumerate(["mean","sample_sd"]):
                equal(piqa["accuracy_percent"][metric][arm][stat], row[name][i], .0005, arm + " " + name)
    for seed, out in z["per_seed"].items():
        source = core["paired"][seed]
        equal(source["active_time_saved_pct"], out["active_time_saved_pct"], .005, "time " + seed)
        for dom in ("wikitext","biomedical"):
            equal(source["fixed_minus_full_ppl_percent"][dom], out[dom+"_ppl_change_pct"], .00005, dom + seed)
    equal(core["mean_paired_active_time_saved_pct"], z["paired_active_time_saved_pct"], .005, "mean time saved")
    for key in ("acc_norm","acc"):
        scored = piqa["fixed8_minus_full20"][key]
        equal(scored["mean_difference_pp"], z["piqa"][key]["mean_difference_pp"], .0005, key)
        for x, y in zip(scored["paired_95pct_question_interval_pp"], z["piqa"][key]["paired_95pct_question_interval_pp"]):
            equal(x,y,.0005,key + " interval")


def review(original_path=None):
    z = json.loads(SUMMARY.read_text())
    rows = z["means_and_sample_sds"]
    if set(z["per_seed"]) != {"42","123","456"}:
        raise ValueError("Expected all three paired calibration draws.")
    gains = [r["active_time_saved_pct"] for r in z["per_seed"].values()]
    if min(gains) <= 0:
        raise ValueError("Saving time on each draw does not match the report.")
    equal(statistics.mean(gains), z["paired_active_time_saved_pct"], .01, "rounded time savings")
    comparisons = [r[d+"_ppl_change_pct"] for r in z["per_seed"].values() for d in ("wikitext","biomedical")]
    if (sum(c <= z["ppl_increase_limit_pct"] for c in comparisons), len(comparisons)) != (
            z["ppl_pairs_passing"],z["ppl_pairs_tested"]):
        raise ValueError("Unexpected number of passing perplexity comparisons.")
    print("\nTable 4: Qwen2.5-3B, completed Colab output (rounded).")
    print(f"{'Measure':<22} {'Full 20':>17}    {'Fixed 8':>17}")
    for key, label in LABELS.items():
        prec = 3 if key.startswith("piqa") else 4
        a,b = (" +/- ".join(f"{x:.{prec}f}" for x in rows[arm][key]) for arm in ("full20","fixed8"))
        print(f"{label:<22} {a:>17}    {b:>17}")
    print(f"Mean paired active time saved: {z['paired_active_time_saved_pct']:.2f}%; "
          f"{z['ppl_pairs_passing']}/{len(comparisons)} comparisons met the 1% limit.")
    for name, metric in (("piqa_norm_percent","acc_norm"),("piqa_raw_percent","acc")):
        v = z["piqa"][metric]
        equal(rows["fixed8"][name][0]-rows["full20"][name][0], v["mean_difference_pp"], .0015, metric)
        lo,hi = v["paired_95pct_question_interval_pp"]
        print(f"{metric}: {v['mean_difference_pp']:+.3f} pp; reported paired 95% interval [{lo:+.3f}, {hi:+.3f}].")
    if original_path:
        check_original(json.loads(Path(original_path).read_text()), z)
        print("The original report agrees with the transcription to its printed precision.")
    else:
        print("3B checks use the printed values. Recomputing the intervals needs the original predictions.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--original", help="Optional path to the 3B search-budget comparison.json.")
    review(ap.parse_args().original)
