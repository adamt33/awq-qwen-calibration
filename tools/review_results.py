"""Read saved reports; standard library only. Run: python tools/review_results.py"""
import hashlib
import json
import math
import statistics as st
from pathlib import Path

results = Path(__file__).resolve().parents[1] / "results"
def load(name):
    return json.loads((results / (name + ".json")).read_text(encoding="utf-8"))
def check(ok, message):
    if not ok:
        raise SystemExit("CHECK FAILED: " + message)
def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)

entries = (results / "checksums.sha256").read_text().splitlines()
for entry in entries:
    expected, name = entry.split("  ", 1)
    check(hashlib.sha256((results/name).read_bytes()).hexdigest() == expected, name)
print(f"Verified {len(entries)} result-file checksums.")
print("\nQwen2.5-1.5B | saved matched-method summary | accuracy in %")
print("method  WikiText PPL   Biomedical PPL   PIQA normalized   PIQA raw")
for method, row in load("gptq_vs_awq")["summary"].items():
    nums = [row[k].get("fixed", row[k].get("mean")) for k in ("wikitext","biomedical","acc_norm","acc")]
    print(f"{method:<6} {nums[0]:>12.4f} {nums[1]:>16.4f} {nums[2]:>17.4f} {nums[3]:>10.4f}")
print("\nSearch budget | recomputed from three matched seeds")
s = load("search_budget")
check(not s["audit_flags"], "source report has audit flags")
seeds=("42","123","456")
check(set(s["per_seed"]) == set(seeds), "unexpected calibration seeds")
print("arm         active seconds   WikiText PPL   Biomedical PPL    time saved")
for arm in ("full20","uniform8","adaptive8"):
    rows = [s["per_seed"][seed][arm] for seed in seeds]
    values = {"active_calibration_seconds":[r["active_calibration_seconds"] for r in rows]}
    for corpus in ("wikitext","biomedical"):
        values[corpus] = [r["results"][corpus]["perplexity"] for r in rows]
    for metric, vals in values.items():
        saved = s["three_seed_stats"][arm][metric]
        check(close(st.mean(vals),saved["mean"]) and close(st.stdev(vals),saved["sample_sd"]), arm+" "+metric)
    t, w, b = [st.mean(values[k]) for k in ("active_calibration_seconds","wikitext","biomedical")]
    save=st.mean(100*(1-r["active_calibration_seconds"]/s["per_seed"][k]["full20"]["active_calibration_seconds"]) for k,r in zip(seeds,rows))
    print(f"{arm:<10} {t:>13.2f} {w:>14.5f} {b:>16.5f} {save:>11.2f}%")
print("\nTime saved is the mean within-seed reduction in active calibration time, not inference latency.")

p = load("piqa_search_budget_console")
original = load("piqa_search_budget") if (results/"piqa_search_budget.json").is_file() else None
if original:
    check(original["protocol"]["version"]=="search-budget-piqa-v1", "wrong PIQA report")
print("\nPIQA | completed Colab output, fixed 8 minus full 20")
for metric, row in p["metrics"].items():
    counts = row["by_seed"]
    check(set(counts)==set(seeds), metric+" seeds")
    nets = [counts[s]["wins"]-counts[s]["losses"] for s in seeds]
    check(nets==[counts[s]["net_correct"] for s in seeds], metric+" win/loss discrepancy")
    delta = 100*st.mean(nets)/p["n_questions"]
    check(abs(delta-row["mean_difference_pp"])<0.00051, metric+" rounded difference")
    lo,hi = row["paired_question_95pct_interval_pp"]
    if original:
        other = original["fixed8_minus_full20"][metric]
        for s in seeds:
            for key in ("wins","losses","net_correct"):
                check(other["by_seed"][s][key]==counts[s][key], metric+" original per-seed counts")
        for arm in ("uniform8","full20"):
            for key in ("mean_pct","sample_sd_pp"):
                check(abs(row[arm][key]-original["three_seed_scores"][arm][metric][key])<0.00051, metric+" original score")
        check(close(other["mean_difference_pp"],delta), metric+" original difference")
        check(all(abs(x-y)<0.00051 for x,y in zip([lo,hi],other["paired_question_95pct_interval_pp"])), metric+" original interval")
    print(f"{metric}: full20 {row['full20']['mean_pct']:.3f}% | fixed8 {row['uniform8']['mean_pct']:.3f}% | difference {delta:+.3f} pp; reported 95% interval [{lo:+.3f}, {hi:+.3f}]")
print("Paired differences checked from net correct answers. Intervals are reported from the run, not recomputed here.")

print("\nTable 2 | component ablation, WikiText / biomedical PPL")
ablation = load("component_ablation")
for method in ("rtn","scaling_only","clipping_only","full_awq"):
    scores=[]
    for domain in ("wikitext","biomedical"):
        v=ablation["statistics"][domain][method]
        scores.append(f"{v['mean']:.3f} +/- {v['sample_sd']:.3f}" if "mean" in v else f"{v['fixed_reference']:.3f}")
    print(f"{method:<14} {scores[0]:>16}   {scores[1]:>16}")
print("\nFigure 2 | mean test PPL after WikiText, mixed and biomedical calibration")
single, mixed = load("calibration_domains"), load("mixed_calibration")
for domain in ("wikitext","biomedical"):
    k=domain+"_perplexity"
    groups=([r[k] for r in single["runs"] if r["calibration_domain"]=="wikitext"],
            [r[k] for r in mixed["runs"]],
            [r[k] for r in single["runs"] if r["calibration_domain"]=="biomedical"])
    check(all(len(g)==3 for g in groups), "missing Figure 2 calibration draw")
    print(domain+": "+", ".join(f"{st.mean(g):.4f}" for g in groups))

from review_3b import review
review()
