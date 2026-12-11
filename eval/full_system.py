"""Run the full neuro-symbolic system on every scenario and draw the headline chart.

For each scenario:
  (a) brain dump -> extract -> plan, validated against the extracted problem (0 by construction),
  (b) the same schedule mapped onto ground-truth ids and validated against the ground truth
      (violations here come from extraction mistakes, an honest end-to-end number),
  (c) plan() on the ground-truth problem directly.

    python eval/full_system.py [--method sa]      # needs results/baseline_llm*.csv for the chart
Writes results/full_system.csv and results/violations.png.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import app  # noqa: E402
import llm  # noqa: E402
import symbolic  # noqa: E402
from extraction_accuracy import match_tasks  # noqa: E402

RESULTS = ROOT / "results"
TYPES = ["overlap", "missed_deadline", "broken_dependency", "outside_window", "outside_day",
         "missing_task", "duplicate_task", "unknown_task", "wrong_duration", "bad_format"]


def run(method: str):
    rows, violation_rows = [], []
    for path in sorted((ROOT / "data" / "scenarios").glob("s*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        truth = scenario["problem"]
        row = {"scenario": scenario["id"], "feasible": scenario["feasible"], "method": method}

        direct = app.plan(truth, method)
        row["truth_status"] = direct["status"]
        row["truth_violations"] = len(direct.get("violations", []))
        row["truth_violation_types"] = [v["type"] for v in direct.get("violations", [])]

        if not scenario.get("brain_dump"):
            rows.append(row)
            continue
        try:
            result = app.plan_from_text(scenario["brain_dump"], method)
        except llm.QuotaExhausted as error:
            print(f"\nStopped at {scenario['id']}: {error}\nResults so far are saved; rerun later to finish.")
            rows.append(row)
            break
        except llm.ExtractionError as error:
            row["e2e_status"] = "extraction_failed"
            row["error"] = str(error)
            rows.append(row)
            continue
        row["e2e_status"] = result["status"]
        row["said_impossible"] = result["status"] == "infeasible"
        if result["status"] == "ok":
            row["e2e_violations_vs_extracted"] = len(result["violations"])
            mapping = match_tasks(result["problem"]["tasks"], truth["tasks"])
            mapped = [{**entry, "task_id": mapping.get(entry["task_id"], f"x_{entry['task_id']}")}
                      for entry in result["schedule"]]
            against_truth = symbolic.validate(truth, mapped)
            row["e2e_violations_vs_truth"] = len(against_truth)
            for violation in against_truth:
                violation_rows.append({"scenario": scenario["id"], "feasible": scenario["feasible"],
                                       "type": violation["type"], "message": violation["message"]})
        else:
            row["reason"] = result["reason"]["message"]
        rows.append(row)
        print(f"{scenario['id']}: truth {row['truth_status']} ({row['truth_violations']} viol), "
              f"end-to-end {row['e2e_status']}"
              + (f" ({row.get('e2e_violations_vs_truth')} viol vs truth)" if result["status"] == "ok" else ""))

    RESULTS.mkdir(exist_ok=True)
    fields = ["scenario", "feasible", "method", "truth_status", "truth_violations", "e2e_status", "said_impossible",
              "e2e_violations_vs_extracted", "e2e_violations_vs_truth", "reason", "error"]
    with open(RESULTS / "full_system.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS / "full_system_violations.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["scenario", "feasible", "type", "message"])
        writer.writeheader()
        writer.writerows(violation_rows)
    return rows, violation_rows


def plot(rows, violation_rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    baseline_path = RESULTS / "baseline_llm.csv"
    summary_path = RESULTS / "baseline_llm_summary.csv"
    if not baseline_path.exists() or not summary_path.exists():
        print("No baseline results yet; run eval/baseline_llm.py to get the chart.")
        return
    with open(baseline_path, encoding="utf-8") as file:
        baseline = [r for r in csv.DictReader(file) if r["feasible"] == "True"]
    with open(summary_path, encoding="utf-8") as file:
        baseline_summary = list(csv.DictReader(file))

    llm_counts = Counter(r["type"] for r in baseline)
    ours_truth = Counter(t for row in rows if row["feasible"] for t in row["truth_violation_types"])
    ours_e2e = Counter(r["type"] for r in violation_rows if r["feasible"])
    types = [t for t in TYPES if llm_counts[t] or ours_e2e[t]] or ["overlap"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [3, 1]})
    x = range(len(types))
    width = 0.27
    left.bar([i - width for i in x], [llm_counts[t] for t in types], width, label="LLM alone", color="#d9534f")
    left.bar(list(x), [ours_e2e[t] for t in types], width, label="Neuro-symbolic, from text", color="#f0ad4e")
    left.bar([i + width for i in x], [ours_truth[t] for t in types], width, label="Neuro-symbolic, given tasks",
             color="#5cb85c")
    left.set_xticks(list(x))
    left.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=12)
    left.set_ylabel("violations (16 feasible scenarios)", fontsize=13)
    left.legend(fontsize=12)
    left.set_title("Constraint violations by type", fontsize=14)

    infeasible = [r for r in baseline_summary if r["feasible"] == "False"]
    llm_detected = sum(r["admitted_impossible"] == "True" for r in infeasible)
    ours_detected = sum(r["truth_status"] == "infeasible" for r in rows if not r["feasible"])
    right.bar(["LLM alone", "Neuro-symbolic"], [llm_detected, ours_detected], color=["#d9534f", "#5cb85c"])
    right.set_ylim(0, max(4, len(infeasible)))
    right.set_ylabel(f"impossible days detected (of {len(infeasible) or 4})", fontsize=13)
    right.set_title("Says “impossible” when it is", fontsize=14)
    for axis in (left, right):
        axis.tick_params(labelsize=12)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Constraint violations: LLM alone vs. neuro-symbolic", fontsize=17, weight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS / "violations.png", dpi=160)
    print(f"Saved {RESULTS / 'violations.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="sa", choices=list(app.METHODS))
    args = parser.parse_args()
    rows, violation_rows = run(args.method)
    plot(rows, violation_rows)


if __name__ == "__main__":
    main()
