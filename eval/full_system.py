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


def _read(name):
    path = RESULTS / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot(rows, violation_rows):
    """Grouped bars per violation type on feasible days, plus impossible days detected."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    llm_text, llm_text_summary = _read("baseline_llm.csv"), _read("baseline_llm_summary.csv")
    llm_given, llm_given_summary = _read("baseline_llm_given_tasks.csv"), _read("baseline_llm_given_tasks_summary.csv")
    if llm_text is None or llm_text_summary is None:
        print("No brain-dump-only baseline yet; run eval/baseline_llm.py to get the chart.")
        return

    series = [("LLM alone, from brain dump", Counter(r["type"] for r in llm_text if r["feasible"] == "True"), "#d9534f")]
    if llm_given is not None:
        series.append(("LLM alone, given task list",
                       Counter(r["type"] for r in llm_given if r["feasible"] == "True"), "#f0ad4e"))
    series.append(("Neuro-symbolic, from brain dump", Counter(r["type"] for r in violation_rows if r["feasible"]),
                   "#5cb85c"))
    types = [t for t in TYPES if any(counts[t] for _, counts, _ in series)] or ["overlap"]

    fig, (left, right) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [3, 1.2]})
    width = 0.8 / len(series)
    for k, (label, counts, color) in enumerate(series):
        xs = [i + (k - (len(series) - 1) / 2) * width for i in range(len(types))]
        bars = left.bar(xs, [counts[t] for t in types], width, label=f"{label} ({sum(counts.values())})", color=color)
        left.bar_label(bars, fontsize=10)
    if not any(sum(counts.values()) for _, counts, _ in series):
        left.set_ylim(0, 5)
        left.text(0.5, 0.5, "0 rules broken on all 16 feasible days, by every method",
                  transform=left.transAxes, ha="center", va="center", fontsize=15, color="#555")
    else:
        left.set_ylim(bottom=0)
    left.set_xticks(range(len(types)))
    left.set_xticklabels([t.replace("_", "\n") for t in types], fontsize=12)
    left.set_ylabel("violations over the 16 feasible days", fontsize=13)
    left.legend(fontsize=12)
    left.set_title("Rules broken, by type (lower is better)", fontsize=14)

    def detected(summary):
        return sum(r["admitted_impossible"] == "True" for r in summary if r["feasible"] == "False")

    names, values, colors = ["LLM alone\n(brain dump)"], [detected(llm_text_summary)], ["#d9534f"]
    if llm_given_summary is not None:
        names.append("LLM alone\n(task list)")
        values.append(detected(llm_given_summary))
        colors.append("#f0ad4e")
    names.append("Neuro-symbolic\n(brain dump)")
    values.append(sum(r.get("e2e_status") == "infeasible" for r in rows if not r["feasible"]))
    colors.append("#5cb85c")
    total = sum(not r["feasible"] for r in rows) or 4
    bars = right.bar(names, values, color=colors)
    right.bar_label(bars, labels=[f"{v}/{total}" for v in values], fontsize=12)
    right.set_ylim(0, total + 0.5)
    right.set_ylabel("impossible days recognised", fontsize=13)
    right.set_title("Says “impossible” when it is", fontsize=14)
    for axis in (left, right):
        axis.tick_params(labelsize=11)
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
