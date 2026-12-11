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
            if not against_truth:
                parts = app.optimize.cost_breakdown(truth, mapped)
                row.update(e2e_cost=round(parts["total"], 2),
                           e2e_switch_cost=round(parts["switches"] * app.optimize.W_SWITCH, 2),
                           e2e_deep_pm_cost=round(parts["deep_pm"] * app.optimize.W_DEEP_PM, 2),
                           e2e_finish_cost=round(parts["finish"] * app.optimize.W_FINISH, 2))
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
              "e2e_violations_vs_extracted", "e2e_violations_vs_truth", "e2e_cost", "e2e_switch_cost",
              "e2e_deep_pm_cost", "e2e_finish_cost", "reason", "error"]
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



LLM_COLOR, OURS_COLOR = "#257de0", "#f47230"  # reference categorical slots 1-2, validated as a pair
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def plot_headline(rows):
    """Headline chart: same correctness, better days. Saved as results/headline.png (16:9, for the video)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    llm = {r["scenario"]: r for r in _read("baseline_llm_summary.csv") or []}
    days = [r for r in rows if r["feasible"] and r.get("e2e_cost") not in (None, "")
            and llm.get(r["scenario"], {}).get("cost")]
    if not days:
        print("Missing baseline or full-system costs; run baseline_llm.py and full_system.py first.")
        return
    days.sort(key=lambda r: float(llm[r["scenario"]]["cost"]) - float(r["e2e_cost"]))
    llm_cost = [float(llm[r["scenario"]]["cost"]) for r in days]
    our_cost = [float(r["e2e_cost"]) for r in days]
    n = len(days)

    plt.rcParams.update({"font.size": 13, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "axes.edgecolor": GRID})
    fig = plt.figure(figsize=(16, 9), dpi=120)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], height_ratios=[1.25, 1], hspace=0.45, wspace=0.22,
                            left=0.06, right=0.98, top=0.84, bottom=0.14)
    ax_days, ax_parts, ax_rules = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])

    # 1) cost per day, as dumbbells
    ys = range(n)
    for y, a, b in zip(ys, llm_cost, our_cost):
        ax_days.plot([b, a], [y, y], color="#c8c8c8", linewidth=2, zorder=1)
    ax_days.scatter(llm_cost, ys, s=230, facecolor="none", edgecolor=LLM_COLOR, marker="o", zorder=2,
                    linewidth=2.5, label="Gemini alone")
    ax_days.scatter(our_cost, ys, s=110, color=OURS_COLOR, marker="D", zorder=3, edgecolor="white", linewidth=2,
                    label="Our system")
    ax_days.set_yticks(list(ys))
    ax_days.set_yticklabels([r["scenario"] for r in days])
    ax_days.set_xlabel("schedule cost (lower is better)")
    ax_days.set_title(f"Cost of each feasible test day (n = {n}): mean {sum(llm_cost) / n:.1f} vs. "
                      f"{sum(our_cost) / n:.1f}", loc="left", fontsize=15, weight="bold", pad=30)
    ax_days.grid(axis="x", color=GRID, linewidth=1)
    ax_days.set_axisbelow(True)
    ax_days.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=12,
                   borderaxespad=0.2, handletextpad=0.3, columnspacing=1.2)
    better = sum(b < a - 1e-9 for a, b in zip(llm_cost, our_cost))
    worse = sum(b > a + 1e-9 for a, b in zip(llm_cost, our_cost))
    ax_days.text(0, 1.012, f"Ours lower on {better} days · equal on {n - better - worse} · higher on {worse}",
                 transform=ax_days.transAxes, color=INK_2, fontsize=12, va="bottom")

    # 2) where the cost comes from (weighted parts, so they add up to the total)
    labels = ["context switches", "deep work\nafter noon", "finishing time"]
    keys = [("switch_cost", "e2e_switch_cost"), ("deep_pm_cost", "e2e_deep_pm_cost"), ("finish_cost", "e2e_finish_cost")]
    llm_parts = [sum(float(llm[r["scenario"]][k]) for r in days) / n for k, _ in keys]
    our_parts = [sum(float(r[k]) for r in days) / n for _, k in keys]
    width = 0.36
    xs = range(len(labels))
    for offset, values, color, name in [(-width / 2 - 0.01, llm_parts, LLM_COLOR, "Gemini alone"),
                                        (width / 2 + 0.01, our_parts, OURS_COLOR, "Our system")]:
        bars = ax_parts.bar([x + offset for x in xs], values, width, color=color, label=name)
        ax_parts.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, fontsize=12, color=INK)
    ax_parts.set_xticks(list(xs))
    ax_parts.set_xticklabels(labels, color=INK)
    ax_parts.set_ylabel("mean cost points")
    ax_parts.set_ylim(0, max(llm_parts + our_parts) * 1.45)
    ax_parts.set_title("Where the cost comes from", loc="left", fontsize=15, weight="bold")
    ax_parts.grid(axis="y", color=GRID, linewidth=1)
    ax_parts.set_axisbelow(True)
    ax_parts.legend(frameon=False, fontsize=12, loc="upper center", ncol=2)

    # 3) hard rules: both sides tie, so a small table says it better than empty bars
    impossible = [r for r in rows if not r["feasible"]]
    llm_broken = sum(int(r["violations"]) for r in llm.values() if r["feasible"] == "True")
    our_broken = sum(int(r.get("e2e_violations_vs_truth") or 0) for r in rows if r["feasible"])
    llm_caught = sum(r["admitted_impossible"] == "True" for r in llm.values() if r["feasible"] == "False")
    our_caught = sum(r.get("e2e_status") == "infeasible" for r in impossible)
    table = [["", "Gemini alone", "Our system"],
             [f"Rules broken ({n} days)", str(llm_broken), str(our_broken)],
             [f"Impossible days recognised", f"{llm_caught} / {len(impossible)}", f"{our_caught} / {len(impossible)}"],
             ["Validity", "not guaranteed", "built in (CSP)"]]
    ax_rules.axis("off")
    ax_rules.set_title("Hard rules", loc="left", fontsize=15, weight="bold")
    for i, row in enumerate(table):
        y = 0.86 - i * 0.24
        for j, (cell, x) in enumerate(zip(row, (0.0, 0.55, 0.79))):
            bold = i == 0 or j == 0
            color = INK if j == 0 or i > 0 else (LLM_COLOR if j == 1 else "#c4521a")
            ax_rules.text(x, y, cell, transform=ax_rules.transAxes, fontsize=12,
                          weight="bold" if bold else "normal", color=color, va="center")
        if i < len(table) - 1:
            ax_rules.plot([0, 1], [y - 0.12] * 2, transform=ax_rules.transAxes, color=GRID, linewidth=1)

    fig.suptitle("Gemini alone vs. our neuro-symbolic planner on 20 generated test days", x=0.06, ha="left",
                 fontsize=20, weight="bold")
    fig.text(0.06, 0.915, "Both start from the same brain dump. Same hard-rule results; our schedules cost less "
             "on average.",
             fontsize=14, color=INK_2)
    fig.text(0.06, 0.025, "Cost = 1 per context switch + 2 per deep-work task starting after 12:00 + 0.5 per hour "
             "until the last task ends (B's cost function), scored on the ground-truth labels.\n"
             "LLM: gemini-3.5-flash, temperature 0. Our system: Gemini extraction + CSP + simulated annealing. "
             "16 feasible + 4 impossible generated days, 8-13 tasks each.", fontsize=11, color=INK_2, linespacing=1.5)
    fig.savefig(RESULTS / "headline.png")
    plt.close(fig)
    print(f"Saved {RESULTS / 'headline.png'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", default="sa", choices=list(app.METHODS))
    args = parser.parse_args()
    rows, violation_rows = run(args.method)
    plot(rows, violation_rows)
    plot_headline(rows)


if __name__ == "__main__":
    main()
