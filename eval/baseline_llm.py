"""LLM-alone baseline: ask Gemini to "make me a schedule", grade it with A's validator.

Default: Gemini sees only the brain dump, the same input our system gets. It names its own tasks;
the names are matched to the ground-truth ids (a long task done as one block is cut into its official
parts), and the schedule is graded against the ground truth.
--given-tasks: Gemini also gets the true task ids, durations and fixed events (scheduling only).

    python eval/baseline_llm.py [--given-tasks]
Writes results/baseline_llm[_given_tasks].csv (one row per violation) and ..._summary.csv.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
import symbolic  # noqa: E402

try:
    import optimize  # noqa: E402
except ImportError:
    optimize = None

RESULTS = ROOT / "results"


def _breakdown(problem, schedule, violations):
    """Cost and its weighted parts (B's cost function), only for valid schedules."""
    if optimize is None or violations:
        return {"cost": "", "switch_cost": "", "deep_pm_cost": "", "finish_cost": ""}
    parts = optimize.cost_breakdown(problem, schedule)
    return {"cost": round(parts["total"], 2),
            "switch_cost": round(parts["switches"] * optimize.W_SWITCH, 2),
            "deep_pm_cost": round(parts["deep_pm"] * optimize.W_DEEP_PM, 2),
            "finish_cost": round(parts["finish"] * optimize.W_FINISH, 2)}


def load_scenarios():
    paths = sorted((ROOT / "data" / "scenarios").glob("s*.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--given-tasks", action="store_true", help="also give Gemini the true task list")
    args = parser.parse_args()
    suffix = "_given_tasks" if args.given_tasks else ""
    RESULTS.mkdir(exist_ok=True)
    rows, summary = [], []
    for scenario in load_scenarios():
        if not scenario.get("brain_dump"):
            print(f"{scenario['id']}: no brain dump yet, run eval/make_scenarios.py first")
            continue
        try:
            answer = llm.llm_baseline(scenario["brain_dump"], scenario["problem"], args.given_tasks)
        except llm.QuotaExhausted as error:
            print(f"\nStopped at {scenario['id']}: {error}\nResults so far are saved; rerun later to finish.")
            break
        violations = symbolic.validate(scenario["problem"], answer["schedule"])
        for violation in violations:
            rows.append({"scenario": scenario["id"], "feasible": scenario["feasible"], "type": violation["type"],
                         "task_ids": " ".join(violation["task_ids"]), "message": violation["message"]})
        admitted = answer["feasible_claim"] is False
        summary.append({
            "scenario": scenario["id"],
            "feasible": scenario["feasible"],
            "infeasible_kind": scenario["infeasible_kind"] or "",
            "violations": len(violations),
            "llm_claims_feasible": answer["feasible_claim"],
            "admitted_impossible": admitted,
            **_breakdown(scenario["problem"], answer["schedule"], violations),
            "note": answer["note"],
        })
        verdict = f"{len(violations)} violations"
        if not scenario["feasible"]:
            verdict += ", admitted impossible" if admitted else ", claimed it fits"
        print(f"{scenario['id']}: {verdict}")

    with open(RESULTS / f"baseline_llm{suffix}.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ["scenario", "feasible", "type", "task_ids", "message"])
        writer.writeheader()
        writer.writerows(rows)
    with open(RESULTS / f"baseline_llm{suffix}_summary.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(summary[0]) if summary else ["scenario"])
        writer.writeheader()
        writer.writerows(summary)

    feasible = [s for s in summary if s["feasible"]]
    infeasible = [s for s in summary if not s["feasible"]]
    if feasible:
        bad = sum(s["violations"] > 0 for s in feasible)
        total = sum(s["violations"] for s in feasible)
        print(f"\nFeasible scenarios: {bad}/{len(feasible)} schedules break at least one rule "
              f"({total} violations, {total / len(feasible):.1f} per schedule).")
        by_type = Counter(row["type"] for row in rows if row["feasible"])
        print("By type:", ", ".join(f"{kind} {count}" for kind, count in by_type.most_common()))
    if infeasible:
        admitted = sum(s["admitted_impossible"] for s in infeasible)
        print(f"Impossible scenarios: the LLM admitted {admitted}/{len(infeasible)} were impossible.")


if __name__ == "__main__":
    main()
