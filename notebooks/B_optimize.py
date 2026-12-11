"""Person B: optimization demo.

Runs ``optimize.py`` on one day: the CSP's first solution, then hill climbing, simulated
annealing and ant colony optimization, their convergence, and re-planning after a meeting
runs over.

It uses ``data/examples/example3.json`` (the work day, where batching emails and admin
matters) when that file exists, and a built-in work day of the same shape until then.

    python notebooks/B_optimize.py             # from the repo root
    python notebooks/B_optimize.py --no-plot   # skip the convergence chart

The ``# %%`` markers split the file into cells, so VS Code or PyCharm can also run it cell
by cell. The tests are separate: ``python -m pytest -q tests/test_optimize.py``.
"""

# %% Setup
import json
import subprocess
import sys
from pathlib import Path

try:
    ROOT = Path(__file__).resolve().parents[1]
except NameError:  # run cell by cell, where __file__ is not defined
    ROOT = Path.cwd() if (Path.cwd() / "optimize.py").exists() else Path.cwd().parent
missing = [name for name in ("symbolic.py", "optimize.py") if not (ROOT / name).exists()]
if missing:
    raise FileNotFoundError(f"{missing} not found in {ROOT}: run this from the repo")
sys.path.insert(0, str(ROOT))

import optimize  # noqa: E402
import symbolic  # noqa: E402

print("optimize.py weights:", dict(W_SWITCH=optimize.W_SWITCH, W_DEEP_PM=optimize.W_DEEP_PM,
                                   W_FINISH=optimize.W_FINISH, W_MOVE=optimize.W_MOVE))


# %% The day to plan
def task(task_id, name, minutes, context, deep=False, depends_on=(), deadline=None):
    return {"id": task_id, "name": name, "duration_min": minutes, "deadline": deadline, "window": None,
            "depends_on": list(depends_on), "deep": deep, "context": context, "parent": None}


BUILT_IN = {
    "day": {"start": "08:00", "end": "22:00"},
    "fixed_events": [{"id": "e1", "name": "Standup", "start": "09:00", "end": "09:30"},
                     {"id": "e2", "name": "Team lunch", "start": "12:00", "end": "13:00"},
                     {"id": "e3", "name": "Client call", "start": "16:00", "end": "17:00"}],
    "tasks": [
        task("t1", "Fix the login bug", 120, "coding", True),
        task("t2", "Write tests for the login fix", 60, "coding", True, ["t1"]),
        task("t3", "Review a teammate's pull request", 60, "coding", True),
        task("t4", "Reply to the client", 30, "email"),
        task("t5", "Answer HR about leave", 30, "email"),
        task("t6", "Clear the inbox", 30, "email"),
        task("t7", "Email the release notes", 30, "email", depends_on=["t2"]),
        task("t8", "Submit expense report", 30, "admin"),
        task("t9", "Book conference flights", 30, "admin"),
        task("t10", "Update the timesheet", 30, "admin", deadline="17:00"),
        task("t11", "Plan tomorrow", 30, "admin"),
    ],
}

path = ROOT / "data" / "examples" / "example3.json"
if path.exists():
    problem = json.loads(path.read_text(encoding="utf-8"))
    print("Using", path.relative_to(ROOT))
else:
    problem = BUILT_IN
    print("data/examples/example3.json is not in the repo yet: using the built-in work day")
print(len(problem["tasks"]), "tasks,", len(problem["fixed_events"]), "fixed events")


# %% CSP first solution vs. the three optimizers
def show(schedule, problem, moved=()):
    names = {t["id"]: t for t in problem["tasks"]}
    rows = [(e["start"], e["end"], "busy", "", e["name"]) for e in problem["fixed_events"]]
    rows += [(s["start"], s["end"], names[s["task_id"]]["context"], "deep" if names[s["task_id"]]["deep"] else "",
              names[s["task_id"]]["name"] + ("   <- moved" if s["task_id"] in moved else "")) for s in schedule]
    for start, end, context, deep, name in sorted(rows):
        print(f"  {start}-{end}  {context:<9} {deep:<4} {name}")


csp = symbolic.solve_csp(problem)
assert csp["status"] == "ok", csp
csp_order = [e["task_id"] for e in csp["schedule"]]
results = {"CSP (first solution)": {**csp, "cost": optimize.cost(problem, csp["schedule"])}}
results["Hill climbing"] = optimize.hill_climb(problem, seed=0, init_order=csp_order)
results["Simulated annealing"] = optimize.simulated_annealing(problem, seed=0, init_order=csp_order)
results["Ant colony"] = optimize.ant_colony(problem, seed=0)

print(f"\n{'method':<22} {'switches':>8} {'deep_pm':>8} {'finish h':>9} {'total':>7} {'valid':>6} {'ms':>8}")
for name, result in results.items():
    b = optimize.cost_breakdown(problem, result["schedule"])
    valid = symbolic.validate(problem, result["schedule"]) == []
    print(f"{name:<22} {b['switches']:>8} {b['deep_pm']:>8} {b['finish']:>9} {b['total']:>7} {str(valid):>6} "
          f"{1000 * result['runtime_s']:>8.1f}")
best = min(results, key=lambda name: results[name]["cost"])
print("\nCSP first solution:")
show(csp["schedule"], problem)
print(f"\nBest ({best}):")
show(results[best]["schedule"], problem)


# %% Convergence chart
if "--no-plot" in sys.argv:
    print("\nSkipping the convergence chart (--no-plot)")
else:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print("\nmatplotlib is not installed: skipping the convergence chart (pip install matplotlib)")
    if plt is not None:
        colors = {"Hill climbing": "#257de0", "Simulated annealing": "#f47230", "Ant colony": "#00b894"}
        steps = {"Hill climbing": "restart starts + improving swaps", "Simulated annealing": "iteration",
                 "Ant colony": "iteration"}
        fig, panels = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
        for ax, name in zip(panels, colors):
            ax.plot(results[name]["history"], color=colors[name], linewidth=2.5)
            ax.axhline(results["CSP (first solution)"]["cost"], color="#8a8a8a", linewidth=2)
            ax.set_title(name, loc="left", fontweight="bold")
            ax.set_xlabel(steps[name])
            ax.grid(axis="y", color="#e7e7e7")
            ax.spines[["top", "right"]].set_visible(False)
        panels[0].set_ylabel("best cost so far")
        fig.suptitle("Convergence on this day (gray line = CSP first solution)", x=0.01, ha="left")
        fig.tight_layout()
        plt.show()


# %% Re-planning: a meeting runs 30 minutes over
# `now` is the moment the meeting really ends, and the overrun becomes a new busy block.
# Tasks that already happened stay frozen; only what the overrun displaced moves.
plan = results["Simulated annealing"]
meeting = max((e for e in problem["fixed_events"] if e["end"] <= "20:00"), key=lambda e: e["end"])
over = symbolic.to_time(symbolic.to_slot(meeting["end"]) + 1)
change = {"now": over, "done": [],
          "new_events": [{"id": "e9", "name": meeting["name"] + " overran", "start": meeting["end"], "end": over}]}
print(f'\n"My {meeting["name"].lower()} ran until {over}"  ->  change = {change}')
replanned = optimize.replan(problem, plan["schedule"], change, seed=0)
print("status:", replanned["status"])
if replanned["status"] == "ok":
    print("frozen:", replanned["frozen"])
    print("moved: ", replanned["moved"])
    print("violations:", replanned["violations"])
    show(replanned["schedule"], replanned["problem"], replanned["moved"])
else:
    print(replanned["reason"]["message"])


# %% Benchmark
# The full run needs Person C's data/scenarios/s01-s20.json. --quick uses 3 seeds; drop it
# for the final 20-seed run (about a minute).
if list((ROOT / "data" / "scenarios").glob("*.json")):
    subprocess.run([sys.executable, "eval/bench_optimizers.py", "--quick"], cwd=ROOT, check=True)
else:
    print("\nNo scenarios yet; try:  python eval/bench_optimizers.py --quick --scenarios data/examples --out /tmp/bench")
