"""Benchmark the optimizers on the ground-truth scenarios (Person B).

For every scenario's ground-truth ``problem``: solve the CSP once, then run hill climbing,
simulated annealing and ant colony optimization for each seed. Hill climbing and simulated
annealing are handed the CSP's order, as ``app.plan`` does; ant colony has no such parameter
and solves the CSP again itself (a fraction of a millisecond). Writes
``results/bench_optimizers.csv`` after every scenario, prints mean +- std per method, and
draws ``results/opt_cost.png``, ``results/opt_runtime.png`` and ``results/opt_convergence.png``.

    python eval/bench_optimizers.py            # 20 seeds (about a minute)
    python eval/bench_optimizers.py --quick    # 3 seeds, for testing

``--scenarios DIR`` also accepts a folder of plain Problem JSON files (e.g. data/examples).
"""

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import optimize  # noqa: E402
import symbolic  # noqa: E402


METHODS = {
    "hc": ("Hill climbing", optimize.hill_climb),
    "sa": ("Simulated annealing", optimize.simulated_annealing),
    "aco": ("Ant colony", optimize.ant_colony),
}
LABELS = {"csp": "CSP (first solution)", **{key: label for key, (label, _) in METHODS.items()}}
FIELDS = ["scenario", "feasible", "seed", "method", "status", "cost", "runtime_s", "valid", "csp_cost", "reason"]

# Chart colors: categorical slots 1-3 of the team palette for the optimizers (checked for
# color-vision deficiency, all pairs), gray for the CSP reference. Method names are always
# printed on the axes, so color never carries identity alone.
COLORS = {"csp": "#8a8a8a", "hc": "#257de0", "sa": "#f47230", "aco": "#00b894"}
INK, INK_SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def load_scenarios(folder: Path) -> list[dict]:
    """Scenario files (with "problem") or plain Problem JSON files, sorted by file name."""
    scenarios = []
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "problem" in data:
            feasible = data.get("feasible")
            scenarios.append({"id": data.get("id", path.stem), "problem": data["problem"],
                              "feasible": feasible if isinstance(feasible, bool) else None})
        elif "tasks" in data:
            scenarios.append({"id": path.stem, "feasible": None, "problem": data})
    return scenarios


def make_row(scenario: dict, seed, method: str, result: dict, runtime: float, csp_cost) -> dict:
    problem = scenario["problem"]
    ok = result["status"] == "ok"
    feasible = scenario["feasible"]
    return {
        "scenario": scenario["id"],
        "feasible": "" if feasible is None else feasible,
        "seed": seed,
        "method": method,
        "status": result["status"],
        "cost": optimize.cost(problem, result["schedule"]) if ok else "",
        "runtime_s": round(runtime, 6),
        "valid": symbolic.validate(problem, result["schedule"]) == [] if ok else "",
        "csp_cost": "" if csp_cost is None else csp_cost,
        "reason": "" if ok else result["reason"]["type"],
    }


def run_benchmark(scenarios: list[dict], seeds: list[int], csv_path: Path | None = None) -> tuple[list[dict], dict]:
    """All rows, plus each method's best-cost histories divided by the CSP cost.

    With ``csv_path`` the rows so far are saved after every scenario, so a late failure
    cannot lose the finished ones.
    """
    rows = []
    histories = {key: [] for key in METHODS}
    for scenario in scenarios:
        problem = scenario["problem"]
        clock = time.perf_counter()
        started = time.perf_counter()
        csp = symbolic.solve_csp(problem)
        csp_runtime = time.perf_counter() - started
        csp_ok = csp["status"] == "ok"
        csp_cost = optimize.cost(problem, csp["schedule"]) if csp_ok else None
        rows.append(make_row(scenario, "", "csp", csp, csp_runtime, csp_cost))
        csp_order = [entry["task_id"] for entry in csp["schedule"]] if csp_ok else None
        best = {}
        for seed in seeds:
            for key, (_, optimizer) in METHODS.items():
                options = {"init_order": csp_order} if key in ("hc", "sa") else {}
                started = time.perf_counter()
                result = optimizer(problem, seed=seed, **options)
                runtime = time.perf_counter() - started
                row = make_row(scenario, seed, key, result, runtime, csp_cost)
                rows.append(row)
                if row["cost"] != "":
                    best[key] = min(best.get(key, row["cost"]), row["cost"])
                    if csp_cost:
                        histories[key].append([value / csp_cost for value in result["history"]])
        if csv_path is not None:
            write_csv(rows, csv_path)
        label = {True: "feasible", False: "infeasible"}.get(scenario["feasible"], "unlabelled")
        found = " ".join(f"{key} {best[key]:.2f}" for key in METHODS if key in best)
        summary = f"csp {csp_cost:.2f} | best {found}" if csp_ok else f"infeasible: {csp['reason']['type']}"
        print(f"{scenario['id']:>16}  {label:<10}  {summary}  ({time.perf_counter() - clock:.1f}s)", flush=True)
    return rows, histories


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values: list[float], digits: int = 3) -> str:
    if not values:
        return "-"
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.{digits}f} +- {spread:.{digits}f}"


def print_summary(rows: list[dict]) -> None:
    print()
    print(f"{'method':<22} {'runs':>5} {'valid':>6} {'cost (mean +- std)':>19} {'vs CSP':>8} "
          f"{'beats CSP':>10} {'runtime ms (mean +- std)':>25}")
    for key in ["csp", *METHODS]:
        ok = [row for row in rows if row["method"] == key and row["status"] == "ok"]
        costs = [row["cost"] for row in ok]
        ratios = [row["cost"] / row["csp_cost"] - 1 for row in ok if row["csp_cost"]]
        beats = [row["cost"] < row["csp_cost"] for row in ok if row["csp_cost"] != ""]
        runtimes = [1000 * row["runtime_s"] for row in ok]  # the same runs as the cost column and the chart
        valid = sum(row["valid"] is True for row in ok)
        change = f"{100 * statistics.mean(ratios):+.1f}%" if ratios and key != "csp" else "-"
        beat_share = f"{100 * sum(beats) / len(beats):.0f}%" if beats and key != "csp" else "-"
        print(f"{LABELS[key]:<22} {len(ok):>5} {valid:>6} {mean_std(costs):>19} {change:>8} "
              f"{beat_share:>10} {mean_std(runtimes, 2):>25}")

    infeasible = [row for row in rows if row["feasible"] is False]
    if infeasible:
        print("\nScenarios labelled infeasible that each method reported as infeasible:")
        for key in ["csp", *METHODS]:
            mine = [row for row in infeasible if row["method"] == key]
            caught = sum(row["status"] == "infeasible" for row in mine)
            print(f"  {LABELS[key]:<22} {caught}/{len(mine)} runs")
    solved = {row["scenario"] for row in rows if row["method"] == "csp" and row["status"] == "ok"}
    unsolved = sorted({row["scenario"] for row in rows if row["method"] == "csp" and row["status"] != "ok"
                       and row["feasible"] is True})
    missed = sorted({row["scenario"] for row in rows if row["method"] != "csp" and row["status"] != "ok"
                     and row["scenario"] in solved})
    invalid = sorted({row["scenario"] for row in rows if row["valid"] is False})
    if unsolved:
        print(f"\nLabelled feasible but the CSP found no schedule: {', '.join(unsolved)} (tell Person A and C)")
    if missed:
        print(f"\nThe CSP solved these but an optimizer returned no schedule: {', '.join(missed)} (optimize.py bug)")
    if invalid:
        print(f"\nINVALID schedules returned on: {', '.join(invalid)} (optimize.py bug)")


def style_axes(axes) -> None:
    axes.set_facecolor("white")
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(AXIS)
    axes.tick_params(colors=INK_SOFT, labelcolor=INK)


def draw_charts(rows: list[dict], histories: dict, out: Path, caption: str) -> list[Path]:
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.size": 16, "axes.titlesize": 20, "axes.labelsize": 17, "xtick.labelsize": 15,
        "ytick.labelsize": 15, "legend.fontsize": 14, "figure.titlesize": 22,
        "font.family": "DejaVu Sans", "text.color": INK,  # ships with matplotlib, so Colab and laptops match
        "axes.labelcolor": INK, "axes.titleweight": "bold",
    })
    written = []

    # 1. Cost relative to the CSP's first solution, per run (paired, so scenarios compare fairly).
    ratios = {key: [row["cost"] / row["csp_cost"] for row in rows
                    if row["method"] == key and row["status"] == "ok" and row["csp_cost"]]
              for key in METHODS}
    keys = [key for key in METHODS if ratios[key]]
    if keys:
        figure, axes = plt.subplots(figsize=(12, 7.5))
        style_axes(axes)
        boxes = axes.boxplot([ratios[key] for key in keys], widths=0.5, patch_artist=True,
                             medianprops={"color": INK, "linewidth": 2},
                             whiskerprops={"color": INK_SOFT}, capprops={"color": INK_SOFT},
                             flierprops={"marker": "o", "markersize": 5, "markerfacecolor": "white",
                                         "markeredgecolor": INK_SOFT})
        for patch, key in zip(boxes["boxes"], keys):
            patch.set_facecolor(COLORS[key])
            patch.set_edgecolor("white")
            patch.set_alpha(0.9)
        axes.axhline(1.0, color=COLORS["csp"], linewidth=2, zorder=1)
        axes.text(len(keys) + 0.45, 1.0, " CSP first\n solution", color=INK_SOFT, va="center", ha="left",
                  fontsize=14)
        everything = [value for key in keys for value in ratios[key]]
        top, bottom = max(max(everything), 1.0), min(everything)
        span = max(top - bottom, 0.05)
        axes.set_ylim(bottom - 0.05 * span, top + 0.14 * span)
        for position, key in enumerate(keys, 1):
            change = 100 * (statistics.mean(ratios[key]) - 1)
            axes.text(position, top + 0.05 * span, f"mean {change:+.1f}%", ha="center", va="bottom", fontsize=15,
                      color=INK, fontweight="bold")
        axes.set_xticks(range(1, len(keys) + 1), [LABELS[key] for key in keys])
        axes.set_xlim(0.4, len(keys) + 1.1)
        axes.set_ylabel("cost ÷ CSP first-solution cost")
        axes.set_title("Schedule cost vs. the CSP's first solution (lower is better)", loc="left", pad=34)
        axes.text(0, 1.02, caption, transform=axes.transAxes, color=INK_SOFT, fontsize=14, va="bottom")
        figure.tight_layout()
        written.append(save(figure, out / "opt_cost.png"))

    # 2. Mean runtime per method (log scale when the methods differ by more than 20x).
    runtime = {key: [row["runtime_s"] for row in rows if row["method"] == key and row["status"] == "ok"]
               for key in ["csp", *METHODS]}
    keys = [key for key in runtime if runtime[key]]
    if keys:
        means = [statistics.mean(runtime[key]) * 1000 for key in keys]
        figure, axes = plt.subplots(figsize=(12, 6.5))
        style_axes(axes)
        axes.grid(axis="y", visible=False)
        axes.grid(axis="x", color=GRID, linewidth=1)
        positions = list(range(len(keys)))[::-1]
        axes.barh(positions, means, height=0.55, color=[COLORS[key] for key in keys], edgecolor="white",
                  linewidth=2)
        log_scale = max(means) / max(min(means), 1e-9) > 20
        if log_scale:
            axes.set_xscale("log")
            axes.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f"{value:g}"))
        for position, value in zip(positions, means):
            label = f"{value:.1f} ms" if value < 1000 else f"{value / 1000:.2f} s"
            axes.text(value * (1.08 if log_scale else 1) + (0 if log_scale else max(means) * 0.01), position,
                      f" {label}", va="center", ha="left", fontsize=15, color=INK)
        axes.set_yticks(positions, [LABELS[key] for key in keys])
        axes.set_xlim(right=max(means) * (6 if log_scale else 1.25))
        axes.set_xlabel("mean runtime per run (ms" + (", log scale)" if log_scale else ")"))
        axes.set_title("Runtime per method", loc="left", pad=34)
        axes.text(0, 1.02, caption, transform=axes.transAxes, color=INK_SOFT, fontsize=14, va="bottom")
        figure.tight_layout()
        written.append(save(figure, out / "opt_runtime.png"))

    # 3. Convergence: mean best cost (÷ CSP cost) over each method's own iterations.
    keys = [key for key in METHODS if histories.get(key)]
    if keys:
        figure, panels = plt.subplots(1, len(keys), figsize=(6 * len(keys), 6.5), sharey=True, squeeze=False)
        steps = {"hc": "restart starts + improving swaps", "sa": "iteration (0 = CSP start)",
                 "aco": "iteration (0 = CSP start)"}
        for axes, key in zip(panels[0], keys):
            style_axes(axes)
            length = max(len(history) for history in histories[key])
            curves = np.array([history + [history[-1]] * (length - len(history)) for history in histories[key]],
                              dtype=float)
            curves[~np.isfinite(curves)] = np.nan
            middle = np.nanmean(curves, axis=0)
            low, high = np.nanpercentile(curves, 25, axis=0), np.nanpercentile(curves, 75, axis=0)
            x = np.arange(length)
            axes.fill_between(x, low, high, color=COLORS[key], alpha=0.18, linewidth=0)
            axes.plot(x, middle, color=COLORS[key], linewidth=2.5)
            axes.axhline(1.0, color=COLORS["csp"], linewidth=2, zorder=1)
            axes.set_title(LABELS[key], loc="left")
            axes.set_xlabel(steps[key])
            axes.text(length - 1, middle[-1], f"{middle[-1]:.2f}", ha="right", va="top", fontsize=15,
                      color=INK, fontweight="bold")
        panels[0][0].set_ylabel("best cost ÷ CSP cost (mean, IQR band)")
        figure.suptitle("Convergence: best cost found so far", x=0.01, ha="left", fontweight="bold")
        figure.text(0.01, 0.905, caption + " · gray line = CSP first solution", color=INK_SOFT, fontsize=14)
        figure.tight_layout(rect=(0, 0, 1, 0.92))
        written.append(save(figure, out / "opt_convergence.png"))
    return written


def save(figure, path: Path) -> Path:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="3 seeds instead of 20")
    parser.add_argument("--seeds", type=int, default=None, help="number of seeds (0..N-1); overrides --quick")
    parser.add_argument("--scenarios", type=Path, default=ROOT / "data" / "scenarios", help="folder of JSON files")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="folder for the CSV and charts")
    parser.add_argument("--label", default="", help="extra text for the chart captions, e.g. 'preview'")
    parser.add_argument("--no-charts", action="store_true", help="skip the matplotlib charts")
    args = parser.parse_args(argv)

    scenarios = load_scenarios(args.scenarios)
    if not scenarios:
        print(f"No scenario files in {args.scenarios}. Person C's eval/make_scenarios.py writes "
              "data/scenarios/s01-s20.json; use --scenarios to point at another folder.")
        return 1
    seeds = list(range(args.seeds if args.seeds is not None else 3 if args.quick else 20))
    print(f"{len(scenarios)} scenarios x {len(seeds)} seeds x {len(METHODS)} optimizers (+ CSP once each)")
    started = time.perf_counter()
    csv_path = args.out / "bench_optimizers.csv"
    rows, histories = run_benchmark(scenarios, seeds, csv_path)
    print_summary(rows)
    print(f"\nWrote {csv_path} ({len(rows)} rows) in {time.perf_counter() - started:.0f}s")
    if not args.no_charts:
        solved = len({row["scenario"] for row in rows if row["method"] == "csp" and row["status"] == "ok"})
        caption = f"{solved} feasible problems × {len(seeds)} seeds"
        if args.label:
            caption = f"{args.label} · {caption}"
        for path in draw_charts(rows, histories, args.out, caption):
            print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
