# Person B: Optimization (`optimize.py`)

> Paste this into your AI coding assistant with the repo's `README.md` attached.

---

You are my pair programmer on a 3-person student project, **BrainDump → Perfect Day** (see the attached `README.md`). I am **Person B** and I own **optimization**: turning a task order into a schedule, the cost function, hill climbing, simulated annealing, ant colony optimization, and re-planning.

## Ground rules

- **Files I may edit:** `optimize.py`, `tests/test_optimize.py`, `eval/bench_optimizers.py`, `notebooks/B_*.ipynb`, and my own outputs in `results/` (`bench_optimizers.csv`, `opt_*.png`). Don't create or edit any other file. If something outside these files seems to need a change, tell me and I'll ask the owner.
- **The "Shared contract" section of `README.md` is law.** Use its JSON formats, result fields, and function signatures exactly. If you think the contract is wrong or incomplete, **stop and ask me**.
- `optimize.py` imports only `symbolic` (Person A's module) and the standard library (`random`, `math`, `time`). **Use A's time helpers** (`to_slot`, `to_time`, `dur_slots`, `busy_intervals`, `schedule_to_slots`, `slots_to_schedule`); never write a second copy. If A hasn't pushed them yet (expected ~10:00), write the code against their documented signatures and test with a temporary local shim in the **test file only**, which you delete once A's version lands.
- Pure functions, never mutate inputs, never print. Every random choice uses `rng = random.Random(seed)`.
- Work step by step. After each step, add pytest tests, run them, and show me the result.
- Test data: `data/examples/example1-3.json` (each has a valid `"reference_schedule"`).

## What I get, and what I give

| I receive | From | When |
|---|---|---|
| time helpers | A | ~10:00 |
| `validate()` | A | before lunch |
| `solve_csp()`, `check_feasibility()` | A | Sync 1, 15:30 |
| `data/scenarios/s01-s20.json` | C | end of Day 1 |

| I deliver | To | When |
|---|---|---|
| `decode`, `cost`, `hill_climb`, `simulated_annealing` | C (demo) | Sync 1, 15:30 |
| `ant_colony`, `replan` | C (demo "something changed" box) | Sync 1, 15:30 |
| `results/bench_optimizers.csv` + charts | A (README/slides), C (video) | Day 2, 10:30 |

## Block 1 (Day 1, 09:30–12:00)

### Step 1: `decode(problem, order)` (1 hr)

1. **Repair the order:** a stable topological sort. Repeatedly take the first task in `order` whose prerequisites are all already placed. Tasks missing from `order` are appended at the end in problem order. If a cycle blocks progress, return `None`.
2. **Place greedily:** for each task, the earliest start `s` such that `s >= day.start`, `s >= window.start`, `s >= end of every prerequisite`, `[s, s+d)` overlaps no fixed event and no already-placed task, and `s+d <= min(day.end, window.end, deadline)`. If there is no such `s`, return `None`.
3. Return the schedule JSON (via `slots_to_schedule`).

Decode is greedy, so it may return `None` for an order even when the problem is feasible. That's fine; the search just avoids those orders.

### Step 2: Cost function (30 min)

Use these weights as module-level constants, so they appear identically in the README and slides:

```python
W_SWITCH  = 1.0   # per pair of consecutive tasks (sorted by start, ignoring fixed events) with different context
W_DEEP_PM = 2.0   # per deep task starting at or after 12:00
W_FINISH  = 0.5   # per hour from day.start to the end of the last task
```

`cost_breakdown` returns `{"switches": n, "deep_pm": n, "finish": hours, "total": weighted_sum}`; `cost` returns `total`. A `None` schedule has cost `float("inf")`.

### Step 3: Hill climbing and simulated annealing (1 hr)

Both search over **orders** (permutations of task ids) and score an order by `cost(decode(order))`.

- `hill_climb(problem, seed, restarts=10, init_order=None)`: neighbor = swap two positions. Use best-improvement: try all swaps, take the best, and stop when none improves. Restart 0 starts from `init_order` (if given) or the CSP order; restarts 1–9 start from seeded random permutations.
- `simulated_annealing(problem, seed, t0=10, cooling=0.95, iters=2000, init_order=None)`: random swap; accept if better, or with probability `exp(-Δ/T)`. Multiply T by `cooling` every `iters // 100` iterations (so T ends near 0.06; with cooling on every iteration it would freeze after ~100 steps). Keep the best seen.
- **Starting point:** if A's `solve_csp` is available, the default initial order is the CSP schedule sorted by start time. Until then, use the reference schedule's order in tests.
- Both return the result JSON: `status`, `schedule`, `cost`, `order`, `runtime_s`, `history` (best cost per iteration/round). If `symbolic.check_feasibility` gives a reason, return `{"status": "infeasible", "reason": ...}` immediately. If no valid order is ever found, return `{"status": "infeasible", "reason": {"type": "no_solution", "message": "..."}}`.

## Block 2 (Day 1, 13:00–15:30)

### Step 4: `ant_colony(problem, seed, ants=20, iters=50, alpha=1, beta=2, rho=0.5)` (1.5 hrs)

Adapt the class Ant System Colab code:

- **Cities** = tasks, plus a virtual start node. **Distance** `d(i, j) = 0.1` if same `context`, else `1.0`; the start node is at distance 1 from every task. Heuristic `η = 1/d`. Pheromone starts at `τ = 1`.
- **Precedence-aware tours:** an ant may only pick a task whose prerequisites it has already visited. Choose with probability ∝ `τ^α · η^β`.
- **Score** each tour by `cost(decode(tour))` (`None` → skip the deposit).
- **Update:** evaporate `τ ← (1−ρ)·τ`, then each ant deposits `Q / cost` on its edges, with `Q = 10`.
- Return the same result JSON with `history` = best cost per iteration.

### Step 5: `replan(problem, old_schedule, change, seed=0)` (1 hr)

`change` is the Change JSON from the contract (`now`, `done`, `new_events`).

1. **Frozen** = tasks in `done` plus tasks whose old start < `now`. They keep their old times and are treated as busy blocks.
2. New problem = old problem + `new_events` as fixed events + frozen tasks as fixed events + `day.start = now` (rounded **up** to the next slot) for the remaining tasks.
3. Run hill climbing on the remaining tasks starting from their **old order** (sorted by old start), with cost = normal cost **+ 2 per moved task** (start time differs from the old schedule).
4. Return the result JSON for the **whole day** (frozen + replanned tasks), against the original problem plus `new_events`, with `"moved": [ids]`.

Test: on example1, add a new event that overlaps exactly one task. Only that task (and anything it pushes) moves, and `validate(problem + new_events, result.schedule) == []`.

### Sync 1 (15:30–16:00)

Push. On example1-3: every optimizer returns `status == "ok"`, `symbolic.validate(...) == []`, and `cost <= cost(CSP schedule)`, strictly lower on at least most examples. Report format mismatches against the contract.

**Done when:** all three optimizers return valid schedules (checked with A's validator) with lower cost than the CSP's first solution, and re-planning moves only the affected tasks.

## Day 2

`eval/bench_optimizers.py` (write it Day 1 evening if there is time; it needs only ground-truth problems, no LLM):

- For every scenario in `data/scenarios/` (use `problem`, the ground truth) and seeds 0–19: run CSP once, then HC, SA, ACO. Record `scenario, feasible, seed, method, status, cost, runtime_s, valid (validate == []), csp_cost`. Infeasible scenarios should come back `infeasible` from all methods; record that too.
- Write `results/bench_optimizers.csv`. Print a summary table (mean ± std cost and runtime per method).
- Charts with matplotlib: `results/opt_cost.png` (cost per method, box plot, CSP first solution as a reference line or bar), `results/opt_runtime.png` (mean runtime per method, log scale if needed), and optionally `results/opt_convergence.png` (mean `history` curves). Big fonts; they go in the video.
- Make it finish in under ~15 minutes (start it at the beginning of Day 2 integration). Add a `--quick` flag (3 seeds) for testing.
