# BrainDump → Perfect Day

**An AI daily planner that can't make impossible schedules.**

You type a messy brain dump, the way people actually think:

> Finish AI report, maybe 3 hours. Gym sometime. Reply to professor's email. Call mom tonight. Deep work is best in the morning for me. I have class 10–12 and a meeting at 3. Need to read the paper before writing the report.

The system turns it into a realistic, optimized schedule for the day.

1. **LLM (neural)** extracts tasks, durations, deadlines, dependencies ("read paper before writing report"), and task types (deep work, admin, personal) into JSON.
2. **CSP (symbolic)** enforces the hard rules: no overlap with class or meetings, deadlines met, dependencies respected, and total work fits in the free hours. If the day is impossible, it says exactly why: *"You have 9 hours of tasks but only 6 free hours."*
3. **Ant Colony Optimization** treats tasks as cities and context-switching cost as distance, so finding the best task order becomes a TSP. It naturally batches similar tasks, such as all the emails.
4. **Hill climbing and simulated annealing** fine-tune the schedule for soft preferences (deep work in the morning, fewer context switches, finish early). We compare all three optimizers.
5. **Re-planning:** type *"my 3pm meeting ran until 4:30"* and hill climbing repairs the schedule from the current plan while moving as few tasks as possible.

**The key result:** 20 test brain dumps with known ground truth. Ask an LLM alone to "make me a schedule", then check its output with our symbolic validator. Count overlaps, missed deadlines, broken dependencies, and overbooked days. One chart, **"constraint violations: LLM alone vs. neuro-symbolic"**, makes the case.

```
brain dump ──► llm.extract() ──► problem JSON ──► user confirms task list (app.py)
                                                     │
                             symbolic.check_feasibility() ──► "impossible, here is why"
                                                     │
                             symbolic.solve_csp()  ──► first valid schedule
                                                     │
                optimize.hill_climb / simulated_annealing / ant_colony ──► better schedule
                                                     │
                             symbolic.validate()   ──► 0 violations, checked every time
                                                     │
                             app.py timeline  ◄── "something changed" ──► optimize.replan()
```

---

## Scope lock

The plan is Day 1 (full day) plus Day 2 (morning): about 8 hours per person, 24 hours total. To make it fit, the scope is locked tight.

| In | Out (add later for your portfolio) |
|---|---|
| One day, 08:00–22:00, 30-min slots | Weekly planning |
| 8–12 tasks per brain dump | Calendar integration |
| CSP + validator + infeasibility explanation | Deployment, Docker |
| Hill climbing, SA, ACO | PSO parameter tuning |
| Re-planning (simple version) | Scaling experiment beyond 15 tasks |
| 20 test scenarios | |

If an idea is not in the left column, it waits.

---

## Team and ownership

Each file has exactly **one owner**, and only the owner edits it. Need a change in someone else's file? Ask them. Separate files mean no Colab editing conflicts and no overlap.

| Person | Role | Owns |
|---|---|---|
| **A** | Symbolic core | `symbolic.py`, `data/examples/example_overload.json`, `tests/test_symbolic.py`, `notebooks/A_*.ipynb`, README + architecture slides (Day 2) |
| **B** | Optimization | `optimize.py`, `eval/bench_optimizers.py`, `tests/test_optimize.py`, `notebooks/B_*.ipynb`, cost/runtime charts |
| **C** | LLM, evaluation, demo | `llm.py`, `app.py`, `data/scenarios/`, `cache/llm/`, `eval/make_scenarios.py`, `eval/baseline_llm.py`, `eval/extraction_accuracy.py`, `eval/full_system.py`, `tests/test_llm.py`, `notebooks/C_*.ipynb`, violations chart, video |
| **All together** | written at kickoff, then frozen | `data/examples/example1-3.json` + `.txt`, the "Shared contract" section of this README |
| shared, append-only | | `requirements.txt`, `.gitignore`; in `results/` each person writes only their own files |

Each member's prompt for their AI coding assistant is in [`prompt/`](prompt/).

---

## Before Day 1 (15 minutes, the night before)

- One person creates the GitHub repo with four empty files: `symbolic.py` (A), `optimize.py` (B), `llm.py` and `app.py` (C).
- Everyone gets a free **Gemini API key** and checks it works in Colab (Colab → 🔑 Secrets → `GEMINI_API_KEY`).
- Everyone reads the **Shared contract** below.

## Timeline

| When | All together | Person A: Symbolic | Person B: Optimization | Person C: LLM + Eval + Demo |
|---|---|---|---|---|
| Day 1, 09:00–09:30 | **Kickoff:** confirm the JSON format, write 3 example brain dumps and their JSON by hand, push stub files | | | |
| Day 1, 09:30–12:00 | | Block 1 | Block 1 | Block 1 |
| Day 1, 12:00–13:00 | Lunch. A pushes `validate()` before lunch | | | |
| Day 1, 13:00–15:30 | | Block 2 | Block 2 | Block 2 |
| Day 1, 15:30–16:00 | **Sync 1:** push code, run each part on the 3 examples, fix format mismatches | | | |
| Day 2, 09:00–10:00 | **Sync 2 / Integration:** connect everything in `app.py`, run the full experiments | | | |
| Day 2, 10:00–10:30 | Record the demo and voice parts | | | |
| Day 2, 10:30–11:30 | | README + slides | Final charts | Edit video |

Each person: 0.5 + 2.5 + 2.5 + 0.5 + 1 + 0.5 + 0.5–1 ≈ 8 hours.

**Work is independent between sync points.** At kickoff everyone pushes a stub of their module (every public function from the contract, right signature, body `raise NotImplementedError`), so everyone can `import` everyone from minute one. Until a real function lands, test against the hand-written examples and your own tiny stand-ins. Never wait on someone.

---

## Assignments in detail

Each person's section below is the full assignment: the original plan (times in brackets), then exactly what each step must do. The matching prompt in [`prompt/`](prompt/) says the same thing, addressed to an AI assistant. If the two ever differ, this README wins.

### Kickoff: everyone together (Day 1, 09:00–09:30)

1. **Confirm the contract (10 min).** Read the "Shared contract" section and close any gaps. Edit the README together; after this it is frozen.
2. **Write 3 examples by hand (10 min).** Create `data/examples/example1.txt` … `example3.txt` (casual brain dumps) and `example1.json` … `example3.json` (Problem JSON, already split). All three must be feasible, and each JSON also gets a hand-made valid `"reference_schedule"`, so every module can test before the CSP exists.
   - **example1**: the brain dump from the intro above (AI report 3 h, gym, professor's email, call mom tonight, class 10–12, meeting at 3, read the paper before the report). 6–8 tasks.
   - **example2**: a student exam day: 9–10 tasks, ≥ 2 deadlines, ≥ 2 dependencies, 1 window, 2 fixed events.
   - **example3**: a work day: 10–12 tasks mixing many `email`/`admin` tasks with `coding`, so context-switch batching matters. 3 fixed events.
3. **Push stub files (10 min).** `symbolic.py`, `optimize.py`, `llm.py`, `app.py` with every public function from the contract (right name, parameters, defaults, type hints, one-line docstring, body `raise NotImplementedError`), real constants (`SLOT_MIN = 30`), and `ExtractionError` in `llm.py`. Also `requirements.txt` (`google-genai`, `gradio`, `plotly`, `matplotlib`, `pandas`, `pytest`), `.gitignore` (`.env`, `__pycache__/`, `.ipynb_checkpoints/`, `.venv/`), the empty folders, and `tests/test_imports.py`, which imports all four modules and loads the three examples.

Prompt: [`prompt/00_kickoff.md`](prompt/00_kickoff.md)

---

### Person A: Symbolic core (`symbolic.py`)

Prompt: [`prompt/person_A_symbolic.md`](prompt/person_A_symbolic.md)

**Edits only:** `symbolic.py`, `tests/test_symbolic.py`, `data/examples/example_overload.json`, `notebooks/A_*.ipynb` (and the README on Day 2, except the contract). Standard library only; imports none of our other modules.

| A delivers | To | By |
|---|---|---|
| Time helpers | B (decode) | ~10:00 |
| `validate()` | C (baseline grading), B (checking optimizers) | **before lunch, 12:00** |
| `build_domains()`, `check_feasibility()`, `solve_csp()` | B (starting point), C (demo, full system) | Sync 1, 15:30 |
| README + 2–3 architecture slides | team, video | Day 2, 11:30 |

#### Block 1 (Day 1, 09:30–12:00)

**1. Time helpers: convert `"10:30"` ↔ slot number, compute free slots from fixed events (30 min)**

- `SLOT_MIN = 30`. `to_slot("10:30") == 21`, `to_time(21) == "10:30"`, `to_slot("22:00") == 44`, `"24:00"` → 48. `to_slot` raises `ValueError` on a bad string.
- `dur_slots(task)` = `duration_min // 30`; raise if not a multiple of 30.
- `busy_intervals(problem)`: fixed events as sorted `(start_slot, end_slot)`.
- `free_intervals(problem)`: the day minus busy intervals, merged and sorted. `free_slots` is the same as a set of slot numbers.
- `schedule_to_slots(schedule)` → `{task_id: (start, end)}`. `slots_to_schedule({task_id: start}, problem)` → schedule JSON sorted by start.
- Push as soon as it works; B needs it.

**2. `validate(problem, schedule)`: returns a list of violations (overlap, missed deadline, broken dependency, outside window, outside the day) (1 hr)**

Returns violation dicts `{"type", "task_ids", "message"}` using only the contract's types. **Never raises**, whatever the input (it will be fed raw LLM output). Checks, in order:

1. `bad_format`: not a list, entry not a dict, missing `task_id`/`start`/`end`, unparsable time, `start >= end`. Skip the bad entry and keep checking the rest.
2. `unknown_task`, `duplicate_task`, `missing_task`.
3. Per entry: `wrong_duration`, `outside_day`, `outside_window`, `missed_deadline` (end > deadline).
4. `broken_dependency`: a prerequisite ends after this task starts (when both are scheduled).
5. `overlap`: every overlapping task–task and task–fixed-event pair, once per pair. Touching is not overlap.

Messages are readable, e.g. `"Write report (09:00-11:00) overlaps Class (10:00-12:00)"`. Tests: each reference schedule → `[]`; one broken schedule per type → exactly that type; garbage (`None`, `"hello"`, `[{"task_id": 5}]`) doesn't crash.

👉 **Push the validator to GitHub before lunch. Person C needs it in the afternoon.**

**3. Start the CSP: build each task's domain of valid start slots (1 hr)**

`build_domains(problem)`: for each task, the sorted start slots `s` where `[s, s+d)` is inside the day, inside the window, ends by the deadline, and overlaps no fixed event. Optional lower bound: `s` ≥ day start + total duration of the task's transitive prerequisites.

#### Block 2 (Day 1, 13:00–15:30)

**4. `solve_csp(problem)`: backtracking with MRV and forward checking (1.5 hrs)**

- Variables = tasks; domains from `build_domains`; constraints = pairwise no-overlap and dependencies (`end(dep) <= start(task)`).
- **MRV:** the unassigned task with the fewest remaining values; break ties by degree.
- **Value order:** earliest start first (gives a deterministic first solution).
- **Forward checking:** after each assignment, prune overlapping starts from unassigned tasks, starts before this end from successors, and starts whose end is after this start from predecessors. Backtrack as soon as a domain is empty.
- Run `check_feasibility` first; if it gives a reason, return `{"status": "infeasible", "reason": ...}` without searching. Stop with `no_solution` after 200,000 nodes.
- Success: `{"status": "ok", "schedule", "runtime_s", "nodes"}`. Tests always assert `validate(problem, result["schedule"]) == []`.

**5. Infeasibility checks: total hours vs. free hours, deadline capacity, dependency cycles. Return a structured reason, such as `{"type": "overload", "need": 9, "have": 6}` (1 hr)**

`check_feasibility(problem)` returns the first problem found (a contract reason dict with a user-facing `message`) or `None`:

1. `cycle` (DFS; `task_ids` lists the cycle, e.g. `["t2", "t5", "t2"]`; a dependency on an unknown id gets a clear message too).
2. `empty_domain`: a task with no valid start.
3. `overload`: total task hours > free hours. Message: *"You have 9.0 hours of tasks but only 6.0 free hours."*
4. `deadline_capacity`: for each distinct deadline D, the tasks that must end by D (plus their transitive prerequisites) need more hours than are free before D.

Create `data/examples/example_overload.json` (example1 plus extra tasks: ~9 h of work, ~6 h free) and test that it returns `overload` with the right numbers. Add one test each for cycle and deadline capacity.

#### Sync 1 (15:30–16:00)

Push. `solve_csp` on example1-3 → `validate == []` on each. Run B's optimizer output and C's extracted problems through `validate`. Any format mismatch is settled by the contract.

#### Day 2

- **09:00–10:00:** help C wire `app.plan()`. Fix any `symbolic.py` bug the 20 scenarios expose; if a scenario labelled feasible can't be solved, tell C which one and why.
- **10:30–11:30:** write the README (how to run, results, B's and C's charts; the contract stays) and the 2–3 architecture slides for the video: the pipeline diagram, how the CSP works (variables, domains, constraints, MRV + forward checking), and an example infeasibility explanation.

**Done when:** the CSP finds a valid schedule for all 3 examples, `validate` returns zero violations on it, and an overloaded example returns a clear reason.

---

### Person B: Optimization (`optimize.py`)

Prompt: [`prompt/person_B_optimize.md`](prompt/person_B_optimize.md)

**Edits only:** `optimize.py`, `tests/test_optimize.py`, `eval/bench_optimizers.py`, `notebooks/B_*.ipynb`, and `results/bench_optimizers.csv` + `results/opt_*.png`. Imports only `symbolic` and the standard library, and **uses A's time helpers** (no second copy). Until A's helpers land (~10:00), a temporary shim may live in the test file only. Every random choice uses `random.Random(seed)`.

| B receives | From | When |
|---|---|---|
| Time helpers | A | ~10:00 |
| `validate()` | A | before lunch |
| `solve_csp()`, `check_feasibility()` | A | Sync 1, 15:30 |
| `data/scenarios/s01-s20.json` | C | end of Day 1 |

| B delivers | To | When |
|---|---|---|
| `decode`, `cost`, `hill_climb`, `simulated_annealing`, `ant_colony`, `replan` | C (demo) | Sync 1, 15:30 |
| `results/bench_optimizers.csv` + cost/runtime charts | A (README, slides), C (video) | Day 2, 10:30 |

#### Block 1 (Day 1, 09:30–12:00)

**1. `decode(problem, order)`: repair the order so prerequisites come first, then place each task at the earliest valid slot; return `None` if impossible (1 hr)**

- **Repair:** a stable topological sort. Repeatedly take the first task in `order` whose prerequisites are all placed; tasks missing from `order` are appended in problem order; a cycle → `None`.
- **Place:** the earliest `s` with `s >= day.start`, `s >= window.start`, `s >=` end of every prerequisite, `[s, s+d)` free of fixed events and already-placed tasks, and `s+d <= min(day.end, window.end, deadline)`. No such `s` → `None`.
- Return schedule JSON via `slots_to_schedule`. Decode is greedy, so `None` for some orders is expected; the search avoids them.

**2. Cost function: context-switch cost + deep-work-after-noon penalty + finishing time (30 min)**

```python
W_SWITCH  = 1.0   # per pair of consecutive tasks (by start time, ignoring fixed events) with different context
W_DEEP_PM = 2.0   # per deep task starting at or after 12:00
W_FINISH  = 0.5   # per hour from day.start to the end of the last task
```

`cost_breakdown` → `{"switches", "deep_pm", "finish", "total"}`; `cost` → `total`; a `None` schedule costs `inf`.

**3. Hill climbing (swap neighbor, 10 random restarts) and simulated annealing (T₀ = 10, cooling 0.95, ~2,000 iterations) (1 hr)**

Both search over orders, scored by `cost(decode(order))`.

- **Hill climbing:** neighbor = swap two positions, best-improvement, stop when no swap improves. Restart 0 starts from `init_order` or the CSP order (CSP schedule sorted by start); restarts 1–9 start from seeded random permutations.
- **Simulated annealing:** random swap; accept if better, or with probability `exp(-Δ/T)`. Multiply T by 0.95 every `iters // 100` iterations (T ends near 0.06; cooling every iteration would freeze it after ~100 steps). Keep the best seen.
- Return the result JSON (`status`, `schedule`, `cost`, `order`, `runtime_s`, `history` = best cost per iteration). If `check_feasibility` gives a reason, return `infeasible` with it; if no valid order is found, return `infeasible` with `no_solution`.

#### Block 2 (Day 1, 13:00–15:30)

**4. Ant Colony: tasks as cities, context-switch cost as distance; 20 ants, 50 iterations, α = 1, β = 2, ρ = 0.5. Adapt the class Ant System Colab (1.5 hrs)**

- Cities = tasks plus a virtual start node. Distance `d(i, j) = 0.1` for the same `context`, else `1.0`; the start node is at distance 1 from every task. `η = 1/d`, initial `τ = 1`.
- Precedence-aware tours: an ant may only pick a task whose prerequisites it has already visited; choose with probability ∝ `τ^α · η^β`.
- Score each tour by `cost(decode(tour))`; a `None` tour deposits nothing.
- Update: `τ ← (1−ρ)·τ`, then each ant deposits `Q / cost` on its edges, with `Q = 10`.
- Same result JSON; `history` = best cost per iteration.

**5. Re-planning: freeze finished tasks, add the new busy block, run hill climbing from the old order with a "+2 per moved task" penalty (1 hr)**

`replan(problem, old_schedule, change, seed)` with the contract's Change JSON:

1. **Frozen** = tasks in `done` plus tasks whose old start < `now`. They keep their times and act as busy blocks.
2. The remaining tasks are planned in a problem with `new_events` and the frozen tasks added as fixed events, and `day.start = now` rounded up to the next slot.
3. Hill climbing starts from the remaining tasks' **old order**; cost = normal cost **+ 2 per task whose start changed**.
4. Return the whole day's schedule (frozen + replanned), checked against the original problem plus `new_events`, with `"moved": [ids]`.

Test: on example1, a new event overlapping exactly one task moves only that task (and anything it pushes), and the result validates with zero violations.

#### Sync 1 (15:30–16:00)

Push. On example1-3, every optimizer returns `ok`, `validate == []`, and `cost <=` the CSP schedule's cost (strictly lower on most).

#### Day 2

`eval/bench_optimizers.py` (can be written on the Day 1 evening; it needs only ground-truth problems, no LLM):

- For every scenario's ground-truth `problem` and seeds 0–19: CSP once, then HC, SA, ACO. Record `scenario, feasible, seed, method, status, cost, runtime_s, valid, csp_cost`. Infeasible scenarios should come back `infeasible` from every method.
- Write `results/bench_optimizers.csv` and print mean ± std cost and runtime per method.
- Charts: `results/opt_cost.png` (box plot per method, CSP first solution as reference), `results/opt_runtime.png` (log scale if needed), optionally `results/opt_convergence.png`. Big fonts.
- Runs in under ~15 min (start it at 09:00 on Day 2); a `--quick` flag (3 seeds) for testing.
- **10:30–11:30:** final charts.

**Done when:** all three optimizers return valid schedules (check them with A's validator) with lower cost than the CSP's first solution, and re-planning moves only the affected tasks.

---

### Person C: LLM, evaluation, demo (`llm.py`, `app.py`)

Prompt: [`prompt/person_C_llm_eval_demo.md`](prompt/person_C_llm_eval_demo.md)

**Edits only:** `llm.py`, `app.py`, `data/scenarios/`, `cache/llm/`, `eval/make_scenarios.py`, `eval/baseline_llm.py`, `eval/extraction_accuracy.py`, `eval/full_system.py`, `tests/test_llm.py`, `notebooks/C_*.ipynb`, and `results/baseline_llm.csv`, `extraction_accuracy.csv`, `full_system.csv`, `violations*.png`, `headline.png`. Never reimplements A's validator or B's optimizers; imports them. Until they land, `app.py` catches `NotImplementedError` and falls back to the example's `"reference_schedule"`, so the UI always demos. The API key comes from `GEMINI_API_KEY` and is never committed.

| C receives | From | When |
|---|---|---|
| `validate()` | A | before lunch |
| `solve_csp()`, `check_feasibility()` | A | Sync 1, 15:30 |
| `hill_climb`, `simulated_annealing`, `ant_colony`, `replan` | B | Sync 1, 15:30 |

| C delivers | To | When |
|---|---|---|
| `extract()` working on example1-3 | everyone (format check) | before lunch / Sync 1 |
| `data/scenarios/s01-s20.json` | A (sanity check), B (benchmark) | end of Day 1 |
| Baseline violation numbers | team (headline result) | end of Day 1 |
| Working demo, violations chart, video | team | Day 2 |

#### Block 1 (Day 1, 09:30–12:00)

**1. `extract(text)`: prompt that outputs only JSON in the agreed format; split tasks over 2 hours; retry once if JSON parsing fails; cache every response to a file (1.5 hrs)**

- **`call_llm(prompt, system=None, json_mode=True)`** is the only Gemini call: `google-genai` SDK, model name in one constant `GEMINI_MODEL` (current free-tier Flash), `temperature=0`, `response_mime_type="application/json"` in JSON mode, retry with backoff on 429 (2 s, 4 s, 8 s, …, max 5 tries).
- **Cache:** key = sha256 of `(model, system, prompt, json_mode)`; file `cache/llm/<key>.json` with `{"model", "system", "prompt", "response"}`. Committed, so teammates can rerun without a key.
- **Prompt:** the full Problem JSON spec (fields, id scheme, allowed `context` values, time phrases → windows, "deadlines on other days → null", day 08:00–22:00, durations rounded up to 30 min, sensible defaults such as email 30 min and gym 60 min), one worked example (example1), and "Output only JSON."
- **Retry once:** if `json.loads` or a light schema check fails (keys, types, `HH:MM`, unique ids, existing `depends_on` ids), retry with the error appended; a second failure raises `ExtractionError`.
- **Post-process in code:** round durations up, `split_long_tasks` (exactly the contract's splitting rule, unit-tested), fill defaults.
- Test on `data/examples/example1-3.txt` against the hand-written JSON.

**2. Scenario generator: 20 random scenarios with ground-truth JSON, 4 of them deliberately impossible, each turned into a casual brain dump (ask the LLM to paraphrase the JSON) (1 hr)**

`eval/make_scenarios.py`; the ground truth is built in **Python, not by the LLM**:

- Seeds 1–20 → `data/scenarios/s01.json` … `s20.json` (contract format). 8–12 tasks from a pool of ~40 realistic templates, plus 1–3 fixed events.
- **Feasible by construction (s01–s16):** first plant a valid schedule, then derive matching constraints (deadlines ≥ planted end, windows containing the planted interval, dependencies only from earlier to later planted tasks). Store it as `"planted_schedule"`. No need to wait for A's CSP.
- **Infeasible (s17–s20):** 2 × `overload`, 1 × `deadline_capacity`, 1 × `cycle` (stated naturally).
- Apply `split_long_tasks` to the ground truth.
- **Brain dump:** Gemini (`json_mode=False`) paraphrases the JSON as a casual first-person dump that mentions every task, event, deadline, window, dependency, and approximate duration, with no lists and no ids.
- After Sync 1, confirm with A's `solve_csp` that feasible ⇔ `status == "ok"` on all 20.

#### Block 2 (Day 1, 13:00–15:30)

**3. LLM-alone baseline: ask the LLM to "make a schedule" for each scenario directly, then grade every one with A's validator. This produces your headline result early (1 hr)**

- `llm_make_schedule(text, problem, given_tasks=False)`: by default Gemini sees **only the brain dump**, the same input our system gets, and returns `{"task": name, "start", "end"}` blocks. The names are matched to the ground-truth ids (a long task done as one block is cut into its official parts), so it is graded against the same truth as our system. With `given_tasks=True` Gemini also gets the true task ids, durations and fixed events (measures scheduling only; kept as a second result). Unparsable output is passed as-is, so `validate` reports `bad_format`.
- `eval/baseline_llm.py`: grade every scenario with `symbolic.validate(scenario["problem"], schedule)`. Save `results/baseline_llm.csv` (one row per violation: `scenario, feasible, type, task_ids, message`) and a summary: violations per scenario, % of scenarios with ≥ 1 violation, and whether the LLM admitted the 4 infeasible scenarios were impossible.

**4. Extraction accuracy: compare `extract()` output with the ground truth (task count, durations, dependencies) (30 min)**

`eval/extraction_accuracy.py`: match extracted tasks to true ones by name (`difflib.SequenceMatcher`, greedy, threshold 0.5). Per scenario: task count (extracted vs. true), matched %, duration exact-match %, deadline match %, dependency precision/recall, fixed events matched. Save `results/extraction_accuracy.csv`. Keep the matcher reusable; `full_system.py` needs it.

**5. Gradio skeleton: text box → extracted task list (for user confirmation) → timeline chart (Plotly) → "something changed" box for re-planning (1 hr)**

- `plan(problem, method="sa", seed=0)`: `check_feasibility` → `solve_csp` → optimizer (`"csp"` = none, `"hc"`, `"sa"`, `"aco"`) → `validate` → result JSON plus `"violations"`. `plan_from_text` = `extract` + `plan`.
- UI (only under `if __name__ == "__main__":`, `share=True` for Colab):
  1. Brain-dump textbox (prefilled with example1) + "Extract".
  2. Editable task table (`gr.Dataframe`) + fixed-events table, for the user to confirm.
  3. Method dropdown (CSP / Hill climbing / Simulated annealing / Ant colony) + "Plan my day".
  4. Plotly timeline (`px.timeline` on a dummy date): fixed events gray, tasks colored by `context`, deep tasks outlined; then the cost breakdown and either "✅ 0 violations" or the infeasibility `message` in a red box.
  5. "Something changed" textbox + "Now" time → `extract_change` (Gemini → Change JSON) → B's `replan` → updated timeline with moved tasks highlighted.

#### Sync 1 (15:30–16:00)

Push. Feed `extract` output for example1-3 straight into A's `solve_csp` and B's optimizers. Any crash or mismatch is settled by the contract.

#### Day 2

- **09:00–10:00 Integration:** wire the real A/B functions into `app.py`. `eval/full_system.py`: for every scenario, `plan_from_text(brain_dump)`, then (a) validate against the extracted problem (0 by construction) and (b) map extracted ids to true ids with the step-4 matcher and validate against the ground truth (an honest measure of extraction errors). For infeasible scenarios, record whether the system said so. Also `plan(scenario["problem"])` on the ground truth (0 violations everywhere). Save `results/full_system.csv`.
- **Chart** `results/violations.png`: grouped bars per violation type, "LLM alone" vs. "Neuro-symbolic" over the 16 feasible scenarios, plus a panel of infeasible scenarios detected (out of 4). Title: **"Constraint violations: LLM alone vs. neuro-symbolic"**.
- **10:00–10:30:** record the demo: type the intro brain dump → confirm tasks → plan → switch optimizer → "my 3pm meeting ran until 4:30" → replan.
- **10:30–11:30:** edit the video (A's slides, B's charts, the violations chart, the demo).

**Done when:** the baseline violation numbers exist, and the demo shows a schedule from typed text.

---

## Shared contract (single source of truth)

This section is the agreement between the three modules. It gets confirmed at kickoff and then frozen. If it must change, agree in the team chat first, edit **this section only**, and tell everyone. Never change the format silently inside your own module.

### Time

- Times are strings `"HH:MM"`, 24-hour, e.g. `"09:00"`, `"13:30"`.
- One **slot = 30 minutes**. Slot number = minutes since midnight // 30, so `"00:00"` → 0, `"10:30"` → 21, `"22:00"` → 44.
- Every duration is a multiple of 30 minutes (extraction rounds up).
- Intervals are half-open `[start, end)`. Two intervals overlap if `a.start < b.end and b.start < a.end`. A task ending at 10:00 and another starting at 10:00 do **not** overlap.

### Problem JSON (output of `llm.extract`, input to everything else)

```json
{
  "day": {"start": "08:00", "end": "22:00"},
  "fixed_events": [
    {"id": "e1", "name": "Class", "start": "10:00", "end": "12:00"},
    {"id": "e2", "name": "Meeting", "start": "15:00", "end": "16:00"}
  ],
  "tasks": [
    {"id": "t1", "name": "Read the paper", "duration_min": 60, "deadline": null, "window": null,
     "depends_on": [], "deep": true, "context": "study", "parent": null},
    {"id": "t2_1", "name": "Write AI report (part 1)", "duration_min": 120, "deadline": null, "window": null,
     "depends_on": ["t1"], "deep": true, "context": "writing", "parent": "t2"},
    {"id": "t2_2", "name": "Write AI report (part 2)", "duration_min": 60, "deadline": null, "window": null,
     "depends_on": ["t2_1"], "deep": true, "context": "writing", "parent": "t2"},
    {"id": "t3", "name": "Reply to professor's email", "duration_min": 30, "deadline": null, "window": null,
     "depends_on": [], "deep": false, "context": "email", "parent": null},
    {"id": "t4", "name": "Call mom", "duration_min": 30, "deadline": null, "window": {"start": "18:00", "end": "22:00"},
     "depends_on": [], "deep": false, "context": "personal", "parent": null}
  ]
}
```

| Field | Meaning |
|---|---|
| `day` | The working day. Nothing may be scheduled outside it. Always `08:00`–`22:00` (scope lock). |
| `fixed_events` | Busy blocks that cannot move (classes, meetings). Ids are `e1`, `e2`, … |
| `tasks[].id` | Unique: `t1`, `t2`, …; split parts are `t2_1`, `t2_2`, … |
| `duration_min` | Multiple of 30, **at most 120** (longer tasks are split). |
| `deadline` | Task must **end** at or before this time, or `null`. Deadlines on other days ("due Friday") become `null`. |
| `window` | Task must lie fully inside `[window.start, window.end)`, or `null` (= whole day). "Tonight" = `18:00`–`22:00`, "this morning" = `08:00`–`12:00`, "this afternoon" = `12:00`–`18:00`. |
| `depends_on` | Ids that must **end** before this task **starts**. |
| `deep` | `true` for focus work (writing, coding, studying, reading papers). Used by the cost function. |
| `context` | One of `writing`, `coding`, `study`, `email`, `admin`, `errands`, `exercise`, `personal`, `chores`. Used for context-switch cost. |
| `parent` | For split parts, the original id (`"t2"`); otherwise `null`. |

**Splitting rule** (in `llm.split_long_tasks`, applied to extracted problems **and** to ground truth): a task longer than 120 min becomes parts of at most 120 min, ids `tX_1`, `tX_2`, …, names suffixed `(part k)`. Part *k+1* depends on part *k*. The original's `depends_on` goes to part 1. Any task that depended on `tX` now depends on the **last** part. The deadline goes to the last part; the window goes to every part.

### Schedule JSON (output of every solver and optimizer, input to `validate`)

A list with exactly one entry per task. Fixed events are **not** included.

```json
[
  {"task_id": "t1", "start": "08:00", "end": "09:00"},
  {"task_id": "t3", "start": "09:00", "end": "09:30"}
]
```

### Violation JSON (output of `symbolic.validate`)

```json
{"type": "overlap", "task_ids": ["t2_1", "e1"], "message": "t2_1 (09:00-11:00) overlaps e1 Class (10:00-12:00)"}
```

`type` is one of: `overlap`, `missed_deadline`, `broken_dependency`, `outside_window`, `outside_day`, `missing_task`, `duplicate_task`, `unknown_task`, `wrong_duration`, `bad_format`. `validate` returns `[]` when the schedule is valid. It must **never crash** on garbage input (the LLM baseline will send garbage); it reports `bad_format` instead.

"Overbooked day" in the chart = the problem is infeasible but the schedule claims to fit everything. It shows up as `overlap` / `outside_day` / `missed_deadline` violations, so no extra type is needed.

### Infeasibility reason JSON (output of `symbolic.check_feasibility`)

```json
{"type": "overload", "need": 9.0, "have": 6.0, "message": "You have 9.0 hours of tasks but only 6.0 free hours."}
{"type": "deadline_capacity", "deadline": "12:00", "need": 3.0, "have": 2.0, "task_ids": ["t1", "t4"], "message": "..."}
{"type": "cycle", "task_ids": ["t2", "t5", "t2"], "message": "..."}
{"type": "empty_domain", "task_ids": ["t3"], "message": "t3 has no valid start time"}
{"type": "no_solution", "message": "No schedule satisfies all constraints."}
```

Hours are floats. Every reason has a human-readable `message`, which the demo shows as-is.

### Result JSON (output of `solve_csp`, every optimizer, and `app.plan`)

```json
{"status": "ok", "schedule": [...], "cost": 12.5, "order": ["t1", "t3", "t2_1"], "runtime_s": 0.41, "history": [15.0, 13.2, 12.5]}
{"status": "infeasible", "reason": {...infeasibility reason...}}
```

`solve_csp` fills `schedule`, `runtime_s`, and `nodes`. Optimizers also fill `cost`, `order`, `history` (best cost per iteration). `replan` also returns `"moved": ["t4", "t6"]`.

### Change JSON (input to `optimize.replan`, made by `llm.extract_change`)

```json
{
  "now": "16:30",
  "done": ["t1", "t3"],
  "new_events": [{"id": "e3", "name": "Meeting overran", "start": "16:00", "end": "16:30"}]
}
```

Tasks in `done`, and any task that started before `now`, are frozen at their old times. Everything else must start at or after `now`. "My 3pm meeting ran until 4:30" becomes a new busy block from the meeting's old end to 16:30.

### Scenario file (`data/scenarios/sNN.json`, made by C)

```json
{
  "id": "s07",
  "seed": 7,
  "feasible": false,
  "infeasible_kind": "overload",
  "problem": { ...ground-truth problem JSON, already split... },
  "brain_dump": "ugh ok so today I have to finish the report by 3..."
}
```

20 scenarios, `s01`–`s20`, 8–12 tasks each, 4 infeasible (`s17`–`s20`). `infeasible_kind` is `null` for feasible scenarios, otherwise a reason type. Feasible scenarios also carry `"planted_schedule"`, the valid schedule the generator built them from.

**Extra keys are allowed and ignored.** Example files (`data/examples/exampleN.json`) are a Problem JSON plus a hand-made `"reference_schedule"`; every function must ignore keys it doesn't know.

### Public functions

```python
# symbolic.py  (A): imports nothing from our other modules
SLOT_MIN = 30
to_slot(hhmm: str) -> int
to_time(slot: int) -> str
dur_slots(task: dict) -> int
busy_intervals(problem: dict) -> list[tuple[int, int]]           # fixed events as slot intervals
free_intervals(problem: dict) -> list[tuple[int, int]]           # day minus fixed events
free_slots(problem: dict) -> set[int]
schedule_to_slots(schedule: list) -> dict[str, tuple[int, int]]  # task_id -> (start, end)
slots_to_schedule(placement: dict[str, int], problem: dict) -> list  # task_id -> start slot  =>  schedule JSON
validate(problem: dict, schedule: list) -> list[dict]
build_domains(problem: dict) -> dict[str, list[int]]            # valid start slots per task
check_feasibility(problem: dict) -> dict | None                  # reason, or None if no obvious problem
solve_csp(problem: dict) -> dict                                 # result JSON

# optimize.py  (B): imports only symbolic
decode(problem: dict, order: list[str]) -> list | None           # schedule JSON or None
cost(problem: dict, schedule: list) -> float
cost_breakdown(problem: dict, schedule: list) -> dict            # {"switches", "deep_pm", "finish", "total"}
hill_climb(problem, seed=0, restarts=10, init_order=None) -> dict
simulated_annealing(problem, seed=0, t0=10.0, cooling=0.95, iters=2000, init_order=None) -> dict
ant_colony(problem, seed=0, ants=20, iters=50, alpha=1.0, beta=2.0, rho=0.5) -> dict
replan(problem: dict, old_schedule: list, change: dict, seed: int = 0) -> dict

# llm.py  (C): imports only symbolic
call_llm(prompt: str, system: str | None = None, json_mode: bool = True) -> str  # the ONLY Gemini call; cached
extract(text: str) -> dict                                       # problem JSON; raises ExtractionError after 1 retry
extract_change(text: str, problem: dict, schedule: list) -> dict  # change JSON
split_long_tasks(problem: dict) -> dict
llm_make_schedule(text: str, problem: dict, given_tasks: bool = False) -> list
                                                                 # LLM-alone baseline from the brain dump only; problem is used
                                                                 # only to map task names to ids -> schedule JSON (may be invalid)

# app.py  (C): imports all three; Gradio UI only starts under `if __name__ == "__main__":`
plan(problem: dict, method: str = "sa", seed: int = 0) -> dict   # check_feasibility -> solve_csp -> optimizer -> validate
plan_from_text(text: str, method: str = "sa", seed: int = 0) -> dict
```

Rules every function follows:

- **Pure:** never mutate the `problem` or `schedule` you receive. Copy first.
- **Seeded:** anything random takes `seed` and uses `random.Random(seed)`, never the global RNG.
- **No printing** in library code; return data. Scripts in `eval/` and notebooks may print.
- Stick to the Python standard library in `symbolic.py` and `optimize.py`. `llm.py` uses `google-genai`, `app.py` uses `gradio` and `plotly`, and charts use `matplotlib`.

---

## Repository layout

```
README.md               plan + shared contract
requirements.txt        shared, append-only
symbolic.py             A
optimize.py             B
llm.py                  C
app.py                  C  (glue: plan(), plan_from_text(), Gradio demo)
data/examples/          all: example1-3.txt (brain dump) + .json (hand-written truth); A: example_overload.json
data/scenarios/         C  s01.json ... s20.json
cache/llm/              C  cached Gemini responses (committed, so everyone can rerun without hitting rate limits)
eval/                   B: bench_optimizers.py   C: make_scenarios.py, baseline_llm.py, extraction_accuracy.py, full_system.py
results/                CSVs and PNG charts (each person writes only their own files)
tests/                  test_symbolic.py (A), test_optimize.py (B), test_llm.py (C)
notebooks/              scratch Colab notebooks, prefixed with your letter (A_, B_, C_)
prompt/                 one prompt per member for their AI coding assistant
```

## Run the symbolic core

From the repository root, use Python 3.10 or newer. The symbolic core uses the standard library. Install pytest to run its tests.

```bash
python -m pip install pytest
python -m pytest -q -rs tests/test_symbolic.py
```

The overload example runs independently of Gemini, the optimizers, and the demo.

```bash
python -c "import json; from pathlib import Path; from symbolic import solve_csp; p = json.loads(Path('data/examples/example_overload.json').read_text(encoding='utf-8')); print(solve_csp(p)['reason']['message'])"
```

Expected output is “You have 9.0 hours of tasks but only 6.0 free hours.”

## Results from the symbolic core

The Person A checkpoint passed 58 tests. An independent exhaustive search agreed with the CSP solver on all 1,200 generated small problems, including 639 feasible cases. The validator accepted the CSP schedule in every feasible case.

The six tests for the three shared examples activate when the kickoff files land. The 20-scenario integration run, optimizer charts, and LLM violation chart are pending the corresponding team code and data.

## Working in Colab

```python
!git clone https://github.com/<team>/<repo>.git && cd <repo> && pip install -q -r requirements.txt
import sys; sys.path.insert(0, "/content/<repo>")
from google.colab import userdata; import os; os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
```

Edit only your own `.py` file, then commit and push it. Use `importlib.reload(module)` after pulling teammates' changes. **Never commit an API key** (`.env` is git-ignored).

## Git workflow

- Commit only files you own. Run `git pull --rebase` before every push.
- Push at least before lunch, at Sync 1 (15:30), and before Day 2 integration.
- Something in another person's module looks wrong? Tell them; don't fix it in their file.
