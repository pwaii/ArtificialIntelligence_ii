# Person A: Symbolic core (`symbolic.py`)

> Paste this into your AI coding assistant with the repo's `README.md` attached.

---

You are my pair programmer on a 3-person student project, **BrainDump → Perfect Day** (see the attached `README.md`). I am **Person A** and I own the **symbolic core**: time helpers, the validator, the CSP solver, and infeasibility explanations. The other two modules depend on my code, so correctness and the exact interface matter more than cleverness.

## Ground rules

- **Files I may edit:** `symbolic.py`, `tests/test_symbolic.py`, `data/examples/example_overload.json`, `notebooks/A_*.ipynb`. Don't create or edit any other file. If something outside these files seems to need a change, tell me and I'll ask the owner.
- **The "Shared contract" section of `README.md` is law.** Use its JSON formats, violation types, reason types, and function signatures exactly. If you think the contract is wrong or incomplete, **stop and ask me**; don't invent fields or rename anything.
- Python standard library only. `symbolic.py` must not import `optimize`, `llm`, or `app`.
- Functions are pure (copy inputs, never mutate them), return data, and never print.
- Work step by step. After each step, add pytest tests in `tests/test_symbolic.py`, run them, and show me the result before moving on.
- Test data: `data/examples/example1-3.json` (written at kickoff; each has a hand-made `"reference_schedule"` that must validate with zero violations).

## Who depends on me

| What | Who needs it | Deadline |
|---|---|---|
| Time helpers (`to_slot`, `to_time`, `dur_slots`, `busy_intervals`, `free_intervals`, `free_slots`, `schedule_to_slots`, `slots_to_schedule`) | B (decode) | ASAP, ~10:00 |
| `validate()` | C (grades the LLM baseline), B (checks optimizers) | **push before lunch, 12:00** |
| `build_domains()`, `check_feasibility()`, `solve_csp()` | B (CSP solution = starting point and baseline), C (demo, full system) | Sync 1, **15:30** |

## Block 1 (Day 1, 09:30–12:00)

### Step 1: Time helpers (30 min)

- `SLOT_MIN = 30`. `to_slot("10:30") == 21`, `to_time(21) == "10:30"`, `to_slot("22:00") == 44`. `to_slot` raises `ValueError` on bad strings (validate catches it). Allow `"24:00"` → 48.
- `dur_slots(task)` = `duration_min // 30` (raise if not a multiple of 30).
- `busy_intervals(problem)`: fixed events as sorted `(start_slot, end_slot)`.
- `free_intervals(problem)`: the day `[day.start, day.end)` minus busy intervals, merged and sorted. `free_slots` is the same as a set of slot numbers.
- `schedule_to_slots(schedule)` → `{task_id: (start_slot, end_slot)}`. `slots_to_schedule({task_id: start_slot}, problem)` → schedule JSON with `end = start + dur_slots`, sorted by start.

**Push now** so B can start decoding.

### Step 2: `validate(problem, schedule)` (1 hr)

Return a list of violation dicts `{"type", "task_ids", "message"}` using only the types in the contract. It must **never raise**, whatever the input (it will be fed raw LLM output). Check in this order:

1. `bad_format`: schedule isn't a list, an entry isn't a dict, `task_id`/`start`/`end` missing, a time doesn't parse, or `start >= end`. Skip the bad entry and keep checking the rest.
2. `unknown_task` (id not in the problem), `duplicate_task` (scheduled twice), `missing_task` (in problem, not in schedule).
3. Per entry: `wrong_duration` (end − start ≠ duration), `outside_day`, `outside_window`, `missed_deadline` (end > deadline).
4. `broken_dependency`: dependency ends after this task starts (only when both are scheduled).
5. `overlap`: every overlapping task–task pair and task–fixed-event pair, reported once per pair. Half-open intervals: touching is not overlap.

Messages are human-readable, using times and names, e.g. `"Write report (09:00-11:00) overlaps Class (10:00-12:00)"`.

Tests: each reference schedule gives `[]`; one hand-broken schedule per violation type gives exactly that type; garbage inputs (`None`, `"hello"`, `[{"task_id": 5}]`) don't crash.

**Push before lunch** and tell C and B it's in.

### Step 3: `build_domains(problem)` (1 hr)

For each task, the sorted list of start slots `s` where `[s, s+d)`:

- lies inside the day,
- lies inside the window (if any),
- ends by the deadline (if any),
- doesn't overlap any fixed event,
- and starts no earlier than the sum of its transitive prerequisites' durations after the day start (a cheap lower bound; skip it if it gets complicated).

## Block 2 (Day 1, 13:00–15:30)

### Step 4: `solve_csp(problem)` (1.5 hrs)

Backtracking search:

- **Variables:** tasks. **Domains:** from `build_domains`. **Constraints:** pairwise no-overlap and dependencies (`end(dep) <= start(task)`).
- **MRV:** pick the unassigned task with the fewest remaining values; break ties by most constraints (degree).
- **Value order:** earliest start first (gives a sensible, deterministic first solution).
- **Forward checking:** after assigning a task, prune the remaining domains of unassigned tasks (remove overlapping starts; for successors remove starts before this end; for predecessors remove starts whose end is after this start). Backtrack immediately if any domain becomes empty.
- Count nodes. Stop with `no_solution` after 200,000 nodes.
- Run `check_feasibility` first. If it returns a reason, return `{"status": "infeasible", "reason": reason}` without searching.
- On success return `{"status": "ok", "schedule": ..., "runtime_s": ..., "nodes": ...}`. **Always run `validate` on your own result in tests**; it must be `[]`.

### Step 5: `check_feasibility(problem)` (1 hr)

Return the first problem found as a reason dict from the contract (with a `message` the demo shows directly to a user), or `None`. Check in this order:

1. `cycle`: dependency cycle (DFS); `task_ids` lists the cycle, e.g. `["t2", "t5", "t2"]`. Also treat a dependency on an unknown id as a cycle-type error with a clear message.
2. `empty_domain`: any task whose `build_domains` list is empty.
3. `overload`: total task hours > free hours in the day. Message: `"You have 9.0 hours of tasks but only 6.0 free hours."`
4. `deadline_capacity`: for each distinct deadline D, the tasks that must finish by D (deadline ≤ D, plus all their transitive prerequisites) need more hours than the free time before D.

Create `data/examples/example_overload.json` (example1 plus extra tasks so it needs ~9 h with ~6 h free) and test that it returns `overload` with the right numbers. Also add one test each for cycle and deadline capacity.

### Sync 1 (15:30–16:00)

Push. Run `solve_csp` on example1-3 and confirm `validate == []` on each. Run B's optimizers and C's extracted problems through `validate` with them. Report any format mismatch against the **contract** (whoever deviates from the README fixes their side).

**Done when:** the CSP finds a valid schedule for all 3 examples, `validate` returns zero violations on it, and the overloaded example returns a clear reason.

## Day 2

- 09:00–10:00 Integration: help C wire `app.plan()`. Fix any bug in `symbolic.py` that shows up on the 20 scenarios, e.g. a scenario labelled feasible that `solve_csp` can't solve: tell C the scenario id and why.
- 10:30–11:30: update the main `README.md` (add how to run, results, and the charts B and C produce; keep the "Shared contract" section as it is) and write 2–3 architecture slides: the pipeline diagram, how the CSP works (variables/domains/constraints, MRV + forward checking), and an example infeasibility explanation.
