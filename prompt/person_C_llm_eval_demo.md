# Person C: LLM, evaluation, demo (`llm.py`, `app.py`)

> Paste this into your AI coding assistant with the repo's `README.md` attached.

---

You are my pair programmer on a 3-person student project, **BrainDump → Perfect Day** (see the attached `README.md`). I am **Person C** and I own the **neural side and the evaluation**: Gemini extraction, the 20 test scenarios, the LLM-alone baseline (our headline result), extraction accuracy, the Gradio demo, and gluing everything together in `app.py`.

## Ground rules

- **Files I may edit:** `llm.py`, `app.py`, `data/scenarios/`, `cache/llm/`, `eval/baseline_llm.py`, `eval/extraction_accuracy.py`, `eval/full_system.py`, `eval/make_scenarios.py`, `tests/test_llm.py`, `notebooks/C_*.ipynb`, and my own outputs in `results/` (`baseline_llm.csv`, `extraction_accuracy.csv`, `full_system.csv`, `violations*.png`). Don't create or edit any other file. If something outside these files seems to need a change, tell me and I'll ask the owner.
- **The "Shared contract" section of `README.md` is law.** `extract()` must output exactly the Problem JSON format, because A's solver and B's optimizers consume it as-is. If you think the contract is wrong, **stop and ask me**.
- `llm.py` imports only `symbolic` and external libraries. `app.py` imports `symbolic`, `optimize`, `llm`. **Never reimplement A's validator or B's optimizers;** import them. Until they land, `app.py` catches `NotImplementedError` and falls back to the example's `"reference_schedule"`, so the UI is always demoable.
- **Never commit the API key.** Read it from `os.environ["GEMINI_API_KEY"]` (in Colab, set it from `userdata.get("GEMINI_API_KEY")`).
- Work step by step. After each step, add pytest tests (offline: use the cache or a monkeypatched `call_llm`), run them, and show me the result.

## What I get, and what I give

| I receive | From | When |
|---|---|---|
| `validate()` | A | before lunch |
| `solve_csp()`, `check_feasibility()` | A | Sync 1, 15:30 |
| `hill_climb`, `simulated_annealing`, `ant_colony`, `replan` | B | Sync 1, 15:30 |

| I deliver | To | When |
|---|---|---|
| `extract()` working on example1-3 | everyone (format check) | Sync 1, 15:30 |
| `data/scenarios/s01-s20.json` | A (sanity check), B (benchmark) | end of Day 1 |
| baseline violation numbers | team (headline result) | end of Day 1 |
| working `app.py` demo, violations chart, video | team | Day 2 |

## Block 1 (Day 1, 09:30–12:00)

### Step 1: `call_llm` + `extract(text)` (1.5 hrs)

**`call_llm(prompt, system=None, json_mode=True)`** is the only function that talks to Gemini:

- Use the `google-genai` SDK. Put the model name in one constant `GEMINI_MODEL` (the current free-tier Flash model), with `temperature=0`, and `response_mime_type="application/json"` when `json_mode`.
- **Cache:** key = sha256 of `(GEMINI_MODEL, system, prompt, json_mode)`. File = `cache/llm/<key>.json` containing `{"model", "system", "prompt", "response"}`. Return the cached response if present. Cache files get committed, so teammates can rerun everything without a key or rate limits.
- On rate-limit (429) or transient errors, retry with backoff (2 s, 4 s, 8 s, …, max 5 tries).

**`extract(text)`:**

- The system prompt contains the full Problem JSON spec from the contract (fields, id scheme, allowed `context` values, the time phrases → window mapping, "deadlines on other days → null", day always `08:00`–`22:00`, durations rounded up to 30 min, reasonable default durations when not stated, e.g. email 30 min, gym 60 min), one worked example (example1 text → JSON), and "Output only JSON."
- Parse the response with `json.loads`. If parsing **or** a light schema check fails (required keys, types, `HH:MM` format, ids unique, `depends_on` ids exist), retry **once**, appending the error message to the prompt. If that fails too, raise `ExtractionError`.
- Post-process in code, not in the prompt: round durations up to 30, then `split_long_tasks(problem)` per the contract's splitting rule, then fill missing optional fields with defaults (`deadline: null`, `window: null`, `depends_on: []`, `parent: null`).

**`split_long_tasks(problem)`:** implement the splitting rule exactly as written in the contract (pure function, unit-tested on a 3-h task with a dependent and a deadline).

Test on `data/examples/example1-3.txt`: compare against the hand-written JSON. **Push before lunch.**

### Step 2: Scenario generator, `eval/make_scenarios.py` (1 hr)

Generate the ground truth **in Python, not with the LLM**, so it's exactly known:

- Seeds 1–20 → `data/scenarios/s01.json` … `s20.json` in the contract's Scenario format. 8–12 tasks each, drawn from a pool of ~40 realistic templates (name, duration, `deep`, `context`), plus 1–3 fixed events (class, meeting, lunch with a friend).
- **Feasible by construction (16 scenarios):** first plant a hidden valid schedule (place tasks in random order into free slots), then derive constraints consistent with it: some deadlines ≥ the planted end, some windows containing the planted interval, some dependencies only from earlier-planted to later-planted tasks. That way every feasible scenario has a known valid schedule without waiting for A's CSP. Keep the planted schedule in the file under `"planted_schedule"`.
- **Infeasible (4 scenarios, s17–s20):** 2 × `overload` (more task hours than free hours), 1 × `deadline_capacity` (too much work before an early deadline), 1 × `cycle` (A before B, B before A, stated naturally).
- Apply `split_long_tasks` to the ground truth.
- **Brain dump:** ask Gemini (`json_mode=False`) to paraphrase the ground-truth JSON as a casual, first-person brain dump, mentioning every task, every fixed event, every deadline/window/dependency, and approximate durations, but **not** in list form and without ids. Cached.

After Sync 1, run A's `check_feasibility`/`solve_csp` on all 20 and confirm the labels match (feasible ⇔ `status == "ok"`). Fix the generator if not.

## Block 2 (Day 1, 13:00–15:30)

### Step 3: LLM-alone baseline, `eval/baseline_llm.py` (1 hr)

`llm_make_schedule(text, problem)`: give Gemini the brain dump **plus the ground-truth task list (id, name, duration)** and the fixed events, and ask it to "make a schedule for today from 08:00 to 22:00 that respects everything I said" as a JSON list of `{"task_id", "start", "end"}`. Giving it the real ids measures **scheduling** ability only (extraction is measured separately in step 4), and makes grading exact. Return whatever it gives (best-effort JSON parse; on parse failure return the raw string, and `validate` reports `bad_format`).

For each scenario: run it, then grade with **A's `symbolic.validate(scenario["problem"], schedule)`**. Save `results/baseline_llm.csv` with one row per violation (`scenario, feasible, type, task_ids, message`) and a summary: violations per scenario, % of scenarios with ≥ 1 violation, and for infeasible scenarios whether the LLM admitted it was impossible (it should say so instead of producing a schedule). Until `validate` lands, write the script and run it right after lunch.

### Step 4: Extraction accuracy, `eval/extraction_accuracy.py` (30 min)

For each scenario: `extract(brain_dump)` vs. `problem`. Match extracted tasks to ground-truth tasks by name similarity (`difflib.SequenceMatcher`, greedy best match, threshold 0.5). Report per scenario: task count (extracted vs. true), matched %, duration exact-match %, deadline match %, dependency precision/recall (on matched pairs), and fixed events matched. Save `results/extraction_accuracy.csv`, and keep the matching function reusable (`eval/full_system.py` needs it).

### Step 5: Gradio skeleton in `app.py` (1 hr)

- `plan(problem, method="sa", seed=0)`: `check_feasibility` → if infeasible, return the reason; else `solve_csp` → optimizer (`"csp"` = no optimizer, `"hc"`, `"sa"`, `"aco"`) → `validate` → result JSON plus `"violations"`.
- `plan_from_text(text, ...)` = `extract` + `plan`.
- UI (start only under `if __name__ == "__main__":`, `share=True` for Colab):
  1. Textbox for the brain dump + "Extract" button, prefilled with example1.
  2. **Editable task table** (`gr.Dataframe`) so the user can confirm or fix extracted tasks, plus a fixed-events table.
  3. Method dropdown (CSP / Hill climbing / Simulated annealing / Ant colony) + "Plan my day" button.
  4. **Plotly timeline** (`px.timeline` with datetimes on a dummy date): fixed events in gray, tasks colored by `context`, deep tasks outlined. Below it: cost breakdown, and either "✅ 0 violations" or the infeasibility `message` in a red box.
  5. "Something changed" textbox (e.g. *"my 3pm meeting ran until 4:30"*) + "Now" time → `extract_change` → B's `replan` → updated timeline with moved tasks highlighted.
- `extract_change(text, problem, schedule)`: Gemini → Change JSON per the contract.

### Sync 1 (15:30–16:00)

Push. Run `extract` on example1-3 and pass the output straight into A's `solve_csp` and B's optimizers. Any crash or mismatch is checked against the **contract** (whoever deviates from the README fixes their side).

**Done when:** the baseline violation numbers exist, and the demo shows a schedule from typed text.

## Day 2

- **09:00–10:00 Integration:** wire the real A/B functions into `app.py` (remove the fallbacks that are no longer needed). Run `eval/full_system.py`: for each scenario, `plan_from_text(brain_dump)`. Then (a) validate against the extracted problem (must be 0 by construction), and (b) map extracted ids → ground-truth ids with the step-4 matcher and validate against the ground truth (violations here come from extraction errors, which is an honest number to show). For infeasible scenarios, record whether the system correctly reported infeasible. Also run `plan(scenario["problem"])` on the ground truth, which should give 0 violations everywhere. Save `results/full_system.csv`.
- **Chart** `results/violations.png`: grouped bars by violation type, "LLM alone" vs. "Neuro-symbolic" (summed over the 16 feasible scenarios), plus a second panel: infeasible scenarios detected (LLM alone vs. ours, out of 4). Title: **"Constraint violations: LLM alone vs. neuro-symbolic"**. Big fonts.
- **10:00–10:30:** record the demo: type the README intro brain dump → confirm tasks → plan → switch optimizer → "my 3pm meeting ran until 4:30" → replan.
- **10:30–11:30:** edit the video (A's architecture slides, B's optimizer charts, your violations chart, the demo).
