# Kickoff prompt (all three together, Day 1, 09:00–09:30)

> Paste this into one assistant on the shared screen, with the repo's `README.md` attached.

---

You are helping a team of three students start a 1.5-day AI project called **BrainDump → Perfect Day**: an LLM extracts tasks from a messy brain dump, a CSP builds a schedule that satisfies every hard constraint, and metaheuristics (hill climbing, simulated annealing, ant colony) optimize it. The attached `README.md` holds the plan and the **Shared contract** (JSON formats + function signatures). Treat that contract as fixed unless we explicitly change it.

We have 30 minutes. Do these three things, in order.

## 1. Confirm the contract (10 min)

Read the "Shared contract" section and list anything ambiguous or contradictory, as a short numbered list of questions. Don't redesign anything; we only want gaps closed. We'll answer and edit the README ourselves.

## 2. Write 3 example brain dumps and their ground-truth JSON (10 min)

Create `data/examples/example1.txt` … `example3.txt` (casual brain-dump text) and `example1.json` … `example3.json` (problem JSON exactly as in the contract, already split by the splitting rule). All three must be **feasible**. Make them different:

- **example1**: the one from the README intro (AI report 3 h, gym, professor email, call mom tonight, class 10–12, meeting at 3, read paper before the report). 6–8 tasks.
- **example2**: a student exam day: 9–10 tasks, at least 2 deadlines, 2 dependencies, 1 window, 2 fixed events.
- **example3**: a work day: 10–12 tasks with many `email`/`admin` tasks mixed with `coding`, so context-switch batching matters. 3 fixed events.

For each one, also write a valid schedule by hand into the same JSON file under the key `"reference_schedule"` (schedule JSON format), so every module can test against it before the CSP exists. Check by hand that it has no overlap, keeps every deadline/window/dependency, and stays inside 08:00–22:00.

## 3. Stub files (10 min)

Create these files with **every public function from the contract**: correct name, parameters, defaults, type hints, a one-line docstring, and the body `raise NotImplementedError`. Constants such as `SLOT_MIN = 30` get their real values. Add an `ExtractionError(Exception)` class in `llm.py`.

- `symbolic.py`: Person A's functions
- `optimize.py`: Person B's functions, with `import symbolic`
- `llm.py`: Person C's functions, with `import symbolic`
- `app.py`: `plan`, `plan_from_text`, plus `if __name__ == "__main__": pass`, with imports of all three modules

Also create:

- `requirements.txt` with `google-genai`, `gradio`, `plotly`, `matplotlib`, `pandas`, `pytest`
- `.gitignore` with `.env`, `__pycache__/`, `.ipynb_checkpoints/`, `.venv/`
- empty folders with `.gitkeep`: `data/scenarios/`, `cache/llm/`, `eval/`, `results/`, `tests/`, `notebooks/`

Finally, write a tiny `tests/test_imports.py` that imports all four modules and loads the three example JSON files. It must pass.

When done, show me the list of files created. We push to `main`, and then everyone starts their own prompt.
