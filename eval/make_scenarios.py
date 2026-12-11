"""Generate the 20 test scenarios in data/scenarios/.

Ground truth is built in Python, not by the LLM. Feasible scenarios (s01-s16) start from a planted
valid schedule and only get constraints that schedule satisfies. s17-s20 are deliberately impossible.
Gemini then paraphrases each one into a casual brain dump.

    python eval/make_scenarios.py            # ground truth + brain dumps (needs GEMINI_API_KEY or cache)
    python eval/make_scenarios.py --no-llm   # ground truth only; keeps existing brain dumps
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402
import symbolic  # noqa: E402

OUT_DIR = ROOT / "data" / "scenarios"
DAY_START, DAY_END = symbolic.to_slot("08:00"), symbolic.to_slot("22:00")
INFEASIBLE = {17: "overload", 18: "overload", 19: "deadline_capacity", 20: "cycle"}

# name, minutes, deep, context
TEMPLATES = [
    ("Write AI report", 180, True, "writing"),
    ("Draft blog post", 90, True, "writing"),
    ("Write project proposal", 120, True, "writing"),
    ("Edit thesis chapter", 120, True, "writing"),
    ("Fix login bug", 90, True, "coding"),
    ("Write unit tests", 60, True, "coding"),
    ("Review teammate's pull request", 60, True, "coding"),
    ("Refactor data pipeline", 120, True, "coding"),
    ("Read the research paper", 60, True, "study"),
    ("Study for statistics exam", 120, True, "study"),
    ("Do practice problems", 90, True, "study"),
    ("Watch lecture recording", 60, True, "study"),
    ("Review flashcards", 30, False, "study"),
    ("Reply to professor's email", 30, False, "email"),
    ("Answer team emails", 30, False, "email"),
    ("Email landlord about the sink", 30, False, "email"),
    ("Send invoice to client", 30, False, "email"),
    ("Pay electricity bill", 30, False, "admin"),
    ("Fill out scholarship form", 60, False, "admin"),
    ("Book dentist appointment", 30, False, "admin"),
    ("Update CV", 60, False, "admin"),
    ("Plan next week", 30, False, "admin"),
    ("Buy groceries", 60, False, "errands"),
    ("Pick up package at post office", 30, False, "errands"),
    ("Return library books", 30, False, "errands"),
    ("Go to the bank", 30, False, "errands"),
    ("Gym workout", 60, False, "exercise"),
    ("Go for a run", 30, False, "exercise"),
    ("Yoga", 60, False, "exercise"),
    ("Call mom", 30, False, "personal"),
    ("Video call with friend", 60, False, "personal"),
    ("Practice guitar", 30, False, "personal"),
    ("Do laundry", 60, False, "chores"),
    ("Clean my room", 60, False, "chores"),
    ("Cook dinner", 60, False, "chores"),
    ("Wash the dishes", 30, False, "chores"),
]
# prerequisite -> dependent pairs that read naturally in a brain dump
NATURAL_DEPS = [
    ("Read the research paper", "Write AI report"),
    ("Buy groceries", "Cook dinner"),
    ("Cook dinner", "Wash the dishes"),
    ("Fix login bug", "Write unit tests"),
    ("Study for statistics exam", "Do practice problems"),
    ("Update CV", "Fill out scholarship form"),
    ("Watch lecture recording", "Review flashcards"),
]
EVENTS = [
    ("AI lecture", 120), ("Team meeting", 60), ("Lunch with Sam", 60), ("Doctor appointment", 60),
    ("Lab session", 120), ("Group project meeting", 60), ("Part-time job shift", 120), ("Seminar", 90),
]
PERIODS = [("08:00", "12:00"), ("12:00", "18:00"), ("18:00", "22:00"), ("09:00", "17:00")]


def _time(slot):
    return symbolic.to_time(slot)


def _pick_events(rng):
    chosen = rng.sample(EVENTS, rng.choice([1, 2, 2, 3, 3]))
    placed = []
    for name, minutes in chosen:
        length = minutes // 30
        for _ in range(50):  # retry the time, keeping at least 30 min between events
            start = 2 * rng.randrange(9, 19 - length // 2) if minutes % 60 == 0 else \
                rng.randrange(symbolic.to_slot("09:00"), symbolic.to_slot("19:00") - length + 1)
            if not any(start < end + 1 and other < start + length + 1 for _, other, end in placed):
                placed.append((name, start, start + length))
                break
    placed.sort(key=lambda event: event[1])
    return [{"id": f"e{i}", "name": name, "start": _time(start), "end": _time(end)}
            for i, (name, start, end) in enumerate(placed, start=1)]


def _pick_tasks(rng, count):
    """Pick templates, preferring to include natural dependency pairs, at most one task over 2 hours."""
    by_name = {t[0]: t for t in TEMPLATES}
    chosen = []
    for before, after in rng.sample(NATURAL_DEPS, rng.randint(1, 3)):
        for name in (before, after):
            if by_name[name] not in chosen:
                chosen.append(by_name[name])
    pool = [t for t in TEMPLATES if t not in chosen]
    rng.shuffle(pool)
    for template in pool:
        if len(chosen) >= count:
            break
        if template[1] > 120 and any(t[1] > 120 for t in chosen):
            continue
        chosen.append(template)
    chosen = chosen[:count]
    names = {t[0] for t in chosen}
    tasks = [
        {"id": f"t{i}", "name": name, "duration_min": minutes, "deadline": None, "window": None,
         "depends_on": [], "deep": deep, "context": context, "parent": None}
        for i, (name, minutes, deep, context) in enumerate(chosen, start=1)
    ]
    ids = {task["name"]: task["id"] for task in tasks}
    for before, after in NATURAL_DEPS:
        if before in names and after in names:
            next(t for t in tasks if t["name"] == after)["depends_on"].append(ids[before])
    return tasks


def _topo_shuffle(rng, tasks):
    order = tasks[:]
    rng.shuffle(order)
    placed, result = set(), []
    while order:
        task = next(t for t in order if set(t["depends_on"]) <= placed)
        order.remove(task)
        placed.add(task["id"])
        result.append(task)
    return result


def _plant(rng, problem):
    """Place every task (before splitting) in a random dependency-respecting order with random gaps."""
    busy = [(symbolic.to_slot(e["start"]), symbolic.to_slot(e["end"])) for e in problem["fixed_events"]]
    tasks = _topo_shuffle(rng, problem["tasks"])
    total = sum(t["duration_min"] // 30 for t in tasks)
    free = DAY_END - DAY_START - sum(end - start for start, end in busy)
    slack = free - total
    if slack < 2:
        return None
    gaps = [0] * len(tasks)
    for _ in range(rng.randint(0, slack - 1)):
        gaps[rng.randrange(len(tasks))] += 1
    placement, cursor = {}, DAY_START
    for task, gap in zip(tasks, gaps):
        length = task["duration_min"] // 30
        start = cursor + gap
        while True:
            clash = [end for b_start, end in busy if start < end and b_start < start + length]
            if not clash:
                break
            start = max(clash)
        if start + length > DAY_END:
            return None
        placement[task["id"]] = (start, start + length)
        cursor = start + length
    return placement


def _add_constraints(rng, problem, placement):
    """Add deadlines and windows that the planted schedule satisfies."""
    for task in problem["tasks"]:
        start, end = placement[task["id"]]
        roll = rng.random()
        if roll < 0.3:
            deadline = min(DAY_END, end + rng.choice([0, 1, 2, 2, 4]))
            # round up to a full hour so it reads naturally ("by 3pm")
            deadline = min(DAY_END, deadline + deadline % 2)
            task["deadline"] = _time(deadline)
        elif roll < 0.45:
            fits = [p for p in PERIODS if symbolic.to_slot(p[0]) <= start and end <= symbolic.to_slot(p[1])]
            if fits:
                window = rng.choice(fits)
                task["window"] = {"start": window[0], "end": window[1]}


def _planted_schedule(problem, placement):
    """Planted schedule for the split problem: parts of a long task sit back to back."""
    schedule, cursor = [], {}
    for task in problem["tasks"]:  # parts appear in order, so each starts where the previous ended
        parent = task["parent"] or task["id"]
        start = cursor.get(parent, placement[parent][0])
        end = start + task["duration_min"] // 30
        cursor[parent] = end
        schedule.append({"task_id": task["id"], "start": _time(start), "end": _time(end)})
    return sorted(schedule, key=lambda entry: entry["start"])


def build(seed):
    rng = random.Random(seed)
    kind = INFEASIBLE.get(seed)
    for _ in range(1000):
        events = _pick_events(rng)
        if kind == "overload":
            tasks = _pick_tasks(rng, rng.randint(10, 12))
            problem = {"day": dict(llm.DAY), "fixed_events": events, "tasks": tasks}
            free = len(symbolic.free_slots(problem)) * 30
            # pad durations until the work clearly exceeds the free time
            while sum(t["duration_min"] for t in tasks) <= free + 60:
                task = rng.choice([t for t in tasks if t["duration_min"] < 120])
                task["duration_min"] += 30
            split = llm.split_long_tasks(problem)
            if (symbolic.check_feasibility(split) or {}).get("type") == kind:
                return split, None
            continue

        tasks = _pick_tasks(rng, rng.randint(8, 12))
        problem = {"day": dict(llm.DAY), "fixed_events": events, "tasks": tasks}
        placement = _plant(rng, problem)
        if placement is None:
            continue
        _add_constraints(rng, problem, placement)

        if kind == "deadline_capacity":
            # an early deadline on several tasks that together don't fit before it
            deadline = rng.choice(["11:00", "12:00", "13:00"])
            problem_d = json.loads(json.dumps(problem))
            before = len([s for s in symbolic.free_slots(problem_d) if s < symbolic.to_slot(deadline)]) * 30
            short = [t for t in problem_d["tasks"] if t["duration_min"] <= 120 and not t["depends_on"]]
            rng.shuffle(short)
            chosen, minutes = [], 0
            for task in short:
                chosen.append(task)
                minutes += task["duration_min"]
                if minutes > before:
                    break
            if minutes <= before:
                continue
            for task in chosen:
                task["deadline"], task["window"] = deadline, None
            split = llm.split_long_tasks(problem_d)
            if (symbolic.check_feasibility(split) or {}).get("type") == kind:
                return split, None
            continue

        if kind == "cycle":
            # A circular wait that people really say: each task waits for the other.
            n = len(problem["tasks"])
            problem["tasks"] += [
                {"id": f"t{n + 1}", "name": "Send thesis draft to supervisor", "duration_min": 30, "deadline": None,
                 "window": None, "depends_on": [f"t{n + 2}"], "deep": False, "context": "email", "parent": None},
                {"id": f"t{n + 2}", "name": "Get supervisor's comments on the draft", "duration_min": 30,
                 "deadline": None, "window": None, "depends_on": [f"t{n + 1}"], "deep": False, "context": "email",
                 "parent": None},
            ]
            split = llm.split_long_tasks(problem)
            if (symbolic.check_feasibility(split) or {}).get("type") == kind:
                return split, None
            continue

        split = llm.split_long_tasks(problem)
        planted = _planted_schedule(split, placement)
        if symbolic.validate(split, planted) == [] and symbolic.check_feasibility(split) is None:
            return split, planted
    raise RuntimeError(f"Could not build scenario for seed {seed}")


# --------------------------------------------------------------------------- brain dumps

DUMP_SYSTEM = """Rewrite a structured day plan as the casual, messy brain dump a busy student would
type into a planner app: first person, informal, one or two paragraphs, not a list, no ids, no JSON.
Mention EVERY task with its rough duration, EVERY fixed event with its time, every deadline
("by 3pm"), every time window ("tonight", "in the morning", "between 9 and 5"), and every
"X before Y" order. You may reorder things and add a little personality, but add no new tasks,
events or constraints. Keep every order exactly as given, even if two orders contradict each other:
real people sometimes write impossible plans, and that must stay visible."""


def brain_dump(problem):
    names = {t["id"]: t["name"] for t in problem["tasks"]}
    parents = {}
    for task in problem["tasks"]:  # describe the unsplit task once
        key = task["parent"] or task["id"]
        entry = parents.setdefault(key, {"task": task["name"].split(" (part ")[0], "minutes": 0, "after": []})
        entry["minutes"] += task["duration_min"]
        if task["deadline"]:
            entry["finish_by"] = task["deadline"]
        if task["window"]:
            entry["only_between"] = f"{task['window']['start']}-{task['window']['end']}"
        for dep in task["depends_on"]:
            dep_task = next(t for t in problem["tasks"] if t["id"] == dep)
            if (dep_task["parent"] or dep_task["id"]) != key:
                entry["after"].append(names[dep].split(" (part ")[0])
    for entry in parents.values():
        if not entry["after"]:
            del entry["after"]
    plan = {"fixed_events": [{"what": e["name"], "from": e["start"], "to": e["end"]} for e in problem["fixed_events"]],
            "tasks": list(parents.values())}
    return llm.call_llm(json.dumps(plan, indent=1), system=DUMP_SYSTEM, json_mode=False).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-llm", action="store_true", help="skip Gemini; keep any existing brain dumps")
    parser.add_argument("--redo", nargs="*", default=[], help="scenario ids whose brain dump to rewrite, e.g. s20")
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in range(1, 21):
        path = OUT_DIR / f"s{seed:02d}.json"
        problem, planted = build(seed)
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        same_problem = old.get("problem") == problem
        dump = old.get("brain_dump") if same_problem and f"s{seed:02d}" not in args.redo else None
        if not args.no_llm and not dump:
            dump = brain_dump(problem)
        scenario = {
            "id": f"s{seed:02d}",
            "seed": seed,
            "feasible": seed not in INFEASIBLE,
            "infeasible_kind": INFEASIBLE.get(seed),
            "problem": problem,
            "brain_dump": dump,
        }
        if planted is not None:
            scenario["planted_schedule"] = planted
        path.write_text(json.dumps(scenario, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        status = "ok" if dump else "no brain dump yet"
        print(f"{scenario['id']}: {len(problem['tasks']):2d} tasks, {len(problem['fixed_events'])} events, "
              f"{'feasible' if scenario['feasible'] else scenario['infeasible_kind']:17s} {status}")


if __name__ == "__main__":
    main()
