"""Time conversion, hard-constraint validation, and scheduling."""

import re
from collections import defaultdict
from itertools import combinations
from time import perf_counter


SLOT_MIN = 30
_SLOTS_PER_DAY = 24 * 60 // SLOT_MIN
_MAX_SEARCH_NODES = 200_000


def to_slot(hhmm: str) -> int:
    """Convert a half-hour time, including 24:00, to a slot."""
    if hhmm == "24:00":
        return _SLOTS_PER_DAY
    if not isinstance(hhmm, str) or not re.fullmatch(r"(?:[01][0-9]|2[0-3]):(?:00|30)", hhmm):
        raise ValueError(f"Invalid half-hour time: {hhmm!r}")
    hours, minutes = map(int, hhmm.split(":"))
    return (hours * 60 + minutes) // SLOT_MIN


def to_time(slot: int) -> str:
    """Convert a slot to a 24-hour HH:MM time."""
    if type(slot) is not int or not 0 <= slot <= _SLOTS_PER_DAY:
        raise ValueError(f"Invalid slot: {slot!r}")
    hours, minutes = divmod(slot * SLOT_MIN, 60)
    return f"{hours:02d}:{minutes:02d}"


def dur_slots(task: dict) -> int:
    """Convert a positive integer duration in minutes to slots."""
    minutes = task["duration_min"]
    if type(minutes) is not int or minutes <= 0 or minutes % SLOT_MIN:
        raise ValueError(f"Duration must be a positive multiple of {SLOT_MIN}: {minutes!r}")
    return minutes // SLOT_MIN


def _interval(block: dict) -> tuple[int, int]:
    return to_slot(block["start"]), to_slot(block["end"])


def busy_intervals(problem: dict) -> list[tuple[int, int]]:
    """Return fixed events sorted by start and end."""
    return sorted(_interval(event) for event in problem["fixed_events"])


def free_intervals(problem: dict) -> list[tuple[int, int]]:
    """Return the maximal gaps between fixed events within the day."""
    cursor, day_end = _interval(problem["day"])
    free = []
    for start, end in busy_intervals(problem):
        start, end = min(start, day_end), min(end, day_end)
        if start >= end or end <= cursor:
            continue
        if cursor < start:
            free.append((cursor, start))
        cursor = end
    if cursor < day_end:
        free.append((cursor, day_end))
    return free


def free_slots(problem: dict) -> set[int]:
    """Return the individual slots available for tasks."""
    return {slot for start, end in free_intervals(problem) for slot in range(start, end)}


def schedule_to_slots(schedule: list) -> dict[str, tuple[int, int]]:
    """Convert a schedule into task IDs and their slot intervals."""
    return {entry["task_id"]: _interval(entry) for entry in schedule}


def slots_to_schedule(placement: dict[str, int], problem: dict) -> list:
    """Build schedule entries in start order from task placements."""
    tasks = {task["id"]: task for task in problem["tasks"]}
    return [
        {
            "task_id": task_id,
            "start": to_time(start),
            "end": to_time(start + dur_slots(tasks[task_id])),
        }
        for task_id, start in sorted(placement.items(), key=lambda item: item[1])
    ]


def _overlaps(start: int, end: int, other_start: int, other_end: int) -> bool:
    return start < other_end and other_start < end


def _violation(kind: str, task_ids: list[str], message: str) -> dict:
    return {"type": kind, "task_ids": task_ids, "message": message}


def validate(problem: dict, schedule: list) -> list[dict]:
    """Report hard-constraint violations, including malformed JSON input."""
    if not isinstance(schedule, list):
        return [_violation("bad_format", [], "The schedule must be a JSON list.")]
    try:
        return _validate_entries(problem, schedule)
    except (KeyError, TypeError, ValueError) as error:
        return [_violation("bad_format", [], f"Invalid scheduling problem: {error}")]


def _validate_entries(problem: dict, schedule: list) -> list[dict]:
    violations = []
    entries = []
    by_task = defaultdict(list)
    for index, entry in enumerate(schedule, start=1):
        task_id = entry.get("task_id") if isinstance(entry, dict) else None
        if not isinstance(task_id, str):
            violations.append(_violation("bad_format", [], f"Entry {index} needs a text task_id."))
            continue
        try:
            start, end = _interval(entry)
            if start >= end:
                raise ValueError("start must be earlier than end")
        except (KeyError, ValueError) as error:
            violations.append(_violation("bad_format", [task_id], f"Entry {index} ({task_id}): {error}."))
            continue
        entries.append((task_id, start, end))
        by_task[task_id].append((start, end))

    tasks = {task["id"]: task for task in problem["tasks"]}
    events = [(event["id"], event["name"], *_interval(event)) for event in problem["fixed_events"]]
    day_start, day_end = _interval(problem["day"])
    names = {task_id: task["name"] for task_id, task in tasks.items()}

    for task_id, _, _ in entries:
        if task_id not in tasks:
            violations.append(_violation("unknown_task", [task_id], f"Unknown task: {task_id}."))
    for task_id, intervals in by_task.items():
        if len(intervals) > 1:
            name = names.get(task_id, task_id)
            violations.append(_violation("duplicate_task", [task_id], f"{name} is scheduled {len(intervals)} times."))
    for task_id in tasks:
        if task_id not in by_task:
            violations.append(_violation("missing_task", [task_id], f"{names[task_id]} is missing from the schedule."))

    def describe(task_id, start, end):
        return f"{names.get(task_id, task_id)} ({to_time(start)}-{to_time(end)})"

    for task_id, start, end in entries:
        task = tasks.get(task_id)
        label = describe(task_id, start, end)
        if task is not None and end - start != dur_slots(task):
            minutes = task["duration_min"]
            violations.append(_violation("wrong_duration", [task_id], f"{label} needs {minutes} minutes."))
        if start < day_start or end > day_end:
            day = problem["day"]
            violations.append(_violation("outside_day", [task_id], f"{label} is outside {day['start']}-{day['end']}."))
        if task is None:
            continue
        window = task["window"]
        if window is not None:
            window_start, window_end = _interval(window)
            if start < window_start or end > window_end:
                message = f"{label} is outside its window {window['start']}-{window['end']}."
                violations.append(_violation("outside_window", [task_id], message))
        deadline = task["deadline"]
        if deadline is not None and end > to_slot(deadline):
            violations.append(_violation("missed_deadline", [task_id], f"{label} ends after its {deadline} deadline."))

    for task_id, start, end in entries:
        if task_id not in tasks:
            continue
        for prerequisite in tasks[task_id]["depends_on"]:
            if prerequisite not in tasks:
                continue
            for prereq_start, prereq_end in by_task.get(prerequisite, ()):
                if prereq_end > start:
                    label = describe(task_id, start, end)
                    dependency = describe(prerequisite, prereq_start, prereq_end)
                    violations.append(_violation("broken_dependency", [task_id, prerequisite],
                                                 f"{label} starts before {dependency} finishes."))

    for (task_id, start, end), (other_id, other_start, other_end) in combinations(entries, 2):
        if _overlaps(start, end, other_start, other_end):
            left = describe(task_id, start, end)
            right = describe(other_id, other_start, other_end)
            violations.append(_violation("overlap", [task_id, other_id], f"{left} overlaps {right}."))
    for task_id, start, end in entries:
        for event_id, name, event_start, event_end in events:
            if event_start < event_end and _overlaps(start, end, event_start, event_end):
                label = describe(task_id, start, end)
                event_label = f"{name} ({to_time(event_start)}-{to_time(event_end)})"
                violations.append(_violation("overlap", [task_id, event_id], f"{label} overlaps {event_label}."))
    return violations


def build_domains(problem: dict) -> dict[str, list[int]]:
    """List the starts that satisfy the day, fixed events, window, and deadline."""
    free = free_intervals(problem)
    day_start, day_end = _interval(problem["day"])
    domains = {}
    for task in problem["tasks"]:
        duration = dur_slots(task)
        window = task["window"]
        earliest, latest_end = _interval(window) if window is not None else (day_start, day_end)
        if task["deadline"] is not None:
            latest_end = min(latest_end, to_slot(task["deadline"]))
        domains[task["id"]] = [
            start
            for free_start, free_end in free
            for start in range(max(earliest, free_start), min(latest_end, free_end) - duration + 1)
        ]
    return domains


def check_feasibility(problem: dict) -> dict | None:
    """Return the first detected obstruction to scheduling all tasks."""
    tasks = {task["id"]: task for task in problem["tasks"]}
    prerequisites: dict[str, set[str]] = {}
    path: list[str] = []
    active: set[str] = set()

    def visit(task_id: str) -> dict | None:
        path.append(task_id)
        active.add(task_id)
        required = set()
        for dependency in tasks[task_id]["depends_on"]:
            if dependency not in tasks:
                return {
                    "type": "cycle",
                    "task_ids": [task_id, dependency],
                    "message": f"{tasks[task_id]['name']} depends on unknown task {dependency}.",
                }
            if dependency in active:
                cycle = path[path.index(dependency):] + [dependency]
                names = " → ".join(tasks[key]["name"] for key in cycle)
                return {"type": "cycle", "task_ids": cycle, "message": f"Dependency cycle: {names}."}
            if dependency not in prerequisites:
                reason = visit(dependency)
                if reason is not None:
                    return reason
            required.add(dependency)
            required.update(prerequisites[dependency])
        prerequisites[task_id] = required
        active.remove(task_id)
        path.pop()
        return None

    for task_id in tasks:
        if task_id not in prerequisites:
            reason = visit(task_id)
            if reason is not None:
                return reason

    domains = build_domains(problem)
    for task_id, task in tasks.items():
        if not domains[task_id]:
            return {
                "type": "empty_domain",
                "task_ids": [task_id],
                "message": f"{task['name']} has no valid start time.",
            }

    available_slots = free_slots(problem)
    need = sum(task["duration_min"] for task in tasks.values()) / 60
    have = len(available_slots) * SLOT_MIN / 60
    if need > have:
        return {
            "type": "overload",
            "need": need,
            "have": have,
            "message": f"You have {need:.1f} hours of tasks but only {have:.1f} free hours.",
        }

    deadlines = defaultdict(list)
    for task_id, task in tasks.items():
        if task["deadline"] is not None:
            deadlines[task["deadline"]].append(task_id)

    due = set()
    for deadline in sorted(deadlines):
        for task_id in deadlines[deadline]:
            due.add(task_id)
            due.update(prerequisites[task_id])
        ids = [task_id for task_id in tasks if task_id in due]
        need = sum(tasks[task_id]["duration_min"] for task_id in ids) / 60
        deadline_slot = to_slot(deadline)
        have = sum(slot < deadline_slot for slot in available_slots) * SLOT_MIN / 60
        if need > have:
            return {
                "type": "deadline_capacity",
                "deadline": deadline,
                "need": need,
                "have": have,
                "task_ids": ids,
                "message": f"Tasks due by {deadline} need {need:.1f} hours, but only {have:.1f} hours are free by then.",
            }
    return None


def solve_csp(problem: dict) -> dict:
    """Find the first valid schedule with MRV and forward checking."""
    started_at = perf_counter()
    reason = check_feasibility(problem)
    if reason is not None:
        return {"status": "infeasible", "reason": reason}

    domains = build_domains(problem)
    durations = {task["id"]: dur_slots(task) for task in problem["tasks"]}
    prerequisites = {task["id"]: set(task["depends_on"]) for task in problem["tasks"]}
    successors = {task_id: set() for task_id in domains}
    for task_id, dependencies in prerequisites.items():
        for dependency_id in dependencies:
            successors[dependency_id].add(task_id)
    neighbors = {task_id: prerequisites[task_id] | successors[task_id] for task_id in domains}
    placement = {}
    nodes = 0
    limit_reached = False

    def search(remaining: dict[str, list[int]]) -> bool:
        nonlocal nodes, limit_reached
        if not remaining:
            return True
        # Every pair has a no-overlap constraint, so precedence edges break MRV ties.
        task_id = min(remaining, key=lambda key: (len(remaining[key]), -len(neighbors[key] & remaining.keys()), key))
        for start in remaining[task_id]:
            if nodes >= _MAX_SEARCH_NODES:
                limit_reached = True
                return False
            nodes += 1
            end = start + durations[task_id]
            narrowed = {}
            for other_id, starts in remaining.items():
                if other_id == task_id:
                    continue
                duration = durations[other_id]
                if other_id in successors[task_id]:
                    valid_starts = [other_start for other_start in starts if end <= other_start]
                elif other_id in prerequisites[task_id]:
                    valid_starts = [other_start for other_start in starts if other_start + duration <= start]
                else:
                    valid_starts = [
                        other_start for other_start in starts
                        if not _overlaps(start, end, other_start, other_start + duration)
                    ]
                if not valid_starts:
                    break
                narrowed[other_id] = valid_starts
            else:
                placement[task_id] = start
                if search(narrowed):
                    return True
                del placement[task_id]
                if limit_reached:
                    return False
        return False

    if search(domains):
        return {
            "status": "ok",
            "schedule": slots_to_schedule(placement, problem),
            "runtime_s": perf_counter() - started_at,
            "nodes": nodes,
        }
    message = "No schedule satisfies all constraints."
    if limit_reached:
        message = f"Search reached its {_MAX_SEARCH_NODES:,}-node limit without finding a schedule."
    return {"status": "infeasible", "reason": {"type": "no_solution", "message": message}}
