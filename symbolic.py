"""Time conversion, hard-constraint validation, and scheduling."""

import re
from collections import defaultdict
from itertools import combinations


SLOT_MIN = 30
_SLOTS_PER_DAY = 24 * 60 // SLOT_MIN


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
