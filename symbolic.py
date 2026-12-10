"""Time conversion, hard-constraint validation, and scheduling."""

import re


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
