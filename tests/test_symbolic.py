"""Contract and regression tests for the symbolic scheduler."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

import symbolic


def task(task_id, duration=30, *, window=None, deadline=None, depends_on=()):
    return {
        "id": task_id,
        "name": f"Task {task_id}",
        "duration_min": duration,
        "window": window,
        "deadline": deadline,
        "depends_on": list(depends_on),
        "deep": False,
        "context": "admin",
        "parent": None,
    }


def block(start, end):
    return {"start": start, "end": end}


def event(event_id, start, end, name="Class"):
    return {"id": event_id, "name": name, **block(start, end)}


def problem(tasks=(), events=(), *, start="08:00", end="22:00"):
    return {"day": block(start, end), "fixed_events": list(events), "tasks": list(tasks)}


def entry(task_id, start, end):
    return {"task_id": task_id, **block(start, end)}


@pytest.mark.parametrize(("time", "slot"), [("00:00", 0), ("10:30", 21), ("22:00", 44), ("24:00", 48)])
def test_time_round_trip(time, slot):
    assert symbolic.SLOT_MIN == 30
    assert symbolic.to_slot(time) == slot
    assert symbolic.to_time(slot) == time


@pytest.mark.parametrize("time", ["8:00", "10:15", "24:30", "25:00", "10:00\n", "", None])
def test_unaligned_or_malformed_time_is_rejected(time):
    with pytest.raises(ValueError):
        symbolic.to_slot(time)


@pytest.mark.parametrize("slot", [-1, 49, "16"])
def test_invalid_slot_is_rejected(slot):
    with pytest.raises(ValueError):
        symbolic.to_time(slot)


def test_duration_slots():
    assert symbolic.dur_slots(task("t1", 120)) == 4
    for invalid in (0, -30, 45, "30"):
        with pytest.raises(ValueError):
            symbolic.dur_slots(task("t1", invalid))


def test_fixed_events_are_sorted_and_clipped_when_calculating_free_time():
    day = problem(
        events=[
            event("e1", "12:00", "13:00"),
            event("e2", "07:00", "09:00"),
            event("e3", "08:30", "10:00"),
            event("e4", "10:00", "11:00"),
            event("e5", "13:30", "15:00"),
            event("e6", "13:00", "13:00"),
            event("e7", "15:00", "16:00"),
        ],
        end="14:00",
    )
    original = deepcopy(day)
    assert symbolic.busy_intervals(day) == [
        (14, 18), (17, 20), (20, 22), (24, 26), (26, 26), (27, 30), (30, 32)
    ]
    assert symbolic.free_intervals(day) == [(22, 24), (26, 27)]
    assert symbolic.free_slots(day) == {22, 23, 26}
    assert day == original


def test_empty_and_fully_occupied_day():
    assert symbolic.free_intervals(problem(end="09:00")) == [(16, 18)]
    assert symbolic.free_slots(problem(events=[event("e1", "07:00", "23:30")])) == set()


def test_schedule_conversions_sort_and_preserve_input():
    day = problem([task("t1"), task("t2", 60)])
    placement = {"t1": 47, "t2": 16}
    original = deepcopy(day), placement.copy()
    schedule = symbolic.slots_to_schedule(placement, day)
    assert schedule == [entry("t2", "08:00", "09:00"), entry("t1", "23:30", "24:00")]
    assert symbolic.schedule_to_slots(schedule) == {"t2": (16, 18), "t1": (47, 48)}
    assert (day, placement) == original


EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"


def read_reference(number):
    path = EXAMPLES / f"example{number}.json"
    if not path.exists():
        pytest.skip(f"Shared kickoff fixture {path.name} is not present")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("number", [1, 2, 3])
def test_team_reference_schedule(number):
    day = read_reference(number)
    assert symbolic.validate(day, day["reference_schedule"]) == []


@pytest.mark.parametrize(("day", "schedule", "kind"), [
    (problem(), [{"task_id": "t1", "start": "08:00"}], "bad_format"),
    (problem(), [entry("t9", "08:00", "08:30")], "unknown_task"),
    (problem([task("t1")]), [entry("t1", "08:00", "08:30"), entry("t1", "08:30", "09:00")], "duplicate_task"),
    (problem([task("t1")]), [], "missing_task"),
    (problem([task("t1")]), [entry("t1", "08:00", "09:00")], "wrong_duration"),
    (problem([task("t1")]), [entry("t1", "07:30", "08:00")], "outside_day"),
    (problem([task("t1", window=block("09:00", "10:00"))]), [entry("t1", "08:00", "08:30")], "outside_window"),
    (problem([task("t1", deadline="08:30")]), [entry("t1", "08:30", "09:00")], "missed_deadline"),
    (problem([task("t1"), task("t2", depends_on=["t1"])]),
     [entry("t1", "08:30", "09:00"), entry("t2", "08:00", "08:30")], "broken_dependency"),
    (problem([task("t1"), task("t2")]), [entry("t1", "08:00", "08:30"), entry("t2", "08:00", "08:30")], "overlap"),
])
def test_reports_one_violation_of_each_type(day, schedule, kind):
    violations = symbolic.validate(day, schedule)
    assert [violation["type"] for violation in violations] == [kind]
    assert set(violations[0]) == {"type", "task_ids", "message"}
    assert violations[0]["message"]


@pytest.mark.parametrize("schedule", [
    None, "hello", [{"task_id": 5}], [None], [entry(["t1"], "08:00", "08:30")],
    [entry("t1", {}, "08:30")], [entry("t1", "08:15", "08:30")], [entry("t1", "08:30", "08:30")],
])
def test_malformed_schedule_returns_bad_format(schedule):
    assert [violation["type"] for violation in symbolic.validate(problem(), schedule)] == ["bad_format"]


@pytest.mark.parametrize("day", [None, [], {}, {"tasks": [{}]}])
def test_malformed_problem_returns_bad_format(day):
    assert [violation["type"] for violation in symbolic.validate(day, [])] == ["bad_format"]


def test_validation_continues_after_malformed_entries_in_check_order():
    day = problem([task("t1"), task("t2", 60)])
    schedule = [entry("t2", "08:00", "08:30"), entry("t3", "09:00", "09:30"), {}]
    before = deepcopy((day, schedule))
    assert [v["type"] for v in symbolic.validate(day, schedule)] == [
        "bad_format", "unknown_task", "missing_task", "wrong_duration",
    ]
    assert (day, schedule) == before


def test_validation_reports_each_overlapping_pair_once():
    day = problem(
        [task("t1", 60), task("t2"), task("t3")],
        [event("e1", "08:00", "08:30"), event("e2", "08:30", "09:00", "Meeting")],
    )
    schedule = [entry("t1", "08:00", "09:00"), entry("t2", "08:00", "08:30"), entry("t3", "08:30", "09:00")]
    violations = symbolic.validate(day, schedule)
    assert [v["task_ids"] for v in violations] == [
        ["t1", "t2"], ["t1", "t3"], ["t1", "e1"], ["t1", "e2"], ["t2", "e1"], ["t3", "e2"],
    ]
    assert all(v["type"] == "overlap" for v in violations)
    assert violations[2]["message"] == "Task t1 (08:00-09:00) overlaps Class (08:00-08:30)."


def test_touching_constraints_and_extra_keys_are_valid():
    day = problem(
        [task("t1"), task("t2", depends_on=["t1"], window=block("08:30", "09:00"), deadline="09:00")],
        [event("e1", "09:00", "10:00")],
    )
    schedule = [entry("t1", "08:00", "08:30"), entry("t2", "08:30", "09:00")]
    day["reference_schedule"] = schedule
    schedule[0]["extra"] = True
    assert symbolic.validate(day, schedule) == []
