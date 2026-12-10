"""Contract and regression tests for the symbolic scheduler."""

from copy import deepcopy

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
