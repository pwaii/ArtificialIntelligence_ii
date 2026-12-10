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


def test_domains_combine_day_events_window_and_deadline():
    day = problem(
        [
            task("t1", 60),
            task("t2", 60, window=block("08:30", "14:00"), deadline="11:00"),
            task("t3", deadline="08:00"),
            task("t4", window=block("07:00", "09:00")),
        ],
        events=[event("e1", "09:30", "10:00"), event("e2", "12:00", "12:30")],
        end="13:00",
    )
    before = deepcopy(day)
    assert symbolic.build_domains(day) == {
        "t1": [16, 17, 20, 21, 22],
        "t2": [17, 20],
        "t3": [],
        "t4": [16, 17],
    }
    assert day == before


def test_domains_require_a_contiguous_gap_for_the_whole_task():
    day = problem([task("t1", 60)], [event("e1", "08:30", "09:00")], end="09:30")
    assert symbolic.free_slots(day) == {16, 18}
    assert symbolic.build_domains(day) == {"t1": []}


def test_domains_for_empty_day_and_time_at_midnight():
    assert symbolic.build_domains(problem()) == {}
    assert symbolic.build_domains(problem([task("t1")], start="23:30", end="24:00")) == {"t1": [47]}


def assert_valid_solution(day):
    before = deepcopy(day)
    result = symbolic.solve_csp(day)
    assert set(result) == {"status", "schedule", "runtime_s", "nodes"}
    assert result["status"] == "ok"
    assert result["runtime_s"] >= 0
    assert symbolic.validate(day, result["schedule"]) == []
    assert day == before
    return result


@pytest.mark.parametrize("number", [1, 2, 3])
def test_solve_team_examples(number):
    assert_valid_solution(read_reference(number))


@pytest.mark.parametrize("fixed_window", ["prerequisite", "successor"])
def test_solver_prunes_predecessor_and_successor_domains(fixed_window):
    prerequisite_window = block("08:00", "08:30") if fixed_window == "prerequisite" else None
    successor_window = block("08:30", "09:00") if fixed_window == "successor" else None
    day = problem([
        task("t1", window=prerequisite_window),
        task("t2", depends_on=["t1"], window=successor_window),
        task("t3"),
    ])
    result = assert_valid_solution(day)
    assert result["schedule"] == [
        entry("t1", "08:00", "08:30"), entry("t2", "08:30", "09:00"), entry("t3", "09:00", "09:30"),
    ]
    assert result["nodes"] == 3
    assert assert_valid_solution(day)["schedule"] == result["schedule"]


def test_degree_breaks_mrv_tie_in_favor_of_task_with_dependencies():
    day = problem([task("t1"), task("t2"), task("t3", depends_on=["t2"])], end="09:30")
    assert assert_valid_solution(day)["schedule"] == [
        entry("t2", "08:00", "08:30"), entry("t1", "08:30", "09:00"), entry("t3", "09:00", "09:30"),
    ]


def test_solver_backtracks_when_earliest_start_leaves_no_valid_completion():
    day = problem([
        task("t1"),
        task("t2", window=block("09:00", "10:30")),
        task("t3", 60, depends_on=["t1"]),
        task("t4", depends_on=["t2"]),
        task("t5"),
    ], end="11:00")
    result = assert_valid_solution(day)
    assert result["nodes"] > len(day["tasks"])


def test_solver_returns_empty_schedule_for_day_without_tasks():
    result = assert_valid_solution(problem())
    assert result["schedule"] == []
    assert result["nodes"] == 0


def test_solver_reports_exhausted_search_separately_from_a_budget_stop(monkeypatch):
    day = problem([
        task("t1", window=block("08:00", "08:30")),
        task("t2", window=block("08:00", "08:30")),
    ])
    assert symbolic.solve_csp(day) == {
        "status": "infeasible",
        "reason": {"type": "no_solution", "message": "No schedule satisfies all constraints."},
    }
    monkeypatch.setattr(symbolic, "_MAX_SEARCH_NODES", 1)
    limited = symbolic.solve_csp(problem([task("t1"), task("t2")]))
    assert limited["status"] == "infeasible"
    assert limited["reason"]["type"] == "no_solution"
    assert "limit" in limited["reason"]["message"]


def test_cycle_takes_precedence_and_reports_only_the_closed_path():
    day = problem(
        [task("t1", depends_on=["t2"]), task("t2", depends_on=["t3"]), task("t3", depends_on=["t2"])],
        events=[event("e1", "08:00", "22:00")],
    )
    reason = symbolic.check_feasibility(day)
    assert reason["type"] == "cycle"
    assert reason["task_ids"] == ["t2", "t3", "t2"]
    assert "Task t2" in reason["message"]
    assert symbolic.solve_csp(day) == {"status": "infeasible", "reason": reason}


def test_unknown_prerequisite_is_a_cycle_type_error():
    day = problem([task("t1", depends_on=["t9"])])
    reason = symbolic.check_feasibility(day)
    assert reason["type"] == "cycle"
    assert reason["task_ids"] == ["t1", "t9"]
    assert "unknown task t9" in reason["message"]
    assert symbolic.solve_csp(day) == {"status": "infeasible", "reason": reason}


def test_empty_domain_takes_precedence_over_overload():
    day = problem([task("t1", 60), task("t2")], end="08:30")
    reason = symbolic.check_feasibility(day)
    assert reason == {"type": "empty_domain", "task_ids": ["t1"], "message": "Task t1 has no valid start time."}
    assert symbolic.solve_csp(day) == {"status": "infeasible", "reason": reason}


def test_overload_example_reports_hours():
    day = json.loads((EXAMPLES / "example_overload.json").read_text(encoding="utf-8"))
    before = deepcopy(day)
    reason = symbolic.check_feasibility(day)
    assert reason == {
        "type": "overload",
        "need": 9.0,
        "have": 6.0,
        "message": "You have 9.0 hours of tasks but only 6.0 free hours.",
    }
    assert type(reason["need"]) is type(reason["have"]) is float
    assert symbolic.solve_csp(day) == {"status": "infeasible", "reason": reason}
    assert day == before


def test_deadline_capacity_counts_earlier_tasks_and_unique_transitive_prerequisites():
    day = problem(
        [
            task("t1"),
            task("t2", depends_on=["t1"]),
            task("t3", deadline="09:00"),
            task("t4", deadline="10:00", depends_on=["t1", "t2"]),
            task("t5", deadline="10:00", depends_on=["t2"]),
            task("t6", deadline="11:00"),
        ],
        [event("e1", "09:00", "09:30")],
    )
    reason = symbolic.check_feasibility(day)
    assert reason["type"] == "deadline_capacity"
    assert reason["deadline"] == "10:00"
    assert reason["need"] == 2.5
    assert reason["have"] == 1.5
    assert reason["task_ids"] == ["t1", "t2", "t3", "t4", "t5"]
    assert "10:00" in reason["message"]
    assert symbolic.solve_csp(day) == {"status": "infeasible", "reason": reason}


def test_exact_deadline_capacity_and_shared_prerequisite_are_feasible():
    day = problem([
        task("t1"), task("t2", deadline="09:30", depends_on=["t1"]),
        task("t3", deadline="09:30", depends_on=["t1"]),
    ], end="09:30")
    assert symbolic.check_feasibility(day) is None
    assert_valid_solution(day)
