"""Tests for optimize.py (decode, cost, the three optimizers, re-planning) and the benchmark script."""

from collections import Counter
from copy import deepcopy
import csv
from functools import lru_cache
import importlib.util
import inspect
import json
import math
from pathlib import Path
import random

import pytest

import optimize
import symbolic


EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"


def task(task_id, duration=30, context="admin", *, deep=False, window=None, deadline=None,
         depends_on=(), name=None):
    return {
        "id": task_id,
        "name": name or f"Task {task_id}",
        "duration_min": duration,
        "deadline": deadline,
        "window": window,
        "depends_on": list(depends_on),
        "deep": deep,
        "context": context,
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


def times(schedule):
    return {item["task_id"]: (item["start"], item["end"]) for item in schedule}


class FixedRandom:
    """Stands in for random.Random where a test needs to choose the "random" number."""

    def __init__(self, value):
        self.value = value
        self.calls = 0

    def random(self):
        self.calls += 1
        return self.value


def spy_on_starts(monkeypatch):
    """Record the start orders each hill-climbing search is given."""
    seen = []
    real = optimize._hill_climb_orders

    def spy(evaluate, starts, history):
        orders = [list(order) for order in starts]
        seen.append(orders)
        return real(evaluate, orders, history)

    monkeypatch.setattr(optimize, "_hill_climb_orders", spy)
    return seen


def swap_costs(day, order):
    """Cost of every order one swap away."""
    for i in range(len(order) - 1):
        for j in range(i + 1, len(order)):
            neighbour = list(order)
            neighbour[i], neighbour[j] = neighbour[j], neighbour[i]
            yield optimize.cost(day, optimize.decode(day, neighbour))


# Stand-ins shaped like the three kickoff examples, so these tests run before
# data/examples/example1-3.json exist. The shared examples are tested too once they land.
INTRO_DAY = problem(
    [
        task("t1", 60, "study", deep=True, name="Read the paper"),
        task("t2_1", 120, "writing", deep=True, depends_on=["t1"], name="Write AI report (part 1)"),
        task("t2_2", 60, "writing", deep=True, depends_on=["t2_1"], name="Write AI report (part 2)"),
        task("t3", 30, "email", name="Reply to professor's email"),
        task("t4", 30, "personal", window=block("18:00", "22:00"), name="Call mom"),
        task("t5", 60, "exercise", name="Go to the gym"),
    ],
    [event("e1", "10:00", "12:00", "Class"), event("e2", "15:00", "16:00", "Meeting")],
)

EXAM_DAY = problem(
    [
        task("t1", 120, "study", deep=True, deadline="13:00", name="Review calculus notes"),
        task("t2", 90, "study", deep=True, deadline="13:00", depends_on=["t1"], name="Practice exam questions"),
        task("t3", 30, "email", deadline="12:00", name="Email the TA about the exam room"),
        task("t4", 60, "study", deep=True, name="Read physics chapter 5"),
        task("t5", 120, "writing", deep=True, depends_on=["t4"], name="Write physics lab report"),
        task("t6", 60, "chores", name="Do laundry"),
        task("t7", 60, "exercise", window=block("18:00", "22:00"), name="Go to the gym"),
        task("t8", 30, "personal", name="Call grandma"),
        task("t9", 30, "email", name="Reply to group chat about the project"),
    ],
    [event("e1", "13:00", "15:00", "Calculus exam"), event("e2", "17:00", "18:00", "Tutoring shift")],
)

WORK_DAY = problem(
    [
        task("t1", 120, "coding", deep=True, name="Fix the login bug"),
        task("t2", 60, "coding", deep=True, depends_on=["t1"], name="Write tests for the login fix"),
        task("t3", 60, "coding", deep=True, name="Review a teammate's pull request"),
        task("t4", 30, "email", name="Reply to the client"),
        task("t5", 30, "email", name="Answer HR about leave"),
        task("t6", 30, "email", name="Clear the inbox"),
        task("t7", 30, "email", depends_on=["t2"], name="Email the release notes"),
        task("t8", 30, "admin", name="Submit expense report"),
        task("t9", 30, "admin", name="Book conference flights"),
        task("t10", 30, "admin", deadline="17:00", name="Update the timesheet"),
        task("t11", 30, "admin", name="Plan tomorrow"),
    ],
    [
        event("e1", "09:00", "09:30", "Standup"),
        event("e2", "12:00", "13:00", "Team lunch"),
        event("e3", "16:00", "17:00", "Client call"),
    ],
)

STAND_INS = {"intro": INTRO_DAY, "exam": EXAM_DAY, "work": WORK_DAY}
PROBLEMS = [*STAND_INS, "example1", "example2", "example3"]
RUNNERS = {
    "hc": optimize.hill_climb,
    "sa": optimize.simulated_annealing,
    "aco": optimize.ant_colony,
}


def load(name):
    if name in STAND_INS:
        return deepcopy(STAND_INS[name])
    path = EXAMPLES / f"{name}.json"
    if not path.exists():
        pytest.skip(f"Shared kickoff fixture {path.name} is not present")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def run(name, method, seed=0):
    """(problem, untouched copy, result); cached because hill climbing takes a moment."""
    day = load(name)
    before = deepcopy(day)
    return day, before, RUNNERS[method](day, seed=seed)


@lru_cache(maxsize=None)
def csp_cost(name):
    day = load(name)
    result = symbolic.solve_csp(day)
    assert result["status"] == "ok"
    return optimize.cost(day, result["schedule"])


def test_cost_weights_match_the_plan():
    assert (optimize.W_SWITCH, optimize.W_DEEP_PM, optimize.W_FINISH, optimize.W_MOVE) == (1.0, 2.0, 0.5, 2.0)


def test_public_signatures_match_the_contract():
    required = inspect.Parameter.empty
    contract = {
        "decode": [("problem", required), ("order", required)],
        "cost": [("problem", required), ("schedule", required)],
        "cost_breakdown": [("problem", required), ("schedule", required)],
        "hill_climb": [("problem", required), ("seed", 0), ("restarts", 10), ("init_order", None)],
        "simulated_annealing": [("problem", required), ("seed", 0), ("t0", 10.0), ("cooling", 0.95), ("iters", 2000),
                                ("init_order", None)],
        "ant_colony": [("problem", required), ("seed", 0), ("ants", 20), ("iters", 50), ("alpha", 1.0), ("beta", 2.0),
                       ("rho", 0.5)],
        "replan": [("problem", required), ("old_schedule", required), ("change", required), ("seed", 0)],
    }
    for name, parameters in contract.items():
        signature = inspect.signature(getattr(optimize, name))
        assert [(item.name, item.default) for item in signature.parameters.values()] == parameters, name


def test_library_calls_print_nothing_and_leave_the_global_rng_alone(capsys):
    day = load("exam")
    random.seed(123)
    state = random.getstate()
    plan = optimize.simulated_annealing(day, seed=1, iters=200)
    optimize.hill_climb(day, seed=1, restarts=3)
    optimize.ant_colony(day, seed=1, iters=5)
    change = {"now": "15:00", "done": [], "new_events": [event("e9", "15:00", "16:00", "Call")]}
    optimize.replan(day, plan["schedule"], change, seed=1)
    optimize.decode(day, plan["order"])
    optimize.cost_breakdown(day, plan["schedule"])
    assert random.getstate() == state
    output = capsys.readouterr()
    assert (output.out, output.err) == ("", "")


@pytest.mark.parametrize("name", STAND_INS)
def test_stand_ins_are_feasible_and_their_csp_solution_validates(name):
    day = load(name)
    result = symbolic.solve_csp(day)
    assert result["status"] == "ok"
    assert symbolic.validate(day, result["schedule"]) == []


# ---------------------------------------------------------------------------
# decode
# ---------------------------------------------------------------------------

def test_decode_places_each_task_at_its_earliest_valid_start():
    day = problem([task("a", 60), task("b"), task("c", 60)], [event("e1", "09:00", "10:00")])
    assert optimize.decode(day, ["a", "b", "c"]) == [
        entry("a", "08:00", "09:00"),
        entry("b", "10:00", "10:30"),
        entry("c", "10:30", "11:30"),
    ]


def test_decode_fills_an_earlier_gap_when_a_later_task_fits_it():
    day = problem([task("a", 60), task("b"), task("c", 60)], [event("e1", "09:30", "10:00")])
    assert optimize.decode(day, ["a", "c", "b"]) == [
        entry("a", "08:00", "09:00"),
        entry("b", "09:00", "09:30"),
        entry("c", "10:00", "11:00"),
    ]


def test_decode_lets_tasks_touch_fixed_events_and_each_other():
    day = problem([task("a", 60), task("b", 60)], [event("e1", "09:00", "10:00")], start="08:00", end="11:00")
    assert optimize.decode(day, ["a", "b"]) == [entry("a", "08:00", "09:00"), entry("b", "10:00", "11:00")]


def test_decode_repairs_the_order_with_a_stable_topological_sort():
    day = problem([task("a"), task("b", depends_on=["a"]), task("c"), task("d")])
    # b waits for a; c is the first ready task, then a, then b, then d.
    assert optimize.decode(day, ["b", "c", "a", "d"]) == [
        entry("c", "08:00", "08:30"),
        entry("a", "08:30", "09:00"),
        entry("b", "09:00", "09:30"),
        entry("d", "09:30", "10:00"),
    ]


def test_decode_starts_a_task_after_its_prerequisites_end():
    day = problem([task("a", 60, window=block("13:00", "15:00")), task("b", depends_on=["a"])])
    assert optimize.decode(day, ["a", "b"]) == [entry("a", "13:00", "14:00"), entry("b", "14:00", "14:30")]


def test_decode_appends_missing_tasks_in_problem_order_and_ignores_unknown_or_repeated_ids():
    day = problem([task("a"), task("b"), task("c")])
    assert optimize.decode(day, ["c", "zzz", "c"]) == [
        entry("c", "08:00", "08:30"),
        entry("a", "08:30", "09:00"),
        entry("b", "09:00", "09:30"),
    ]
    assert optimize.decode(day, []) == optimize.decode(day, ["a", "b", "c"])


def test_decode_respects_windows_and_deadlines():
    day = problem([
        task("late", 60, window=block("18:00", "22:00")),
        task("early", 60, deadline="09:00"),
        task("free", 30),
    ])
    assert optimize.decode(day, ["late", "free", "early"]) is None  # free takes 08:00, early misses 09:00
    assert optimize.decode(day, ["late", "early", "free"]) == [
        entry("early", "08:00", "09:00"),
        entry("free", "09:00", "09:30"),
        entry("late", "18:00", "19:00"),
    ]


@pytest.mark.parametrize("day", [
    problem([task("a", depends_on=["b"]), task("b", depends_on=["a"])]),
    problem([task("a", depends_on=["ghost"])]),
    problem([task("a", 120), task("b", 120)], start="08:00", end="11:00"),
])
def test_decode_returns_none_when_no_schedule_comes_out(day):
    assert optimize.decode(day, ["a", "b"]) is None


@pytest.mark.parametrize("name", PROBLEMS)
def test_decoded_random_orders_are_always_valid(name):
    day = load(name)
    before = deepcopy(day)
    ids = [item["id"] for item in day["tasks"]]
    rng = random.Random(7)
    decoded = 0
    for _ in range(300):
        order = ids[:]
        rng.shuffle(order)
        schedule = optimize.decode(day, order)
        if schedule is not None:
            decoded += 1
            assert symbolic.validate(day, schedule) == []
    assert decoded > 0
    assert day == before


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

COST_DAY = problem(
    [
        task("a", 60, "writing", deep=True),
        task("b", 30, "email"),
        task("c", 30, "email"),
        task("d", 60, "writing", deep=True),
    ],
    [event("e1", "10:00", "12:00")],
)
COST_SCHEDULE = [
    entry("a", "08:00", "09:00"),
    entry("b", "09:00", "09:30"),
    entry("c", "09:30", "10:00"),
    entry("d", "12:00", "13:00"),
]


def test_cost_breakdown_by_hand():
    # writing -> email -> email -> writing is 2 switches (the class in between does not count);
    # d is deep and starts at 12:00; the last task ends 5 hours after 08:00.
    assert optimize.cost_breakdown(COST_DAY, COST_SCHEDULE) == {
        "switches": 2, "deep_pm": 1, "finish": 5.0, "total": 2 * 1.0 + 1 * 2.0 + 5 * 0.5,
    }
    assert optimize.cost(COST_DAY, COST_SCHEDULE) == 6.5


def test_cost_sorts_entries_by_start_and_ignores_unknown_ids():
    shuffled = [COST_SCHEDULE[3], COST_SCHEDULE[1], entry("zzz", "20:00", "21:00"), COST_SCHEDULE[0], COST_SCHEDULE[2]]
    assert optimize.cost(COST_DAY, shuffled) == 6.5


def test_deep_work_before_noon_is_free():
    morning = [entry("a", "08:00", "09:00"), entry("d", "09:00", "10:00"), entry("b", "12:00", "12:30"),
               entry("c", "12:30", "13:00")]
    assert optimize.cost_breakdown(COST_DAY, morning) == {"switches": 1, "deep_pm": 0, "finish": 5.0, "total": 3.5}


def test_a_missing_schedule_costs_infinity():
    assert optimize.cost(COST_DAY, None) == math.inf
    parts = ("switches", "deep_pm", "finish", "total")
    assert optimize.cost_breakdown(COST_DAY, None) == dict.fromkeys(parts, math.inf)


# ---------------------------------------------------------------------------
# hill climbing, simulated annealing, ant colony
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", RUNNERS)
@pytest.mark.parametrize("name", PROBLEMS)
def test_optimizer_returns_a_valid_schedule_no_worse_than_the_csp(name, method):
    day, before, result = run(name, method)
    assert day == before
    assert result["status"] == "ok"
    assert result.keys() == {"status", "schedule", "cost", "order", "runtime_s", "history"}
    assert isinstance(result["runtime_s"], float) and 0 < result["runtime_s"] < 60
    assert symbolic.validate(day, result["schedule"]) == []
    assert result["cost"] == optimize.cost(day, result["schedule"])
    assert sorted(result["order"]) == sorted(item["id"] for item in day["tasks"])
    assert optimize.decode(day, result["order"]) == result["schedule"]
    history = result["history"]
    assert history[-1] == result["cost"]
    assert all(earlier >= later for earlier, later in zip(history, history[1:]))
    assert result["cost"] <= csp_cost(name)


@pytest.mark.parametrize("method", RUNNERS)
def test_optimizers_beat_the_csp_first_solution_on_most_stand_ins(method):
    better = [name for name in STAND_INS if run(name, method)[2]["cost"] < csp_cost(name)]
    assert len(better) >= 2, better


@pytest.mark.parametrize("method", RUNNERS)
def test_the_same_seed_gives_the_same_result(method):
    first = RUNNERS[method](load("work"), seed=3)
    second = RUNNERS[method](load("work"), seed=3)
    for key in ("schedule", "cost", "order", "history"):
        assert first[key] == second[key]


OVERLOAD_DAY = problem([task(f"t{n}", 120) for n in range(1, 9)], [event("e1", "10:00", "12:00")])
CYCLE_DAY = problem([task("t1", depends_on=["t2"]), task("t2", depends_on=["t1"])])


@pytest.mark.parametrize("method", RUNNERS)
@pytest.mark.parametrize(("day", "kind"), [(OVERLOAD_DAY, "overload"), (CYCLE_DAY, "cycle")])
def test_infeasible_problems_return_the_symbolic_reason(method, day, kind):
    reason = symbolic.check_feasibility(day)
    assert reason["type"] == kind
    result = RUNNERS[method](deepcopy(day))
    assert result["status"] == "infeasible"
    assert result["reason"] == reason
    assert result["runtime_s"] >= 0


@pytest.mark.parametrize("method", RUNNERS)
def test_an_infeasible_problem_is_reported_without_searching(method, monkeypatch):
    def searched(*args, **kwargs):
        raise AssertionError("searched a problem that check_feasibility had already rejected")

    monkeypatch.setattr(optimize, "_place", searched)
    monkeypatch.setattr(symbolic, "solve_csp", searched)
    result = RUNNERS[method](deepcopy(OVERLOAD_DAY))
    assert (result["status"], result["reason"]["type"]) == ("infeasible", "overload")


@pytest.mark.parametrize("method", RUNNERS)
def test_the_overload_example_is_reported_as_infeasible(method):
    path = EXAMPLES / "example_overload.json"
    if not path.exists():
        pytest.skip("example_overload.json is not present")
    result = RUNNERS[method](json.loads(path.read_text(encoding="utf-8")))
    assert result["status"] == "infeasible"
    assert result["reason"]["type"] == "overload"
    assert result["reason"]["message"] == "You have 9.0 hours of tasks but only 6.0 free hours."


@pytest.mark.parametrize("method", RUNNERS)
def test_a_conflict_the_quick_checks_miss_gives_no_solution(method):
    # Both tasks must fit in 08:00-09:30, which holds 90 of the 120 minutes they need.
    day = problem([task("a", 60, window=block("08:00", "09:30")), task("b", 60, window=block("08:00", "09:30"))])
    assert symbolic.check_feasibility(day) is None
    result = RUNNERS[method](day)
    assert result["status"] == "infeasible"
    assert result["reason"] == symbolic.solve_csp(day)["reason"]  # the CSP's own words, not a second wording
    assert result["reason"]["type"] == "no_solution"


@pytest.mark.parametrize("method", RUNNERS)
@pytest.mark.parametrize("tasks", [[], [task("only", 60)]])
def test_tiny_problems_work(method, tasks):
    day = problem(tasks)
    result = RUNNERS[method](day)
    assert result["status"] == "ok"
    assert symbolic.validate(day, result["schedule"]) == []
    assert result["order"] == [item["id"] for item in tasks]
    assert result["cost"] == optimize.cost(day, result["schedule"]) == (0.5 if tasks else 0.0)
    assert result["history"][-1] == result["cost"]


# An order for WORK_DAY that decodes to a schedule costing 16.25; the CSP's order costs 14.25.
WORK_START = ["t8", "t11", "t4", "t5", "t3", "t9", "t7", "t6", "t10", "t2", "t1"]


@pytest.mark.parametrize("method", ["hc", "sa"])
def test_the_search_starts_from_the_given_order_or_else_the_csp_order(method):
    day = load("work")
    assert optimize.cost(day, optimize.decode(day, WORK_START)) == 16.25
    given = RUNNERS[method](day, init_order=WORK_START)
    assert given["history"][0] == 16.25
    assert given["cost"] <= 16.25
    csp_order = [item["task_id"] for item in symbolic.solve_csp(day)["schedule"]]
    from_csp = optimize.cost(day, optimize.decode(day, csp_order))
    assert from_csp != 16.25
    assert RUNNERS[method](day)["history"][0] == from_csp


@pytest.mark.parametrize("method", ["hc", "sa"])
def test_an_init_order_that_does_not_decode_is_replaced_by_the_csp_solution(method):
    tasks = [task(f"t{n}", 60, deadline=f"{8 + n:02d}:00") for n in range(1, 9)]
    day = problem(tasks)
    backwards = [f"t{n}" for n in range(8, 0, -1)]
    assert optimize.decode(day, backwards) is None
    result = RUNNERS[method](day, init_order=backwards)
    assert result["status"] == "ok"
    assert symbolic.validate(day, result["schedule"]) == []
    assert all(math.isfinite(value) for value in result["history"])


def test_hill_climb_makes_ten_starts_the_first_from_the_csp_solution(monkeypatch):
    seen = spy_on_starts(monkeypatch)
    day = load("work")
    ids = sorted(item["id"] for item in day["tasks"])
    optimize.hill_climb(day, seed=0)
    starts = seen[-1]
    assert len(starts) == 10
    assert starts[0] == [item["task_id"] for item in symbolic.solve_csp(day)["schedule"]]
    assert all(sorted(order) == ids for order in starts)
    assert len({tuple(order) for order in starts}) == 10  # nine different seeded shuffles

    given = list(reversed(ids))
    optimize.hill_climb(day, seed=0, restarts=4, init_order=given)
    assert len(seen[-1]) == 4
    assert seen[-1][0] == given


def test_different_seeds_explore_differently(monkeypatch):
    day = load("work")
    old = optimize.simulated_annealing(day, seed=0)["schedule"]
    assert len({tuple(optimize.simulated_annealing(day, seed=seed)["history"]) for seed in range(6)}) > 1

    seen = spy_on_starts(monkeypatch)
    optimize.hill_climb(day, seed=0)
    optimize.hill_climb(day, seed=1)
    assert seen[0][0] == seen[1][0]  # both start from the CSP order
    assert seen[0][1:] != seen[1][1:]  # the shuffles depend on the seed
    change = {"now": "09:30", "done": [], "new_events": [event("e9", "13:00", "14:00", "Fire drill")]}
    optimize.replan(day, old, change, seed=0)
    optimize.replan(day, old, change, seed=1)
    assert seen[2][0] == seen[3][0]  # both start from the old order
    assert seen[2][1:] != seen[3][1:]

    tours = []
    real = optimize._aco_update
    monkeypatch.setattr(optimize, "_aco_update", lambda pheromone, scored, rho: (
        tours.append([tuple(tour) for tour, _ in scored]), real(pheromone, scored, rho))[1])
    optimize.ant_colony(day, seed=0, iters=1)
    optimize.ant_colony(day, seed=1, iters=1)
    assert tours[0] == tours[2]  # the CSP ant is the same
    assert tours[1] != tours[3]  # the colony's tours depend on the seed


@pytest.mark.parametrize("name", STAND_INS)
def test_hill_climbing_ends_on_an_order_no_swap_improves(name):
    day = load(name)
    for seed in range(3):
        result = optimize.hill_climb(day, seed=seed)
        assert min(swap_costs(day, result["order"])) >= result["cost"]


def test_hill_climb_returns_the_order_it_stopped_on():
    # For this start, the schedule's own start order is one swap away from a cheaper day, so it
    # tells "the order the search stopped on" (a local optimum) apart from "the order of the day".
    day = load("exam")
    result = optimize.hill_climb(day, restarts=1, init_order=["t1", "t2", "t5", "t3", "t9", "t4", "t6", "t7", "t8"])
    assert min(swap_costs(day, result["order"])) >= result["cost"]
    day_order = [item["task_id"] for item in result["schedule"]]
    assert min(swap_costs(day, day_order)) < result["cost"]


def test_hill_climbing_takes_the_best_swap_and_stops_at_a_local_optimum():
    day = load("work")
    result = optimize.hill_climb(day, restarts=1, init_order=WORK_START)
    history = result["history"]
    assert history[0] == 16.25
    better = {value for value in swap_costs(day, WORK_START) if value < history[0]}
    assert len(better) > 1  # several swaps improve, so "best" and "first" differ here
    assert history[1] == min(better)  # the best neighbour, not just any better one
    assert len(history) > 3  # it keeps climbing after the first step
    assert min(swap_costs(day, result["order"])) >= result["cost"]  # no swap improves the final order


def test_simulated_annealing_acceptance_rule():
    untouched = FixedRandom(0.999)
    assert optimize._accept(4.0, 5.0, 1.0, untouched)  # better: always
    assert optimize._accept(5.0, 5.0, 1.0, untouched)  # equal: always
    assert untouched.calls == 0
    # Worse by 1 at T = 1 is accepted with probability exp(-1) = 0.3679.
    assert optimize._accept(6.0, 5.0, 1.0, FixedRandom(0.36))
    assert not optimize._accept(6.0, 5.0, 1.0, FixedRandom(0.37))
    assert optimize._accept(6.0, 5.0, 10.0, FixedRandom(0.90))  # hot: exp(-0.1) = 0.905
    assert not optimize._accept(6.0, 5.0, 0.1, FixedRandom(0.001))  # cold: exp(-10) = 0.00005
    assert not optimize._accept(6.0, 5.0, 0.0, FixedRandom(0.0))  # T = 0 is greedy
    assert not optimize._accept(math.inf, 5.0, 10.0, FixedRandom(0.0))  # no schedule at all: never


def test_simulated_annealing_cools_every_20_iterations_and_ends_near_0_06(monkeypatch):
    temperatures = []
    real = optimize._accept

    def spy(candidate, current, temperature, rng):
        temperatures.append(temperature)
        return real(candidate, current, temperature, rng)

    monkeypatch.setattr(optimize, "_accept", spy)
    optimize.simulated_annealing(load("work"), seed=0)
    assert len(temperatures) == 2000
    assert temperatures[0] == temperatures[19] == 10.0
    assert temperatures[20] == pytest.approx(9.5)
    assert len(set(temperatures)) == 100
    assert temperatures[-1] == pytest.approx(10.0 * 0.95 ** 99)  # 0.062; the 100th cooling step gives 0.059


def test_simulated_annealing_returns_the_best_order_it_saw_not_the_last():
    day = load("work")
    result = optimize.simulated_annealing(day, seed=1, t0=1000.0, cooling=1.0, iters=400)  # a hot random walk
    assert result["cost"] == min(result["history"]) == result["history"][-1]
    assert result["cost"] == optimize.cost(day, result["schedule"])


def test_ant_colony_pheromone_starts_at_one_and_the_csp_ant_walks_first(monkeypatch):
    day = load("work")
    snapshots = []
    real = optimize._aco_update
    monkeypatch.setattr(optimize, "_aco_update", lambda pheromone, scored, rho: (
        snapshots.append([row[:] for row in pheromone]), real(pheromone, scored, rho))[1])
    optimize.ant_colony(day, seed=0, iters=1)
    tasks = len(day["tasks"])
    assert len(snapshots[0]) == tasks + 1 and all(len(row) == tasks for row in snapshots[0])
    assert all(value == 1.0 for row in snapshots[0] for value in row)  # tau = 1 on every edge
    csp_order = [item["task_id"] for item in symbolic.solve_csp(day)["schedule"]]
    deposit = 10.0 / optimize.cost(day, optimize.decode(day, csp_order))
    trail = [value for row in snapshots[1] for value in row if value != 1.0]
    assert len(trail) == tasks and all(value == pytest.approx(1.0 + deposit) for value in trail)


def test_ant_colony_rejects_an_evaporation_rate_outside_0_to_1():
    with pytest.raises(ValueError, match="rho"):
        optimize.ant_colony(load("intro"), rho=1.5)


def test_ant_colony_visibility_favours_the_same_context():
    prep = optimize._Prepared(problem([task("a", context="email"), task("b", context="email"),
                                       task("c", context="coding")]))
    visibility = optimize._aco_visibility(prep, beta=2.0)
    assert visibility[0][1] == visibility[1][0] == pytest.approx(100.0)  # d = 0.1, eta = 10, eta ** 2
    assert visibility[0][2] == visibility[2][1] == 1.0  # another context: d = 1
    assert visibility[3] == [1.0, 1.0, 1.0]  # the start node is 1 away from every task
    assert optimize._aco_visibility(prep, beta=1.0)[0][1] == pytest.approx(10.0)


def test_ant_colony_picks_in_proportion_to_pheromone_and_visibility():
    assert optimize._aco_weights([2.0, 3.0, 5.0], [100.0, 1.0, 7.0], [0, 1], alpha=2.0) == [400.0, 9.0]
    assert optimize._aco_weights([2.0, 3.0, 5.0], [100.0, 1.0, 7.0], [2], alpha=1.0) == [35.0]
    spins = (0.0, 0.24, 0.26, 0.74, 0.76, 0.99)
    assert [optimize._aco_pick([7, 8, 9], [1.0, 2.0, 1.0], FixedRandom(spin)) for spin in spins] == [7, 7, 8, 8, 9, 9]
    rng = random.Random(0)
    picks = Counter(optimize._aco_pick(["x", "y"], [1.0, 3.0], rng) for _ in range(4000))
    assert 0.72 < picks["y"] / 4000 < 0.78
    assert optimize._aco_pick([1, 2], [0.0, 0.0], random.Random(0)) in (1, 2)  # no trail at all: any candidate


def test_ant_colony_evaporates_then_deposits_q_over_cost():
    pheromone = [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]  # two tasks; the last row is the start node
    optimize._aco_update(pheromone, [([1, 0], 20.0), ([0, 1], math.inf)], rho=0.5)
    # Everything halves; the tour start -> 1 -> 0 then adds 10 / 20; the tour that failed adds nothing.
    assert pheromone == [[0.5, 0.5], [1.0, 0.5], [0.5, 1.0]]


def test_ant_colony_runs_20_ants_for_50_iterations_with_the_given_parameters(monkeypatch):
    updates, alphas, betas = [], set(), []
    real_update, real_weights, real_visibility = optimize._aco_update, optimize._aco_weights, optimize._aco_visibility
    monkeypatch.setattr(optimize, "_aco_update", lambda pheromone, scored, rho: (
        updates.append((len(scored), rho)), real_update(pheromone, scored, rho))[1])
    monkeypatch.setattr(optimize, "_aco_weights", lambda trail, visibility, candidates, alpha: (
        alphas.add(alpha), real_weights(trail, visibility, candidates, alpha))[1])
    monkeypatch.setattr(optimize, "_aco_visibility", lambda prep, beta: (
        betas.append(beta), real_visibility(prep, beta))[1])
    day = problem([task(f"t{n}", context=("email", "coding")[n % 2]) for n in range(6)])

    result = optimize.ant_colony(day, seed=0)
    assert updates == [(1, 0.0)] + [(20, 0.5)] * 50  # the CSP ant's trail, then 50 iterations of 20 ants
    assert (alphas, betas) == ({1.0}, [2.0])
    assert len(result["history"]) == 51

    updates.clear(), alphas.clear(), betas.clear()
    optimize.ant_colony(day, seed=0, ants=3, iters=4, alpha=1.5, beta=3.0, rho=0.25)
    assert updates == [(1, 0.0)] + [(3, 0.25)] * 4
    assert (alphas, betas) == ({1.5}, [3.0])


def test_more_restarts_never_hurt_hill_climbing():
    one = optimize.hill_climb(load("exam"), seed=5, restarts=1)
    ten = optimize.hill_climb(load("exam"), seed=5, restarts=10)
    assert ten["cost"] <= one["cost"]


def test_simulated_annealing_records_one_best_cost_per_iteration():
    result = optimize.simulated_annealing(load("work"), seed=1, iters=300)
    assert len(result["history"]) == 301  # the start, then one entry per iteration


def test_every_ant_tour_visits_prerequisites_first(monkeypatch):
    day = load("work")
    ids = [item["id"] for item in day["tasks"]]
    tours = []
    real = optimize._aco_update
    monkeypatch.setattr(optimize, "_aco_update", lambda pheromone, scored, rho: (
        tours.extend(tour for tour, _ in scored), real(pheromone, scored, rho))[1])
    optimize.ant_colony(day, seed=0, iters=10)
    assert len(tours) == 1 + 20 * 10
    for tour in tours:
        assert sorted(tour) == list(range(len(ids)))  # every task exactly once
        position = {ids[index]: place for place, index in enumerate(tour)}
        for item in day["tasks"]:
            assert all(position[dependency] < position[item["id"]] for dependency in item["depends_on"])




@pytest.mark.parametrize("method", RUNNERS)
def test_a_day_with_one_valid_order_still_gets_a_schedule(method):
    # Eight one-hour tasks due 09:00, 10:00, ..., 16:00: only 1 of 8! orders decodes, so
    # random tours almost never find it. Every optimizer starts from the CSP solution.
    tasks = [task(f"t{n}", 60, ("email", "coding")[n % 2], deadline=f"{8 + n:02d}:00") for n in range(8, 0, -1)]
    day = problem(tasks)
    result = RUNNERS[method](day, seed=0)
    assert result["status"] == "ok"
    assert symbolic.validate(day, result["schedule"]) == []
    assert result["history"][0] == csp_cost_of(day)


def csp_cost_of(day):
    return optimize.cost(day, symbolic.solve_csp(day)["schedule"])


def test_ant_colony_batches_contexts_on_the_work_day():
    day, _, result = run("work", "aco")
    csp_schedule = symbolic.solve_csp(day)["schedule"]
    assert optimize.cost_breakdown(day, result["schedule"])["switches"] < \
        optimize.cost_breakdown(day, csp_schedule)["switches"]


# ---------------------------------------------------------------------------
# replan
# ---------------------------------------------------------------------------

def with_events(day, events):
    updated = deepcopy(day)
    updated["fixed_events"] = updated["fixed_events"] + list(events)
    return updated


def pick_movable_task(day, schedule):
    """The first afternoon task with no window, deadline, or dependents."""
    dependents = {dependency for item in day["tasks"] for dependency in item["depends_on"]}
    tasks = {item["id"]: item for item in day["tasks"]}
    for item in schedule:
        candidate = tasks[item["task_id"]]
        if (item["start"] >= "12:00" and candidate["window"] is None and candidate["deadline"] is None
                and candidate["id"] not in dependents):
            return item
    pytest.skip("no afternoon task without a window, deadline, or dependents")


@pytest.mark.parametrize("name", PROBLEMS)
def test_replan_moves_only_the_task_a_new_event_overlaps(name):
    day, _, plan = run(name, "sa")
    target = pick_movable_task(day, plan["schedule"])
    new_event = {"id": "e9", "name": "Surprise visit", "start": target["start"], "end": target["end"]}
    change = {"now": target["start"], "done": [], "new_events": [new_event]}
    inputs = deepcopy((day, plan["schedule"], change))

    result = optimize.replan(day, plan["schedule"], change)

    assert (day, plan["schedule"], change) == inputs
    assert result["status"] == "ok"
    updated = with_events(day, [new_event])
    assert result["problem"] == updated
    assert symbolic.validate(updated, result["schedule"]) == []
    old, new = times(plan["schedule"]), times(result["schedule"])
    assert result["moved"] == [task_id for task_id in new if old[task_id] != new[task_id]]
    assert target["task_id"] in result["moved"]
    # Any other task that moved was pushed: its old slot is now used by a moved task,
    # or one of its prerequisites now ends after its old start.
    tasks = {item["id"]: item for item in day["tasks"]}
    for task_id in result["moved"]:
        if task_id == target["task_id"]:
            continue
        lost_slot = any(new[other][0] < old[task_id][1] and old[task_id][0] < new[other][1]
                        for other in result["moved"] if other != task_id)
        waited = any(new[dependency][1] > old[task_id][0] for dependency in tasks[task_id]["depends_on"])
        assert lost_slot or waited, task_id
    if name in STAND_INS:
        assert result["moved"] == [target["task_id"]]
    assert result["move_penalty"] == optimize.W_MOVE * len(result["moved"])
    assert result["cost"] == optimize.cost(updated, result["schedule"])
    assert result["history"][-1] == result["cost"] + result["move_penalty"]


def test_replan_after_the_3pm_meeting_runs_until_4_30():
    day, _, plan = run("intro", "sa")
    overrun = {"id": "e3", "name": "Meeting overran", "start": "16:00", "end": "16:30"}
    result = optimize.replan(day, plan["schedule"], {"now": "16:30", "done": [], "new_events": [overrun]})
    assert result["status"] == "ok"
    updated = with_events(day, [overrun])
    assert symbolic.validate(updated, result["schedule"]) == []
    old, new = times(plan["schedule"]), times(result["schedule"])
    for task_id, (start, end) in old.items():
        if start < "16:00":
            assert new[task_id] == (start, end)  # already happened: frozen
        else:
            assert new[task_id][0] >= "16:30"  # still to do: not before now
    displaced = {task_id for task_id, (start, end) in old.items() if start < "16:30" and end > "16:00"}
    assert displaced <= set(result["moved"])
    assert set(result["frozen"]) == {task_id for task_id, (start, _) in old.items() if start < "16:00"}


def test_replan_without_a_change_keeps_every_task():
    for schedule in (run("work", "sa")[2]["schedule"], symbolic.solve_csp(load("work"))["schedule"]):
        result = optimize.replan(load("work"), schedule, {"now": "08:00", "done": [], "new_events": []})
        assert result["status"] == "ok"
        assert result["moved"] == []
        assert result["schedule"] == schedule


def test_replan_keeps_tasks_in_a_hand_made_schedule_with_gaps():
    day = problem([task("a", 60, "email"), task("b", 60, "email"), task("c", 60, "email")])
    old = [entry("a", "09:00", "10:00"), entry("b", "13:00", "14:00"), entry("c", "17:00", "18:00")]
    lunch = {"id": "e1", "name": "Lunch", "start": "13:00", "end": "13:30"}
    result = optimize.replan(day, old, {"now": "11:00", "done": [], "new_events": [lunch]})
    assert result["moved"] == ["b"]
    assert times(result["schedule"]) == {"a": ("09:00", "10:00"), "b": ("11:00", "12:00"), "c": ("17:00", "18:00")}


def test_done_tasks_keep_their_time_even_if_planned_later():
    day = problem([task("a"), task("b"), task("c")])
    old = [entry("a", "08:00", "08:30"), entry("b", "08:30", "09:00"), entry("c", "20:00", "20:30")]
    result = optimize.replan(day, old, {"now": "08:00", "done": ["c"], "new_events": [event("e1", "08:00", "08:30")]})
    assert result["status"] == "ok"
    assert "c" in result["frozen"]
    assert times(result["schedule"])["c"] == ("20:00", "20:30")
    assert symbolic.validate(result["problem"], result["schedule"]) == []


def test_replan_waits_for_a_frozen_prerequisite_to_end():
    day = problem([task("a", 60), task("b", depends_on=["a"]), task("c")])
    old = [entry("c", "08:00", "08:30"), entry("a", "13:00", "14:00"), entry("b", "14:00", "14:30")]
    change = {"now": "09:00", "done": ["a"], "new_events": [event("e1", "14:00", "14:30", "Dentist")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert times(result["schedule"])["b"] == ("14:30", "15:00")  # not 09:00: a ends at 14:00
    assert symbolic.validate(result["problem"], result["schedule"]) == []


def test_a_task_whose_prerequisite_did_not_happen_is_planned_again():
    # At 12:00 we learn a fire alarm covered a's slot. b "started" at 10:00, but it needs a,
    # so it cannot have happened either: both are planned again, a first.
    day = problem([task("a", 60), task("b", depends_on=["a"]), task("c")])
    old = [entry("c", "08:00", "08:30"), entry("a", "09:00", "10:00"), entry("b", "10:00", "10:30")]
    change = {"now": "12:00", "done": [], "new_events": [event("e1", "09:00", "10:00", "Fire alarm")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert result["frozen"] == ["c"]
    assert times(result["schedule"]) == {"c": ("08:00", "08:30"), "a": ("12:00", "13:00"), "b": ("13:00", "13:30")}
    assert result["order"] == ["c", "a", "b"]
    assert result["violations"] == []


def test_prerequisites_of_a_done_task_are_done_and_a_finished_task_under_a_new_event_is_reported():
    # b is done, so a (its prerequisite) is done too and is not planned a second time. The
    # contract freezes finished tasks at their old times, so the dentist over a's slot is
    # reported as a violation instead of being resolved by moving finished work.
    day = problem([task("a"), task("b", depends_on=["a"]), task("c")])
    old = [entry("c", "08:00", "08:30"), entry("a", "13:00", "13:30"), entry("b", "13:30", "14:00")]
    change = {"now": "09:00", "done": ["b"], "new_events": [event("e1", "13:00", "13:30", "Dentist")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert result["frozen"] == ["c", "a", "b"]
    assert result["schedule"] == old
    assert result["moved"] == []
    assert result["violations"] == symbolic.validate(result["problem"], result["schedule"])
    assert [(item["type"], item["task_ids"]) for item in result["violations"]] == [("overlap", ["a", "e1"])]


def test_replan_packs_the_rest_again_when_keeping_tasks_in_place_cannot_work():
    # q (90 min, after p) loses 19:30-21:00 and nothing that long is free after p's old slot,
    # so p has to move earlier as well, although its own slot is untouched.
    day = problem([task("p", 60), task("q", 90, depends_on=["p"])])
    old = [entry("p", "18:30", "19:30"), entry("q", "19:30", "21:00")]
    change = {"now": "08:30", "done": [], "new_events": [event("e1", "19:30", "21:00", "Concert")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert result["violations"] == []
    assert result["moved"] == ["p", "q"]
    assert times(result["schedule"]) == {"p": ("08:30", "09:30"), "q": ("09:30", "11:00")}
    assert all(math.isfinite(value) for value in result["history"])
    assert result["history"][-1] == result["cost"] + result["move_penalty"]


def test_replan_moves_one_pinned_task_rather_than_packing_the_whole_day_again():
    # e (90 min, after c) loses 20:30-21:00. Nothing that long is free after c's slot, so c has
    # to finish earlier. Only c and e move; a, b and d stay exactly where they were.
    day = problem(
        [task("a", 120), task("b"), task("c", 60, depends_on=["a"]), task("d", window=block("18:00", "22:00")),
         task("e", 90, depends_on=["c"])],
        [event("e1", "19:00", "20:00", "Dinner")],
    )
    old = [entry("a", "13:30", "15:30"), entry("b", "16:30", "17:00"), entry("c", "17:30", "18:30"),
           entry("d", "18:30", "19:00"), entry("e", "20:30", "22:00")]
    assert symbolic.validate(day, old) == []
    change = {"now": "10:00", "done": [], "new_events": [event("e2", "20:30", "21:00", "Call")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert result["violations"] == []
    assert result["moved"] == ["c", "e"]
    assert times(result["schedule"]) == {"a": ("13:30", "15:30"), "c": ("15:30", "16:30"), "b": ("16:30", "17:00"),
                                         "e": ("17:00", "18:30"), "d": ("18:30", "19:00")}
    history = result["history"]
    assert history[-1] == result["cost"] + result["move_penalty"]
    assert all(earlier >= later for earlier, later in zip(history, history[1:]))


def test_replan_lets_two_pinned_tasks_go_before_packing_everything_again():
    # d loses its evening, and with a -> b -> d both a and b must finish earlier. x has nothing
    # to do with it and keeps its slot; packing the whole rest of the day again would move x too.
    day = problem([task("x"), task("a", 60), task("b", 60, depends_on=["a"]), task("d", 90, depends_on=["b"])])
    old = [entry("x", "14:00", "14:30"), entry("a", "17:00", "18:00"), entry("b", "18:00", "19:00"),
           entry("d", "19:00", "20:30")]
    change = {"now": "08:00", "done": [], "new_events": [event("e1", "20:00", "22:00", "Concert")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert result["violations"] == []
    assert result["moved"] == ["a", "b", "d"]
    assert times(result["schedule"])["x"] == ("14:00", "14:30")


def test_replan_packs_the_rest_again_when_more_than_two_tasks_must_give_way():
    # d (90 min) loses its evening, and a -> b -> c -> d is a chain: all three of a, b and c
    # have to finish earlier although their own slots are untouched. Letting one or two tasks
    # go is not enough here, so the rest of the day is packed again from the CSP's solution.
    day = problem([task("a", 60), task("b", 60, depends_on=["a"]), task("c", 60, depends_on=["b"]),
                   task("d", 90, depends_on=["c"])])
    old = [entry("a", "16:00", "17:00"), entry("b", "17:00", "18:00"), entry("c", "18:00", "19:00"),
           entry("d", "19:00", "20:30")]
    change = {"now": "08:00", "done": [], "new_events": [event("e1", "20:00", "22:00", "Concert")]}
    result = optimize.replan(day, old, change)
    assert result["status"] == "ok"
    assert result["violations"] == []
    assert result["moved"] == ["a", "b", "c", "d"]
    assert times(result["schedule"])["d"][1] <= "20:00"
    assert result["history"][-1] == result["cost"] + result["move_penalty"]


def test_replan_says_infeasible_when_nothing_fits_even_after_letting_tasks_go():
    # Both tasks need 08:00-09:30 (90 minutes for 120 minutes of work); the quick checks miss it.
    day = problem([task("a", 60, window=block("08:00", "09:30")), task("b", 60, window=block("08:00", "09:30")),
                   task("c")])
    old = [entry("a", "08:00", "09:00"), entry("c", "09:00", "09:30"), entry("b", "09:30", "10:30")]
    result = optimize.replan(day, old, {"now": "08:00", "done": [], "new_events": []})
    assert result["status"] == "infeasible"
    assert result["reason"]["type"] == "no_solution"


@pytest.mark.parametrize(("change", "message"), [
    ({"now": "4:30pm"}, "HH:MM"),
    ({"now": "16:61"}, "HH:MM"),
    ({"now": "16:30", "new_events": [{"id": "e9", "name": "Call", "start": "16:00"}]}, "start and an end"),
    ({"now": "16:30", "new_events": [{"id": "e9", "name": "Call", "start": "16:00", "end": "soon"}]}, "HH:MM"),
])
def test_replan_names_the_problem_in_a_malformed_change(change, message):
    day, _, plan = run("intro", "sa")
    with pytest.raises(ValueError, match=message):
        optimize.replan(day, plan["schedule"], change)


def test_replan_reports_no_violations_for_a_consistent_change():
    day, _, plan = run("work", "sa")
    change = {"now": "13:00", "done": ["t1"], "new_events": [event("e9", "14:00", "15:00", "Fire drill")]}
    result = optimize.replan(day, plan["schedule"], change)
    assert result["status"] == "ok"
    assert result["violations"] == []
    assert symbolic.validate(result["problem"], result["schedule"]) == []


def test_results_are_strict_json():
    day, _, plan = run("exam", "sa")
    change = {"now": "15:00", "done": [], "new_events": [event("e9", "15:00", "16:00", "Call")]}
    results = [run("exam", method)[2] for method in RUNNERS]
    results.append(optimize.replan(day, plan["schedule"], change))
    results.append(optimize.hill_climb(OVERLOAD_DAY))
    for result in results:
        assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_replan_rounds_now_up_and_widens_new_events_to_whole_slots():
    day = problem([task("a", 60), task("b", 60)])
    old = [entry("a", "16:00", "17:00"), entry("b", "17:00", "18:00")]
    change = {"now": "16:10", "done": [], "new_events": [event("e1", "16:10", "16:20", "Call")]}
    result = optimize.replan(day, old, change)
    assert result["problem"]["fixed_events"] == [event("e1", "16:00", "16:30", "Call")]
    assert change["new_events"] == [event("e1", "16:10", "16:20", "Call")]  # the caller's event is left as typed
    assert result["status"] == "ok"
    assert all(item["start"] >= "16:30" for item in result["schedule"])
    assert symbolic.validate(result["problem"], result["schedule"]) == []


def test_replan_treats_a_time_inside_a_slot_as_the_next_slot_boundary():
    late_report = {"now": "16:10", "done": [], "new_events": [event("e1", "15:00", "16:00", "Call")]}
    day = problem([task("a", 60), task("b", 60)])
    old = [entry("b", "15:00", "16:00"), entry("a", "16:00", "17:00")]
    result = optimize.replan(day, old, late_report)
    assert result["frozen"] == ["a"]  # a started at 16:00, before 16:10
    assert times(result["schedule"])["b"] == ("17:00", "18:00")
    alone = optimize.replan(problem([task("b", 60)]), [entry("b", "15:00", "16:00")], late_report)
    assert times(alone["schedule"])["b"] == ("16:30", "17:30")  # not 16:00, which is before 16:10


def test_a_task_under_way_keeps_blocking_its_slot():
    day = problem([task("a", 120), task("b", 60)])
    old = [entry("a", "09:00", "11:00"), entry("b", "11:00", "12:00")]
    change = {"now": "10:00", "done": [], "new_events": [event("e1", "11:00", "12:00", "Visitor")]}
    result = optimize.replan(day, old, change)
    assert result["frozen"] == ["a"]
    assert times(result["schedule"]) == {"a": ("09:00", "11:00"), "b": ("12:00", "13:00")}
    assert result["violations"] == []


def test_replan_starts_hill_climbing_from_the_old_order(monkeypatch):
    seen = spy_on_starts(monkeypatch)
    day = problem([task("a"), task("b"), task("c"), task("d")])
    old = [entry("d", "09:00", "09:30"), entry("b", "10:00", "10:30"), entry("a", "11:00", "11:30"),
           entry("c", "12:00", "12:30")]
    optimize.replan(day, old, {"now": "09:30", "done": [], "new_events": [event("e1", "10:00", "10:30")]})
    assert seen[0][0] == ["b", "a", "c"]  # d is frozen; the others in the order they were planned
    assert len(seen[0]) == optimize.REPLAN_RESTARTS


def test_replan_explains_when_the_rest_of_the_day_no_longer_fits():
    day, _, plan = run("intro", "sa")
    evening = {"id": "e3", "name": "Emergency shift", "start": "16:00", "end": "22:00"}
    result = optimize.replan(day, plan["schedule"], {"now": "16:00", "done": [], "new_events": [evening]})
    assert result["status"] == "infeasible"
    assert result["reason"]["type"] == "empty_domain"  # the first task left has nowhere to go
    assert result["reason"]["message"].endswith("has no valid start time.")


def test_replan_at_the_end_of_the_day_freezes_everything():
    day, _, plan = run("intro", "sa")
    result = optimize.replan(day, plan["schedule"], {"now": "22:00", "done": [], "new_events": []})
    assert result["status"] == "ok"
    assert result["moved"] == []
    assert result["schedule"] == plan["schedule"]


def test_replan_is_seeded():
    day, _, plan = run("work", "sa")
    change = {"now": "13:00", "done": [], "new_events": [event("e9", "13:00", "15:00", "Fire drill")]}
    first = optimize.replan(day, plan["schedule"], change, seed=4)
    second = optimize.replan(day, plan["schedule"], change, seed=4)
    assert first["schedule"] == second["schedule"]
    assert first["moved"] == second["moved"]


# ---------------------------------------------------------------------------
# eval/bench_optimizers.py
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bench():
    path = Path(__file__).resolve().parents[1] / "eval" / "bench_optimizers.py"
    spec = importlib.util.spec_from_file_location("bench_optimizers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def scenario_folder(tmp_path):
    folder = tmp_path / "scenarios"
    folder.mkdir()
    files = {
        "s01": {"id": "s01", "seed": 1, "feasible": True, "infeasible_kind": None, "problem": WORK_DAY},
        "s02": {"id": "s02", "seed": 2, "feasible": False, "infeasible_kind": "overload", "problem": OVERLOAD_DAY},
        "plain": EXAM_DAY,  # a bare Problem JSON, like the files in data/examples
        "odd": {"id": "odd", "feasible": "yes", "problem": INTRO_DAY},  # a label that is not a boolean
    }
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")
    return folder


def test_benchmark_records_every_run_with_the_readme_columns(bench, scenario_folder, tmp_path, capsys):
    out = tmp_path / "results"
    assert bench.main(["--seeds", "2", "--scenarios", str(scenario_folder), "--out", str(out), "--no-charts"]) == 0
    with (out / "bench_optimizers.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0])[:9] == ["scenario", "feasible", "seed", "method", "status", "cost", "runtime_s", "valid",
                                 "csp_cost"]
    assert len(rows) == 4 * (1 + 2 * 3)  # per scenario: the CSP once, then three optimizers x two seeds
    groups = {name: [row for row in rows if row["scenario"] == name] for name in ("s01", "s02", "plain", "odd")}
    assert [row["method"] for row in groups["s01"]] == ["csp", "hc", "sa", "aco", "hc", "sa", "aco"]
    assert [row["seed"] for row in groups["s01"]] == ["", "0", "0", "0", "1", "1", "1"]
    for row in groups["s01"]:
        assert (row["feasible"], row["status"], row["valid"], row["reason"]) == ("True", "ok", "True", "")
        assert float(row["cost"]) <= float(row["csp_cost"]) == csp_cost("work")
        assert float(row["runtime_s"]) > 0
    for row in groups["s02"]:
        assert (row["feasible"], row["status"], row["reason"]) == ("False", "infeasible", "overload")
        assert (row["cost"], row["valid"], row["csp_cost"]) == ("", "", "")
    assert {row["feasible"] for row in groups["plain"] + groups["odd"]} == {""}  # unlabelled, still benchmarked
    assert {row["status"] for row in groups["plain"] + groups["odd"]} == {"ok"}

    printed = capsys.readouterr().out
    table = [line for line in printed.splitlines() if not line.startswith("Wrote")]
    assert all(line.isascii() for line in table)  # a legacy Windows console cannot print anything else
    hill_climbing = next(line for line in table if line.startswith("Hill climbing"))
    assert hill_climbing.split()[2:4] == ["6", "6"]  # 6 runs, all 6 valid
    assert "runtime ms" in printed
    assert printed.count("2/2 runs") == 3 and "1/1 runs" in printed  # s02: each optimizer twice, the CSP once


def test_benchmark_draws_its_three_charts(bench, scenario_folder, tmp_path):
    pytest.importorskip("matplotlib")
    out = tmp_path / "results"
    assert bench.main(["--quick", "--scenarios", str(scenario_folder), "--out", str(out)]) == 0
    for name in ("opt_cost.png", "opt_runtime.png", "opt_convergence.png"):
        assert (out / name).stat().st_size > 10_000


def test_benchmark_without_scenarios_says_what_is_missing(bench, tmp_path, capsys):
    assert bench.main(["--scenarios", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "No scenario files" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()
