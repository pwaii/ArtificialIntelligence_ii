"""Optimize a valid day: decode task orders, score them, search, and re-plan.

Every optimizer searches over task *orders*. ``decode`` turns an order into a schedule by
placing each task at its earliest valid start, so every schedule the three optimizers return
meets the hard constraints by construction and the search only has to lower the soft cost.
Each of them starts from the CSP's first solution, so it returns a schedule whenever the CSP
finds one and never a costlier one. The ``order`` in a result is the order the search ended
on: ``decode`` repairs it, so it may name a task before one of its prerequisites.
"""

import copy
import itertools
import math
import random
from time import perf_counter

import symbolic


W_SWITCH = 1.0   # per pair of consecutive tasks (by start time, ignoring fixed events) with different context
W_DEEP_PM = 2.0  # per deep task starting at or after 12:00
W_FINISH = 0.5   # per hour from day.start to the end of the last task
W_MOVE = 2.0     # re-planning only: per task whose start time changed

NOON = "12:00"
ACO_Q = 10.0               # pheromone deposited per tour is ACO_Q / cost
ACO_SAME_CONTEXT = 0.1     # distance between two tasks with the same context
ACO_OTHER_CONTEXT = 1.0    # distance between tasks with different contexts, and from the start node
REPLAN_RESTARTS = 3        # hill-climbing runs in replan: the old order, then seeded shuffles of it

_NO_SOLUTION = {"type": "no_solution", "message": "No schedule satisfies all constraints."}


# ---------------------------------------------------------------------------
# Decoding an order into a schedule
# ---------------------------------------------------------------------------

class _Prepared:
    """A problem converted to slots once, so a search can decode thousands of orders quickly."""

    __slots__ = ("ids", "dur", "lo", "hi", "deps", "context", "deep", "busy", "day_start", "noon")

    def __init__(self, problem: dict):
        to_slot = symbolic.to_slot
        self.day_start = to_slot(problem["day"]["start"])
        day_end = to_slot(problem["day"]["end"])
        self.noon = to_slot(NOON)
        size = to_slot("24:00")
        self.busy = bytearray(size)
        for start, end in symbolic.busy_intervals(problem):
            for slot in range(max(start, 0), min(end, size)):
                self.busy[slot] = 1
        self.ids, self.dur, self.lo, self.hi = [], {}, {}, {}
        self.deps, self.context, self.deep = {}, {}, {}
        for task in problem["tasks"]:
            task_id = task["id"]
            earliest, latest_end = self.day_start, day_end
            window = task.get("window")
            if window is not None:
                earliest = max(earliest, to_slot(window["start"]))
                latest_end = min(latest_end, to_slot(window["end"]))
            if task.get("deadline") is not None:
                latest_end = min(latest_end, to_slot(task["deadline"]))
            self.ids.append(task_id)
            self.dur[task_id] = symbolic.dur_slots(task)
            self.lo[task_id] = earliest
            self.hi[task_id] = latest_end
            self.deps[task_id] = tuple(task.get("depends_on") or ())
            self.context[task_id] = task.get("context")
            self.deep[task_id] = bool(task.get("deep"))

    def complete(self, order) -> list:
        """Known ids from ``order`` without repeats, then the missing ids in problem order."""
        seen = set()
        result = []
        for task_id in order or ():
            if task_id in self.dur and task_id not in seen:
                seen.add(task_id)
                result.append(task_id)
        result.extend(task_id for task_id in self.ids if task_id not in seen)
        return result


def _repair(prep: _Prepared, order) -> list | None:
    """Stable topological sort: repeatedly take the first task whose prerequisites are placed."""
    pending = prep.complete(order)
    placed = set()
    sequence = []
    while pending:
        for index, task_id in enumerate(pending):
            if all(dependency in placed for dependency in prep.deps[task_id]):
                break
        else:
            return None  # a cycle, or a dependency on an unknown task
        del pending[index]
        placed.add(task_id)
        sequence.append(task_id)
    return sequence


def _place(prep: _Prepared, order, anchor: dict | None = None) -> dict | None:
    """Map task id -> start slot, each at its earliest valid start; None if a task cannot fit.

    With ``anchor`` (task id -> preferred start), a task keeps its anchored start whenever
    that start is still valid. Re-planning uses this so unaffected tasks stay where they were.
    """
    sequence = _repair(prep, order)
    if sequence is None:
        return None
    busy = bytearray(prep.busy)
    start_of = {}
    for task_id in sequence:
        duration = prep.dur[task_id]
        earliest = prep.lo[task_id]
        for dependency in prep.deps[task_id]:
            earliest = max(earliest, start_of[dependency] + prep.dur[dependency])
        last_start = prep.hi[task_id] - duration
        start = None
        if anchor is not None:
            preferred = anchor.get(task_id)
            if (preferred is not None and earliest <= preferred <= last_start
                    and busy.find(1, preferred, preferred + duration) == -1):
                start = preferred
        if start is None:
            candidate = earliest
            while candidate <= last_start:
                blocked = busy.find(1, candidate, candidate + duration)
                if blocked == -1:
                    start = candidate
                    break
                candidate = blocked + 1
            else:
                return None
        busy[start:start + duration] = b"\x01" * duration
        start_of[task_id] = start
    return start_of


def decode(problem: dict, order: list[str]) -> list | None:
    """Turn a task order into a schedule (earliest valid start per task), or None if it fails.

    The order is repaired first so prerequisites come first. Ids that are not tasks and
    repeated ids are ignored; tasks missing from ``order`` are appended in problem order.
    """
    prep = _Prepared(problem)
    start_of = _place(prep, order)
    if start_of is None:
        return None
    return symbolic.slots_to_schedule(start_of, problem)


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------

def _breakdown(prep: _Prepared, intervals: dict) -> dict:
    """Soft cost of task id -> (start slot, end slot)."""
    timeline = sorted(intervals, key=lambda task_id: (intervals[task_id][0], task_id))
    contexts = [prep.context[task_id] for task_id in timeline]
    switches = sum(left != right for left, right in zip(contexts, contexts[1:]))
    deep_pm = sum(1 for task_id in timeline if prep.deep[task_id] and intervals[task_id][0] >= prep.noon)
    last_end = max((end for _, end in intervals.values()), default=prep.day_start)
    finish = max(0, last_end - prep.day_start) * symbolic.SLOT_MIN / 60
    total = W_SWITCH * switches + W_DEEP_PM * deep_pm + W_FINISH * finish
    return {"switches": switches, "deep_pm": deep_pm, "finish": finish, "total": total}


def _intervals(prep: _Prepared, start_of: dict) -> dict:
    return {task_id: (start, start + prep.dur[task_id]) for task_id, start in start_of.items()}


def cost_breakdown(problem: dict, schedule: list) -> dict:
    """Return {"switches", "deep_pm", "finish", "total"}; all four are inf for a None schedule.

    ``switches`` and ``deep_pm`` are counts and ``finish`` is hours; ``total`` is their weighted
    sum. Meant for schedules that pass ``symbolic.validate``: entries for unknown task ids are
    ignored and a missing task is not noticed.
    """
    if schedule is None:
        return {"switches": math.inf, "deep_pm": math.inf, "finish": math.inf, "total": math.inf}
    prep = _Prepared(problem)
    intervals = {task_id: interval for task_id, interval in symbolic.schedule_to_slots(schedule).items()
                 if task_id in prep.dur}
    return _breakdown(prep, intervals)


def cost(problem: dict, schedule: list) -> float:
    """Weighted soft cost of a schedule (lower is better); inf for None."""
    return cost_breakdown(problem, schedule)["total"]


# ---------------------------------------------------------------------------
# Shared search machinery
# ---------------------------------------------------------------------------

def _order_scorer(prep: _Prepared, score=None, anchor: dict | None = None):
    """Memoized order -> value, where value = cost of the decoded order (inf if it fails)."""
    memo = {}

    def evaluate(order) -> float:
        key = tuple(order)
        value = memo.get(key)
        if value is None:
            start_of = _place(prep, key, anchor)
            if start_of is None:
                value = math.inf
            elif score is None:
                value = _breakdown(prep, _intervals(prep, start_of))["total"]
            else:
                value = score(start_of)
            memo[key] = value
        return value

    return evaluate


def _csp_order(problem: dict, prep: _Prepared) -> tuple[list, dict | None]:
    """(task ids of the CSP's first solution by start, None), or (problem order, the CSP's reason)."""
    result = symbolic.solve_csp(problem)
    if result.get("status") != "ok":
        return list(prep.ids), result.get("reason")
    order = [entry["task_id"] for entry in sorted(result["schedule"], key=lambda e: symbolic.to_slot(e["start"]))]
    return order, None


def _start_order(problem: dict, prep: _Prepared, evaluate, init_order) -> tuple[list, dict | None]:
    """``init_order`` if it decodes to a schedule, otherwise the CSP's first solution.

    The second value is the CSP's reason when it found no solution to start from.
    """
    if init_order is not None:
        order = prep.complete(init_order)
        if not math.isinf(evaluate(order)):
            return order, None
    order, reason = _csp_order(problem, prep)
    return prep.complete(order), reason


def _hill_climb_orders(evaluate, starts, history: list) -> tuple[list | None, float]:
    """Best-improvement swap search from every start order; appends the best-so-far to history."""
    best_order, best_value = None, math.inf
    for start in starts:
        current = list(start)
        current_value = evaluate(current)
        if current_value < best_value:
            best_order, best_value = list(current), current_value
        history.append(best_value)
        size = len(current)
        while True:
            move, move_value = None, current_value
            for i in range(size - 1):
                for j in range(i + 1, size):
                    current[i], current[j] = current[j], current[i]
                    value = evaluate(current)
                    current[i], current[j] = current[j], current[i]
                    if value < move_value:
                        move, move_value = (i, j), value
            if move is None:
                break
            i, j = move
            current[i], current[j] = current[j], current[i]
            current_value = move_value
            if current_value < best_value:
                best_order, best_value = list(current), current_value
            history.append(best_value)
    return best_order, best_value


def _accept(candidate: float, current: float, temperature: float, rng: random.Random) -> bool:
    if candidate <= current:
        return True
    if math.isinf(candidate) or temperature <= 0:
        return False
    return rng.random() < math.exp(-(candidate - current) / temperature)


def _infeasible(reason: dict, started: float) -> dict:
    return {"status": "infeasible", "reason": reason, "runtime_s": perf_counter() - started}


def _finite(history: list) -> list:
    """History without the "no valid schedule yet" entries (inf is not valid JSON)."""
    return [value for value in history if math.isfinite(value)]


def _result(problem: dict, prep: _Prepared, order: list | None, value: float, history: list,
            started: float, reason: dict | None = None) -> dict:
    """Result JSON for the best order, or infeasible (with the CSP's reason if it gave one)."""
    if order is None or math.isinf(value):
        return _infeasible(reason or dict(_NO_SOLUTION), started)
    schedule = symbolic.slots_to_schedule(_place(prep, order), problem)
    return {
        "status": "ok",
        "schedule": schedule,
        "cost": value,
        "order": list(order),
        "runtime_s": perf_counter() - started,
        "history": _finite(history),
    }


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------

def hill_climb(problem: dict, seed: int = 0, restarts: int = 10, init_order: list[str] | None = None) -> dict:
    """Best-improvement swap hill climbing with random restarts.

    Restart 0 starts from ``init_order`` or, if it is None or does not decode, from the CSP's
    first solution (pass the CSP order yourself to skip solving it again); the other restarts
    use seeded shuffles (``restarts`` below 1 counts as 1). ``history`` holds the best cost at
    the start of every restart and after every improving swap.
    """
    started = perf_counter()
    reason = symbolic.check_feasibility(problem)
    if reason is not None:
        return _infeasible(reason, started)
    rng = random.Random(seed)
    prep = _Prepared(problem)
    evaluate = _order_scorer(prep)
    first, csp_reason = _start_order(problem, prep, evaluate, init_order)

    def starts():
        yield first
        for _ in range(max(1, restarts) - 1):
            order = list(prep.ids)
            rng.shuffle(order)
            yield order

    history = []
    order, value = _hill_climb_orders(evaluate, starts(), history)
    return _result(problem, prep, order, value, history, started, csp_reason)


def simulated_annealing(problem: dict, seed: int = 0, t0: float = 10.0, cooling: float = 0.95,
                        iters: int = 2000, init_order: list[str] | None = None) -> dict:
    """Simulated annealing over orders with random swaps.

    Starts from ``init_order`` or, if it is None or does not decode, from the CSP's first
    solution. T is multiplied by ``cooling`` every ``iters // 100`` iterations, so it ends near
    t0 * cooling**100. ``history[k]`` is the best cost after k iterations (k = 0 is the start).
    """
    started = perf_counter()
    reason = symbolic.check_feasibility(problem)
    if reason is not None:
        return _infeasible(reason, started)
    rng = random.Random(seed)
    prep = _Prepared(problem)
    evaluate = _order_scorer(prep)
    current, csp_reason = _start_order(problem, prep, evaluate, init_order)
    current_value = evaluate(current)
    best_order, best_value = list(current), current_value
    history = [best_value]
    temperature = t0
    cool_every = max(1, iters // 100)
    size = len(current)
    for step in range(iters):
        if size >= 2:
            i, j = rng.sample(range(size), 2)
            current[i], current[j] = current[j], current[i]
            value = evaluate(current)
            if _accept(value, current_value, temperature, rng):
                current_value = value
                if current_value < best_value:
                    best_order, best_value = list(current), current_value
            else:
                current[i], current[j] = current[j], current[i]
        history.append(best_value)
        if (step + 1) % cool_every == 0:
            temperature *= cooling
    return _result(problem, prep, best_order, best_value, history, started, csp_reason)


def _aco_visibility(prep: _Prepared, beta: float) -> list:
    """eta ** beta for every edge, eta = 1 / distance; the last row is the virtual start node."""
    ids = prep.ids
    size = len(ids)
    visibility = [[0.0] * size for _ in range(size + 1)]
    for a in range(size + 1):
        for b in range(size):
            if a == b:
                continue
            same = a < size and prep.context[ids[a]] == prep.context[ids[b]]
            distance = ACO_SAME_CONTEXT if same else ACO_OTHER_CONTEXT
            visibility[a][b] = (1.0 / distance) ** beta
    return visibility


def _aco_weights(pheromone_row: list, visibility_row: list, candidates: list, alpha: float) -> list:
    """tau ** alpha * eta ** beta for each candidate next task."""
    return [pheromone_row[k] ** alpha * visibility_row[k] for k in candidates]


def _aco_pick(candidates: list, weights: list, rng: random.Random) -> int:
    """Roulette wheel: pick a candidate with probability proportional to its weight."""
    total = sum(weights)
    if not (total > 0 and math.isfinite(total)):
        return candidates[rng.randrange(len(candidates))]
    threshold = rng.random() * total
    for candidate, weight in zip(candidates, weights):
        threshold -= weight
        if threshold < 0:
            return candidate
    return candidates[-1]


def _aco_update(pheromone: list, scored: list, rho: float) -> None:
    """Evaporate every trail, then each valid (tour, cost) deposits ACO_Q / cost on its edges."""
    for row in pheromone:
        for k in range(len(row)):
            row[k] *= 1.0 - rho
    home = len(pheromone) - 1
    for tour, value in scored:
        if math.isinf(value):
            continue
        deposit = ACO_Q / value if value > 0 else ACO_Q
        here = home
        for k in tour:
            pheromone[here][k] += deposit
            here = k


def ant_colony(problem: dict, seed: int = 0, ants: int = 20, iters: int = 50, alpha: float = 1.0,
               beta: float = 2.0, rho: float = 0.5) -> dict:
    """Ant System: tasks are cities, context switches are distances, tours respect prerequisites.

    Pheromone is directed (``tau[i][j]`` = "do j right after i") because a day is a sequence,
    not a round trip, and starts at 1 on every edge. Each ant deposits ACO_Q / cost on its
    edges after evaporation. "Ant zero" walks first: it follows the CSP's first solution, is
    scored and deposits like any other ant. So the colony always has one valid tour to learn
    from and, like the other optimizers, never returns anything costlier than the CSP's
    solution. ``history[0]`` is that ant's cost, then one entry per iteration.
    """
    if not 0.0 <= rho <= 1.0:
        raise ValueError(f"rho must be between 0 and 1, got {rho!r}")
    started = perf_counter()
    reason = symbolic.check_feasibility(problem)
    if reason is not None:
        return _infeasible(reason, started)
    rng = random.Random(seed)
    prep = _Prepared(problem)
    ids = prep.ids
    size = len(ids)
    home = size  # index of the virtual start node
    index = {task_id: position for position, task_id in enumerate(ids)}
    prerequisites = [[index[d] for d in prep.deps[task_id] if d in index] for task_id in ids]
    visibility = _aco_visibility(prep, beta)
    pheromone = [[1.0] * size for _ in range(size + 1)]
    evaluate = _order_scorer(prep)

    def build_tour() -> list | None:
        visited = [False] * size
        tour = []
        here = home
        for _ in range(size):
            candidates = [k for k in range(size)
                          if not visited[k] and all(visited[p] for p in prerequisites[k])]
            if not candidates:
                return None
            here = _aco_pick(candidates, _aco_weights(pheromone[here], visibility[here], candidates, alpha), rng)
            visited[here] = True
            tour.append(here)
        return tour

    best_order, best_value = None, math.inf
    csp_order, csp_reason = _csp_order(problem, prep)
    csp_tour = _repair(prep, csp_order)
    if csp_tour is not None:
        value = evaluate(csp_tour)
        if not math.isinf(value):
            best_order, best_value = csp_tour, value
            _aco_update(pheromone, [([index[task_id] for task_id in csp_tour], value)], 0.0)
    history = [best_value]
    for _ in range(iters):
        scored = []
        for _ in range(ants):
            tour = build_tour()
            if tour is None:
                continue
            order = [ids[k] for k in tour]
            value = evaluate(order)
            scored.append((tour, value))
            if value < best_value:
                best_order, best_value = order, value
        _aco_update(pheromone, scored, rho)
        history.append(best_value)
    return _result(problem, prep, best_order, best_value, history, started, csp_reason)


# ---------------------------------------------------------------------------
# Re-planning
# ---------------------------------------------------------------------------

def _minutes(hhmm: str) -> int:
    """Minutes since midnight for any HH:MM (symbolic.to_slot accepts only :00 and :30)."""
    try:
        hours, minutes = str(hhmm).strip().split(":")
        total = int(hours) * 60 + int(minutes)
        valid = hours.isdigit() and minutes.isdigit() and int(minutes) < 60 and total <= 24 * 60
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(f"Invalid time {hhmm!r}: expected HH:MM, for example 16:30")
    return total


def _snap_event(event: dict, number: int) -> dict:
    """Copy of a new busy block widened to whole slots (16:15-16:40 -> 16:00-17:00)."""
    if not isinstance(event, dict) or "start" not in event or "end" not in event:
        raise ValueError(f"A new event needs a start and an end: {event!r}")
    snapped = dict(event)
    snapped.setdefault("id", f"new{number}")
    snapped.setdefault("name", "Busy")
    snapped["start"] = symbolic.to_time(_minutes(event["start"]) // symbolic.SLOT_MIN)
    snapped["end"] = symbolic.to_time(-(-_minutes(event["end"]) // symbolic.SLOT_MIN))
    return snapped


def _frozen_tasks(tasks: dict, old: dict, now: int, done_ids, blocks: list) -> dict:
    """Task id -> old (start, end) for every task that keeps its time.

    Done tasks are frozen, and so are their prerequisites: a finished task means its
    prerequisites are finished too. A task that started before ``now`` is frozen as well,
    unless a new event overlaps it or one of its prerequisites is not frozen; then it cannot
    have happened as planned, so it is planned again.
    """
    done = set()
    stack = [task_id for task_id in done_ids if task_id in tasks]
    while stack:
        task_id = stack.pop()
        if task_id not in done:
            done.add(task_id)
            stack.extend(d for d in tasks[task_id]["depends_on"] if d in tasks)
    finished = {task_id for task_id in done if task_id in old}
    started = {task_id for task_id, (start, end) in old.items()
               if task_id not in finished and start < now
               and not any(start < block_end and block_start < end for block_start, block_end in blocks)}
    while True:
        stranded = {task_id for task_id in started
                    if any(d in tasks and d not in finished and d not in started
                           for d in tasks[task_id]["depends_on"])}
        if not stranded:
            break
        started -= stranded
    return {task_id: old[task_id] for task_id in old if task_id in finished or task_id in started}


def replan(problem: dict, old_schedule: list, change: dict, seed: int = 0) -> dict:
    """Repair a schedule after a change while moving as few tasks as possible.

    Frozen tasks keep their old times (see ``_frozen_tasks``). The rest are planned from
    ``now`` (rounded up to a slot) by hill climbing that starts from their old order and
    minimizes cost + W_MOVE per moved task; a task keeps its old slot whenever that is still
    valid. If that leaves no valid plan, one task and then two are allowed to leave their
    slots, and as a last resort the remaining tasks are packed again from the CSP's solution.

    The result covers the whole day. ``cost`` is the plain cost of that day, ``order`` its
    task ids by start time, and ``history`` the best cost + move penalty found so far (empty
    when nothing had to be planned). It adds ``moved``, ``frozen``, ``move_penalty``,
    ``problem`` (the original problem plus the new events, widened to whole slots, which the
    schedule is planned against) and ``violations`` (``symbolic.validate`` on that problem).
    Violations are empty unless the change contradicts itself: a finished task that a new
    event overlaps keeps its old time, as the contract says, and is reported there.

    Raises ValueError when a time in ``change`` is not HH:MM or a new event lacks start or end.
    """
    started = perf_counter()
    rng = random.Random(seed)
    tasks = {task["id"]: task for task in problem["tasks"]}
    old = {task_id: interval for task_id, interval in symbolic.schedule_to_slots(old_schedule).items()
           if task_id in tasks}
    new_events = [_snap_event(event, number) for number, event in enumerate(change.get("new_events") or (), 1)]
    full_problem = copy.deepcopy(problem)
    full_problem["fixed_events"] = full_problem["fixed_events"] + new_events

    day_start, day_end = symbolic.to_slot(problem["day"]["start"]), symbolic.to_slot(problem["day"]["end"])
    now = day_start
    if change.get("now"):
        now = max(day_start, -(-_minutes(change["now"]) // symbolic.SLOT_MIN))
    blocks = [(symbolic.to_slot(event["start"]), symbolic.to_slot(event["end"])) for event in new_events]
    frozen = _frozen_tasks(tasks, old, now, change.get("done") or (), blocks)
    frozen_ids = sorted(frozen, key=lambda task_id: (frozen[task_id][0], task_id))
    remaining = [task_id for task_id in tasks if task_id not in frozen]
    anchor = {task_id: old[task_id][0] for task_id in remaining if task_id in old}
    full_prep = _Prepared(full_problem)

    def finish(start_of: dict, history: list) -> dict:
        placement = {task_id: frozen[task_id][0] for task_id in frozen_ids}
        placement.update(start_of)
        schedule = symbolic.slots_to_schedule(placement, problem)
        moved = [entry["task_id"] for entry in schedule
                 if entry["task_id"] in start_of and anchor.get(entry["task_id"]) != start_of[entry["task_id"]]]
        return {
            "status": "ok",
            "schedule": schedule,
            "cost": cost(full_problem, schedule),
            "order": [entry["task_id"] for entry in schedule],
            "runtime_s": perf_counter() - started,
            "history": list(itertools.accumulate(_finite(history), min)),
            "moved": moved,
            "frozen": frozen_ids,
            "move_penalty": W_MOVE * len(moved),
            "problem": full_problem,
            "violations": symbolic.validate(full_problem, schedule),
        }

    if not remaining:
        return finish({}, [])

    # The tasks still to plan, as a problem of their own: the day starts at `now`, and frozen
    # tasks become busy blocks. A dependency on a frozen task becomes a later window start.
    sub_tasks = []
    for task_id in remaining:
        task = copy.deepcopy(tasks[task_id])
        release = max([now] + [frozen[d][1] for d in task["depends_on"] if d in frozen])
        task["depends_on"] = [d for d in task["depends_on"] if d not in frozen]
        if release > now:
            window = task.get("window")
            window_start, window_end = ((symbolic.to_slot(window["start"]), symbolic.to_slot(window["end"]))
                                        if window is not None else (day_start, day_end))
            task["window"] = {"start": symbolic.to_time(max(window_start, release)),
                              "end": symbolic.to_time(window_end)}
        sub_tasks.append(task)
    frozen_blocks = [{"id": task_id, "name": tasks[task_id]["name"],
                      "start": symbolic.to_time(frozen[task_id][0]), "end": symbolic.to_time(frozen[task_id][1])}
                     for task_id in frozen_ids]
    sub_problem = {
        "day": {"start": symbolic.to_time(now), "end": problem["day"]["end"]},
        "fixed_events": full_problem["fixed_events"] + frozen_blocks,
        "tasks": sub_tasks,
    }
    reason = symbolic.check_feasibility(sub_problem)
    if reason is not None:
        return _infeasible(reason, started)

    sub_prep = _Prepared(sub_problem)

    def score(start_of: dict) -> float:
        intervals = dict(frozen)
        moved = 0
        for task_id, start in start_of.items():
            intervals[task_id] = (start, start + sub_prep.dur[task_id])
            moved += anchor.get(task_id) != start
        return _breakdown(full_prep, intervals)["total"] + W_MOVE * moved

    old_order = sorted(remaining, key=lambda task_id: (task_id not in old, old.get(task_id, (0, 0))[0]))

    def starts():
        yield old_order
        for _ in range(REPLAN_RESTARTS - 1):
            order = list(old_order)
            rng.shuffle(order)
            yield order

    history = []
    pinned = anchor
    order, value = _hill_climb_orders(_order_scorer(sub_prep, score, pinned), starts(), history)
    if order is None:
        # Keeping every task in place left no room. Ask the CSP whether any plan exists at all.
        solved = symbolic.solve_csp(sub_problem)
        if solved["status"] != "ok":
            return _infeasible(solved["reason"], started)
        # One does, so a task whose own slot is still fine has to move for another to fit (say
        # a prerequisite must finish earlier). Let one task leave its slot, then two, and keep
        # the best plan found.
        pinned_ids = [task_id for task_id in old_order if task_id in anchor]
        for size in (1, 2):
            for released in itertools.combinations(pinned_ids, size):
                pins = {task_id: start for task_id, start in anchor.items() if task_id not in released}
                found, found_value = _hill_climb_orders(_order_scorer(sub_prep, score, pins), [old_order], history)
                if found_value < value:
                    order, value, pinned = found, found_value, pins
            if order is not None:
                break
        if order is None:
            # Still nothing: pack the remaining tasks again from the CSP's solution, which always decodes.
            pinned = None
            csp_order = [entry["task_id"] for entry in solved["schedule"]]
            order, value = _hill_climb_orders(_order_scorer(sub_prep, score, pinned), [csp_order, old_order], history)
    if order is None:
        return _infeasible(dict(_NO_SOLUTION), started)
    return finish(_place(sub_prep, order, pinned), history)
