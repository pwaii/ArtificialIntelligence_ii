"""Offline tests for Person C's code. Gemini is replaced by a fake; no API key needed."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

import app  # noqa: E402
import llm  # noqa: E402
import symbolic  # noqa: E402
from extraction_accuracy import compare, match_tasks  # noqa: E402

SCENARIOS = sorted((ROOT / "data" / "scenarios").glob("s*.json"))


def task(task_id, name, minutes, **extra):
    return {"id": task_id, "name": name, "duration_min": minutes, "deadline": None, "window": None,
            "depends_on": [], "deep": False, "context": "admin", "parent": None, **extra}


@pytest.fixture
def fake_llm(monkeypatch):
    """Queue replies for call_llm and record the prompts it received."""
    replies, prompts = [], []

    def fake(prompt, system=None, json_mode=True):
        prompts.append(prompt)
        return replies.pop(0)

    monkeypatch.setattr(llm, "call_llm", fake)
    return replies, prompts


# --------------------------------------------------------------------------- splitting

def test_split_long_task_follows_contract():
    problem = {"day": llm.DAY, "fixed_events": [], "tasks": [
        task("t1", "Read paper", 60),
        task("t2", "Write report", 180, deadline="17:00", depends_on=["t1"], window={"start": "08:00", "end": "18:00"}),
        task("t3", "Email report", 30, depends_on=["t2"]),
    ]}
    split = llm.split_long_tasks(problem)
    by_id = {t["id"]: t for t in split["tasks"]}
    assert [t["id"] for t in split["tasks"]] == ["t1", "t2_1", "t2_2", "t3"]
    assert (by_id["t2_1"]["duration_min"], by_id["t2_2"]["duration_min"]) == (120, 60)
    assert by_id["t2_1"]["depends_on"] == ["t1"] and by_id["t2_2"]["depends_on"] == ["t2_1"]
    assert by_id["t3"]["depends_on"] == ["t2_2"]
    assert by_id["t2_1"]["deadline"] is None and by_id["t2_2"]["deadline"] == "17:00"
    assert by_id["t2_1"]["window"] == by_id["t2_2"]["window"] == {"start": "08:00", "end": "18:00"}
    assert by_id["t2_1"]["parent"] == "t2" and by_id["t2_1"]["name"] == "Write report (part 1)"
    assert problem["tasks"][1]["duration_min"] == 180  # input not mutated
    assert llm.split_long_tasks(split) == split  # idempotent


# --------------------------------------------------------------------------- normalisation

def test_normalize_cleans_model_output():
    raw = {"fixed_events": [{"name": "Class", "start": "10:00", "end": "11:45"}],
           "tasks": [{"id": "t1", "name": "Gym", "duration_min": 50, "deadline": "9:15",
                      "window": {"start": "17:10", "end": "21:00"}, "depends_on": [], "deep": "false",
                      "context": "Sports"}]}
    problem = llm.normalize_problem(raw)
    t = problem["tasks"][0]
    assert problem["day"] == {"start": "08:00", "end": "22:00"}
    assert problem["fixed_events"] == [{"id": "e1", "name": "Class", "start": "10:00", "end": "12:00"}]
    assert t["duration_min"] == 60 and t["deadline"] == "09:00"
    assert t["window"] == {"start": "17:30", "end": "21:00"}
    assert t["deep"] is False and t["context"] == "admin" and t["parent"] is None


@pytest.mark.parametrize("raw", [
    [],
    {"tasks": []},
    {"tasks": [{"id": "t1", "name": "A", "duration_min": 30, "depends_on": ["t9"]}]},
    {"tasks": [{"id": "t1", "name": "A", "duration_min": "soon"}]},
    {"tasks": [{"id": "t1", "name": "A", "duration_min": 30}, {"id": "t1", "name": "B", "duration_min": 30}]},
])
def test_normalize_rejects_broken_output(raw):
    with pytest.raises(ValueError):
        llm.normalize_problem(raw)


def test_parse_json_handles_code_fences():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert llm.parse_json('Sure! Here it is: [1, 2]') == [1, 2]


# --------------------------------------------------------------------------- extract

GOOD = json.dumps({"fixed_events": [{"id": "e1", "name": "Class", "start": "10:00", "end": "12:00"}],
                   "tasks": [{"id": "t1", "name": "Write report", "duration_min": 180, "deadline": None,
                              "window": None, "depends_on": [], "deep": True, "context": "writing"}]})


def test_extract_returns_contract_problem(fake_llm):
    replies, _ = fake_llm
    replies.append(GOOD)
    problem = llm.extract("write report 3h, class 10-12")
    assert [t["id"] for t in problem["tasks"]] == ["t1_1", "t1_2"]
    assert symbolic.check_feasibility(problem) is None


def test_extract_retries_once(fake_llm):
    replies, prompts = fake_llm
    replies += ["not json at all", GOOD]
    assert len(llm.extract("anything")["tasks"]) == 2
    assert len(prompts) == 2 and "invalid" in prompts[1]


def test_extract_gives_up_after_retry(fake_llm):
    replies, _ = fake_llm
    replies += ["nope", '{"tasks": []}']
    with pytest.raises(llm.ExtractionError):
        llm.extract("anything")


def test_call_llm_uses_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    calls = []

    class FakeModels:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            return type("Reply", (), {"text": '{"ok": true}'})()

    monkeypatch.setattr(llm, "_get_client", lambda: type("Client", (), {"models": FakeModels()})())
    monkeypatch.setattr(llm, "MIN_SECONDS_BETWEEN_CALLS", 0)
    assert llm.call_llm("hello") == '{"ok": true}'
    assert llm.call_llm("hello") == '{"ok": true}'
    assert len(calls) == 1 and len(list(tmp_path.glob("*.json"))) == 1


def test_call_llm_switches_key_when_daily_quota_runs_out(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(llm, "MIN_SECONDS_BETWEEN_CALLS", 0)
    monkeypatch.setattr(llm, "_exhausted_keys", set())
    monkeypatch.setattr(llm, "_api_keys", lambda: ["key-a", "key-b"])
    used = []

    class QuotaError(Exception):
        code = 429

        def __str__(self):
            return "GenerateRequestsPerDayPerProjectPerModel-FreeTier 'retryDelay': '3600s'"

    def client():
        key = llm._active_key()

        class Models:
            def generate_content(self, **kwargs):
                used.append(key)
                if key == "key-a":
                    raise QuotaError()
                return type("Reply", (), {"text": "{}"})()

        return type("Client", (), {"models": Models()})()

    monkeypatch.setattr(llm, "_get_client", client)
    assert llm.call_llm("first") == "{}"
    assert used == ["key-a", "key-b"]
    monkeypatch.setattr(llm, "_api_keys", lambda: ["key-a"])
    monkeypatch.setattr(llm, "_exhausted_keys", set())
    with pytest.raises(llm.QuotaExhausted, match="1.0 h"):
        llm.call_llm("second")


def test_api_keys_reads_numbered_keys(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("GEMINI_API_KEY=first\nGEMINI_API_KEY_2=second\nOTHER=x\n")
    monkeypatch.setattr(llm, "ROOT", tmp_path)
    for name in [n for n in llm.os.environ if n.startswith("GEMINI_API_KEY")]:
        monkeypatch.delenv(name)
    assert llm._api_keys() == ["first", "second"]


# --------------------------------------------------------------------------- change + baseline

def test_extract_change_cleans_ids_and_times(fake_llm):
    replies, _ = fake_llm
    problem = {"day": llm.DAY, "fixed_events": [{"id": "e1", "name": "Meeting", "start": "15:00", "end": "16:00"}],
               "tasks": [task("t1", "Email", 30), task("t2", "Gym", 60)]}
    schedule = [{"task_id": "t1", "start": "08:00", "end": "08:30"}, {"task_id": "t2", "start": "16:00", "end": "17:00"}]
    replies.append(json.dumps({"now": "16:30", "done": ["t1", "t99"],
                               "new_events": [{"name": "Meeting overran", "start": "16:00", "end": "16:30"}]}))
    change = llm.extract_change("my 3pm meeting ran until 4:30", problem, schedule)
    assert change == {"now": "16:30", "done": ["t1"],
                      "new_events": [{"id": "e2", "name": "Meeting overran", "start": "16:00", "end": "16:30"}]}


def test_baseline_keeps_garbage_for_the_validator(fake_llm):
    replies, _ = fake_llm
    problem = {"day": llm.DAY, "fixed_events": [], "tasks": [task("t1", "Email", 30)]}
    replies.append("Here is your day: email at 9!")
    answer = llm.llm_baseline("email someone", problem)
    assert answer["feasible_claim"] is None
    assert symbolic.validate(problem, answer["schedule"])[0]["type"] == "bad_format"
    replies.append(json.dumps({"feasible": False, "note": "too much", "schedule": []}))
    assert llm.llm_baseline("email someone", problem)["feasible_claim"] is False


# --------------------------------------------------------------------------- matching

def test_match_tasks_by_name():
    truth = [task("t1", "Write AI report (part 1)", 120, context="writing"),
             task("t2", "Write AI report (part 2)", 60, context="writing"),
             task("t3", "Call mom", 30, context="personal"), task("t4", "Pay electricity bill", 30)]
    extracted = [task("t1_2", "Write AI report (part 2)", 60, context="writing"),
                 task("t1_1", "Write AI report (part 1)", 120, context="writing"),
                 task("t9", "Phone mom", 30, context="personal"), task("t8", "Juggle", 60, context="personal")]
    assert match_tasks(extracted, truth) == {"t1_1": "t1", "t1_2": "t2", "t9": "t3"}
    scores = compare({"fixed_events": [], "tasks": extracted}, {"fixed_events": [], "tasks": truth})
    assert scores["matched"] == 3 and scores["task_recall"] == 0.75 and scores["duration_exact"] == 1.0


# --------------------------------------------------------------------------- app

def test_plan_gives_valid_schedule_or_reason():
    problem = llm.normalize_problem({"fixed_events": [{"name": "Class", "start": "10:00", "end": "12:00"}],
                                     "tasks": [{"id": "t1", "name": "Read", "duration_min": 60},
                                               {"id": "t2", "name": "Write", "duration_min": 180, "depends_on": ["t1"]}]})
    for method in app.METHODS:
        result = app.plan(problem, method)
        assert result["status"] == "ok" and result["violations"] == []
    overloaded = llm.normalize_problem({"tasks": [{"id": f"t{i}", "name": f"Job {i}", "duration_min": 120}
                                                  for i in range(1, 9)]})
    result = app.plan(overloaded, "csp")
    assert result["status"] == "infeasible" and result["reason"]["type"] == "overload"


def test_tables_round_trip():
    problem = llm.normalize_problem(json.loads(GOOD))
    tasks_df, events_df = app.problem_to_tables(problem)
    parents = {t["id"]: t["parent"] for t in problem["tasks"]}
    assert app.tables_to_problem(tasks_df, events_df, parents) == problem


# --------------------------------------------------------------------------- scenarios

@pytest.mark.skipif(not SCENARIOS, reason="run eval/make_scenarios.py first")
@pytest.mark.parametrize("path", SCENARIOS, ids=lambda p: p.stem)
def test_scenario_labels_match_the_solver(path):
    scenario = json.loads(path.read_text(encoding="utf-8"))
    problem = scenario["problem"]
    assert llm.split_long_tasks(problem) == problem
    result = symbolic.solve_csp(problem)
    if scenario["feasible"]:
        assert result["status"] == "ok"
        assert symbolic.validate(problem, scenario["planted_schedule"]) == []
    else:
        assert result["reason"]["type"] == scenario["infeasible_kind"]


def test_map_named_schedule_cuts_long_blocks_into_parts():
    problem = llm.normalize_problem({"tasks": [
        {"id": "t1", "name": "Read the research paper", "duration_min": 60, "context": "study"},
        {"id": "t2", "name": "Write AI report", "duration_min": 180, "depends_on": ["t1"], "context": "writing"},
        {"id": "t3", "name": "Call mom", "duration_min": 30, "context": "personal"},
    ]})
    entries = [{"task": "Read the paper", "start": "08:00", "end": "09:00"},
               {"task": "Write the AI report", "start": "09:00", "end": "12:00"},
               {"task": "Walk the dog", "start": "12:00", "end": "12:30"}]
    schedule = llm.map_named_schedule(entries, problem)
    assert schedule[:3] == [{"task_id": "t1", "start": "08:00", "end": "09:00"},
                            {"task_id": "t2_1", "start": "09:00", "end": "11:00"},
                            {"task_id": "t2_2", "start": "11:00", "end": "12:00"}]
    kinds = sorted(v["type"] for v in symbolic.validate(problem, schedule))
    assert kinds == ["missing_task", "unknown_task"]  # Call mom missing, Walk the dog unknown
    assert llm.map_named_schedule("not a list", problem) == "not a list"


def test_map_named_schedule_accepts_a_long_task_in_two_blocks():
    problem = llm.normalize_problem({"tasks": [
        {"id": "t1", "name": "Write AI report", "duration_min": 180, "context": "writing"},
        {"id": "t2", "name": "Call mom", "duration_min": 30, "context": "personal"},
    ]})
    entries = [{"task": "Write AI report (part 1)", "start": "08:00", "end": "10:00"},
               {"task": "Call mom", "start": "10:00", "end": "10:30"},
               {"task": "Write AI report part 2", "start": "13:00", "end": "14:00"}]
    schedule = llm.map_named_schedule(entries, problem)
    assert [(e["task_id"], e["start"], e["end"]) for e in schedule] == [
        ("t1_1", "08:00", "10:00"), ("t2", "10:00", "10:30"), ("t1_2", "13:00", "14:00")]
    assert symbolic.validate(problem, schedule) == []


def test_normalize_rounds_short_window_outward_and_rejects_id_clash():
    problem = llm.normalize_problem({"tasks": [{"id": "t1", "name": "Call bank", "duration_min": 30,
                                                "window": {"start": "09:15", "end": "09:45"}}]})
    assert problem["tasks"][0]["window"] == {"start": "09:00", "end": "10:00"}
    with pytest.raises(ValueError, match="duplicate"):
        llm.normalize_problem({"tasks": [{"id": "t2", "name": "Write", "duration_min": 180},
                                         {"id": "t2_1", "name": "Other", "duration_min": 30}]})


def test_plan_says_when_an_optimizer_ran_but_failed(monkeypatch):
    problem = llm.normalize_problem({"tasks": [{"id": "t1", "name": "Read", "duration_min": 60}]})
    monkeypatch.setattr(app.optimize, "simulated_annealing",
                        lambda problem, seed=0: {"status": "infeasible", "reason": {"type": "no_solution"}})
    result = app.plan(problem, "sa")
    assert result["status"] == "ok" and "could not find" in result["note"]
