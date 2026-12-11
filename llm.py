"""Gemini side of the planner: extraction, change parsing, and the LLM-alone baseline.

Every request to Gemini goes through ``call_llm``, which caches responses in
``cache/llm/`` so the experiments can be rerun without an API key.
"""

import hashlib
import json
import math
import os
import re
import time
from copy import deepcopy
from difflib import SequenceMatcher
from pathlib import Path

import symbolic


GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache" / "llm"
DAY = {"start": "08:00", "end": "22:00"}
MAX_TASK_MIN = 120
CONTEXTS = ("writing", "coding", "study", "email", "admin", "errands", "exercise", "personal", "chores")
MIN_SECONDS_BETWEEN_CALLS = float(os.environ.get("LLM_MIN_INTERVAL", "4"))
_RETRY_CODES = {429, 500, 502, 503, 504}

_last_call = 0.0


class ExtractionError(Exception):
    """Raised when Gemini's output can't be turned into a valid problem after one retry."""


class QuotaExhausted(RuntimeError):
    """Gemini's daily free-tier quota for this model is used up; retrying today won't help."""


def _is_daily_quota(error) -> bool:
    text = str(error)
    return getattr(error, "code", None) == 429 and ("PerDay" in text or "per day" in text)


# --------------------------------------------------------------------------- Gemini access


def _api_keys() -> list[str]:
    """All keys, in order: GEMINI_API_KEY, then GEMINI_API_KEY_2, _3, ... (environment first, then .env).

    Each Google project has its own free daily quota, so teammates' keys can be pooled."""
    found = {}
    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            found[name.strip()] = value.strip().strip("'\"")
    found.update({name: value.strip() for name, value in os.environ.items()})
    names = sorted((n for n in found if re.fullmatch(r"GEMINI_API_KEY(_\d+)?", n) and found[n]),
                   key=lambda n: int(n.rsplit("_", 1)[1]) if n[-1].isdigit() else 1)
    keys = list(dict.fromkeys(found[n] for n in names))
    if not keys:
        raise RuntimeError("Set GEMINI_API_KEY (environment variable, Colab secret, or .env file).")
    return keys


_clients = {}
_exhausted_keys = set()


def _active_key() -> str:
    for key in _api_keys():
        if key not in _exhausted_keys:
            return key
    raise QuotaExhausted(f"Every key's daily free-tier quota for {GEMINI_MODEL} is used up.")


def _get_client():
    from google import genai

    key = _active_key()
    if key not in _clients:
        _clients[key] = genai.Client(api_key=key)
    return _clients[key]


def _cache_path(prompt: str, system, json_mode: bool) -> Path:
    key = json.dumps([GEMINI_MODEL, system, prompt, json_mode], ensure_ascii=False)
    return CACHE_DIR / f"{hashlib.sha256(key.encode('utf-8')).hexdigest()}.json"


def call_llm(prompt: str, system: str | None = None, json_mode: bool = True) -> str:
    """Send one prompt to Gemini and return the text, using the file cache when possible."""
    global _last_call
    path = _cache_path(prompt, system, json_mode)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["response"]
    if os.environ.get("LLM_OFFLINE") == "1":
        raise RuntimeError("LLM_OFFLINE=1 and the response is not cached.")

    from google.genai import types

    config = types.GenerateContentConfig(
        temperature=0,
        system_instruction=system,
        response_mime_type="application/json" if json_mode else None,
    )
    delay, attempt = 5.0, 0
    while True:
        wait = MIN_SECONDS_BETWEEN_CALLS - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()
        try:
            response = _get_client().models.generate_content(model=GEMINI_MODEL, contents=prompt, config=config)
            text = response.text or ""
            break
        except Exception as error:  # the SDK raises APIError subclasses with a numeric .code
            if _is_daily_quota(error):
                _exhausted_keys.add(_active_key())  # switch to the next key, if there is one
                try:
                    _active_key()
                except QuotaExhausted:
                    reset = re.search(r"retryDelay'?\"?:\s*'?\"?(\d+)s", str(error))
                    raise QuotaExhausted(
                        f"Daily free-tier quota for {GEMINI_MODEL} is used up on every key"
                        + (f" (resets in about {int(reset.group(1)) / 3600:.1f} h)" if reset else "")
                        + ". Cached replies still work; rerun later, or add another key to .env (GEMINI_API_KEY_3, _4, ...)."
                    ) from None
                continue
            attempt += 1
            if getattr(error, "code", None) not in _RETRY_CODES or attempt == 5:
                raise
            time.sleep(delay)
            delay *= 2
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    record = {"model": GEMINI_MODEL, "system": system, "prompt": prompt, "json_mode": json_mode, "response": text}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return text


def parse_json(text: str):
    """Parse JSON from a model reply, tolerating Markdown code fences and surrounding prose."""
    if not isinstance(text, str):
        raise ValueError("Model reply is not text.")
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"[\[{].*[\]}]", cleaned, re.DOTALL)
        if match is None:
            raise
        return json.loads(match.group(0))


# --------------------------------------------------------------------------- normalisation


def _norm_time(value, rounding: str, field: str) -> str:
    """Turn '9:00', '9.30', '14:15' into a half-hour 'HH:MM', rounding 'down' or 'up'."""
    match = re.fullmatch(r"\s*(\d{1,2})(?:[:.](\d{2}))?\s*", str(value))
    if match is None:
        raise ValueError(f"{field}: {value!r} is not a time like 'HH:MM'.")
    hours, minutes = int(match.group(1)), int(match.group(2) or 0)
    if hours > 24 or minutes > 59 or (hours == 24 and minutes):
        raise ValueError(f"{field}: {value!r} is not a valid time.")
    total = hours * 60 + minutes
    step = symbolic.SLOT_MIN
    total = (total // step) * step if rounding == "down" else math.ceil(total / step) * step
    return symbolic.to_time(min(total, 24 * 60) // step)


def _norm_duration(value, field: str) -> int:
    try:
        minutes = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field}: duration {value!r} is not a number of minutes.") from None
    if not minutes > 0:
        raise ValueError(f"{field}: duration must be positive.")
    return max(symbolic.SLOT_MIN, math.ceil(minutes / symbolic.SLOT_MIN) * symbolic.SLOT_MIN)


def _clip(time_str: str, low: str, high: str) -> str:
    return min(max(time_str, low), high)  # zero-padded HH:MM strings sort like times


def normalize_problem(raw) -> dict:
    """Check and clean a problem dict (from Gemini or the demo's tables) into the contract format.

    Raises ValueError with a readable message when something can't be repaired.
    """
    if not isinstance(raw, dict):
        raise ValueError("Top level must be a JSON object with 'fixed_events' and 'tasks'.")
    raw_tasks = raw.get("tasks")
    raw_events = raw.get("fixed_events", []) or []
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("'tasks' must be a non-empty list.")
    if not isinstance(raw_events, list):
        raise ValueError("'fixed_events' must be a list.")

    events = []
    for index, event in enumerate(raw_events, start=1):
        if not isinstance(event, dict):
            raise ValueError(f"fixed_events[{index}] must be an object.")
        label = f"fixed event {event.get('name', index)!r}"
        start = _clip(_norm_time(event.get("start"), "down", label), DAY["start"], DAY["end"])
        end = _clip(_norm_time(event.get("end"), "up", label), DAY["start"], DAY["end"])
        if start >= end:
            continue  # entirely outside the day
        events.append({"id": f"e{len(events) + 1}", "name": str(event.get("name") or "Busy"), "start": start, "end": end})

    tasks, seen = [], set()
    for index, task in enumerate(raw_tasks, start=1):
        if not isinstance(task, dict):
            raise ValueError(f"tasks[{index}] must be an object.")
        task_id = str(task.get("id") or f"t{index}").strip()
        if task_id in seen:
            raise ValueError(f"Task id {task_id!r} is used twice.")
        seen.add(task_id)
        label = f"task {task_id}"
        if not str(task.get("name") or "").strip():
            raise ValueError(f"{label} needs a name.")
        deadline = task.get("deadline")
        window = task.get("window")
        if isinstance(window, dict):
            raw_start, raw_end = window.get("start"), window.get("end")
            window = {"start": _norm_time(raw_start, "up", label + " window"),
                      "end": _norm_time(raw_end, "down", label + " window")}
            if window["start"] >= window["end"]:  # e.g. 09:15-09:45 rounds inward to nothing: round outward
                window = {"start": _norm_time(raw_start, "down", label + " window"),
                          "end": _norm_time(raw_end, "up", label + " window")}
            if window["start"] >= window["end"]:
                raise ValueError(f"{label}: window start must be before window end.")
        elif window not in (None, ""):
            raise ValueError(f"{label}: window must be null or {{'start', 'end'}}.")
        else:
            window = None
        depends_on = task.get("depends_on") or []
        if isinstance(depends_on, str):
            depends_on = [part.strip() for part in depends_on.split(",") if part.strip()]
        if not isinstance(depends_on, list):
            raise ValueError(f"{label}: depends_on must be a list of task ids.")
        context = str(task.get("context") or "admin").strip().lower()
        tasks.append({
            "id": task_id,
            "name": str(task["name"]).strip(),
            "duration_min": _norm_duration(task.get("duration_min"), label),
            "deadline": None if deadline in (None, "") else _norm_time(deadline, "down", label + " deadline"),
            "window": window,
            "depends_on": [str(dep).strip() for dep in depends_on],
            "deep": bool(task.get("deep", False)) if not isinstance(task.get("deep"), str)
            else task["deep"].strip().lower() in ("true", "yes", "1"),
            "context": context if context in CONTEXTS else "admin",
            "parent": task.get("parent") or None,
        })
    for task in tasks:
        unknown = [dep for dep in task["depends_on"] if dep not in seen]
        if unknown:
            raise ValueError(f"Task {task['id']} depends on unknown task id(s) {unknown}.")
        if task["id"] in task["depends_on"]:
            raise ValueError(f"Task {task['id']} depends on itself.")
    problem = split_long_tasks({"day": dict(DAY), "fixed_events": events, "tasks": tasks})
    ids = [task["id"] for task in problem["tasks"]]
    clashes = sorted({task_id for task_id in ids if ids.count(task_id) > 1})
    if clashes:
        raise ValueError(f"Splitting long tasks created duplicate ids {clashes}; rename those tasks.")
    return problem


def split_long_tasks(problem: dict) -> dict:
    """Split tasks longer than 120 minutes into chained parts, following the shared contract."""
    problem = deepcopy(problem)
    new_tasks, last_part = [], {}
    for task in problem["tasks"]:
        if task["duration_min"] <= MAX_TASK_MIN:
            new_tasks.append(task)
            continue
        remaining, parts = task["duration_min"], []
        while remaining > 0:
            parts.append(min(MAX_TASK_MIN, remaining))
            remaining -= parts[-1]
        for k, minutes in enumerate(parts, start=1):
            new_tasks.append({
                **task,
                "id": f"{task['id']}_{k}",
                "name": f"{task['name']} (part {k})",
                "duration_min": minutes,
                "deadline": task["deadline"] if k == len(parts) else None,
                "depends_on": list(task["depends_on"]) if k == 1 else [f"{task['id']}_{k - 1}"],
                "parent": task["id"],
            })
        last_part[task["id"]] = f"{task['id']}_{len(parts)}"
    for task in new_tasks:
        task["depends_on"] = [last_part.get(dep, dep) for dep in task["depends_on"]]
    problem["tasks"] = new_tasks
    return problem


# --------------------------------------------------------------------------- extraction

EXAMPLE_TEXT = (
    "Finish AI report, maybe 3 hours. Gym sometime. Reply to professor's email. Call mom tonight. "
    "Deep work is best in the morning for me. I have class 10-12 and a meeting at 3. "
    "Need to read the paper before writing the report."
)

EXAMPLE_JSON = {
    "fixed_events": [
        {"id": "e1", "name": "Class", "start": "10:00", "end": "12:00"},
        {"id": "e2", "name": "Meeting", "start": "15:00", "end": "16:00"},
    ],
    "tasks": [
        {"id": "t1", "name": "Read the paper", "duration_min": 60, "deadline": None, "window": None,
         "depends_on": [], "deep": True, "context": "study"},
        {"id": "t2", "name": "Write AI report", "duration_min": 180, "deadline": None, "window": None,
         "depends_on": ["t1"], "deep": True, "context": "writing"},
        {"id": "t3", "name": "Gym", "duration_min": 60, "deadline": None, "window": None,
         "depends_on": [], "deep": False, "context": "exercise"},
        {"id": "t4", "name": "Reply to professor's email", "duration_min": 30, "deadline": None, "window": None,
         "depends_on": [], "deep": False, "context": "email"},
        {"id": "t5", "name": "Call mom", "duration_min": 30, "deadline": None,
         "window": {"start": "18:00", "end": "22:00"}, "depends_on": [], "deep": False, "context": "personal"},
    ],
}

EXTRACT_SYSTEM = f"""You turn a person's messy to-do brain dump for ONE day (08:00-22:00) into JSON.
Output only a JSON object with exactly two keys, "fixed_events" and "tasks".

fixed_events: things at a set time that cannot move (classes, meetings, appointments, shifts).
  Each: {{"id": "e1", "name": str, "start": "HH:MM", "end": "HH:MM"}} in 24-hour time.
  If only a start is given, assume 1 hour ("meeting at 3" -> 15:00-16:00). Times like "3" in a
  daytime context mean 15:00; "10-12" means 10:00-12:00.

tasks: things the person must do whose time is flexible. Each:
  "id": "t1", "t2", ... in the order mentioned
  "name": short imperative name, e.g. "Reply to professor's email"
  "duration_min": integer minutes, rounded up to a multiple of 30. If not stated use typical values:
      email/reply/call/pay a bill 30, gym/workout 60, groceries/errands 60, reading a paper 60,
      cooking 60, laundry 60, studying/writing/coding 120.
  "deadline": "HH:MM" by which it must be FINISHED today, else null. A deadline on another day
      ("due Friday", "next week") is null.
  "window": {{"start": "HH:MM", "end": "HH:MM"}} if it must happen within a time range, else null.
      "this morning" 08:00-12:00, "this afternoon"/"after lunch" 12:00-18:00, "tonight"/"this evening"
      18:00-22:00, "after 5" 17:00-22:00, "before 2" 08:00-14:00.
  "depends_on": list of task ids that must be finished before this one starts
      ("read the paper before writing the report" -> the report depends on the paper).
  "deep": true for focused work (writing, coding, studying, reading papers, problem sets), else false.
  "context": one of {", ".join(CONTEXTS)}.

Rules: include every task mentioned, and nothing that isn't. Fixed events are NOT tasks. Preferences
("deep work is best in the morning") are not tasks. Do not split long tasks yourself.

Example brain dump:
{EXAMPLE_TEXT}
Example output:
{json.dumps(EXAMPLE_JSON)}"""


def extract(text: str) -> dict:
    """Brain dump text -> problem JSON (contract format), retrying once on invalid output."""
    prompt = f"Brain dump:\n{text}"
    reply = call_llm(prompt, system=EXTRACT_SYSTEM)
    try:
        return normalize_problem(parse_json(reply))
    except ValueError as error:  # json.JSONDecodeError is a ValueError
        retry = (f"{prompt}\n\nYour previous answer was invalid: {error}\n"
                 f"Previous answer:\n{reply}\n\nReturn the corrected JSON only.")
        reply = call_llm(retry, system=EXTRACT_SYSTEM)
        try:
            return normalize_problem(parse_json(reply))
        except ValueError as second_error:
            raise ExtractionError(f"Could not extract tasks: {second_error}") from second_error


# --------------------------------------------------------------------------- re-planning input

CHANGE_SYSTEM = """A person has a schedule for today and something changed. Read their message and
output only a JSON object: {"now": "HH:MM" or null, "done": [task ids already finished],
"new_events": [{"name": str, "start": "HH:MM", "end": "HH:MM"}]}.
new_events are NEW busy blocks: an overrunning meeting becomes a block from the meeting's old end to
its new end ("my 3pm meeting ran until 4:30" with the meeting at 15:00-16:00 -> 16:00-16:30); a new
appointment becomes a block at its time (default 1 hour). Use 24-hour times. Only list task ids that
exist in the schedule."""


def extract_change(text: str, problem: dict, schedule: list) -> dict:
    """Free-text 'something changed' message -> change JSON (contract format)."""
    names = {task["id"]: task["name"] for task in problem["tasks"]}
    lines = [f"- {entry['task_id']}: {names.get(entry['task_id'], '?')} {entry['start']}-{entry['end']}"
             for entry in schedule]
    events = [f"- {event['name']} {event['start']}-{event['end']}" for event in problem["fixed_events"]]
    prompt = ("Fixed events:\n" + ("\n".join(events) or "- none") + "\n\nCurrent schedule:\n"
              + "\n".join(lines) + f"\n\nMessage: {text}")
    reply = call_llm(prompt, system=CHANGE_SYSTEM)
    try:
        raw = parse_json(reply)
    except ValueError:
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    taken = {event["id"] for event in problem["fixed_events"]}
    new_events, number = [], len(taken)
    for event in raw.get("new_events") or []:
        try:
            start = _norm_time(event["start"], "down", "new event")
            end = _norm_time(event["end"], "up", "new event")
        except (KeyError, TypeError, ValueError):
            continue
        if start >= end:
            continue
        number += 1
        while f"e{number}" in taken:
            number += 1
        taken.add(f"e{number}")
        new_events.append({"id": f"e{number}", "name": str(event.get("name") or "Busy"), "start": start, "end": end})
    now = raw.get("now")
    try:
        now = _norm_time(now, "up", "now") if now else None
    except ValueError:
        now = None
    done = [task_id for task_id in raw.get("done") or [] if task_id in names]
    return {"now": now, "done": done, "new_events": new_events}


# --------------------------------------------------------------------------- matching names to ids


_STOPWORDS = {"the", "a", "an", "my", "to", "do", "for", "with", "at", "on", "of", "and", "some", "up", "go"}


def _words(name: str) -> set:
    return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", name) if w not in _STOPWORDS} or set(name.split())


def _similarity(a: dict, b: dict) -> float:
    """Half character similarity, half shared meaningful words, plus small bonuses for the same context
    and duration. Paraphrased brain dumps change wording ("Phone mom" vs "Call mom")."""
    name_a, name_b = str(a["name"]).lower().strip(), str(b["name"]).lower().strip()
    words_a, words_b = _words(name_a), _words(name_b)
    overlap = len(words_a & words_b) / min(len(words_a), len(words_b)) if words_a and words_b else 0.0
    score = 0.5 * SequenceMatcher(None, name_a, name_b).ratio() + 0.5 * overlap
    if a.get("context") is not None:
        score += 0.15 * (a.get("context") == b.get("context"))
    score += 0.1 * (a.get("duration_min") is not None and a.get("duration_min") == b.get("duration_min"))
    return score


def match_tasks(extracted: list, truth: list, threshold: float = 0.45) -> dict:
    """Greedy best match. Returns {extracted_id: true_id} for pairs scoring >= threshold."""
    pairs = sorted(
        ((_similarity(e, t), e["id"], t["id"]) for e in extracted for t in truth),
        reverse=True,
    )
    mapping, used = {}, set()
    for score, extracted_id, true_id in pairs:
        if score < threshold:
            break
        if extracted_id not in mapping and true_id not in used:
            mapping[extracted_id] = true_id
            used.add(true_id)
    return mapping



# --------------------------------------------------------------------------- LLM-alone baseline

BASELINE_SYSTEM = """You are a helpful day-planning assistant. Make a schedule for today between
08:00 and 22:00 that respects everything the person said. Output only a JSON object:
{"feasible": true or false, "note": "one short sentence", "schedule": [{"task_id": "t1", "start": "HH:MM", "end": "HH:MM"}, ...]}
Use the given task ids and durations, 24-hour times on half hours, and schedule every task once.
If it is impossible to fit everything, set "feasible" to false, say why in "note", and still give
your best attempt."""


BASELINE_DUMP_SYSTEM = """You are a helpful day-planning assistant. Read the person's brain dump and
make a schedule for today between 08:00 and 22:00 that respects everything they said. Output only a
JSON object:
{"feasible": true or false, "note": "one short sentence", "schedule": [{"task": "short task name", "start": "HH:MM", "end": "HH:MM"}, ...]}
Include every task they mentioned exactly once, each as one continuous block, and do not list the
fixed events (classes, meetings, appointments) as tasks. Use 24-hour times on half hours. If it is
impossible to fit everything, set "feasible" to false, say why in "note", and still give your best attempt."""


def _parse_baseline_reply(reply: str) -> dict:
    try:
        data = parse_json(reply)
    except ValueError:
        return {"feasible_claim": None, "note": "", "schedule": reply, "raw": reply}
    if isinstance(data, list):
        return {"feasible_claim": None, "note": "", "schedule": data, "raw": reply}
    if not isinstance(data, dict):
        return {"feasible_claim": None, "note": "", "schedule": reply, "raw": reply}
    claim = data.get("feasible")
    return {
        "feasible_claim": claim if isinstance(claim, bool) else None,
        "note": str(data.get("note") or ""),
        "schedule": data.get("schedule", reply),
        "raw": reply,
    }


def map_named_schedule(entries, problem: dict) -> list:
    """Turn [{"task": name, "start", "end"}] into schedule JSON with the problem's task ids.

    Names are matched to the problem's tasks, with split parts grouped back under their original task.
    A long task may come as one block or several; its blocks (in time order) are cut into the official
    parts back to back, so it is graded against the ground truth like our system. Unmatched entries keep
    a made-up id, so validate reports them as unknown.
    """
    if not isinstance(entries, list):
        return entries  # garbage: let validate report bad_format
    parents = {}
    for task in problem["tasks"]:
        key = task["parent"] or task["id"]
        group = parents.setdefault(key, {"id": key, "name": task["name"].split(" (part ")[0],
                                          "duration_min": 0, "context": task["context"], "parts": []})
        group["duration_min"] += task["duration_min"]
        group["parts"].append(task)
    named, slots = [], {}
    for index, entry in enumerate(entries):
        name = (entry.get("task") or entry.get("name") or entry.get("task_id") or "") if isinstance(entry, dict) else ""
        try:
            slots[index] = (symbolic.to_slot(entry["start"]), symbolic.to_slot(entry["end"]))
        except (KeyError, TypeError, ValueError, AttributeError):
            pass
        minutes = (slots[index][1] - slots[index][0]) * symbolic.SLOT_MIN if index in slots else None
        named.append({"id": f"llm{index}", "name": re.sub(r"\s*\(?part \d+\)?\s*$", "", str(name), flags=re.I),
                      "duration_min": minutes, "context": None})
    mapping = match_tasks(named, list(parents.values()))
    # second pass: extra blocks of a task that has several parts (the model split it itself)
    multi = [group for group in parents.values() if len(group["parts"]) > 1]
    for item in named:
        if item["id"] not in mapping and multi:
            best = max(multi, key=lambda group: _similarity({**item, "duration_min": None}, group))
            if _similarity({**item, "duration_min": None}, best) >= 0.45:
                mapping[item["id"]] = best["id"]

    schedule, blocks = [], {}
    for index, entry in enumerate(entries):
        parent_id = mapping.get(f"llm{index}")
        if not isinstance(entry, dict):
            schedule.append(entry)
        elif parent_id is None:
            schedule.append({"task_id": f"unmatched: {named[index]['name']}", "start": entry.get("start"),
                             "end": entry.get("end")})
        elif index not in slots:
            schedule.append({"task_id": parents[parent_id]["parts"][0]["id"], "start": entry.get("start"),
                             "end": entry.get("end")})
        else:
            blocks.setdefault(parent_id, []).append(slots[index])
    for parent_id, spans in blocks.items():
        parts = list(parents[parent_id]["parts"])
        spans.sort()
        for b, (cursor, end) in enumerate(spans):
            last_block = b == len(spans) - 1
            while parts and cursor < end:
                part = parts.pop(0)
                part_end = end if (last_block and not parts) else min(end, cursor + symbolic.dur_slots(part))
                schedule.append({"task_id": part["id"], "start": symbolic.to_time(cursor), "end": symbolic.to_time(part_end)})
                cursor = part_end
            if cursor < end:  # more blocks than parts: the extra time is an unknown task
                schedule.append({"task_id": f"extra: {parents[parent_id]['name']}", "start": symbolic.to_time(cursor),
                                 "end": symbolic.to_time(end)})
    return sorted(schedule, key=lambda e: str(e.get("start")) if isinstance(e, dict) else "")


def llm_baseline(text: str, problem: dict, given_tasks: bool = False) -> dict:
    """Ask Gemini alone for a schedule.

    given_tasks=False (default): Gemini sees only the brain dump, names its own tasks, and the
    names are matched to the problem's ids for grading. given_tasks=True: Gemini also gets the
    task ids, durations and fixed events. Returns feasible claim, note, schedule, raw reply.
    """
    if not given_tasks:
        reply = call_llm(f"My brain dump for today:\n{text}\n\nMake me a schedule.", system=BASELINE_DUMP_SYSTEM)
        answer = _parse_baseline_reply(reply)
        answer["llm_schedule"] = answer["schedule"]
        answer["schedule"] = map_named_schedule(answer["schedule"], problem)
        return answer
    tasks = "\n".join(f"- {task['id']}: {task['name']} ({task['duration_min']} min)" for task in problem["tasks"])
    events = "\n".join(f"- {event['name']} {event['start']}-{event['end']}" for event in problem["fixed_events"])
    prompt = (f"My brain dump for today:\n{text}\n\nTasks (use these ids):\n{tasks}\n\n"
              f"Fixed events:\n{events or '- none'}\n\nMake me a schedule.")
    return _parse_baseline_reply(call_llm(prompt, system=BASELINE_SYSTEM))


def llm_make_schedule(text: str, problem: dict, given_tasks: bool = False) -> list:
    """LLM-alone baseline -> schedule JSON with the problem's ids (best effort, may be invalid).

    By default Gemini sees only the brain dump; ``problem`` is used only to map its task names to ids."""
    return llm_baseline(text, problem, given_tasks)["schedule"]
