"""Compare llm.extract() output with the ground truth of every scenario.

    python eval/extraction_accuracy.py
Writes results/extraction_accuracy.csv. ``match_tasks`` is reused by full_system.py.
"""

import csv
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import llm  # noqa: E402

RESULTS = ROOT / "results"
THRESHOLD = 0.5


def _similarity(a: dict, b: dict) -> float:
    """Name similarity (characters or shared words, whichever is higher) plus small bonuses for the
    same context and duration, since paraphrased brain dumps change wording ("Phone mom" vs "Call mom")."""
    name_a, name_b = a["name"].lower().strip(), b["name"].lower().strip()
    words_a, words_b = set(name_a.split()), set(name_b.split())
    jaccard = len(words_a & words_b) / len(words_a | words_b) if words_a | words_b else 0.0
    score = max(SequenceMatcher(None, name_a, name_b).ratio(), jaccard)
    score += 0.15 * (a.get("context") == b.get("context")) + 0.1 * (a.get("duration_min") == b.get("duration_min"))
    return score


def match_tasks(extracted: list, truth: list, threshold: float = THRESHOLD) -> dict:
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


def compare(extracted: dict, truth: dict) -> dict:
    """Accuracy numbers for one scenario."""
    mapping = match_tasks(extracted["tasks"], truth["tasks"])
    ext = {task["id"]: task for task in extracted["tasks"]}
    true = {task["id"]: task for task in truth["tasks"]}
    matched = len(mapping)

    def share(check):
        return sum(check(ext[e], true[t]) for e, t in mapping.items()) / matched if matched else 0.0

    true_deps = {(dep, task_id) for task_id, task in true.items() for dep in task["depends_on"]}
    ext_deps = {(mapping.get(dep), mapping.get(task_id)) for task_id, task in ext.items() for dep in task["depends_on"]}
    found = true_deps & ext_deps
    true_events = {(e["start"], e["end"]) for e in truth["fixed_events"]}
    ext_events = {(e["start"], e["end"]) for e in extracted["fixed_events"]}
    return {
        "true_tasks": len(true),
        "extracted_tasks": len(ext),
        "matched": matched,
        "task_recall": matched / len(true),
        "task_precision": matched / len(ext) if ext else 0.0,
        "duration_exact": share(lambda e, t: e["duration_min"] == t["duration_min"]),
        "deadline_match": share(lambda e, t: e["deadline"] == t["deadline"]),
        "window_match": share(lambda e, t: e["window"] == t["window"]),
        "deep_match": share(lambda e, t: e["deep"] == t["deep"]),
        "dep_precision": len(found) / len(ext_deps) if ext_deps else 1.0,
        "dep_recall": len(found) / len(true_deps) if true_deps else 1.0,
        "events_true": len(true_events),
        "events_matched": len(true_events & ext_events),
    }


def main():
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for path in sorted((ROOT / "data" / "scenarios").glob("s*.json")):
        scenario = json.loads(path.read_text(encoding="utf-8"))
        if not scenario.get("brain_dump"):
            continue
        try:
            extracted = llm.extract(scenario["brain_dump"])
        except llm.QuotaExhausted as error:
            print(f"\nStopped at {scenario['id']}: {error}\nResults so far are saved; rerun later to finish.")
            break
        except llm.ExtractionError as error:
            print(f"{scenario['id']}: extraction failed: {error}")
            rows.append({"scenario": scenario["id"], "error": str(error)})
            continue
        row = {"scenario": scenario["id"], **compare(extracted, scenario["problem"]), "error": ""}
        rows.append(row)
        print(f"{scenario['id']}: tasks {row['extracted_tasks']}/{row['true_tasks']}, matched {row['matched']}, "
              f"durations {row['duration_exact']:.0%}, deps recall {row['dep_recall']:.0%}, "
              f"events {row['events_matched']}/{row['events_true']}")
    if not rows:
        print("No scenarios with brain dumps. Run eval/make_scenarios.py first.")
        return
    fields = ["scenario"] + [k for k in rows[0] if k not in ("scenario", "error")] + ["error"]
    with open(RESULTS / "extraction_accuracy.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)
    ok = [row for row in rows if not row.get("error")]
    if ok:
        print("\nMean over scenarios:")
        for key in ("task_recall", "task_precision", "duration_exact", "deadline_match", "window_match",
                    "dep_precision", "dep_recall"):
            print(f"  {key:15s} {sum(row[key] for row in ok) / len(ok):.0%}")
        print(f"  exact task count {sum(r['extracted_tasks'] == r['true_tasks'] for r in ok)}/{len(ok)} scenarios")


if __name__ == "__main__":
    main()
