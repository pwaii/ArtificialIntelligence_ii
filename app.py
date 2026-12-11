"""Glue code and Gradio demo: brain dump -> tasks -> valid, optimized schedule -> re-planning.

    python app.py            # open http://localhost:7860
In Colab, run with SHARE=1 for a public link.
"""

import os
from datetime import datetime

import symbolic
import llm

try:
    import optimize
except ImportError:  # Person B's module not merged yet
    optimize = None

METHODS = {"csp": None, "hc": "hill_climb", "sa": "simulated_annealing", "aco": "ant_colony"}
METHOD_LABELS = {"CSP only (first valid schedule)": "csp", "Hill climbing": "hc",
                 "Simulated annealing": "sa", "Ant colony": "aco"}


def _optimizer(method: str):
    name = METHODS.get(method)
    return getattr(optimize, name, None) if optimize and name else None


def _cost_breakdown(problem: dict, schedule: list):
    if optimize is None or not hasattr(optimize, "cost_breakdown"):
        return None
    try:
        return optimize.cost_breakdown(problem, schedule)
    except NotImplementedError:
        return None


def plan(problem: dict, method: str = "sa", seed: int = 0) -> dict:
    """check_feasibility -> solve_csp -> optimizer -> validate. Returns result JSON plus 'violations'."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; use one of {list(METHODS)}.")
    reason = symbolic.check_feasibility(problem)
    if reason is not None:
        return {"status": "infeasible", "reason": reason, "method": method}
    csp = symbolic.solve_csp(problem)
    if csp["status"] != "ok":
        return {**csp, "method": method}

    result = {**csp, "method": "csp", "csp_schedule": csp["schedule"]}
    optimizer = _optimizer(method)
    if method != "csp":
        try:
            optimized = optimizer(problem, seed=seed) if optimizer else None
        except NotImplementedError:
            optimized = None
        if optimized and optimized.get("status") == "ok":
            result = {**optimized, "method": method, "csp_schedule": csp["schedule"]}
        elif optimized is None:
            result["note"] = f"Optimizer '{method}' is not available yet, so this is the CSP's first valid schedule."
        else:
            result["note"] = (f"Optimizer '{method}' could not find a better valid order, "
                              "so this is the CSP's first valid schedule.")
    breakdown = _cost_breakdown(problem, result["schedule"])
    if breakdown is not None:
        result["cost_breakdown"] = breakdown
        result["cost"] = breakdown["total"]
        csp_breakdown = _cost_breakdown(problem, csp["schedule"])
        result["csp_cost"] = csp_breakdown["total"] if csp_breakdown else None
    result["violations"] = symbolic.validate(problem, result["schedule"])
    return result


def plan_from_text(text: str, method: str = "sa", seed: int = 0) -> dict:
    """extract + plan. The extracted problem is returned under 'problem'."""
    problem = llm.extract(text)
    return {**plan(problem, method, seed), "problem": problem}


# --------------------------------------------------------------------------- tables <-> problem

TASK_COLUMNS = ["id", "name", "duration_min", "deadline", "window_start", "window_end", "depends_on", "deep", "context"]
EVENT_COLUMNS = ["id", "name", "start", "end"]


def problem_to_tables(problem: dict):
    import pandas as pd

    tasks = [{
        "id": t["id"], "name": t["name"], "duration_min": t["duration_min"], "deadline": t["deadline"] or "",
        "window_start": (t["window"] or {}).get("start", ""), "window_end": (t["window"] or {}).get("end", ""),
        "depends_on": ", ".join(t["depends_on"]), "deep": bool(t["deep"]), "context": t["context"],
    } for t in problem["tasks"]]
    events = [{key: e[key] for key in EVENT_COLUMNS} for e in problem["fixed_events"]]
    return pd.DataFrame(tasks, columns=TASK_COLUMNS), pd.DataFrame(events, columns=EVENT_COLUMNS)


def tables_to_problem(tasks_df, events_df, parents: dict | None = None) -> dict:
    def rows(df):
        if df is None:
            return []
        return [{k: ("" if v is None or v != v else v) for k, v in row.items()}  # v != v catches NaN
                for row in df.to_dict("records") if str(row.get("name", "")).strip()]

    tasks = []
    for row in rows(tasks_df):
        start, end = str(row["window_start"]).strip(), str(row["window_end"]).strip()
        tasks.append({
            "id": str(row["id"]).strip(), "name": row["name"], "duration_min": row["duration_min"],
            "deadline": str(row["deadline"]).strip() or None,
            "window": {"start": start or "08:00", "end": end or "22:00"} if (start or end) else None,
            "depends_on": str(row["depends_on"]), "deep": row["deep"], "context": row["context"],
            "parent": (parents or {}).get(str(row["id"]).strip()),
        })
    events = [{"name": r["name"], "start": str(r["start"]), "end": str(r["end"])} for r in rows(events_df)]
    return llm.normalize_problem({"fixed_events": events, "tasks": tasks})


# --------------------------------------------------------------------------- timeline

def timeline(problem: dict, schedule: list, moved=()):
    import pandas as pd
    import plotly.express as px

    def at(hhmm):
        return datetime(2026, 1, 1) + (datetime.strptime(hhmm, "%H:%M") - datetime(1900, 1, 1)) \
            if hhmm != "24:00" else datetime(2026, 1, 2)

    tasks = {t["id"]: t for t in problem["tasks"]}
    rows = [{"Item": f"🔒 {e['name']}", "Start": at(e["start"]), "Finish": at(e["end"]), "Kind": "fixed event",
             "Label": f"{e['start']}-{e['end']}"} for e in problem["fixed_events"]]
    for entry in schedule:
        task = tasks.get(entry["task_id"], {"name": entry["task_id"], "context": "?", "deep": False})
        mark = "↻ " if entry["task_id"] in moved else ""
        rows.append({"Item": f"{mark}{task['name']}", "Start": at(entry["start"]), "Finish": at(entry["end"]),
                     "Kind": task["context"], "Label": f"{entry['start']}-{entry['end']}" + (" · deep" if task["deep"] else "")})
    df = pd.DataFrame(rows).sort_values("Start")
    colors = {"fixed event": "#9e9e9e"}
    fig = px.timeline(df, x_start="Start", x_end="Finish", y="Item", color="Kind", text="Label",
                      color_discrete_map=colors, category_orders={"Item": list(df["Item"])})
    fig.update_yaxes(title=None)
    fig.update_xaxes(range=[at(problem["day"]["start"]), at(problem["day"]["end"])], tickformat="%H:%M",
                     dtick=2 * 3600000, title=None, showgrid=True)
    fig.update_traces(textposition="inside", insidetextanchor="middle")
    fig.update_layout(height=140 + 34 * len(df), margin=dict(l=10, r=10, t=10, b=10), legend_title_text="",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def _status_markdown(result: dict) -> str:
    if result["status"] == "infeasible":
        return f"### ❌ This day is impossible\n**{result['reason']['message']}**"
    lines = []
    if result["violations"]:
        lines.append(f"### ⚠️ {len(result['violations'])} violations")
        lines += [f"- {v['message']}" for v in result["violations"]]
    else:
        lines.append("### ✅ 0 violations: every deadline, dependency and fixed event is respected")
    if result.get("note"):
        lines.append(f"_{result['note']}_")
    breakdown = result.get("cost_breakdown")
    if breakdown:
        lines.append(f"**Cost {breakdown['total']:.1f}**: {breakdown.get('switches')} context switches, "
                     f"{breakdown.get('deep_pm')} deep tasks after noon, finishing after "
                     f"{breakdown.get('finish'):.1f} h"
                     + (f" (CSP's first schedule cost {result['csp_cost']:.1f})" if result.get("csp_cost") else ""))
    if result.get("moved") is not None:
        lines.append(f"**Moved:** {', '.join(result['moved']) or 'nothing'}")
    return "\n\n".join(lines)


# --------------------------------------------------------------------------- UI

def build_ui():
    import gradio as gr

    def on_extract(text):
        try:
            problem = llm.extract(text)
        except Exception as error:  # show any extraction/API problem in the UI
            return gr.update(), gr.update(), f"### ❌ Extraction failed\n{error}", gr.update()
        tasks_df, events_df = problem_to_tables(problem)
        return tasks_df, events_df, "Check the tasks and fixed events below, fix anything wrong, then press **Plan my day**.", problem

    def on_plan(tasks_df, events_df, method_label, problem_state):
        parents = {t["id"]: t["parent"] for t in (problem_state or {}).get("tasks", [])}
        try:
            problem = tables_to_problem(tasks_df, events_df, parents)
        except ValueError as error:
            return None, f"### ❌ Fix the tables first\n{error}", problem_state, None
        result = plan(problem, METHOD_LABELS[method_label])
        if result["status"] != "ok":
            return None, _status_markdown(result), problem, None
        return timeline(problem, result["schedule"]), _status_markdown(result), problem, result["schedule"]

    def on_replan(text, now, problem, schedule):
        unchanged = (gr.update(), gr.update())  # chart, events table
        if not problem or not schedule:
            return *unchanged, "Plan your day first.", problem, schedule
        if optimize is None or not hasattr(optimize, "replan"):
            return *unchanged, "Re-planning needs `optimize.replan` from Person B.", problem, schedule
        typed_now = None
        if (now or "").strip():
            try:
                typed_now = llm._norm_time(now, "up", "Time now")
            except ValueError:
                return *unchanged, "### ❌ Write the time now as HH:MM, for example 16:30.", problem, schedule
        try:
            change = llm.extract_change(text, problem, schedule)
        except Exception as error:
            return *unchanged, f"### ❌ Couldn't understand the change\n{error}", problem, schedule
        change["now"] = typed_now or change["now"]
        if not change["now"]:  # without a time we can't tell which tasks already happened
            return *unchanged, "### ❌ What time is it now? Fill in **Time now** (HH:MM) and re-plan.", problem, schedule
        try:
            result = optimize.replan(problem, schedule, change)
        except NotImplementedError:
            return *unchanged, "Person B's `replan` is still a stub.", problem, schedule
        if result.get("status") != "ok":
            return *unchanged, _status_markdown(result), problem, schedule
        new_problem = {**problem, "fixed_events": problem["fixed_events"] + change["new_events"]}
        result["violations"] = symbolic.validate(new_problem, result["schedule"])
        summary = (f"**Change understood:** now {change['now']}, done {change['done'] or 'nothing'}, new busy "
                   + (", ".join(f"{e['name']} {e['start']}-{e['end']}" for e in change["new_events"]) or "none"))
        return (timeline(new_problem, result["schedule"], set(result.get("moved", []))),
                problem_to_tables(new_problem)[1],
                summary + "\n\n" + _status_markdown(result), new_problem, result["schedule"])

    with gr.Blocks(title="BrainDump → Perfect Day") as demo:
        gr.Markdown("# 🧠 BrainDump → Perfect Day\nType your messy to-do list. The LLM extracts the tasks, "
                    "a CSP guarantees the hard rules, and a metaheuristic makes the day nicer.")
        example = llm.normalize_problem(llm.EXAMPLE_JSON)  # pre-filled so planning works before extracting
        example_tasks, example_events = problem_to_tables(example)
        problem_state, schedule_state = gr.State(example), gr.State(None)
        text = gr.Textbox(label="Brain dump", value=llm.EXAMPLE_TEXT, lines=4)
        extract_btn = gr.Button("1. Extract tasks", variant="primary")
        status = gr.Markdown()
        tasks_table = gr.Dataframe(value=example_tasks, label="Tasks (edit to fix mistakes)", interactive=True,
                                   wrap=True)
        events_table = gr.Dataframe(value=example_events, label="Fixed events", interactive=True)
        with gr.Row():
            method = gr.Dropdown(list(METHOD_LABELS), value="Simulated annealing", label="Optimizer")
            plan_btn = gr.Button("2. Plan my day", variant="primary")
        chart = gr.Plot(label="Your day")
        result_md = gr.Markdown()
        gr.Markdown("### Something changed?")
        with gr.Row():
            change_text = gr.Textbox(label="What happened", placeholder="my 3pm meeting ran until 4:30", scale=4)
            now = gr.Textbox(label="Time now (HH:MM)", placeholder="16:30", scale=1)
        replan_btn = gr.Button("3. Re-plan")

        extract_btn.click(on_extract, [text], [tasks_table, events_table, status, problem_state])
        plan_btn.click(on_plan, [tasks_table, events_table, method, problem_state],
                       [chart, result_md, problem_state, schedule_state])
        replan_btn.click(on_replan, [change_text, now, problem_state, schedule_state],
                         [chart, events_table, result_md, problem_state, schedule_state])
    return demo


if __name__ == "__main__":
    build_ui().launch(share=os.environ.get("SHARE") == "1")
