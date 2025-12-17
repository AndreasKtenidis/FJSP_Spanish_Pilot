# apps/gantt_app.py
import os, sys, json
from datetime import datetime
import pandas as pd
import streamlit as st
import plotly.express as px
#from streamlit.runtime.scriptrunner import add_script_run_ctx  

st.set_page_config(page_title="FJSP Gantt", layout="wide")

def _extract_events_path_from_argv(default_path: str) -> str:
    
    args = sys.argv
    if "--" in args:
        tail = args[args.index("--") + 1 :]
        if "--events" in tail:
            i = tail.index("--events")
            if i + 1 < len(tail):
                return tail[i + 1]
    return default_path

def load_assignments(jsonl_path: str) -> pd.DataFrame:
    rows = []
    if not os.path.exists(jsonl_path):
        return pd.DataFrame()
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: 
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue
            if ev.get("type") != "assign":
                continue

            s_min = ev.get("start_min")
            e_min = ev.get("end_min")
            s_iso = ev.get("start_iso")
            e_iso = ev.get("end_iso")

            
            def _parse_ts(iso, fallback_min):
                if isinstance(iso, str):
                    
                    try:
                        return datetime.fromisoformat(iso.replace("/", "-"))
                    except Exception:
                        pass
               
                return None

            start_dt = _parse_ts(s_iso, s_min)
            end_dt   = _parse_ts(e_iso, e_min)
            if start_dt is None or end_dt is None:
                continue

            rows.append({
                "Episode": ev.get("episode_id"),
                "Provider": ev.get("provider", "UNKprov"),
                "Machine": ev.get("machine", "UNKmach"),
                "Task": f"{ev.get('provider','?')}/{ev.get('machine','?')}",
                "Part": ev.get("part", ev.get("part_id", "")),
                "OpID": ev.get("op_id", ""),
                "Start": start_dt,
                "Finish": end_dt,
                "DurationMin": float(ev.get("dur_min", (ev.get("end_min", 0)-ev.get("start_min", 0)))),
                "IdleBeforeMin": float(ev.get("idle_before_min", 0.0)),
            })
    return pd.DataFrame(rows)

# ---------- UI ----------
st.sidebar.title("Controls")

default_events = _extract_events_path_from_argv("logs/events.jsonl")
events_path = st.sidebar.text_input("Path to events.jsonl", value=default_events)

autorefresh_sec = st.sidebar.number_input("Auto-refresh (sec)", min_value=0, max_value=3600, value=5, step=1)
group_by = st.sidebar.selectbox("Group rows by", ["Machine", "Provider", "Task"])
color_by = st.sidebar.selectbox("Color bars by", ["Provider", "Machine", "Episode"])

if autorefresh_sec > 0:
    st.rerun()  
    st.experimental_singleton.clear()  

st.title("📊 FJSP Live Gantt")

if not os.path.exists(events_path):
    st.error(f"File not found: {events_path}")
    st.stop()


if autorefresh_sec > 0:
    st.experimental_set_query_params(_=datetime.utcnow().isoformat())
    st.rerun()  
st_autorefresh = st.experimental_memo 

_ = st.rerun()  
st.runtime.legacy_caching.clear_cache()

from streamlit_autorefresh import st_autorefresh  # type: ignore
st_autorefresh(interval=autorefresh_sec * 1000, key="auto")

df = load_assignments(events_path)
if df.empty:
    st.warning("No assignments found yet.")
    st.stop()


min_dt, max_dt = df["Start"].min(), df["Finish"].max()
date_range = st.slider("Date/Time range", min_value=min_dt, max_value=max_dt,
                       value=(min_dt, max_dt))
mask = (df["Start"] >= date_range[0]) & (df["Finish"] <= date_range[1])
fdf = df.loc[mask].copy()


ycol = group_by
fig = px.timeline(
    fdf,
    x_start="Start", x_end="Finish",
    y=ycol,
    color=color_by,
    hover_data=["Part", "OpID", "Provider", "Machine", "DurationMin", "IdleBeforeMin", "Episode"],
)
fig.update_yaxes(autorange="reversed") 
fig.update_layout(height=700, xaxis_title="Time", yaxis_title=ycol)

st.plotly_chart(fig, use_container_width=True)


col1, col2, col3 = st.columns(3)
with col1: st.metric("Assignments", len(fdf))
with col2: st.metric("Span (h)", round((fdf["Finish"].max() - fdf["Start"].min()).total_seconds()/3600, 2))
with col3: st.metric("Avg Dur (min)", round(fdf["DurationMin"].mean(), 1))
