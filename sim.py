"""
Demo UI.  Run:  pip install streamlit matplotlib numpy
                streamlit run dashboard.py
"""
import random
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sim import CFG, STRATS, run, compare

st.set_page_config(page_title="The Short Window", layout="wide")
st.title("The Short Window - Flood Gauge Uplink Simulator")
st.caption("A device that can reach the network for only a few seconds, at unknown times. "
           "What should it say first?")

cfg = dict(CFG)
if "seed" not in st.session_state:
    st.session_state.seed = 3

with st.sidebar:
    st.header("Link conditions")
    cfg["bw"] = st.slider("Bandwidth (bytes/s)", 20, 200, CFG["bw"])
    cfg["loss"] = st.slider("Packet loss", 0.0, 0.6, CFG["loss"], 0.05)
    cfg["gap_max"] = st.slider("Max gap between windows (s)", 600, 3600, CFG["gap_max"], 300)
    cfg["dur_max"] = st.slider("Max window length (s)", 1.0, 10.0, CFG["dur_max"], 0.5)
    if st.button("New random scenario"):
        st.session_state.seed = random.randint(0, 9999)
    st.write(f"Scenario seed: **{st.session_state.seed}**")
    runs = st.slider("Runs for comparison", 20, 200, 60, 20)

seed = st.session_state.seed
tab1, tab2 = st.tabs(["One scenario (replay)", "Comparison over many runs"])


def server_view(r, grid):
    """Level the server believes at each time on grid (latest delivered reading)."""
    ev = sorted((r["ts"][i], d, r["levels"][i]) for i, d in r["delivered"].items())
    view, k, best_t, best_v = [], 0, -1, np.nan
    by_time = sorted(((d, ts, lv) for ts, d, lv in ev))
    for g in grid:
        while k < len(by_time) and by_time[k][0] <= g:
            if by_time[k][1] > best_t:
                best_t, best_v = by_time[k][1], by_time[k][2]
            k += 1
        view.append(best_v)
    return np.array(view)


with tab1:
    results = {s: run(s, cfg, seed, log=True) for s in STRATS}
    any_r = results["FIFO"]
    total_h = cfg["sim_time"] / 3600
    t_now = st.slider("Replay time (hours)", 0.0, total_h, float(any_r["t_cross"] / 3600 + 0.5), 0.05)
    grid = np.linspace(0, cfg["sim_time"], 600)
    true_now = np.interp(t_now * 3600, any_r["ts"], any_r["levels"])
    colors = {"FIFO": "#c44", "LATEST": "#ca4", "TIERED": "#4a7"}

    cols = st.columns(3)
    for col, s in zip(cols, STRATS):
        r = results[s]
        view = server_view(r, grid)
        idx = int(np.searchsorted(grid, t_now * 3600))
        idx = min(idx, len(grid) - 1)
        seen = view[idx]
        with col:
            st.subheader(s)
            c1, c2 = st.columns(2)
            c1.metric("Alert latency", f"{r['latency_min']:.0f} min")
            c2.metric("History delivered", f"{r['history_pct']:.0f} %")
            known = (not np.isnan(seen)) and seen >= cfg["thr"]
            st.write(f"True level now: **{true_now:.2f} m**")
            st.write(f"Server believes: **{'-' if np.isnan(seen) else f'{seen:.2f} m'}**  "
                     + ("🚨 ALERT KNOWN" if known else "(no alert yet)"))
            fig, ax = plt.subplots(figsize=(5, 3.2))
            tt = np.array(any_r["ts"]) / 3600
            ax.plot(tt, any_r["levels"], color="#999", lw=1, label="true level")
            ax.step(grid / 3600, view, where="post", color=colors[s], lw=2, label="server's view")
            ax.axhline(cfg["thr"], color="red", ls="--", lw=0.8)
            for (a, b) in r["windows"]:
                ax.axvspan(a / 3600, b / 3600 + 0.02, color="green", alpha=0.3)
            ax.axvline(t_now, color="black", lw=1)
            ax.set_xlabel("hours"); ax.set_ylabel("water level (m)")
            ax.legend(loc="upper left", fontsize=7)
            st.pyplot(fig)
            plt.close(fig)
    st.caption("Grey = real water level. Coloured step line = what the server knows. "
               "Green bands = connectivity windows. Drag the replay slider across the flood, "
               "or press 'New random scenario' in the sidebar.")

with tab2:
    tb = compare(cfg, runs)
    st.dataframe({s: {"Mean alert latency (min)": round(v["mean_latency"], 1),
                      "P90 latency (min)": round(v["p90_latency"], 1),
                      "History delivered (%)": round(v["history"], 1),
                      "Alert never delivered (%)": round(v["missed"], 1)}
                  for s, v in tb.items()})
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    c = ["#c44", "#ca4", "#4a7"]
    ax[0].bar(tb.keys(), [v["mean_latency"] for v in tb.values()], color=c)
    ax[0].set_title("Alert latency (min) - lower is better")
    ax[1].bar(tb.keys(), [v["history"] for v in tb.values()], color=c)
    ax[1].set_title("History delivered (%) - higher is better")
    st.pyplot(fig)
