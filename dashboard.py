"""
Demo UI.  Run:  pip install streamlit matplotlib numpy
                streamlit run dashboard.py
"""
import streamlit as st
import matplotlib.pyplot as plt
from sim import CFG, STRATS, run, compare

st.set_page_config(page_title="The Short Window", layout="wide")
st.title("The Short Window - Flood Gauge Uplink Simulator")
st.caption("A device that can reach the network for only a few seconds, at unknown times. "
           "What should it say first?")

cfg = dict(CFG)
with st.sidebar:
    st.header("Link conditions")
    cfg["bw"] = st.slider("Bandwidth (bytes/s)", 20, 200, CFG["bw"])
    cfg["loss"] = st.slider("Packet loss", 0.0, 0.6, CFG["loss"], 0.05)
    cfg["gap_max"] = st.slider("Max gap between windows (s)", 600, 3600, CFG["gap_max"], 300)
    cfg["dur_max"] = st.slider("Max window length (s)", 1.0, 10.0, CFG["dur_max"], 0.5)
    seed = st.number_input("Scenario seed", 0, 999, 3)
    runs = st.slider("Runs for comparison", 20, 200, 60, 20)

tab1, tab2 = st.tabs(["One scenario (timeline)", "Comparison over many runs"])

with tab1:
    cols = st.columns(3)
    for col, s in zip(cols, STRATS):
        r = run(s, cfg, int(seed), log=True)
        with col:
            st.subheader(s)
            st.metric("Alert latency", f"{r['latency_min']:.1f} min")
            st.metric("History delivered", f"{r['history_pct']:.0f} %")
            fig, ax = plt.subplots(figsize=(5, 3))
            t_h = [t / 3600 for t in r["ts"]]
            ax.plot(t_h, r["levels"], color="#357", lw=1)
            ax.axhline(cfg["thr"], color="red", ls="--", lw=0.8)
            for (a, b) in r["windows"]:
                ax.axvspan(a / 3600, b / 3600 + 0.02, color="green", alpha=0.35)
            d = r["delivered"]
            ax.scatter([r["ts"][i] / 3600 for i in d], [r["levels"][i] for i in d],
                       s=6, color="orange", zorder=3, label="reached server")
            ax.set_xlabel("hours"); ax.set_ylabel("water level (m)")
            ax.legend(loc="upper left", fontsize=7)
            st.pyplot(fig)
    st.caption("Green bands = connectivity windows. Orange dots = readings the server has received.")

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
