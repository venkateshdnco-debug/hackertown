"""
The Short Window - simulation core.
Scenario: remote flood gauge that can talk to the network only in short, random windows.
Compares 3 strategies: FIFO (naive), LATEST (newest only), TIERED (ours).
Run:  python sim.py      (prints a results table + saves results.png)
"""
import math, random
import numpy as np

CFG = dict(
    sim_time=6 * 3600,   # 6 hours simulated
    sample_every=60,     # one sensor reading per minute
    bw=50,               # link speed, bytes/second
    loss=0.20,           # packet loss probability
    gap_min=300, gap_max=1800,   # seconds between windows (device cannot know)
    dur_min=1.0, dur_max=5.0,    # window length in seconds (device cannot know)
    setup=0.5,           # seconds lost joining the network at each window
    hdr=4, rec=12,       # packet header bytes, payload bytes -> 16 B packet
    thr=3.0,             # flood alert threshold (metres)
)
PKT = lambda c: c["hdr"] + c["rec"]
STRATS = ["FIFO", "LATEST", "TIERED"]


def make_levels(cfg, rng):
    n = cfg["sim_time"] // cfg["sample_every"]
    t_flood = rng.uniform(3600, 4 * 3600)
    lv = []
    for i in range(n):
        t = i * cfg["sample_every"]
        v = 1.0 + 0.05 * math.sin(t / 900) + rng.gauss(0, 0.02)
        v += 3.5 / (1 + math.exp(-(t - t_flood - 900) / 250))   # flood ramp
        lv.append(v)
    return lv


def make_windows(cfg, rng):
    w, t = [], 0
    while True:
        t += rng.uniform(cfg["gap_min"], cfg["gap_max"])
        if t >= cfg["sim_time"]:
            return w
        w.append((t, t + rng.uniform(cfg["dur_min"], cfg["dur_max"])))


def run(strategy, cfg=CFG, seed=0, log=False):
    rng = random.Random(seed)
    levels = make_levels(cfg, rng)
    windows = make_windows(cfg, rng)
    ts = [i * cfg["sample_every"] for i in range(len(levels))]
    cross = next((i for i, v in enumerate(levels) if v >= cfg["thr"]), None)
    t_cross = ts[cross]
    delivered = {}            # sample index -> delivery time
    events = []               # packet log for the demo UI
    tx = PKT(cfg) / cfg["bw"]

    for (ws, we) in windows:
        avail = [i for i, t in enumerate(ts) if t <= ws]       # samples generated so far
        pending = [i for i in avail if i not in delivered]
        if not pending:
            continue
        t = ws + cfg["setup"]
        newest = avail[-1]

        def send(idx_list, tier):
            """transmit one packet carrying idx_list; returns False if no time left."""
            nonlocal t
            if t + tx > we:
                return None
            t += tx
            ok = rng.random() > cfg["loss"]
            if ok:
                for i in idx_list:
                    delivered.setdefault(i, t)
            if log:
                events.append(dict(t=t, tier=tier, ok=ok, idx=list(idx_list)))
            return ok

        if strategy == "FIFO":                      # oldest first, 1 reading / packet
            for i in pending:
                while True:
                    r = send([i], 3)
                    if r is None or r:
                        break
                if r is None:
                    break

        elif strategy == "LATEST":                  # newest reading only
            while True:
                r = send([newest], 0)
                if r is None or r:
                    break

        else:                                       # TIERED
            # tier 0: 16-byte digest of the CURRENT state (level, trend, alert flag)
            while True:
                r = send([newest], 0)
                if r is None or r:
                    break
            if r is not None:
                # tier 1: alert/event readings, newest first
                ev = [i for i in reversed(pending)
                      if levels[i] >= cfg["thr"] and i not in delivered]
                for i in ev:
                    while True:
                        r = send([i], 1)
                        if r is None or r:
                            break
                    if r is None:
                        break
                # tier 2: delta-compressed history, 12 readings per packet, newest first
                rest = [i for i in reversed(pending) if i not in delivered]
                for k in range(0, len(rest), 12):
                    chunk = rest[k:k + 12]
                    while True:
                        r = send(chunk, 2)
                        if r is None or r:
                            break
                    if r is None:
                        break

    hit = [d for i, d in delivered.items() if levels[i] >= cfg["thr"]]
    latency = (min(hit) - t_cross) if hit else (cfg["sim_time"] - t_cross)
    out = dict(latency_min=latency / 60,
               history_pct=100 * len(delivered) / len(levels),
               missed=not hit)
    if log:
        out.update(levels=levels, ts=ts, windows=windows, events=events,
                   delivered=delivered, t_cross=t_cross)
    return out


def compare(cfg=CFG, runs=100):
    res = {s: [run(s, cfg, seed) for seed in range(runs)] for s in STRATS}
    table = {}
    for s, r in res.items():
        lat = [x["latency_min"] for x in r]
        table[s] = dict(mean_latency=np.mean(lat), p90_latency=np.percentile(lat, 90),
                        history=np.mean([x["history_pct"] for x in r]),
                        missed=100 * np.mean([x["missed"] for x in r]))
    return table


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tb = compare()
    print(f"{'strategy':8} {'alert latency (min)':>20} {'p90 (min)':>10} {'history %':>10} {'missed %':>9}")
    for s, v in tb.items():
        print(f"{s:8} {v['mean_latency']:20.1f} {v['p90_latency']:10.1f} {v['history']:10.1f} {v['missed']:9.1f}")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(tb.keys(), [v["mean_latency"] for v in tb.values()], color=["#c44", "#ca4", "#4a7"])
    ax[0].set_title("Flood-alert latency (min, lower = better)")
    ax[1].bar(tb.keys(), [v["history"] for v in tb.values()], color=["#c44", "#ca4", "#4a7"])
    ax[1].set_title("History delivered (%, higher = better)")
    plt.tight_layout(); plt.savefig("results.png", dpi=150)
    print("saved results.png")
