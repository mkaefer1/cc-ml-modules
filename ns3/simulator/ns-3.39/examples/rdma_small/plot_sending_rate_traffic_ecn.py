"""
Research-grade RDMA packet trace plotting for ns-3 DCQCN simulations
Author: Cleaned for stable histogram-based analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

# ==========================================================
# CONFIG
# ==========================================================
CSV_PATH = "/home/jooertli/ns3-datacenter/simulator/ns-3.39/mix/rdma-all-to-all.csv"
OUT_DIR = "/home/jooertli/ns3-datacenter/simulator/ns-3.39/mix/plots/"

BIN_WIDTH = 10e-6   # 10 microseconds
LINK_CAPACITY_GBPS = 100

plt.style.use("default")
plt.rcParams["figure.facecolor"] = "white"

# ==========================================================
# LOAD DATA
# ==========================================================
print("Loading packet logs...")
df = pd.read_csv(CSV_PATH)

df["time_s"] = df["time_ns"] / 1e9
df["pkt_size_bytes"] = df["pkt_size"]

data_tx = df[df["event"] == "DATA_TX"].copy()

print(f"Total packets: {len(df)}")
print(f"DATA_TX packets: {len(data_tx)}")
print(f"ECN marked: {df['ecn'].sum()} / {len(df)}")

# ==========================================================
# TIME BINS
# ==========================================================
t_min = df["time_s"].min()
t_max = df["time_s"].max()

bins = np.arange(t_min, t_max + BIN_WIDTH, BIN_WIDTH)
time_axis = bins[:-1]

senders = sorted(data_tx["sender_id"].unique())
colors = plt.cm.tab10(np.linspace(0, 1, len(senders)))

# ==========================================================
# PLOT 1: PER-SENDER THROUGHPUT
# ==========================================================
fig, ax = plt.subplots(figsize=(14, 7))

sender_rates = {}

for sender_id, color in zip(senders, colors):
    sender = data_tx[data_tx["sender_id"] == sender_id]

    bytes_per_bin, _ = np.histogram(
        sender["time_s"],
        bins=bins,
        weights=sender["pkt_size_bytes"]
    )

    throughput = (bytes_per_bin * 8) / (BIN_WIDTH * 1e9)
    sender_rates[sender_id] = throughput

    smooth = ndimage.gaussian_filter1d(throughput, sigma=2)

    ax.plot(
        time_axis,
        smooth,
        linewidth=2,
        label=f"Sender {sender_id}",
        color=color
    )

ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red")
ax.set_title("Per-Sender Sending Rate")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Gbps")
ax.set_ylim(0, 110)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR + "plot_sending_rates.png", dpi=200)

# ==========================================================
# PLOT 2: AGGREGATE OFFERED LOAD
# ==========================================================
fig, ax = plt.subplots(figsize=(14, 7))

all_bytes, _ = np.histogram(
    data_tx["time_s"],
    bins=bins,
    weights=data_tx["pkt_size_bytes"]
)

agg_throughput = (all_bytes * 8) / (BIN_WIDTH * 1e9)
smooth = ndimage.gaussian_filter1d(agg_throughput, sigma=2)

ax.fill_between(time_axis, smooth, alpha=0.4)
ax.plot(time_axis, smooth, linewidth=2)

ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red")

ax.set_title("Aggregate OFFERED LOAD")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Gbps")
#ax.set_ylim(0, 110)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR + "plot_switch_traffic.png", dpi=200)

# ==========================================================
# PLOT 3: ECN MARKING RATE
# ==========================================================
fig, ax = plt.subplots(figsize=(14, 7))

for sender_id, color in zip(senders, colors):
    sender = data_tx[data_tx["sender_id"] == sender_id]

    marked, _ = np.histogram(
        sender[sender["ecn"] == 1]["time_s"],
        bins=bins
    )

    total, _ = np.histogram(
        sender["time_s"],
        bins=bins
    )

    ratio = np.divide(
        marked,
        total,
        out=np.zeros_like(marked, dtype=float),
        where=total != 0
    ) * 100

    smooth = ndimage.gaussian_filter1d(ratio, sigma=2)

    ax.plot(time_axis, smooth, linewidth=2, label=f"Sender {sender_id}", color=color)

ax.set_title("ECN Marking Ratio")
ax.set_xlabel("Time (s)")
ax.set_ylabel("ECN %")
ax.set_ylim(0, 100)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR + "plot_ecn_markings.png", dpi=200)

# ==========================================================
# PLOT 4: ALPHA EVOLUTION (DCQCN CORE SIGNAL)
# ==========================================================
fig, ax = plt.subplots(figsize=(14, 7))

for sender_id, color in zip(senders, colors):
    sender = data_tx[data_tx["sender_id"] == sender_id]

    ax.plot(
        sender["time_s"],
        sender["alpha"],
        linewidth=1.5,
        alpha=0.8,
        label=f"Sender {sender_id}",
        color=color
    )

ax.set_title("DCQCN Alpha Evolution")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Alpha")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR + "plot_alpha.png", dpi=200)

# ==========================================================
# PLOT 5: FAIRNESS (STACKED AREA)
# ==========================================================
fig, ax = plt.subplots(figsize=(14, 7))

stack_data = [sender_rates[s] for s in senders]

ax.stackplot(
    time_axis,
    *stack_data,
    labels=[f"Sender {s}" for s in senders],
    alpha=0.8
)

ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", color="red")

ax.set_title("Sender Fairness (Stacked Throughput)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Gbps")
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_DIR + "plot_fairness.png", dpi=200)

print("✓ All plots saved successfully")