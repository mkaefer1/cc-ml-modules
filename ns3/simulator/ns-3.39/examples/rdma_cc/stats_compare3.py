import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
import math
import os

# ----------------------------
# GLOBAL CONFIG
# ----------------------------
SCENARIO = ""
LINK_CAPACITY_GBPS = 100
BIN_WIDTH = 10e-6   # 10 microseconds
K_MIN_KB = 50
K_MAX_KB = 250
PKT_SIZE = 4096

# Visual identity for each dataset
STYLE = {
    "dcqcn": dict(linestyle="-",  alpha=0.85, linewidth=1.5),
    "ml":    dict(linestyle="--", alpha=0.85, linewidth=1.5),
}
LABEL = {
    "dcqcn": "DCQCN",
    "ml":    "ML",
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _get_dynamic_fair_share(df, bins, capacity=LINK_CAPACITY_GBPS):
    """
    Calculates the dynamic C/N fair share for each time bin using vectorized pandas operations.
    """
    df_tx = df[df["event"] == "DATA_TX"].copy()
    if "time_s" not in df_tx.columns:
        df_tx["time_s"] = df_tx["time_ns"] / 1e9
        
    # Vectorized bin assignment
    bin_indices = pd.cut(df_tx["time_s"], bins=bins, labels=False, include_lowest=True)
    
    # Create a unique hash for each flow combination (sender, receiver, flow_num)
    df_tx['flow_hash'] = df_tx.groupby(['sender_id', 'receiver_id', 'flow_num']).ngroup()
    
    # Count unique active flows per time bin
    counts = df_tx.groupby(bin_indices)['flow_hash'].nunique()
    
    # Initialize the target array with the max capacity
    dynamic_share = np.full(len(bins) - 1, capacity, dtype=float)
    
    # Apply the C/N math vector-wise where flows are active
    valid_bins = counts.index.dropna().astype(int)
    valid_counts = counts.values
    
    mask = valid_counts > 0
    dynamic_share[valid_bins[mask]] = capacity / valid_counts[mask]
    
    return dynamic_share
def _legend_handles(keys):
    """Return Line2D handles that distinguish the two datasets."""
    return [
        Line2D([0], [0], color="black", label=LABEL[k], **STYLE[k])
        for k in keys
    ]

def _common_time_bins(*dfs):
    t_min = min(d["time_s"].min() for d in dfs)
    t_max = max(d["time_s"].max() for d in dfs)
    return np.arange(t_min, t_max + BIN_WIDTH, BIN_WIDTH)

# ─────────────────────────────────────────────────────────────────────────────
# 1. FCT COMPARISON  →  grouped bar chart
# ─────────────────────────────────────────────────────────────────────────────
def plot_fct_comparison(datasets, OUT_DIR):
    keys = list(datasets.keys())
    bar_colors = {"dcqcn": "#2ca02c", "ml": "#1f77b4"}

    fct_per_key = {}
    all_flow_ids = set()
    for k, (df, _) in datasets.items():
        sub = df[(df["event"] == "DATA_TX") | (df["event"] == "ACK")]
        fct = (
            sub.groupby(["sender_id", "receiver_id", "flow_num"])
            .agg(start=("time_ns", "min"), end=("time_ns", "max"))
            .reset_index()
        )
        fct["fct_ms"] = (fct["end"] - fct["start"]) / 1e6
        fct["flow_id"] = fct.apply(
            lambda r: f"S{r.sender_id}->R{r.receiver_id}", axis=1
        )
        fct_per_key[k] = fct.groupby("flow_id")["fct_ms"].max()
        all_flow_ids.update(fct_per_key[k].index)

    flow_ids = sorted(all_flow_ids)
    x = np.arange(len(flow_ids))
    n = len(keys)
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(12, len(flow_ids) * 0.6 * n), 6))
    for i, k in enumerate(keys):
        lookup = fct_per_key[k].to_dict()
        vals = [float(lookup.get(fid, 0)) for fid in flow_ids]
        offset = (i - (n - 1) / 2) * width
        ax.bar(x + offset, vals, width, label=LABEL[k], color=bar_colors[k], alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(flow_ids, rotation=45, ha="right")
    ax.set_ylabel("Flow Completion Time (ms)")
    ax.set_title("FCT Comparison")
    
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"fct_bars_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 2. IPG VS ECN RATIO  →  overlay on same axes
# ─────────────────────────────────────────────────────────────────────────────
def plot_ipg_vs_ecn(datasets, OUT_DIR, target_sender=0):
    keys = list(datasets.keys())
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax2 = ax1.twinx()

    ipg_colors  = {"dcqcn": "navy",   "ml": "steelblue"}
    ecn_colors  = {"dcqcn": "crimson","ml": "salmon"}

    for k, (df, _) in datasets.items():
        sender_df = df[df["sender_id"] == target_sender].copy()
        acks = sender_df[sender_df["event"] == "ACK"].copy()
        acks["ecn_rolling"] = acks["ecn"].rolling(window=50, min_periods=1).mean()
        data_tx = sender_df[sender_df["event"] == "DATA_TX"].copy()
        data_tx["ipg"] = data_tx["tx_delta"]

        ax1.plot(data_tx["time_ms"], data_tx["ipg"],
                 color=ipg_colors[k], label=f"IPG {LABEL[k]}", **STYLE[k])
        ax2.plot(acks["time_ms"], acks["ecn_rolling"],
                 color=ecn_colors[k], label=f"ECN {LABEL[k]}", **STYLE[k])

    ax1.set_xlabel("Time (ms)")
    ax1.set_ylabel("Inter-Packet Gap (ns)", color="navy")
    ax1.tick_params(axis="y", labelcolor="navy")
    ax2.set_ylabel("Ratio of ACKs ECN marked", color="crimson")
    ax2.tick_params(axis="y", labelcolor="crimson")
    ax2.set_ylim(0, 1.1)

    handles = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels  = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(handles, labels, fontsize=9, loc="upper left", bbox_to_anchor=(1.12, 1))

    plt.title(f"Sender {target_sender}: IPG vs ECN Feedback")
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"ipg_ecn_sender_{target_sender}_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 3. QUEUE OCCUPANCY  →  overlay
# ─────────────────────────────────────────────────────────────────────────────
def plot_contextual_queue(q_datasets, OUT_DIR):
    keys = list(q_datasets.keys())
    fig, ax = plt.subplots(figsize=(12, 6))

    all_times = pd.concat([q for q, _ in q_datasets.values()])["time_ms"]

    color_maps = {
        "dcqcn": plt.cm.Blues(np.linspace(0.45, 0.95, 8)),
        "ml": plt.cm.Oranges(np.linspace(0.45, 0.95, 8))
    }

    for k, (q_df, _) in q_datasets.items():
        ports = sorted(q_df["port_id"].unique())
        for pi, port in enumerate(ports):
            port_data = q_df[q_df["port_id"] == port]
            color = color_maps[k][pi % len(color_maps[k])]
            ax.plot(
                port_data["time_ms"],
                port_data["queue_occupancy"] / 1024,
                color=color,
                label=f"Port {port} ({LABEL[k]})",
            )

    ax.axhline(y=K_MIN_KB, color="orange", linestyle="--", label=f"K_min ({K_MIN_KB} KB)")
    ax.axhline(y=K_MAX_KB, color="red",     linestyle="--", label=f"K_max ({K_MAX_KB} KB)")
    ax.fill_between(
        sorted(all_times.unique()), K_MIN_KB, K_MAX_KB,
        color="yellow", alpha=0.1, label="ECN Marking Zone"
    )

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Queue Occupancy (KB)")
    ax.set_title("Switch Queue Occupancy with DCQCN Thresholds")
    
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize="small", ncol=1)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"contextual_queue_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 4. PER-FLOW SENDING RATE  →  subplot grid, one panel per sender
# ─────────────────────────────────────────────────────────────────────────────
def plot_flow_sending_rate(datasets, OUT_DIR):
    all_senders = set()
    for k, (df, _) in datasets.items():
        all_senders.update(df[df["event"] == "DATA_TX"]["sender_id"].unique())
    all_senders = sorted(all_senders)

    ncols = min(3, len(all_senders))
    nrows = math.ceil(len(all_senders) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 4 * nrows),
                             sharex=False, sharey=True,
                             squeeze=False)

    tab10 = plt.cm.tab10.colors
    style_handles = _legend_handles(list(datasets.keys()))

    for idx, sender in enumerate(all_senders):
        ax = axes[idx // ncols][idx % ncols]

        first_df = next(iter(datasets.values()))[0]
        sender_flows = (
            first_df[first_df["sender_id"] == sender][["receiver_id", "flow_num"]]
            .drop_duplicates()
            .sort_values(["receiver_id", "flow_num"])
            .values
        )
        flow_color = {(rid, fnum): tab10[i % len(tab10)]
                      for i, (rid, fnum) in enumerate(sender_flows)}

        for k, (df, _) in datasets.items():
            df = df.copy()
            df["time_s"] = df["time_ns"] / 1e9
            data_tx = df[(df["event"] == "DATA_TX") & (df["sender_id"] == sender)]
            t_min, t_max = df["time_s"].min(), df["time_s"].max()
            bins = np.arange(t_min, t_max + BIN_WIDTH, BIN_WIDTH)
            time_axis = bins[:-1]

            for rid, fnum in sender_flows:
                flow = data_tx[(data_tx["receiver_id"] == rid) &
                               (data_tx["flow_num"] == fnum)]
                if flow.empty:
                    continue
                bpb, _ = np.histogram(flow["time_s"], bins=bins, weights=flow["pkt_size"])
                throughput = (bpb * 8) / (BIN_WIDTH * 1e9)
                color = flow_color[(rid, fnum)]
                lbl = f"→R{rid}" if k == list(datasets.keys())[0] else None
                ax.plot(time_axis, throughput, color=color, label=lbl, **STYLE[k])

        ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=1.5, color="red", alpha=0.7)
        ax.set_title(f"Sender {sender}", fontsize=10)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Gbps", fontsize=8)
        
        ax.set_ylim(0, 140)
        ax.grid(alpha=0.3)

        flow_handles = [
            Line2D([0], [0], color=flow_color[(rid, fnum)], lw=2, label=f"→R{rid}")
            for rid, fnum in sender_flows
        ]
        ax.legend(handles=flow_handles + style_handles,
                  fontsize=7, ncol=2, loc="upper right", framealpha=0.9)

    for idx in range(len(all_senders), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle("Per-Flow Sending Rate (binned)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_flow_sending_rates_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 5. AGGREGATE OFFERED LOAD  →  overlay
# ─────────────────────────────────────────────────────────────────────────────
def plot_switch_traffic(datasets, OUT_DIR):
    agg_colors = {"dcqcn": "#1f77b4", "ml": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(14, 7))

    for k, (df, _) in datasets.items():
        df = df.copy()
        df["time_s"] = df["time_ns"] / 1e9
        data_tx = df[df["event"] == "DATA_TX"]
        t_min, t_max = df["time_s"].min(), df["time_s"].max()
        bins = np.arange(t_min, t_max + BIN_WIDTH, BIN_WIDTH)
        time_axis = bins[:-1]

        all_bytes, _ = np.histogram(data_tx["time_s"], bins=bins, weights=data_tx["pkt_size"])
        throughput = (all_bytes * 8) / (BIN_WIDTH * 1e9)

        color = agg_colors.get(k, "gray")
        ax.fill_between(time_axis, throughput, alpha=0.2, color=color)
        ax.plot(time_axis, throughput, color=color, label=LABEL[k], **STYLE[k])

    ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red", label="Link Cap")
    ax.set_title("Aggregate Offered Load")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gbps")
    
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_switch_traffic_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 6. FAIRNESS  →  side-by-side subplots
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# 6. FAIRNESS  →  side-by-side subplots
# ─────────────────────────────────────────────────────────────────────────────
def plot_fairness(datasets, OUT_DIR):
    keys = list(datasets.keys())
    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(14 * n, 7), sharey=True)
    if n == 1:
        axes = [axes]

    fairness_bin_width = 1e-3
    tab10 = plt.cm.tab10(np.linspace(0, 1, 10))

    for ax, k in zip(axes, keys):
        df, label = datasets[k]
        df = df.copy()
        df["time_s"] = df["time_ns"] / 1e9
        data_tx = df[df["event"] == "DATA_TX"].copy()
        senders = sorted(data_tx["sender_id"].unique())

        t_min, t_max = df["time_s"].min(), df["time_s"].max()
        bins = np.arange(t_min, t_max + fairness_bin_width, fairness_bin_width)
        time_axis = bins[:-1]

        rates = {}
        for i, sid in enumerate(senders):
            sender = data_tx[data_tx["sender_id"] == sid]
            bpb, _ = np.histogram(sender["time_s"], bins=bins, weights=sender["pkt_size"])
            rates[sid] = (bpb * 8) / (fairness_bin_width * 1e9)

        ax.stackplot(
            time_axis,
            *[rates[s] for s in senders],
            labels=[f"Sender {s}" for s in senders],
            colors=[tab10[i % 10] for i in range(len(senders))],
            alpha=0.8,
            step="mid",
        )

        data_tx_cap = data_tx.copy()
        data_tx_cap["bin_idx"] = pd.cut(data_tx_cap["time_s"], bins=bins, labels=False, include_lowest=True)
        
        # Track both unique receivers and unique senders per bin
        active_receivers_per_bin = data_tx_cap.groupby("bin_idx")["receiver_id"].nunique()
        active_senders_per_bin = data_tx_cap.groupby("bin_idx")["sender_id"].nunique()
        
        dynamic_link_cap = np.zeros(len(time_axis))
        for bin_idx, r_count in active_receivers_per_bin.items():
            if 0 <= bin_idx < len(time_axis):
                s_count = active_senders_per_bin.get(bin_idx, 0)
                
                if r_count > 0 and s_count > 0:
                    # ─────────────────────────────────────────────────────────────────
                    # CHOOSE YOUR LOGIC HERE:
                    # ─────────────────────────────────────────────────────────────────
                    # SCENARIO A: Dynamic Aggregate Ceiling (Default)
                    # If paths are independent, total capacity scales with active bottlenecks
                    dynamic_link_cap[int(bin_idx)] = LINK_CAPACITY_GBPS * r_count
                    line_label = "Dynamic Aggregate Cap"
                    
                    # SCENARIO B: Per-Flow Fair Share Target (Uncomment to use instead)
                    # Shows the target thickness for any single band in the stack
                    # dynamic_link_cap[int(bin_idx)] = LINK_CAPACITY_GBPS / s_count
                    # line_label = "Per-Flow Fair Share Target"
                    # ─────────────────────────────────────────────────────────────────
                else:
                    dynamic_link_cap[int(bin_idx)] = 0

        ax.step(
            time_axis, 
            dynamic_link_cap, 
            where='mid', 
            linestyle="--", 
            linewidth=2, 
            color="red", 
            label=line_label
        )

        ax.axvline(0.02, linestyle=":", color="gray", linewidth=1.5, alpha=0.7)
        ax.axvline(0.08, linestyle=":", color="gray", linewidth=1.5, alpha=0.7)
        ax.set_title(f"Sender Fairness – {label}")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.3)
        
        if ax == axes[-1]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)

    axes[0].set_ylabel("Gbps")
    plt.suptitle("Sender Fairness (Stacked Throughput)", fontsize=14, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_fairness_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 7. RTT  →  subplot grid, DCQCN vs ML overlaid side-by-side
# ─────────────────────────────────────────────────────────────────────────────
def plot_rtt(datasets, OUT_DIR):
    keys = list(datasets.keys())
    n = len(keys)
    
    fig, axes = plt.subplots(1, n, figsize=(8 * n, 5), sharey=True)
    if n == 1:
        axes = [axes]

    tab10 = plt.cm.tab10.colors

    for ax, k in zip(axes, keys):
        df, label = datasets[k]
        ack_df = df[df["event"] == "ACK"]
        if ack_df.empty:
            continue

        senders = sorted(ack_df["sender_id"].unique())
        
        for i, sender in enumerate(senders):
            s = ack_df[ack_df["sender_id"] == sender]
            rtt_us = s["curr_rtt"] / 1e3
            color = tab10[i % len(tab10)]
            
            ax.plot(
                s["time_ms"], 
                rtt_us, 
                label=f"Sender {sender}", 
                color=color, 
                linewidth=1.2
            )

        ax.yaxis.set_major_locator(MultipleLocator(5))
        ax.yaxis.set_minor_locator(MultipleLocator(1))
        ax.grid(which="major", alpha=0.4)
        ax.grid(which="minor", alpha=0.15, linestyle=":")
        
        ax.set_xlabel("Time (ms)")
        ax.set_title(f"RTT Evolution – {label}")
        
        if ax == axes[-1]:
            ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)

    axes[0].set_ylabel("RTT (µs)")
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"rtt_evo_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 8. EXACT PER-FLOW RATE  →  subplot grid, one panel per sender
# ─────────────────────────────────────────────────────────────────────────────
def plot_flow_sending_rate_exact(datasets, OUT_DIR):
    all_senders = set()
    for k, (df, _) in datasets.items():
        all_senders.update(df[df["event"] == "DATA_TX"]["sender_id"].unique())
    all_senders = sorted(all_senders)

    ncols = min(3, len(all_senders))
    nrows = math.ceil(len(all_senders) / ncols)
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(7 * ncols, 4 * nrows),
                             sharex=False, sharey=True,
                             squeeze=False)

    tab10 = plt.cm.tab10.colors
    style_handles = _legend_handles(list(datasets.keys()))

    for idx, sender in enumerate(all_senders):
        ax = axes[idx // ncols][idx % ncols]

        first_df = next(iter(datasets.values()))[0]
        sender_flows = (
            first_df[first_df["sender_id"] == sender][["receiver_id", "flow_num"]]
            .drop_duplicates()
            .sort_values(["receiver_id", "flow_num"])
            .values
        )
        flow_color = {(rid, fnum): tab10[i % len(tab10)]
                      for i, (rid, fnum) in enumerate(sender_flows)}

        for k, (df, _) in datasets.items():
            df = df.copy()
            df["time_s"] = df["time_ns"] / 1e9
            data_tx = df[(df["event"] == "DATA_TX") &
                         (df["sender_id"] == sender)].copy()

            for rid, fnum in sender_flows:
                flow = data_tx[(data_tx["receiver_id"] == rid) &
                               (data_tx["flow_num"] == fnum)].sort_values("time_s")
                if len(flow) < 2:
                    continue
                times = flow["time_s"].values
                sizes = flow["pkt_size"].values
                dt = np.diff(times)
                valid = dt > 0
                dt, sizes_v, times_mid = dt[valid], sizes[1:][valid], times[1:][valid]
                throughput = (sizes_v * 8) / dt / 1e9
                color = flow_color[(rid, fnum)]
                lbl = f"->R{rid}" if k == list(datasets.keys())[0] else None
                ax.plot(times_mid, throughput, color=color, label=lbl, **STYLE[k])

        ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=1.5, color="red", alpha=0.7)
        ax.set_title(f"Sender {sender}", fontsize=10)
        ax.set_xlabel("Time (s)", fontsize=8)
        ax.set_ylabel("Gbps", fontsize=8)
        
        ax.set_ylim(0, 140)
        ax.grid(alpha=0.3)

        flow_handles = [
            Line2D([0], [0], color=flow_color[(rid, fnum)], lw=2, label=f"->R{rid}")
            for rid, fnum in sender_flows
        ]
        ax.legend(handles=flow_handles + style_handles,
                  fontsize=7, ncol=2, loc="upper right", framealpha=0.9)

    for idx in range(len(all_senders), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle("Per-Flow Sending Rate (Exact Packet Serialization)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_flow_sending_rates_exact_{SCENARIO}.png",
                dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# 9. PACKET LOSS STATS
# ─────────────────────────────────────────────────────────────────────────────
def expected_pkts(flow_bytes, pkt_size=PKT_SIZE):
    return math.ceil(flow_bytes / pkt_size)

def packet_loss_stats(datasets, OUT_DIR):
    log_path = OUT_DIR + f"loss_stats_{SCENARIO}.txt"
    with open(log_path, "w") as f:
        for k, (df, label) in datasets.items():
            f.write(f"\n{'='*60}\n  {label}\n{'='*60}\n")
            tx = (
                df[df["event"] == "DATA_TX"]
                .groupby(["sender_id", "receiver_id", "flow_num"])
                .size()
                .rename("tx_count")
            )
            rx_raw = df[df["event"] == "DATA_RX"].copy()
            rx = (
                rx_raw
                .groupby(["receiver_id", "sender_id", "flow_num"])
                .size()
                .rename("rx_count")
            )
            rx.index.names = ["sender_id", "receiver_id", "flow_num"]
            stats = pd.concat([tx, rx], axis=1).fillna(0).astype(int)
            flow_sizes = df.groupby(["sender_id", "receiver_id", "flow_num"])["flow_size"].first()
            stats = stats.join(flow_sizes)
            stats["expected"] = stats["flow_size"].apply(expected_pkts)
            stats["lost"] = stats["tx_count"] - stats["rx_count"]
            stats["retransmitted"] = (stats["tx_count"] - stats["expected"]).clip(lower=0)
            stats["loss_rate_%"] = (stats["lost"] / stats["tx_count"] * 100).round(2)
            f.write(
                stats[["expected", "tx_count", "rx_count", "lost", "retransmitted", "loss_rate_%"]].to_string()
            )
            f.write("\n")

# ─────────────────────────────────────────────────────────────────────────────
# 10. FCT MACRO UNIFIED
# ─────────────────────────────────────────────────────────────────────────────
def plot_fct_macro_unified(datasets, OUT_DIR):
    keys = list(datasets.keys())  # ['dcqcn', 'ml']
    
    # Define standard data center size bins
    bins = [0, 100*1024, 1024*1024, 10*1024*1024, np.inf]
    bin_labels = ["Very Small (<100KB)", "Small (100KB-1MB)", "Medium (1MB-10MB)", "Large (>10MB)"]
    
    bin_colors = {
        "Very Small (<100KB)": "#9ecae1",       # Light Blue
        "Small (100KB-1MB)": "#3182bd",   # Mid Blue
        "Medium (1MB-10MB)": "#fdd0a2",     # Light Orange
        "Large (>10MB)": "#e6550d"          # Dark Orange
    }
    
    hatch_style = {"dcqcn": "", "ml": "///"}
    alpha_style = {"dcqcn": 0.9, "ml": 0.75}
    
    fct_data = {}
    all_senders = set()
    
    for k, (df, _) in datasets.items():
        sub = df[df["event"].isin(["DATA_TX", "ACK"])]
        fct = (
            sub.groupby(["sender_id", "receiver_id", "flow_num"])
            .agg(start=("time_ns", "min"), end=("time_ns", "max"), size=("flow_size", "first"))
            .reset_index()
        )
        fct["fct_ms"] = (fct["end"] - fct["start"]) / 1e6
        fct["size_bin"] = pd.cut(fct["size"], bins=bins, labels=bin_labels)
        fct_data[k] = fct
        all_senders.update(fct["sender_id"].unique())
        
    all_senders = sorted(list(all_senders))
    if not all_senders:
        return
        
    active_labels = [b for b in bin_labels if any(not fct_data[k][fct_data[k]["size_bin"] == b].empty for k in keys)]
    
    fig, ax = plt.subplots(figsize=(max(14, len(all_senders) * 1.8), 6.5))
    
    x_coords = np.arange(len(all_senders))
    bars_per_sender = len(active_labels) * len(keys)
    
    total_cluster_width = 0.75
    width = total_cluster_width / bars_per_sender 
    
    legend_dict = {}
    
    for s_idx, sender in enumerate(all_senders):
        bar_counter = 0
        
        for b_lbl in active_labels:
            for k in keys:
                sender_df = fct_data[k][fct_data[k]["sender_id"] == sender]
                bin_flows = sender_df[sender_df["size_bin"] == b_lbl]
                
                if not bin_flows.empty:
                    mean_val = bin_flows["fct_ms"].mean()
                    p05 = bin_flows["fct_ms"].quantile(0.05)
                    p95 = bin_flows["fct_ms"].quantile(0.95)
                    
                    # FIXED: Protect against lower error bound reaching 0 on log scale
                    yerr_lower = max(0, mean_val - p05)
                    if mean_val > 0 and (mean_val - yerr_lower) <= 0:
                        yerr_lower = mean_val * 0.99 

                    yerr_upper = max(0, p95 - mean_val)
                else:
                    mean_val, yerr_lower, yerr_upper = 0, 0, 0
                    
                offset = (bar_counter - (bars_per_sender - 1) / 2) * width
                x_pos = s_idx + offset
                
                asymmetric_error = np.array([[yerr_lower], [yerr_upper]])
                
                ax.bar(
                    x_pos, 
                    mean_val, 
                    width, 
                    color=bin_colors[b_lbl],
                    hatch=hatch_style[k],
                    alpha=alpha_style[k],
                    edgecolor="#333333",
                    linewidth=0.7,
                    yerr=asymmetric_error if mean_val > 0 else None,
                    error_kw=dict(ecolor="#222222", lw=0.9, capsize=2, alpha=0.6)
                )
                
                if b_lbl not in legend_dict:
                    legend_dict[b_lbl] = plt.Rectangle((0,0), 1, 1, color=bin_colors[b_lbl], label=b_lbl)
                algo_lbl = LABEL[k]
                if algo_lbl not in legend_dict:
                    legend_dict[algo_lbl] = plt.Rectangle((0,0), 1, 1, facecolor="none", edgecolor="#333333", 
                                                          hatch=hatch_style[k], label=algo_lbl)
                
                bar_counter += 1
                
    ax.set_xticks(x_coords)
    ax.set_xticklabels([f"Sender {int(s)}" for s in all_senders], fontsize=10, fontweight="semibold")
    
    # FIXED: Switch to Symmetrical Logarithmic Scale
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylabel("Flow Completion Time (ms) [Log Scale]", fontsize=11)
    
    ax.set_title("Unified FCT Profiling Matrix\nGrouped by Sender, Categorized by Size Class, and Masked by Protocol Layer", 
                 fontsize=13, fontweight="bold", pad=12)
    
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    
    handles = list(legend_dict.values())
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0, framealpha=0.95)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"fct_macro_unified_{SCENARIO}.png", dpi=200, bbox_inches="tight")
    plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global SCENARIO

    parser = argparse.ArgumentParser(
        description="DCQCN evaluation — optionally compare with an ML model run."
    )
    parser.add_argument("--packet_log",  required=True,  help="Primary packet log CSV")
    parser.add_argument("--queue_log",   required=True,  help="Primary queue log CSV")
    parser.add_argument("--packet_log2", required=True,   help="ML packet log CSV (optional)")
    parser.add_argument("--queue_log2",  required=True,   help="ML queue log CSV (optional)")
    parser.add_argument("--scenario",    required=True,  help="Scenario name / subdir")
    parser.add_argument("--dyn", action="store_true")
    args = parser.parse_args()

    SCENARIO = args.scenario.replace("/", "")

    OUT_DIR = "/mnt/scratch/jooertli/ns3-datacenter/simulator/ns-3.39/data_out/plots/compare/"
    OUT_DIR += (SCENARIO + "/")
    if args.dyn:
        OUT_DIR += "DYN/"
    os.makedirs(OUT_DIR, exist_ok=True)

    def load(plog, qlog):
        df  = pd.read_csv(plog)
        qdf = pd.read_csv(qlog)
        df["time_ms"]  = df["time_ns"]  / 1e6
        qdf["time_ms"] = qdf["time_ns"] / 1e6
        return df, qdf

    df1, q1 = load(args.packet_log, args.queue_log)

    pkt_datasets  = {"dcqcn": (df1, "DCQCN")}
    q_datasets    = {"dcqcn": (q1,  "DCQCN")}

    df2, q2 = load(args.packet_log2, args.queue_log2)
    pkt_datasets["ml"] = (df2, "ML")
    q_datasets["ml"]   = (q2,  "ML")

    plot_fct_comparison(pkt_datasets, OUT_DIR)
    plot_contextual_queue(q_datasets, OUT_DIR)
    plot_flow_sending_rate(pkt_datasets, OUT_DIR)
    plot_ipg_vs_ecn(pkt_datasets, OUT_DIR)
    plot_rtt(pkt_datasets, OUT_DIR)
    plot_switch_traffic(pkt_datasets, OUT_DIR)
    plot_fairness(pkt_datasets, OUT_DIR)
    packet_loss_stats(pkt_datasets, OUT_DIR)
    plot_flow_sending_rate_exact(pkt_datasets, OUT_DIR)
    plot_fct_macro_unified(pkt_datasets, OUT_DIR)

    print(f"All plots saved to: {OUT_DIR}")

if __name__ == "__main__":
    main()