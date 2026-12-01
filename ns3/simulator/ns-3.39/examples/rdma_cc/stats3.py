import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import math
import os

# ----------------------------
# INPUT FILES
# ----------------------------
#packet_file = "/mnt/scratch/jooertli/ns3-datacenter/simulator/ns-3.39/data_out/rdma-all-to-all.csv"
#queue_file = "/mnt/scratch/jooertli/ns3-datacenter/simulator/ns-3.39/data_out/queue-alltoall.csv"
#SCENARIO = "ALL_TO_ALL"
SCENARIO = ""
LINK_CAPACITY_GBPS = 100
BIN_WIDTH = 10e-6   # 10 microseconds
K_MIN_KB = 50 
K_MAX_KB = 250
PKT_SIZE = 4096


def plot_fct_comparison(df, OUT_DIR):
    # Calculate FCT per flow
    df = df[(df["event"] == "DATA_TX") | (df["event"] == "ACK")]
    fct_data = df.groupby(['sender_id', 'receiver_id', 'flow_num']).agg(
        start=('time_ns', 'min'),
        end=('time_ns', 'max')
    ).reset_index()
    fct_data['fct_ms'] = (fct_data['end'] - fct_data['start']) / 1e6


    
    plt.figure(figsize=(12, 6))
    colors = ['#2ca02c']
    #if t == 'Elephant' else '#1f77b4' for t in fct_data['flow_type']
    
    bars = plt.bar(range(len(fct_data)), fct_data['fct_ms'], color=colors)
    plt.xticks(range(len(fct_data)), [f"S{s}->R{r}" for s, r in zip(fct_data['sender_id'], fct_data['receiver_id'])], rotation=45)
    
    plt.ylabel("Flow Completion Time (ms)")
    plt.title("FCT Comparison")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Simple Legend
    #from matplotlib.lines import Line2D
    #legend_elements = [Line2D([0], [0], color='#2ca02c', lw=4, label='Elephant'),
    #                   Line2D([0], [0], color='#1f77b4', lw=4, label='Mouse')]
    #plt.legend(handles=legend_elements)
    
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"fct_bars_{SCENARIO}.png")

# ==========================================================
# 2. IPG VS ECN RATIO 
# ==========================================================
def plot_ipg_vs_ecn(df, OUT_DIR, target_sender=0):
    # 1. Filter events
    all_sender_events = df[df["sender_id"] == target_sender].copy()
    
    acks = all_sender_events[all_sender_events["event"] == "ACK"].copy()
    acks["ecn_rolling"] = acks["ecn"].rolling(window=50, min_periods=1).mean()
    
    data_tx = all_sender_events[all_sender_events["event"] == "DATA_TX"].copy()
    data_tx["ipg"] = data_tx["tx_delta"] 

    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot IPG (Primary Axis)
    ax1.set_xlabel('Time (ms)')
    ax1.set_ylabel('Inter-Packet Gap (ns)', color='navy')
    # Use scatter or a thin line to avoid "90-degree" visual artifacts
    ax1.plot(data_tx["time_ms"], data_tx["ipg"], color='navy', alpha=0.4, label="IPG")
    ax1.tick_params(axis='y', labelcolor='navy')
    
    # Plot ECN Ratio (Secondary Axis)
    ax2 = ax1.twinx()
    ax2.set_ylabel('Ratio of ACKs ECN marked', color='crimson')
    # Plot using the ACK timestamps so the ECN ratio aligns with when the feedback arrived
    ax2.plot(acks["time_ms"], acks["ecn_rolling"], color='crimson', label="ECN Ratio")
    ax2.set_ylim(0, 1.1)

    plt.title(f"Sender {target_sender}: IPG vs. ECN Feedback")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"ipg_ecn_sender_{target_sender}_{SCENARIO}.png")

# ==========================================================
# 3. CONTEXTUAL QUEUE OCCUPANCY
# ==========================================================
def plot_contextual_queue(q_df, OUT_DIR):
    plt.figure(figsize=(12, 6))
    
    for port in q_df["port_id"].unique():
        port_data = q_df[q_df["port_id"] == port]
        # Convert bytes to KB for context
        plt.plot(port_data["time_ms"], port_data["queue_occupancy"] / 1024, label=f"Port {port}")

    # Add DCQCN Threshold Lines
    plt.axhline(y=K_MIN_KB, color='orange', linestyle='--', label=f'K_min ({K_MIN_KB}KB)')
    plt.axhline(y=K_MAX_KB, color='red', linestyle='--', label=f'K_max ({K_MAX_KB}KB)')
    
    # Shade the ECN marking zone
    plt.fill_between(q_df["time_ms"].unique(), K_MIN_KB, K_MAX_KB, color='yellow', alpha=0.1, label="ECN Marking Zone")

    plt.xlabel("Time (ms)")
    plt.ylabel("Queue Occupancy (KB)")
    plt.title("Switch Queue Occupancy with DCQCN Thresholds")
    plt.legend(loc='upper right', fontsize='small', ncol=2)
    plt.grid(alpha=0.3)
    plt.savefig(OUT_DIR + f"contextual_queue_{SCENARIO}.png")

# ==========================================================
# PLOT 1: PER FLOW SENDING RATE
# ==========================================================
def plot_flow_sending_rate(df, OUT_DIR):
    fig, ax = plt.subplots(figsize=(16, 8))

    flow_rates = {}
    
    df["time_us"] = df["time_ns"] / 1000.0
    df["time_s"] = df["time_ns"] / 1e9
    t_min = df["time_s"].min()
    t_max = df["time_s"].max()
    data_tx = df[df["event"] == "DATA_TX"].copy()
    pairs = (
    data_tx[["sender_id", "receiver_id", "flow_num"]]
        .drop_duplicates()
        .sort_values(["sender_id", "receiver_id", "flow_num"])
        .values
    )
    bins = np.arange(t_min, t_max + BIN_WIDTH, BIN_WIDTH)
    time_axis = bins[:-1]

    colors = plt.cm.tab20(np.linspace(0, 1, len(pairs)))

    for (sender_id, receiver_id, flow_num), color in zip(pairs, colors):

        flow = data_tx[
            (data_tx["sender_id"] == sender_id) &
            (data_tx["receiver_id"] == receiver_id) &
            (data_tx["flow_num"] == flow_num)
        ]

        bytes_per_bin, _ = np.histogram(
            flow["time_s"],
            bins=bins,
            weights=flow["pkt_size"]
        )

        throughput = (bytes_per_bin * 8) / (BIN_WIDTH * 1e9)
        flow_rates[(sender_id, receiver_id, flow_num)] = throughput

        ax.plot(
            time_axis,
            throughput,
            linewidth=1.5,
            label=f"{flow_num}{sender_id}->{receiver_id}",
            color=color
        )

    ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red")

    ax.set_title("Per-Flow Sending Rate (Sender → Receiver)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gbps")
    ax.set_ylim(0, 110)
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_flow_sending_rates_{SCENARIO}.png", dpi=200)

# ==========================================================
# PLOT 2: AGGREGATE OFFERED LOAD
# ==========================================================
def plot_switch_traffic(df, OUT_DIR):

    fig, ax = plt.subplots(figsize=(14, 7))
    data_tx = df[df["event"] == "DATA_TX"].copy()
    df["time_us"] = df["time_ns"] / 1000.0
    df["time_s"] = df["time_ns"] / 1e9
    t_min = df["time_s"].min()
    t_max = df["time_s"].max()
    bins = np.arange(t_min, t_max + BIN_WIDTH, BIN_WIDTH)
    time_axis = bins[:-1]

    all_bytes, _ = np.histogram(
        data_tx["time_s"],
        bins=bins,
        weights=data_tx["pkt_size"]
    )

    agg_throughput = (all_bytes * 8) / (BIN_WIDTH * 1e9)

    ax.fill_between(time_axis, agg_throughput, alpha=0.4)
    ax.plot(time_axis, agg_throughput, linewidth=2)

    ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red")

    ax.set_title("Aggregate OFFERED LOAD")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gbps")
    #ax.set_ylim(0, 110)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_switch_traffic{SCENARIO}.png", dpi=200)

# ==========================================================
# PLOT 5: FAIRNESS (STACKED AREA)
# ==========================================================

def plot_fairness(df, OUT_DIR):

    fig, ax = plt.subplots(figsize=(14, 7))
    data_tx = df[df["event"] == "DATA_TX"].copy()
    senders = sorted(data_tx["sender_id"].unique())
    df["time_us"] = df["time_ns"] / 1000.0
    df["time_s"] = df["time_ns"] / 1e9
    t_min = df["time_s"].min()
    t_max = df["time_s"].max()
    
    # Use coarser bin width (1ms) to clearly show staggered node removal transitions
    fairness_bin_width = 1e-3  # 1 millisecond
    bins = np.arange(t_min, t_max + fairness_bin_width, fairness_bin_width)
    time_axis = bins[:-1]
    sender_rates = {}
    colors = plt.cm.tab10(np.linspace(0, 1, len(senders)))

    for sender_id, color in zip(senders, colors):
        sender = data_tx[data_tx["sender_id"] == sender_id]

        bytes_per_bin, _ = np.histogram(
            sender["time_s"],
            bins=bins,
            weights=sender["pkt_size"]
        )

        throughput = (bytes_per_bin * 8) / (fairness_bin_width * 1e9)
        sender_rates[sender_id] = throughput

    stack_data = [sender_rates[s] for s in senders]

    ax.stackplot(
        time_axis,
        *stack_data,
        labels=[f"Sender {s}" for s in senders],
        alpha=0.8,
        step='mid'  # Use step plot to show sharp transitions when nodes stop
    )

    ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red", label="100 Gbps Link Cap")
    
    # Add vertical lines to mark phase boundaries
    ax.axvline(0.02, linestyle=':', color='gray', linewidth=1.5, alpha=0.7, label="Phase 1 End (node removal start)")
    ax.axvline(0.08, linestyle=':', color='gray', linewidth=1.5, alpha=0.7, label="Phase 3 Start")

    ax.set_title("Sender Fairness (Stacked Throughput) - Staggered Node Removal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gbps")
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(OUT_DIR + f"plot_fairness_{SCENARIO}.png", dpi=200)

# ----------------------------
# RTT INFLATION
# ----------------------------
def plot_rtt(df, OUT_DIR):
    fig, ax = plt.subplots(figsize=(10, 5))

    ack_df = df[df["event"] == "ACK"]
    t_min = ack_df["curr_rtt"].min()
    t_max = ack_df["curr_rtt"].max()
    print("min rtt: ", t_min)
    print("max rtt: ", t_max)

    for sender in sorted(ack_df["sender_id"].unique()):
        s = ack_df[ack_df["sender_id"] == sender]
        rtt_us = s["curr_rtt"] / 1e3   # ns → µs
        ax.plot(s["time_ms"], rtt_us, label=f"Sender {sender}", linewidth=1.2)

    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax.grid(which="major", alpha=0.4)
    ax.grid(which="minor", alpha=0.15, linestyle=":")

    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("RTT (µs)")
    ax.set_title("DCQCN RTT Evolution")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR + f"rtt_evo_{SCENARIO}.png", dpi=200)

# ----------------------------
# PACKET LOSS
# ----------------------------
def expected_pkts(flow_bytes, pkt_size=PKT_SIZE):
    return math.ceil(flow_bytes / pkt_size)
def packet_loss_stats(df, OUT_DIR):
    log_path = OUT_DIR + f"loss_stats_{SCENARIO}.txt"
    tx = (
    df[df["event"] == "DATA_TX"]
    .groupby(["sender_id", "receiver_id", "flow_num"])
    .size()
    .rename("tx_count")
    )
    rx_raw = df[df["event"] == "DATA_RX"].copy()
    rx = (
        rx_raw
        .groupby(["receiver_id", "sender_id", "flow_num"])   # flip: receiver_id=orig sender, sender_id=recv node
        .size()
        .rename("rx_count")
    )

    rx.index.names = ["sender_id", "receiver_id", "flow_num"]

    # --- Combine ---
    stats = pd.concat([tx, rx], axis=1).fillna(0).astype(int)
    flow_sizes = (
        df.groupby(["sender_id", "receiver_id", "flow_num"])["flow_size"]
        .first()
    )
    stats = stats.join(flow_sizes)
    
    stats["expected"] = stats["flow_size"].apply(expected_pkts)


    stats["lost"]         = stats["tx_count"] - stats["rx_count"]
    stats["retransmitted"] = (stats["tx_count"] - stats["expected"]).clip(lower=0)
    stats["loss_rate_%"]  = (stats["lost"] / stats["tx_count"] * 100).round(2)
    with open(log_path, "w") as f:
        f.write("loss statistics\n")
        f.write(stats[["expected", "tx_count", "rx_count", "lost", "retransmitted", "loss_rate_%"]].to_string())
    #print(stats[["expected", "tx_count", "rx_count", "lost", "retransmitted", "loss_rate_%"]])

def plot_flow_sending_rate_exact(df, OUT_DIR):
    fig, ax = plt.subplots(figsize=(16, 8))

    df = df.copy()
    df["time_s"] = df["time_ns"] / 1e9

    data_tx = df[df["event"] == "DATA_TX"].copy()

    pairs = (
        data_tx[["sender_id", "receiver_id", "flow_num"]]
        .drop_duplicates()
        .sort_values(["sender_id", "receiver_id", "flow_num"])
        .values
    )

    colors = plt.cm.tab20(np.linspace(0, 1, len(pairs)))

    for (sender_id, receiver_id, flow_num), color in zip(pairs, colors):

        flow = data_tx[
            (data_tx["sender_id"] == sender_id) &
            (data_tx["receiver_id"] == receiver_id) &
            (data_tx["flow_num"] == flow_num)
        ].copy()

        if len(flow) < 2:
            continue

        flow = flow.sort_values("time_s")

        times = flow["time_s"].values
        sizes = flow["pkt_size"].values

        dt = np.diff(times)

        valid = dt > 0
        dt = dt[valid]
        sizes = sizes[1:][valid]
        times_mid = times[1:][valid]

        throughput = (sizes * 8) / dt / 1e9

        ax.plot(
            times_mid,
            throughput,
            linewidth=1.2,
            label=f"{sender_id}->{receiver_id} flow {flow_num}",
            color=color
        )

    ax.axhline(LINK_CAPACITY_GBPS, linestyle="--", linewidth=2, color="red")

    ax.set_title("Per-Flow Sending Rate (Exact Packet Serialization)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gbps")
    ax.set_ylim(0, 110)

    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUT_DIR + f"plot_flow_sending_rates_exact_{SCENARIO}.png",
        dpi=200
    )

def main():
    global SCENARIO
    OUT_DIR = "/mnt/scratch/jooertli/ns3-datacenter/simulator/ns-3.39/data_out/plots/"
    parser = argparse.ArgumentParser()
    parser.add_argument("--packet_log", required=True)
    parser.add_argument("--queue_log", required=True)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--ml", action="store_true")
    parser.add_argument("--dyn", action="store_true")
    args = parser.parse_args()
    df = pd.read_csv(args.packet_log)
    q_df = pd.read_csv(args.queue_log)
    if(args.ml):
        OUT_DIR = OUT_DIR + args.scenario + "_ML/"
    else:
        OUT_DIR = OUT_DIR + args.scenario + "/"
    if(args.dyn):
        OUT_DIR = OUT_DIR + "DYN/"
    
    SCENARIO = args.scenario
    if("/" in SCENARIO):
        SCENARIO = SCENARIO = SCENARIO.replace("/", "")
    
    os.makedirs(OUT_DIR, exist_ok=True)
    # convert time to ms
    df["time_ms"] = df["time_ns"] / 1e6
    q_df["time_ms"] = q_df["time_ns"] / 1e6

    plot_fct_comparison(df, OUT_DIR)
    plot_contextual_queue(q_df, OUT_DIR)
    plot_flow_sending_rate(df, OUT_DIR)
    plot_ipg_vs_ecn(df, OUT_DIR)
    plot_rtt(df, OUT_DIR)
    plot_switch_traffic(df, OUT_DIR)
    plot_fairness(df, OUT_DIR)
    packet_loss_stats(df, OUT_DIR)
    plot_flow_sending_rate_exact(df, OUT_DIR)


    
if __name__ == "__main__":
    main()
