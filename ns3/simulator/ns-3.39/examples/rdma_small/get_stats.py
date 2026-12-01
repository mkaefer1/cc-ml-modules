import pandas as pd

# Load CSV
df = pd.read_csv("/home/jooertli/ns3-datacenter/simulator/ns-3.39/mix/rdma-bursts.csv")

# Group by event and ecn, then count occurrences
grouped = df.groupby(["event", "ecn"]).size().reset_index(name="count")

# Total count per event
event_counts = df["event"].value_counts()

print("=== Event Counts ===")
print(event_counts)
print()

print("=== ECN Stats per Event ===")
for event in df["event"].unique():
    print(f"\nEvent: {event}")
    
    subset = grouped[grouped["event"] == event]
    
    # Unique ECN values
    unique_ecn = subset["ecn"].tolist()
    print(f"Unique ECN values: {unique_ecn}")
    
    # Counts per ECN
    print("ECN counts:")
    for _, row in subset.iterrows():
        print(f"  ECN={row['ecn']}: {row['count']}")