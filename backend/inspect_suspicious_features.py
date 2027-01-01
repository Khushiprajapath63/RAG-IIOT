
import pandas as pd

df = pd.read_csv(
    "processed/cleaned_dataset.csv",
    low_memory=False
)

columns = [
    "dns.qry.name",
    "dns.qry.qu",
    "udp.stream",
    "icmp.transmit_timestamp",
    "tcp.seq",
    "tcp.ack",
    "tcp.ack_raw",
    "udp.time_delta"
]

for col in columns:
    print(f"\n===== {col} =====")

    values = df[col]

    print("Data type:", values.dtype)
    print("Unique values:", values.nunique())
    print("Sample values:")
    print(values[values != 0].dropna().head(10).tolist())
