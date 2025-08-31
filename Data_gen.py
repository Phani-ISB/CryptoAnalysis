# data_gen.py
import pandas as pd
import numpy as np
import random
import string
from datetime import datetime, timedelta


def random_hex(n=64):
    """Generate random hex string of length n"""
    return ''.join(random.choices('abcdef' + string.digits, k=n))


def random_address():
    """Generate random Ethereum-like address"""
    return "0x" + ''.join(random.choices('abcdef' + string.digits, k=40))


def generate_transactions(n=200000, n_clusters=1500, darknet_size=100, force_suspicious=50):
    data = []
    base_time = datetime.utcnow()
    
    # fixed pool of addresses for clustering
    from_address_pool = [random_address() for _ in range(n_clusters)]
    
    # choose darknet addresses from the pool
    darknet_addresses = set(random.sample(from_address_pool, darknet_size))
    
    # larger pool for ToAddress (more variety)
    to_address_pool = [random_address() for _ in range(n_clusters * 2)]
    
    address_labels = ["exchange", "mixer", "darknet", "wallet", "defi"]
    token_types = ["BTC", "ETH", "USDT", "WBTC", "DAI"]
    chains = ["Bitcoin", "Ethereum", "Polygon", "BSC"]

    for i in range(n):
        tx_id = random_hex()
        ts = base_time - timedelta(seconds=random.randint(0, 60*60*24*30))
        block = random.randint(1000000, 2000000)

        # pick addresses
        from_addr = random.choice(from_address_pool)
        
        # ~35% of transactions go to darknet addresses
        if random.random() < 0.35:
            to_addr = random.choice(list(darknet_addresses))
        else:
            to_addr = random.choice(to_address_pool)

        # transaction value and fee
        if i < force_suspicious:  
            # Force first N suspicious transactions
            val = round(random.uniform(100000, 500000), 2)  # very large
            fee = round(random.uniform(2, 10), 6)  # high fee
            addr_from_label = "darknet"
            addr_to_label = "mixer"
            status = "Failure"
        else:
            val = round(np.random.exponential(scale=5000), 2)  # skewed dist
            fee = round(random.uniform(0.0001, 5), 6)
            status = random.choice(["Success", "Failure"])
            addr_from_label = (
                "darknet" if from_addr in darknet_addresses else random.choice(address_labels)
            )
            addr_to_label = (
                "darknet" if to_addr in darknet_addresses else random.choice(address_labels)
            )

        tx_type = random.choice(["transfer", "contract_call"])
        token = random.choice(token_types)
        num_inputs = random.randint(1, 5)
        num_outputs = random.randint(1, 5)
        direction = random.choice(["outgoing", "incoming"])
        delta = random.randint(0, 86400)  # seconds since prev tx
        avg_tx_size = round(random.uniform(100, 10000), 2)

        bal_before = round(random.uniform(0, 100000), 2)
        bal_after = round(bal_before - val if direction == "outgoing" else bal_before + val, 2)

        chain = random.choice(chains)
        contract_interaction = (tx_type == "contract_call")
        mixer_flag = (addr_from_label == "mixer" or addr_to_label == "mixer")

        # suspicious labeling
        suspicious = 0
        if from_addr in darknet_addresses or to_addr in darknet_addresses:
            suspicious = 1
        if mixer_flag:
            suspicious = 1
        if val > 50000:
            suspicious = 1
        if status == "Failure" and fee > 1:
            suspicious = 1

        data.append([
            tx_id, ts.isoformat(), block,
            from_addr, to_addr, val, fee, tx_type, token,
            num_inputs, num_outputs, addr_from_label, addr_to_label,
            direction, status, delta, avg_tx_size,
            bal_before, bal_after, chain,
            contract_interaction, mixer_flag, suspicious
        ])

    cols = [
        "TransactionID","Timestamp","BlockNumber","FromAddress","ToAddress",
        "ValueTransferred","TransactionFee","TransactionType","TokenType",
        "NumInputs","NumOutputs","AddressLabelFrom","AddressLabelTo",
        "TransactionDirection","TransactionStatus","TimeDeltaFromPrevTx","AvgTxSize",
        "BalanceBefore","BalanceAfter","Chain",
        "SmartContractInteraction","MixingTumblingFlag","IsSuspicious"
    ]
    return pd.DataFrame(data, columns=cols)


if __name__ == "__main__":
    print("🚀 Generating synthetic transaction dataset...")
    df = generate_transactions(50000)  # generate 50k txns
    df.to_csv("synthetic_transactions.csv", index=False)
    print("✅ Dataset saved as synthetic_transactions.csv")
    print("🔎 Example suspicious rows:")
    print(df[df["IsSuspicious"] == 1].head())
