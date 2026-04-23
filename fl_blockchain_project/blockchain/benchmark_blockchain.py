import os
import time
from statistics import mean

from blockchain.ethereum_client import EthereumClient
from blockchain.blockchain_node import SimpleBlockchain
from config import GANACHE_URL, BLOCKCHAIN_MODE


def benchmark_simple(num_updates: int = 10):
    bc = SimpleBlockchain()
    latencies = []
    for i in range(num_updates):
        start = time.time()
        bc.add_new_transaction({"client_id": f"h{i%3}", "model_hash": f"hash_{i}", "timestamp": str(time.time())})
        bc.mine()
        latencies.append(time.time() - start)
    return {"mode": "simple", "updates": num_updates, "avg_latency_sec": mean(latencies), "estimated_cost_usd": 0.0}


def benchmark_ethereum(num_updates: int = 10):
    client = EthereumClient(provider_url=GANACHE_URL)
    latencies = []
    for i in range(num_updates):
        model_hash = f"hash_{i:06d}"
        start = time.time()
        client.register_model_update(f"h{i%3}", model_hash)
        latencies.append(time.time() - start)
    return {"mode": BLOCKCHAIN_MODE, "updates": num_updates, "avg_latency_sec": mean(latencies), "estimated_cost_usd": 0.0}


def main():
    num_updates = int(os.environ.get("FL_BENCH_NUM_UPDATES", "10"))
    if BLOCKCHAIN_MODE == "simple":
        result = benchmark_simple(num_updates)
    else:
        result = benchmark_ethereum(num_updates)
    print(result)


if __name__ == "__main__":
    main()
