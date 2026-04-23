import subprocess
import time
import requests
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import get_logger
logger = get_logger("Simulation")

def start_server():
    """Khởi động FL Server trong tiến trình riêng."""
    logger.info("--- Starting FL Server ---")
    server_process = subprocess.Popen(
        [sys.executable, "server/fl_server.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    time.sleep(5)
    return server_process

def start_client(client_id, port):
    """Khởi động FL Client trong tiến trình riêng."""
    logger.info(f"--- Starting FL Client: {client_id} on port {port} ---")
    client_process = subprocess.Popen(
        [sys.executable, "client/fl_client.py", client_id, str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    time.sleep(3)
    return client_process

def main():
    # 1. Khởi động Server
    server_process = start_server()
    
    # 2. Khởi động 2 Client
    client1_process = start_client("Hospital_A", 8001)
    client2_process = start_client("Hospital_B", 8002)
    
    try:
        logger.info("\n--- Bắt đầu quy trình Federated Learning qua FastAPI ---")
        
        # Kiểm tra blockchain mode
        health = requests.get("http://localhost:8000/health").json()
        logger.info(f"Server blockchain mode: {health.get('blockchain_mode', 'unknown')}")
        
        # Bước 1: Pull global model
        logger.info("\n[Step 1] Clients pulling global model...")
        requests.get("http://localhost:8001/pull_global_model")
        requests.get("http://localhost:8002/pull_global_model")
        
        # Bước 2: Train locally
        logger.info("\n[Step 2] Clients training locally...")
        requests.post("http://localhost:8001/train", json={"epochs": 1, "batch_size": 16})
        requests.post("http://localhost:8002/train", json={"epochs": 1, "batch_size": 16})
        
        # Bước 3: Submit updates (client tự register on-chain rồi gửi weights)
        logger.info("\n[Step 3] Clients submitting updates...")
        r1 = requests.post("http://localhost:8001/submit_update")
        logger.info(f"Client A: {r1.json()}")
        r2 = requests.post("http://localhost:8002/submit_update")
        logger.info(f"Client B: {r2.json()}")
        
        # Bước 4: Mine/Complete round
        logger.info("\n[Step 4] Server completing round...")
        r = requests.post("http://localhost:8000/mine_block")
        logger.info(f"Result: {r.json()}")
        
        # Bước 5: Aggregate
        logger.info("\n[Step 5] Server aggregating (robust strategy over local-DP updates)...")
        r = requests.post("http://localhost:8000/aggregate_model")
        logger.info(f"Result: {r.json()}")
        
        # Kiểm tra trạng thái
        logger.info("\n--- Blockchain Status ---")
        status = requests.get("http://localhost:8000/blockchain_status").json()
        for key, val in status.items():
            logger.info(f"  {key}: {val}")
        
        # Hiển thị on-chain updates
        logger.info("\n--- On-chain Updates ---")
        updates = requests.get("http://localhost:8000/blockchain_updates").json()
        for u in updates.get("updates", []):
            if isinstance(u, dict) and 'client_id' in u:
                logger.info(f"  {u['client_id']} | round {u.get('round_number', '?')} | "
                           f"hash: {str(u.get('model_hash', ''))[:20]}...")
        
        logger.info("\n--- Mô phỏng hoàn tất thành công! ---")
        
    except Exception as e:
        logger.error(f"Lỗi: {e}")
        import traceback
        traceback.print_exc()
    finally:
        logger.info("\nShutting down processes...")
        server_process.terminate()
        client1_process.terminate()
        client2_process.terminate()

if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
