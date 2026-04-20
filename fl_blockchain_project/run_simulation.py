import subprocess
import time
import requests
import os
import sys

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
    # Đợi server khởi động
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
    # Đợi client khởi động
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
        
        # Bước 1: Client kéo mô hình toàn cục ban đầu
        logger.info("\n[Step 1] Clients pulling global model...")
        requests.get("http://localhost:8001/pull_global_model")
        requests.get("http://localhost:8002/pull_global_model")
        
        # Bước 2: Client huấn luyện cục bộ
        # Fix: TrainingRequest chỉ có epochs và batch_size
        logger.info("\n[Step 2] Clients training locally...")
        requests.post("http://localhost:8001/train", json={"epochs": 1, "batch_size": 16})
        requests.post("http://localhost:8002/train", json={"epochs": 1, "batch_size": 16})
        
        # Bước 3: Client gửi bản cập nhật lên Server & Blockchain
        # Fix: submit_update sẽ tự động register_transaction + submit trọng số
        logger.info("\n[Step 3] Clients submitting updates (via Blockchain)...")
        r1 = requests.post("http://localhost:8001/submit_update")
        logger.info(f"Client A submit: {r1.json()}")
        r2 = requests.post("http://localhost:8002/submit_update")
        logger.info(f"Client B submit: {r2.json()}")
        
        # Bước 4: Server đào khối mới trên Blockchain (xác nhận các pending transactions)
        logger.info("\n[Step 4] Server mining blockchain block...")
        r = requests.post("http://localhost:8000/mine_block")
        logger.info(f"Mine result: {r.json()}")
        
        # Bước 5: Server tổng hợp mô hình (Weighted FedAvg + Differential Privacy)
        logger.info("\n[Step 5] Server aggregating global model (Weighted FedAvg + DP)...")
        r = requests.post("http://localhost:8000/aggregate_model")
        logger.info(f"Aggregate result: {r.json()}")
        
        # Kiểm tra trạng thái cuối cùng
        logger.info("\n--- Kiểm tra trạng thái hệ thống ---")
        status = requests.get("http://localhost:8000/blockchain_status").json()
        logger.info(f"Blockchain Length: {status['chain_length']}")
        logger.info(f"Chain Valid: {status['chain_valid']}")
        
        logger.info("\n--- Mô phỏng hoàn tất thành công! ---")
        
    except Exception as e:
        logger.error(f"Lỗi trong quá trình mô phỏng: {e}")
    finally:
        # Dọn dẹp các tiến trình
        logger.info("\nShutting down processes...")
        server_process.terminate()
        client1_process.terminate()
        client2_process.terminate()

if __name__ == "__main__":
    # Đảm bảo đang ở đúng thư mục dự án
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
