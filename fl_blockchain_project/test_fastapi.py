import subprocess
import time
import requests
import sys
import os

# Thêm đường dẫn dự án vào sys.path để các module có thể được import khi chạy các file con
os.environ["PYTHONPATH"] = os.getcwd()

from config import get_logger
logger = get_logger("TestFastAPI")

logger.info("--- Starting FL Server ---")
server_proc = subprocess.Popen([sys.executable, "server/fl_server.py"])
time.sleep(5)

logger.info("--- Starting FL Client A ---")
client_proc = subprocess.Popen([sys.executable, "client/fl_client.py", "Hospital_A", "8001"])
time.sleep(5)

try:
    logger.info("--- Testing Health Check ---")
    r = requests.get("http://localhost:8000/health")
    logger.info(f"Server Health: {r.json()}")
    
    r = requests.get("http://localhost:8001/health")
    logger.info(f"Client A Health: {r.json()}")
    
    logger.info("--- Simulation Step: Pull Global Model ---")
    r = requests.get("http://localhost:8001/pull_global_model")
    logger.info(f"Pull Model: {r.json()}")

    logger.info("--- Simulation Step: Train ---")
    # Fix: TrainingRequest chỉ có epochs và batch_size, không có num_samples
    r = requests.post("http://localhost:8001/train", json={"epochs": 1, "batch_size": 16})
    logger.info(f"Train Result: {r.json()}")

    logger.info("--- Simulation Step: Submit ---")
    r = requests.post("http://localhost:8001/submit_update")
    logger.info(f"Submit Result: {r.json()}")

    logger.info("--- Simulation Step: Mine ---")
    r = requests.post("http://localhost:8000/mine_block")
    logger.info(f"Mine Result: {r.json()}")

    logger.info("--- Simulation Step: Aggregate ---")
    r = requests.post("http://localhost:8000/aggregate_model")
    logger.info(f"Aggregate Result: {r.json()}")

    logger.info("--- Blockchain Status ---")
    r = requests.get("http://localhost:8000/blockchain_status")
    logger.info(f"Blockchain: {r.json()}")

finally:
    server_proc.terminate()
    client_proc.terminate()
    logger.info("--- Done ---")
