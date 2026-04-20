from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
from typing import List, Dict, Any, Optional
import hashlib
import json
import uvicorn

from models.disease_model import VinDrResNet, get_model_parameters, set_model_parameters
from blockchain.blockchain_node import SimpleBlockchain
from server.aggregator import FederatedServer
from config import (
    get_logger, NUM_CLASSES, SERVER_HOST, SERVER_PORT,
    TLS_ENABLED, TLS_CERTFILE, TLS_KEYFILE
)

logger = get_logger("FL-Server")

# Khởi tạo FastAPI app
app = FastAPI(title="VinDr-SpineXR Federated Server", version="3.0.0",
              description="Federated Learning Server với Blockchain verification và Differential Privacy")

# Khởi tạo các thành phần chính cho VinDr-SpineXR
blockchain = SimpleBlockchain()
fl_server = FederatedServer(lambda: VinDrResNet(num_classes=NUM_CLASSES), blockchain)

# ==================== Pydantic Models ====================
class ModelUpdateRequest(BaseModel):
    client_id: str
    parameters: List[List[float]]
    model_hash: str
    num_samples: int = 1  # Số mẫu dữ liệu client đã huấn luyện (cho Weighted FedAvg)

class GlobalModelResponse(BaseModel):
    parameters: List[List[float]]
    round_number: int

class TransactionRequest(BaseModel):
    client_id: str
    model_hash: str

# ==================== Endpoints ====================

@app.get("/health")
async def health_check():
    return {
        "status": "Server is running",
        "num_classes": NUM_CLASSES,
        "round_number": fl_server.round_number,
        "dp_enabled": True,
        "tls_enabled": TLS_ENABLED,
    }

@app.get("/global_model")
async def get_global_model():
    """Client gọi endpoint này để lấy mô hình toàn cục mới nhất."""
    params = fl_server.get_global_parameters()
    params_list = [p.tolist() for p in params]
    return GlobalModelResponse(
        parameters=params_list,
        round_number=fl_server.round_number
    )

@app.post("/submit_update")
async def submit_model_update(update_request: ModelUpdateRequest):
    """
    Client gửi bản cập nhật mô hình sau khi huấn luyện cục bộ.
    Server sẽ xác thực hash qua Blockchain trước khi chấp nhận.
    """
    try:
        parameters = [np.array(p) for p in update_request.parameters]
        success = fl_server.register_client_update(
            update_request.client_id,
            parameters,
            update_request.model_hash,
            num_samples=update_request.num_samples,
        )
        if not success:
            raise HTTPException(status_code=400, detail="Model update verification failed")
        return {
            "status": "success",
            "message": f"Model update from {update_request.client_id} registered successfully",
            "pending_updates": len(fl_server.client_updates),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Lỗi khi xử lý submit_update: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/register_transaction")
async def register_blockchain_transaction(tx_request: TransactionRequest):
    """Đăng ký giao dịch mới trên Blockchain (hash của model update)."""
    try:
        transaction = {
            'client_id': tx_request.client_id,
            'model_hash': tx_request.model_hash,
            'timestamp': str(np.datetime64('now')),
        }
        blockchain.add_new_transaction(transaction)
        return {"status": "success", "message": "Transaction registered on blockchain"}
    except Exception as e:
        logger.error(f"Lỗi khi đăng ký transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/mine_block")
async def mine_new_block():
    """Đào block mới, xác nhận các giao dịch pending."""
    try:
        block_index = blockchain.mine()
        if block_index == -1:
            return {"status": "no_transactions", "message": "Không có giao dịch nào để đào."}
        return {
            "status": "success",
            "block_index": block_index,
            "chain_length": len(blockchain.chain),
        }
    except Exception as e:
        logger.error(f"Lỗi khi mine block: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/aggregate_model")
async def aggregate_global_model():
    """Thực hiện Weighted FedAvg + Differential Privacy để tổng hợp mô hình toàn cục."""
    try:
        success = fl_server.aggregate()
        if not success:
            return {"status": "skipped", "message": "Không có bản cập nhật nào để tổng hợp."}
        return {
            "status": "success",
            "message": "Global model aggregated successfully (Weighted FedAvg + DP)",
            "round_number": fl_server.round_number,
        }
    except Exception as e:
        logger.error(f"Lỗi khi aggregate: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/blockchain_status")
async def get_blockchain_status():
    """Trạng thái blockchain hiện tại."""
    last_block = blockchain.last_block
    is_valid = blockchain.is_valid_chain()
    return {
        "chain_length": len(blockchain.chain),
        "pending_transactions": len(blockchain.unconfirmed_transactions),
        "last_block_hash": last_block.hash,
        "chain_valid": is_valid,
    }

@app.get("/blockchain_chain")
async def get_blockchain_chain():
    """Xuất toàn bộ dữ liệu chuỗi blockchain."""
    return {"chain": blockchain.get_chain_data()}

if __name__ == "__main__":
    logger.info(f"Starting VinDr Federated Server on http://{SERVER_HOST}:{SERVER_PORT}")
    
    # Hỗ trợ TLS/HTTPS nếu được cấu hình
    ssl_kwargs = {}
    if TLS_ENABLED:
        import os
        if os.path.exists(TLS_CERTFILE) and os.path.exists(TLS_KEYFILE):
            ssl_kwargs = {"ssl_certfile": TLS_CERTFILE, "ssl_keyfile": TLS_KEYFILE}
            logger.info(f"TLS enabled: cert={TLS_CERTFILE}, key={TLS_KEYFILE}")
        else:
            logger.warning(f"TLS cert/key files not found! Falling back to HTTP.")
    
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, **ssl_kwargs)
