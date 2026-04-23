from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
from typing import List, Dict, Any, Optional
import hashlib
import json
import uvicorn

from models.detection_model import VinDrFasterRCNN
from server.aggregator import FederatedServer
from config import (
    get_logger, NUM_CLASSES, SERVER_HOST, SERVER_PORT,
    TLS_ENABLED, TLS_CERTFILE, TLS_KEYFILE,
    BLOCKCHAIN_MODE, GANACHE_URL, FL_AGGREGATION_STRATEGY, DP_LOCAL_ENABLED
)

logger = get_logger("FL-Server")

# Khởi tạo FastAPI app
app = FastAPI(title="VinDr-SpineXR Federated Server", version="4.0.0",
              description="Federated Learning Server with Local-DP clients and robust aggregation")

# ==================== Khởi tạo Blockchain ====================
def create_blockchain():
    """Tạo blockchain client dựa trên config (Ethereum hoặc SimpleBlockchain)."""
    if BLOCKCHAIN_MODE in {"ethereum_local", "ethereum_testnet", "consortium"}:
        try:
            from blockchain.ethereum_client import EthereumClient
            client = EthereumClient(provider_url=GANACHE_URL)
            logger.info(f"✅ Đang sử dụng blockchain mode={BLOCKCHAIN_MODE}")
            return client
        except Exception as e:
            logger.warning(f"Không thể kết nối Ethereum: {e}. Fallback sang SimpleBlockchain.")
    
    # Fallback: SimpleBlockchain (mô phỏng)
    from blockchain.blockchain_node import SimpleBlockchain
    logger.info("⚠️ Đang sử dụng SimpleBlockchain (mô phỏng in-memory)")
    return SimpleBlockchain()

blockchain = create_blockchain()
fl_server = FederatedServer(lambda: VinDrFasterRCNN(num_classes=NUM_CLASSES), blockchain)

# ==================== Pydantic Models ====================
class ModelUpdateRequest(BaseModel):
    client_id: str
    parameters: List[Any]
    model_hash: str
    num_samples: int = 1
    dp_noise_multiplier: float = 0.0
    privacy_epsilon: float = 0.0

class GlobalModelResponse(BaseModel):
    parameters: List[List[float]]
    round_number: int

class TransactionRequest(BaseModel):
    client_id: str
    model_hash: str

# ==================== Endpoints ====================

@app.get("/health")
async def health_check():
    is_ethereum = BLOCKCHAIN_MODE == "ethereum" and hasattr(blockchain, 'w3')
    return {
        "status": "Server is running",
        "num_classes": NUM_CLASSES,
        "round_number": fl_server.round_number,
        "blockchain_mode": "ethereum" if is_ethereum else "simple",
        "dp_local_enabled": DP_LOCAL_ENABLED,
        "aggregation_strategy": FL_AGGREGATION_STRATEGY,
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
    """Client gửi bản cập nhật mô hình. Server xác thực hash qua Blockchain."""
    try:
        parameters = [np.array(p) for p in update_request.parameters]
        success = fl_server.register_client_update(
            update_request.client_id,
            parameters,
            update_request.model_hash,
            num_samples=update_request.num_samples,
            dp_noise_multiplier=update_request.dp_noise_multiplier,
            privacy_epsilon=update_request.privacy_epsilon,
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
    """Đăng ký model hash lên blockchain (on-chain nếu dùng Ethereum)."""
    try:
        if hasattr(blockchain, 'register_model_update'):
            # Ethereum mode — on-chain transaction
            result = blockchain.register_model_update(
                tx_request.client_id, tx_request.model_hash
            )
            return {
                "status": "success",
                "message": "Transaction recorded on Ethereum blockchain",
                "block_number": result.get('block_number'),
                "tx_hash": result.get('tx_hash'),
            }
        else:
            # SimpleBlockchain mode
            transaction = {
                'client_id': tx_request.client_id,
                'model_hash': tx_request.model_hash,
                'timestamp': str(np.datetime64('now')),
            }
            blockchain.add_new_transaction(transaction)
            return {"status": "success", "message": "Transaction registered (simulated)"}
    except Exception as e:
        logger.error(f"Lỗi khi đăng ký transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/mine_block")
async def mine_new_block():
    """
    Đào block mới (SimpleBlockchain) hoặc complete round (Ethereum).
    Với Ethereum, mining được thực hiện tự động bởi Ganache.
    """
    try:
        if hasattr(blockchain, 'complete_round'):
            # Ethereum mode — complete FL round on-chain
            result = blockchain.complete_round()
            return {
                "status": "success",
                "message": "Round completed on Ethereum blockchain",
                "block_number": result.get('block_number'),
                "tx_hash": result.get('tx_hash'),
            }
        else:
            # SimpleBlockchain mode
            block_index = blockchain.mine()
            if block_index == -1:
                return {"status": "no_transactions"}
            return {
                "status": "success",
                "block_index": block_index,
                "chain_length": len(blockchain.chain),
            }
    except Exception as e:
        logger.error(f"Lỗi khi mine/complete round: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/aggregate_model")
async def aggregate_global_model():
    """Robust aggregation over locally privatized updates."""
    try:
        success = fl_server.aggregate()
        if not success:
            return {"status": "skipped", "message": "Không có bản cập nhật nào để tổng hợp."}
        return {
            "status": "success",
            "message": f"Global model aggregated ({FL_AGGREGATION_STRATEGY})",
            "round_number": fl_server.round_number,
            "rejected_updates": fl_server.rejected_updates,
        }
    except Exception as e:
        logger.error(f"Lỗi khi aggregate: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/blockchain_status")
async def get_blockchain_status():
    """Trạng thái blockchain hiện tại."""
    if hasattr(blockchain, 'get_chain_info'):
        # Ethereum mode
        info = blockchain.get_chain_info()
        return {
            "mode": "ethereum",
            "connected": info.get('connected'),
            "chain_id": info.get('chain_id'),
            "block_number": info.get('block_number'),
            "contract_address": info.get('contract_address'),
            "current_round": info.get('current_round'),
            "total_updates": info.get('total_updates'),
            "provider": info.get('provider'),
        }
    else:
        # SimpleBlockchain mode
        last_block = blockchain.last_block
        return {
            "mode": "simple",
            "chain_length": len(blockchain.chain),
            "pending_transactions": len(blockchain.unconfirmed_transactions),
            "last_block_hash": last_block.hash,
            "chain_valid": blockchain.is_valid_chain(),
        }

@app.get("/blockchain_updates")
async def get_blockchain_updates():
    """Lấy toàn bộ model updates đã ghi trên blockchain."""
    if hasattr(blockchain, 'get_all_updates'):
        updates = blockchain.get_all_updates()
        return {"mode": "ethereum", "updates": updates}
    else:
        return {"mode": "simple", "updates": blockchain.get_chain_data()}

if __name__ == "__main__":
    logger.info(f"Starting VinDr Federated Server on http://{SERVER_HOST}:{SERVER_PORT}")
    
    ssl_kwargs = {}
    if TLS_ENABLED:
        import os
        if os.path.exists(TLS_CERTFILE) and os.path.exists(TLS_KEYFILE):
            ssl_kwargs = {"ssl_certfile": TLS_CERTFILE, "ssl_keyfile": TLS_KEYFILE}
            logger.info(f"TLS enabled: cert={TLS_CERTFILE}")
        else:
            logger.warning("TLS cert/key files not found! Falling back to HTTP.")
    
    uvicorn.run(app, host=SERVER_HOST, port=SERVER_PORT, **ssl_kwargs)
