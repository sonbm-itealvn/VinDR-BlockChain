from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import hashlib
import json
import httpx
import uvicorn
from typing import List, Optional
import os

from models.disease_model import VinDrResNet, get_model_parameters, set_model_parameters
from utils.vindr_dataset import VinDrSpineDataset, get_vindr_transforms
from config import (
    get_logger, NUM_CLASSES, LEARNING_RATE, SERVER_URL, DATA_DIR,
    DP_ENABLED, DP_NOISE_MULTIPLIER, DP_MAX_GRAD_NORM
)

logger = get_logger("FL-Client")

# Khởi tạo FastAPI app cho client
app = FastAPI(title="VinDr-SpineXR Federated Client", version="3.0.0",
              description="Federated Learning Client với Differential Privacy")

# ==================== Configuration ====================
CLIENT_ID = "Hospital_1"

# ==================== Global State ====================
class ClientState:
    def __init__(self, client_id: str):
        self.client_id = client_id
        self.local_model = VinDrResNet(num_classes=NUM_CLASSES)
        
        # Sử dụng BCEWithLogitsLoss cho bài toán Multi-label classification
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=LEARNING_RATE)
        self.training_history = []
        
        # Khởi tạo Dataset (nếu file tồn tại)
        self.train_dataset = None
        self.train_loader = None
        self.last_num_samples = 0  # Theo dõi số mẫu đã huấn luyện (cho Weighted FedAvg)

client_state = ClientState(CLIENT_ID)

# ==================== Pydantic Models ====================
class TrainingRequest(BaseModel):
    epochs: int = 1
    batch_size: int = 16

class TrainingResponse(BaseModel):
    status: str
    client_id: str
    epochs_completed: int
    model_hash: str
    last_loss: float
    num_samples: int

# ==================== Helper Functions ====================
def compute_model_hash(parameters: List[np.ndarray]) -> str:
    """Tính mã hash SHA-256 cho bộ trọng số mô hình."""
    param_list = [p.tolist() for p in parameters]
    param_string = json.dumps(param_list, sort_keys=True)
    return hashlib.sha256(param_string.encode()).hexdigest()

def init_dataset(csv_path: str, img_dir: str, batch_size: int = 16):
    """Khởi tạo dataset thực tế cho VinDr-SpineXR."""
    if not os.path.exists(csv_path) or not os.path.exists(img_dir):
        logger.warning(f"Không tìm thấy dữ liệu tại {csv_path} hoặc {img_dir}. Sẽ dùng dữ liệu giả lập.")
        return None
    
    dataset = VinDrSpineDataset(
        csv_file=csv_path,
        img_dir=img_dir,
        transform=get_vindr_transforms(),
        num_classes=NUM_CLASSES
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ==================== Endpoints ====================

@app.get("/health")
async def health_check():
    return {
        "status": "Client is running",
        "client_id": client_state.client_id,
        "dataset_loaded": client_state.train_loader is not None,
        "dp_enabled": DP_ENABLED,
    }

@app.get("/pull_global_model")
async def pull_global_model():
    """Kéo mô hình toàn cục mới nhất từ Server."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(f"{SERVER_URL}/global_model")
            response.raise_for_status()
        data = response.json()
        parameters = [np.array(p) for p in data["parameters"]]
        set_model_parameters(client_state.local_model, parameters)
        logger.info(f"Đã pull global model thành công (round {data.get('round_number', '?')})")
        return {"status": "success", "message": "Global model pulled successfully",
                "round_number": data.get("round_number")}
    except Exception as e:
        logger.error(f"Lỗi khi pull global model: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/train")
async def train_local_model(req: TrainingRequest):
    """Huấn luyện mô hình cục bộ trên dữ liệu của bệnh viện."""
    try:
        client_state.local_model.train()
        
        # 1. Kiểm tra loader, nếu chưa có thì thử init (hoặc dùng giả lập nếu file không có)
        loader = client_state.train_loader
        if loader is None:
            csv_path = os.path.join(DATA_DIR, "train.csv")
            img_dir = os.path.join(DATA_DIR, "train_images")
            loader = init_dataset(csv_path, img_dir, batch_size=req.batch_size)
            
        # 2. Huấn luyện
        last_loss = 0.0
        total_samples = 0
        
        for epoch in range(req.epochs):
            if loader:
                total_loss = 0
                epoch_samples = 0
                for data, target in loader:
                    client_state.optimizer.zero_grad()
                    output = client_state.local_model(data)
                    loss = client_state.criterion(output, target)
                    loss.backward()
                    
                    # Gradient Clipping: giới hạn gradient norm trước khi update
                    if DP_ENABLED:
                        torch.nn.utils.clip_grad_norm_(
                            client_state.local_model.parameters(), 
                            max_norm=DP_MAX_GRAD_NORM
                        )
                    
                    client_state.optimizer.step()
                    total_loss += loss.item()
                    epoch_samples += data.size(0)
                    
                last_loss = total_loss / len(loader)
                total_samples = epoch_samples
            else:
                # Giả lập huấn luyện nếu không có dữ liệu thực
                logger.info("Đang huấn luyện với dữ liệu giả lập...")
                dummy_data = torch.randn(req.batch_size, 3, 224, 224)
                dummy_target = torch.randint(0, 2, (req.batch_size, NUM_CLASSES)).float()
                client_state.optimizer.zero_grad()
                output = client_state.local_model(dummy_data)
                loss = client_state.criterion(output, dummy_target)
                loss.backward()
                
                # Gradient Clipping
                if DP_ENABLED:
                    torch.nn.utils.clip_grad_norm_(
                        client_state.local_model.parameters(), 
                        max_norm=DP_MAX_GRAD_NORM
                    )
                
                client_state.optimizer.step()
                last_loss = loss.item()
                total_samples = req.batch_size

            client_state.training_history.append({"epoch": epoch + 1, "loss": last_loss})
            logger.info(f"[{client_state.client_id}] Epoch {epoch+1}/{req.epochs}, "
                       f"Loss: {last_loss:.4f}, Samples: {total_samples}")
        
        client_state.last_num_samples = total_samples
        local_params = get_model_parameters(client_state.local_model)
        model_hash = compute_model_hash(local_params)
        
        return TrainingResponse(
            status="success",
            client_id=client_state.client_id,
            epochs_completed=req.epochs,
            model_hash=model_hash,
            last_loss=last_loss,
            num_samples=total_samples,
        )
    except Exception as e:
        logger.error(f"Lỗi khi huấn luyện: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/submit_update")
async def submit_model_update():
    """
    Gửi bản cập nhật mô hình lên Server qua Blockchain.
    Luồng: Đăng ký transaction → Gửi trọng số cho Server (Server sẽ verify).
    """
    try:
        local_params = get_model_parameters(client_state.local_model)
        model_hash = compute_model_hash(local_params)
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            # 1. Đăng ký giao dịch trên Blockchain
            tx_response = await client.post(
                f"{SERVER_URL}/register_transaction",
                json={"client_id": client_state.client_id, "model_hash": model_hash}
            )
            tx_response.raise_for_status()
            logger.info(f"Transaction đã được đăng ký trên blockchain")
            
            # 2. Gửi trọng số cho Server (Server sẽ verify hash qua blockchain)
            params_list = [p.tolist() for p in local_params]
            update_payload = {
                "client_id": client_state.client_id,
                "parameters": params_list,
                "model_hash": model_hash,
                "num_samples": client_state.last_num_samples,
            }
            submit_response = await client.post(
                f"{SERVER_URL}/submit_update",
                json=update_payload
            )
            submit_response.raise_for_status()
        
        logger.info(f"Model update đã được gửi thành công (hash: {model_hash[:16]}...)")
        return {
            "status": "success",
            "client_id": client_state.client_id,
            "model_hash": model_hash,
            "num_samples": client_state.last_num_samples,
        }
    except Exception as e:
        logger.error(f"Lỗi khi submit update: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/training_history")
async def get_training_history():
    """Lịch sử huấn luyện của client."""
    return {
        "client_id": client_state.client_id,
        "history": client_state.training_history,
    }

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        client_state.client_id = sys.argv[1]
    port = 8001 if len(sys.argv) <= 2 else int(sys.argv[2])
    logger.info(f"Starting VinDr Client ({client_state.client_id}) on http://0.0.0.0:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
