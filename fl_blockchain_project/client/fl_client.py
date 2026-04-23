from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import hashlib
import json
import httpx
import uvicorn
from typing import List, Optional
import os

from models.detection_model import VinDrFasterRCNN, get_model_parameters, set_model_parameters
from utils.vindr_detection_dataset import (
    VinDrSpineDetectionDataset,
    get_vindr_detection_transforms,
    detection_collate_fn,
)
from config import (
    get_logger, NUM_CLASSES, LEARNING_RATE, SERVER_URL, DATA_DIR,
    DP_ENABLED, DP_NOISE_MULTIPLIER, DP_MAX_GRAD_NORM, DP_LOCAL_ENABLED,
    DP_ADAPTIVE_ENABLED, DP_ADAPTIVE_MIN_MULTIPLIER, DP_ADAPTIVE_MAX_MULTIPLIER,
    DP_ADAPTIVE_WARMUP_ROUNDS, DP_ACCOUNTANT_DELTA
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
        self.local_model = VinDrFasterRCNN(num_classes=NUM_CLASSES)
        self.optimizer = optim.SGD(self.local_model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
        self.training_history = []
        
        # Khởi tạo Dataset (nếu file tồn tại)
        self.train_dataset = None
        self.train_loader = None
        self.last_num_samples = 0  # Theo dõi số mẫu đã huấn luyện (cho Weighted FedAvg)
        self.current_round = 0
        self.last_noise_multiplier = 0.0
        self.last_privacy_epsilon = 0.0
        self.last_private_params: Optional[List[np.ndarray]] = None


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
    dp_noise_multiplier: float
    privacy_epsilon: float

# ==================== Helper Functions ====================
def compute_model_hash(parameters: List[np.ndarray]) -> str:
    """Tính mã hash SHA-256 cho bộ trọng số mô hình."""
    param_list = [p.tolist() for p in parameters]
    param_string = json.dumps(param_list, sort_keys=True)
    return hashlib.sha256(param_string.encode()).hexdigest()

def init_dataset(csv_path: str, img_dir: str, batch_size: int = 16):
    """Khởi tạo detection dataset thực tế cho VinDr-SpineXR."""
    if not os.path.exists(csv_path) or not os.path.exists(img_dir):
        logger.warning(f"Không tìm thấy dữ liệu tại {csv_path} hoặc {img_dir}. Sẽ dùng dữ liệu giả lập.")
        return None
    
    checksum_path = os.path.join(DATA_DIR, "SHA256SUMS.txt")
    dataset = VinDrSpineDetectionDataset(
        annotation_file=csv_path,
        image_dir=img_dir,
        transform=get_vindr_detection_transforms(),
        num_classes=NUM_CLASSES
    )
    if os.path.exists(checksum_path):
        logger.info(f"Detected checksum manifest: {checksum_path}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=detection_collate_fn)


def current_noise_multiplier() -> float:
    if not (DP_ENABLED and DP_LOCAL_ENABLED):
        return 0.0
    if not DP_ADAPTIVE_ENABLED:
        return DP_NOISE_MULTIPLIER
    progress = min(1.0, client_state.current_round / max(1, DP_ADAPTIVE_WARMUP_ROUNDS))
    return DP_ADAPTIVE_MIN_MULTIPLIER + progress * (DP_ADAPTIVE_MAX_MULTIPLIER - DP_ADAPTIVE_MIN_MULTIPLIER)


def apply_local_dp(parameters: List[np.ndarray]) -> List[np.ndarray]:
    noise_multiplier = current_noise_multiplier()
    client_state.last_noise_multiplier = noise_multiplier
    if noise_multiplier <= 0.0:
        client_state.last_privacy_epsilon = 0.0
        return parameters
    noise_scale = noise_multiplier * DP_MAX_GRAD_NORM
    private_params = []
    for p in parameters:
        noise = np.random.normal(0.0, noise_scale, size=p.shape).astype(p.dtype)
        private_params.append(p + noise)
    # approximate epsilon to track privacy-utility tradeoff per round
    client_state.last_privacy_epsilon = float(np.sqrt(max(1, client_state.current_round)) / (noise_multiplier + 1e-12))
    logger.info(
        f"[{client_state.client_id}] Local DP applied "
        f"(noise_multiplier={noise_multiplier:.4f}, epsilon~{client_state.last_privacy_epsilon:.4f}, delta={DP_ACCOUNTANT_DELTA})"
    )
    return private_params


def to_detection_targets(target_batch, images):
    if isinstance(target_batch, list) and target_batch and isinstance(target_batch[0], dict):
        return target_batch
    if isinstance(target_batch, tuple) and target_batch and isinstance(target_batch[0], dict):
        return list(target_batch)
    if isinstance(target_batch, torch.Tensor):
        converted = []
        for i, img in enumerate(images):
            _, h, w = img.shape
            label = int(torch.argmax(target_batch[i]).item()) + 1 if target_batch[i].numel() > 0 else 1
            converted.append({
                "boxes": torch.tensor([[0.0, 0.0, float(w - 1), float(h - 1)]], dtype=torch.float32),
                "labels": torch.tensor([label], dtype=torch.int64),
                "image_id": torch.tensor([i]),
                "area": torch.tensor([float((w - 1) * (h - 1))], dtype=torch.float32),
                "iscrowd": torch.zeros((1,), dtype=torch.int64),
            })
        return converted
    raise TypeError("Unsupported target format for detection.")

# ==================== Endpoints ====================

@app.get("/health")
async def health_check():
    return {
        "status": "Client is running",
        "client_id": client_state.client_id,
        "dataset_loaded": client_state.train_loader is not None,
        "dp_enabled": DP_ENABLED and DP_LOCAL_ENABLED,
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
            csv_path = os.path.join(DATA_DIR, "annotations", "train.csv")
            if not os.path.exists(csv_path):
                csv_path = os.path.join(DATA_DIR, "train.csv")
            img_dir = os.path.join(DATA_DIR, "train_images")
            loader = init_dataset(csv_path, img_dir, batch_size=req.batch_size)
            
        # 2. Huấn luyện detection
        last_loss = 0.0
        total_samples = 0
        
        for epoch in range(req.epochs):
            if loader:
                total_loss = 0
                epoch_samples = 0
                for data, target in loader:
                    images = data if isinstance(data, list) else [img for img in data]
                    targets = to_detection_targets(target, images)
                    client_state.optimizer.zero_grad()
                    loss_dict = client_state.local_model(images, targets)
                    loss = sum(v for v in loss_dict.values())
                    loss.backward()
                    
                    # Gradient Clipping: giới hạn gradient norm trước khi update
                    if DP_ENABLED:
                        torch.nn.utils.clip_grad_norm_(
                            client_state.local_model.parameters(), 
                            max_norm=DP_MAX_GRAD_NORM
                        )
                    
                    client_state.optimizer.step()
                    total_loss += loss.item()
                    epoch_samples += len(images)
                    
                last_loss = total_loss / len(loader)
                total_samples = epoch_samples
            else:
                # Giả lập huấn luyện nếu không có dữ liệu thực
                logger.info("Đang huấn luyện với dữ liệu giả lập...")
                dummy_data = [torch.randn(3, 224, 224) for _ in range(req.batch_size)]
                dummy_target = []
                for i in range(req.batch_size):
                    dummy_target.append({
                        "boxes": torch.tensor([[10.0, 10.0, 200.0, 200.0]], dtype=torch.float32),
                        "labels": torch.tensor([1], dtype=torch.int64),
                        "image_id": torch.tensor([i]),
                        "area": torch.tensor([190.0 * 190.0], dtype=torch.float32),
                        "iscrowd": torch.zeros((1,), dtype=torch.int64),
                    })
                client_state.optimizer.zero_grad()
                loss_dict = client_state.local_model(dummy_data, dummy_target)
                loss = sum(v for v in loss_dict.values())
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
        client_state.current_round += 1
        local_params = get_model_parameters(client_state.local_model)
        client_state.last_private_params = apply_local_dp(local_params)
        model_hash = compute_model_hash(client_state.last_private_params)
        
        return TrainingResponse(
            status="success",
            client_id=client_state.client_id,
            epochs_completed=req.epochs,
            model_hash=model_hash,
            last_loss=last_loss,
            num_samples=total_samples,
            dp_noise_multiplier=client_state.last_noise_multiplier,
            privacy_epsilon=client_state.last_privacy_epsilon,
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
        local_params = client_state.last_private_params
        if local_params is None:
            local_params = apply_local_dp(get_model_parameters(client_state.local_model))
            client_state.last_private_params = local_params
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
                "dp_noise_multiplier": client_state.last_noise_multiplier,
                "privacy_epsilon": client_state.last_privacy_epsilon,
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
            "dp_noise_multiplier": client_state.last_noise_multiplier,
            "privacy_epsilon": client_state.last_privacy_epsilon,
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
