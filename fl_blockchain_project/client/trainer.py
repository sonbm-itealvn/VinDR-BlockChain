import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import hashlib
import json
import time
from typing import List, Dict, Any

from config import get_logger, DP_ENABLED, DP_MAX_GRAD_NORM

logger = get_logger("Trainer")

class FederatedClient:
    """Client thực hiện huấn luyện mô hình cục bộ (dùng cho offline simulation)."""
    def __init__(self, client_id: str, model_class, blockchain):
        self.client_id = client_id
        self.local_model = model_class()
        self.blockchain = blockchain
        # BCEWithLogitsLoss cho multi-label classification (thống nhất với fl_client.py)
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(self.local_model.parameters(), lr=0.0001)
        self.last_num_samples = 0

    def set_global_parameters(self, global_parameters: List[np.ndarray]):
        """Cập nhật mô hình cục bộ với trọng số từ server."""
        params_dict = zip(self.local_model.state_dict().keys(), global_parameters)
        state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        self.local_model.load_state_dict(state_dict)

    def train(self, train_loader, epochs: int = 1):
        """Huấn luyện mô hình trên dữ liệu cục bộ với Gradient Clipping."""
        self.local_model.train()
        total_samples = 0
        for epoch in range(epochs):
            for data, target in train_loader:
                self.optimizer.zero_grad()
                output = self.local_model(data)
                # Multi-label: target cần là float tensor
                if target.dtype != torch.float32:
                    # Chuyển single-label int tensor sang multi-label one-hot
                    num_classes = output.shape[1]
                    target_onehot = torch.zeros(target.size(0), num_classes)
                    target_onehot.scatter_(1, target.unsqueeze(1), 1.0)
                    target = target_onehot
                loss = self.criterion(output, target)
                loss.backward()
                
                # Gradient Clipping
                if DP_ENABLED:
                    torch.nn.utils.clip_grad_norm_(
                        self.local_model.parameters(), 
                        max_norm=DP_MAX_GRAD_NORM
                    )
                
                self.optimizer.step()
                total_samples += data.size(0)
                
        self.last_num_samples = total_samples
        logger.info(f"Client {self.client_id} hoàn thành huấn luyện cục bộ "
                    f"({total_samples} samples, {epochs} epochs).")

    def get_local_parameters(self) -> List[np.ndarray]:
        """Lấy trọng số mô hình sau khi huấn luyện."""
        return [val.cpu().detach().numpy() for val in self.local_model.state_dict().values()]

    def submit_to_blockchain(self, parameters: List[np.ndarray]) -> str:
        """Gửi hash của bản cập nhật mô hình lên Blockchain."""
        # 1. Tính hash cho bộ trọng số
        param_list = [p.tolist() for p in parameters]
        param_string = json.dumps(param_list, sort_keys=True)
        model_hash = hashlib.sha256(param_string.encode()).hexdigest()

        # 2. Tạo giao dịch trên Blockchain
        transaction = {
            'client_id': self.client_id,
            'model_hash': model_hash,
            'timestamp': str(time.time()),
        }
        self.blockchain.add_new_transaction(transaction)
        logger.info(f"Client {self.client_id} đã đẩy giao dịch lên Blockchain "
                    f"(hash: {model_hash[:16]}...).")
        return model_hash
