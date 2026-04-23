import torch
import torch.optim as optim
import numpy as np
import hashlib
import json
import time
from typing import List, Dict, Any

from config import (
    get_logger,
    DP_ENABLED,
    DP_MAX_GRAD_NORM,
    DP_LOCAL_ENABLED,
    DP_NOISE_MULTIPLIER,
    DP_ADAPTIVE_ENABLED,
    DP_ADAPTIVE_MIN_MULTIPLIER,
    DP_ADAPTIVE_MAX_MULTIPLIER,
    DP_ADAPTIVE_WARMUP_ROUNDS,
    DP_ACCOUNTANT_DELTA,
)

logger = get_logger("Trainer")


class FederatedClient:
    """Client thực hiện huấn luyện mô hình cục bộ (dùng cho offline simulation)."""
    def __init__(self, client_id: str, model_class, blockchain):
        self.client_id = client_id
        self.local_model = model_class()
        self.blockchain = blockchain
        self.optimizer = optim.SGD(self.local_model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
        self.last_num_samples = 0
        self.current_round = 0
        self.last_noise_multiplier = 0.0
        self.last_privacy_epsilon = 0.0

    def set_global_parameters(self, global_parameters: List[np.ndarray]):
        """Cập nhật mô hình cục bộ với trọng số từ server."""
        params_dict = zip(self.local_model.state_dict().keys(), global_parameters)
        state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
        self.local_model.load_state_dict(state_dict)

    def train(self, train_loader, epochs: int = 1):
        """Huấn luyện mô hình detection cục bộ với Faster R-CNN loss dict."""
        self.local_model.train()
        total_samples = 0
        for epoch in range(epochs):
            for data, target in train_loader:
                images = self._to_image_list(data)
                targets = self._to_detection_targets(target, images)
                self.optimizer.zero_grad()
                loss_dict = self.local_model(images, targets)
                loss = sum(loss for loss in loss_dict.values())
                loss.backward()
                
                # Gradient Clipping
                if DP_ENABLED:
                    torch.nn.utils.clip_grad_norm_(
                        self.local_model.parameters(), 
                        max_norm=DP_MAX_GRAD_NORM
                    )
                
                self.optimizer.step()
                total_samples += len(images)
                
        self.last_num_samples = total_samples
        logger.info(f"Client {self.client_id} hoàn thành huấn luyện cục bộ "
                    f"({total_samples} samples, {epochs} epochs).")
        self.current_round += 1

    @staticmethod
    def _to_image_list(data):
        if isinstance(data, torch.Tensor):
            return [img for img in data]
        if isinstance(data, (list, tuple)):
            return list(data)
        raise TypeError("Unsupported image batch type for detection training.")

    @staticmethod
    def _to_detection_targets(target_batch, images):
        # Expected format: list[dict] from detection collate_fn.
        if isinstance(target_batch, list) and target_batch and isinstance(target_batch[0], dict):
            return target_batch
        if isinstance(target_batch, tuple) and target_batch and isinstance(target_batch[0], dict):
            return list(target_batch)

        # Fallback for tensor labels: create one full-image bbox per sample.
        if isinstance(target_batch, torch.Tensor):
            converted = []
            for i, img in enumerate(images):
                _, h, w = img.shape
                label = int(torch.argmax(target_batch[i]).item()) + 1 if target_batch[i].numel() > 0 else 1
                boxes = torch.tensor([[0.0, 0.0, float(w - 1), float(h - 1)]], dtype=torch.float32)
                labels = torch.tensor([label], dtype=torch.int64)
                converted.append({
                    "boxes": boxes,
                    "labels": labels,
                    "image_id": torch.tensor([i]),
                    "area": torch.tensor([float((w - 1) * (h - 1))], dtype=torch.float32),
                    "iscrowd": torch.zeros((1,), dtype=torch.int64),
                })
            return converted

        raise TypeError("Unsupported target batch format for detection training.")

    def _current_noise_multiplier(self) -> float:
        if not (DP_ENABLED and DP_LOCAL_ENABLED):
            return 0.0
        if not DP_ADAPTIVE_ENABLED:
            return DP_NOISE_MULTIPLIER
        progress = min(1.0, self.current_round / max(1, DP_ADAPTIVE_WARMUP_ROUNDS))
        return DP_ADAPTIVE_MIN_MULTIPLIER + progress * (DP_ADAPTIVE_MAX_MULTIPLIER - DP_ADAPTIVE_MIN_MULTIPLIER)

    def _apply_local_dp(self, parameters: List[np.ndarray]) -> List[np.ndarray]:
        noise_multiplier = self._current_noise_multiplier()
        self.last_noise_multiplier = noise_multiplier
        if noise_multiplier <= 0.0:
            self.last_privacy_epsilon = 0.0
            return parameters
        noise_scale = noise_multiplier * DP_MAX_GRAD_NORM
        noisy_parameters = []
        for p in parameters:
            noise = np.random.normal(0.0, noise_scale, size=p.shape).astype(p.dtype)
            noisy_parameters.append(p + noise)

        # Approximate epsilon for reporting (not a strict accountant).
        sampling_rate = min(1.0, self.last_num_samples / max(1, self.last_num_samples))
        self.last_privacy_epsilon = float((np.sqrt(max(1, self.current_round)) * sampling_rate) / (noise_multiplier + 1e-12))
        logger.info(
            f"Client {self.client_id}: local DP applied "
            f"(noise_multiplier={noise_multiplier:.4f}, epsilon~{self.last_privacy_epsilon:.4f}, delta={DP_ACCOUNTANT_DELTA})"
        )
        return noisy_parameters

    def get_local_parameters(self) -> List[np.ndarray]:
        parameters = [val.cpu().detach().numpy() for val in self.local_model.state_dict().values()]
        return self._apply_local_dp(parameters)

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
