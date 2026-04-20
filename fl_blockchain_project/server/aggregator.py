import torch
import numpy as np
from typing import List, Dict, Any, Callable, Optional
import hashlib
import json

from config import get_logger, DP_ENABLED, DP_NOISE_MULTIPLIER, DP_MAX_GRAD_NORM

logger = get_logger("Aggregator")

class FederatedServer:
    """Server thực hiện tổng hợp mô hình toàn cục với Differential Privacy."""
    def __init__(self, model_factory: Callable[[], torch.nn.Module], blockchain):
        """
        model_factory: Hàm tạo ra instance của mô hình (để linh hoạt số lượng lớp).
        """
        self.global_model = model_factory()
        self.blockchain = blockchain
        self.client_updates: List[Dict[str, Any]] = []  # Lưu cả metadata (num_samples)
        self.round_number = 0

    def get_global_parameters(self) -> List[np.ndarray]:
        """Lấy trọng số mô hình toàn cục."""
        return [val.cpu().detach().numpy() for val in self.global_model.state_dict().values()]

    def register_client_update(self, client_id: str, parameters: List[np.ndarray], 
                                model_hash: str, num_samples: int = 1) -> bool:
        """
        Đăng ký bản cập nhật mô hình từ client sau khi xác thực qua Blockchain.
        
        Args:
            client_id: ID của client
            parameters: Trọng số mô hình
            model_hash: Hash SHA-256 của trọng số
            num_samples: Số lượng mẫu dữ liệu client đã sử dụng (cho weighted FedAvg)
        """
        # 1. Xác thực hash trọng số
        computed_hash = self.compute_parameters_hash(parameters)
        if computed_hash != model_hash:
            logger.error(f"Hash không khớp cho client {client_id}. "
                        f"Expected: {model_hash[:16]}..., Got: {computed_hash[:16]}...")
            return False

        # 2. Xác thực trên Blockchain
        if self.blockchain.verify_model_update(client_id, model_hash):
            # 3. Gradient Clipping: giới hạn norm của mỗi layer để chống poisoning
            clipped_params = self._clip_model_update(parameters)
            
            self.client_updates.append({
                "client_id": client_id,
                "parameters": clipped_params,
                "num_samples": num_samples,
            })
            logger.info(f"Xác thực thành công bản cập nhật từ client {client_id} "
                       f"(num_samples={num_samples})")
            return True
        else:
            logger.warning(f"Bản cập nhật từ client {client_id} chưa được ghi nhận trên Blockchain!")
            return False

    def _clip_model_update(self, parameters: List[np.ndarray]) -> List[np.ndarray]:
        """
        Gradient Clipping: Giới hạn L2-norm của model update để chống Byzantine/poisoning attack.
        Nếu norm > DP_MAX_GRAD_NORM, scale toàn bộ trọng số xuống.
        """
        if not DP_ENABLED:
            return parameters
        
        # Tính tổng L2-norm của tất cả các layer
        total_norm = np.sqrt(sum(np.sum(p ** 2) for p in parameters))
        
        if total_norm > DP_MAX_GRAD_NORM:
            clip_factor = DP_MAX_GRAD_NORM / (total_norm + 1e-8)
            clipped = [p * clip_factor for p in parameters]
            logger.info(f"Gradient clipped: norm {total_norm:.4f} → {DP_MAX_GRAD_NORM}")
            return clipped
        
        return parameters

    def _add_dp_noise(self, parameters: List[np.ndarray]) -> List[np.ndarray]:
        """
        Differential Privacy: Thêm Gaussian noise vào trọng số sau khi aggregation.
        Theo cơ chế Gaussian mechanism: noise ~ N(0, σ² * S²)
        trong đó S = sensitivity (DP_MAX_GRAD_NORM), σ = DP_NOISE_MULTIPLIER.
        """
        if not DP_ENABLED:
            return parameters
        
        noisy_params = []
        noise_scale = DP_NOISE_MULTIPLIER * DP_MAX_GRAD_NORM
        
        for p in parameters:
            noise = np.random.normal(0, noise_scale, size=p.shape).astype(p.dtype)
            noisy_params.append(p + noise)
        
        logger.info(f"Differential Privacy: Đã thêm Gaussian noise (σ={noise_scale:.6f})")
        return noisy_params

    def aggregate(self) -> bool:
        """
        Thực hiện thuật toán Weighted FedAvg với Differential Privacy.
        
        Weighted FedAvg: w_global = Σ(n_k / N) * w_k
        trong đó n_k = số mẫu của client k, N = tổng số mẫu tất cả clients.
        """
        if not self.client_updates:
            logger.warning("Không có bản cập nhật nào để tổng hợp.")
            return False

        # 1. Tính tổng số mẫu
        total_samples = sum(update["num_samples"] for update in self.client_updates)
        
        if total_samples == 0:
            logger.error("Tổng số mẫu = 0, không thể tính weighted average.")
            return False

        # 2. Weighted FedAvg
        num_layers = len(self.client_updates[0]["parameters"])
        new_parameters = [np.zeros_like(self.client_updates[0]["parameters"][i]) 
                         for i in range(num_layers)]
        
        for update in self.client_updates:
            weight = update["num_samples"] / total_samples
            for i, param in enumerate(update["parameters"]):
                new_parameters[i] += weight * param
        
        weights_str = ["{:.2f}".format(u["num_samples"]/total_samples) for u in self.client_updates]
        logger.info(f"Weighted FedAvg: {len(self.client_updates)} clients, "
                    f"tổng {total_samples} samples (weights: {weights_str})")

        # 3. Thêm Differential Privacy noise
        new_parameters = self._add_dp_noise(new_parameters)

        # 4. Cập nhật mô hình toàn cục
        new_state_dict = {}
        for (name, _), new_weight in zip(self.global_model.state_dict().items(), new_parameters):
            new_state_dict[name] = torch.tensor(new_weight, dtype=torch.float32)
        
        self.global_model.load_state_dict(new_state_dict)
        self.client_updates = []
        self.round_number += 1
        logger.info(f"Đã hoàn thành tổng hợp mô hình toàn cục (Round {self.round_number}).")
        return True

    @staticmethod
    def compute_parameters_hash(parameters: List[np.ndarray]) -> str:
        """Tính mã hash SHA-256 cho bộ trọng số mô hình."""
        param_list = [p.tolist() for p in parameters]
        param_string = json.dumps(param_list, sort_keys=True)
        return hashlib.sha256(param_string.encode()).hexdigest()
