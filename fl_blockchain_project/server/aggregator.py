import torch
import numpy as np
from typing import List, Dict, Any, Callable, Optional
import hashlib
import json

from config import (
    get_logger,
    DP_ENABLED,
    DP_MAX_GRAD_NORM,
    FL_AGGREGATION_STRATEGY,
    ROBUST_FILTER_ENABLED,
    ROBUST_FILTER_METHOD,
    ROBUST_TRIM_RATIO,
    ROBUST_COSINE_THRESHOLD,
    FEDPROX_MU,
    SCAFFOLD_STEP_SIZE,
    DECOUPLE_BACKBONE_PREFIX,
    DECOUPLE_HEAD_PREFIX,
)

logger = get_logger("Aggregator")

class FederatedServer:
    """Server thực hiện tổng hợp mô hình toàn cục với robust aggregation."""
    def __init__(self, model_factory: Callable[[], torch.nn.Module], blockchain):
        self.global_model = model_factory()
        self.blockchain = blockchain
        self.parameter_names = list(self.global_model.state_dict().keys())
        self.client_updates: List[Dict[str, Any]] = []
        self.rejected_updates: List[Dict[str, Any]] = []
        self.round_number = 0

    def get_global_parameters(self) -> List[np.ndarray]:
        return [val.cpu().detach().numpy() for val in self.global_model.state_dict().values()]

    def register_client_update(
        self,
        client_id: str,
        parameters: List[np.ndarray],
        model_hash: str,
        num_samples: int = 1,
        dp_noise_multiplier: float = 0.0,
        privacy_epsilon: float = 0.0,
    ) -> bool:
        computed_hash = self.compute_parameters_hash(parameters)
        if computed_hash != model_hash:
            logger.error(
                f"Hash không khớp cho client {client_id}. "
                f"Expected: {model_hash[:16]}..., Got: {computed_hash[:16]}..."
            )
            return False

        if self.blockchain.verify_model_update(client_id, model_hash):
            clipped_params = self._clip_model_update(parameters)
            self.client_updates.append({
                "client_id": client_id,
                "parameters": clipped_params,
                "num_samples": num_samples,
                "dp_noise_multiplier": float(dp_noise_multiplier),
                "privacy_epsilon": float(privacy_epsilon),
            })
            logger.info(
                f"Xác thực thành công bản cập nhật từ client {client_id} "
                f"(num_samples={num_samples}, epsilon={privacy_epsilon:.4f})"
            )
            return True
        logger.warning(f"Bản cập nhật từ client {client_id} chưa được ghi nhận trên Blockchain!")
        return False

    def _clip_model_update(self, parameters: List[np.ndarray]) -> List[np.ndarray]:
        if not DP_ENABLED:
            return parameters

        total_norm = np.sqrt(sum(np.sum(p ** 2) for p in parameters))
        if total_norm > DP_MAX_GRAD_NORM:
            clip_factor = DP_MAX_GRAD_NORM / (total_norm + 1e-8)
            clipped = [p * clip_factor for p in parameters]
            logger.info(f"Gradient clipped: norm {total_norm:.4f} → {DP_MAX_GRAD_NORM}")
            return clipped
        return parameters

    @staticmethod
    def _flatten_parameters(parameters: List[np.ndarray]) -> np.ndarray:
        return np.concatenate([p.reshape(-1) for p in parameters])

    def _robust_filter_updates(self) -> List[Dict[str, Any]]:
        if not self.client_updates or not ROBUST_FILTER_ENABLED:
            return self.client_updates

        updates = self.client_updates
        vectors = [self._flatten_parameters(u["parameters"]) for u in updates]
        accepted_mask = [True] * len(updates)

        if ROBUST_FILTER_METHOD == "trimmed_mean":
            norms = np.array([np.linalg.norm(v) for v in vectors], dtype=np.float64)
            order = np.argsort(norms)
            trim_each_side = int(len(order) * ROBUST_TRIM_RATIO)
            rejected = set(order[:trim_each_side].tolist() + order[-trim_each_side:].tolist())
            accepted_mask = [i not in rejected for i in range(len(updates))]
        elif ROBUST_FILTER_METHOD == "krum" and len(updates) >= 3:
            distances = np.zeros((len(vectors), len(vectors)), dtype=np.float64)
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    d = np.linalg.norm(vectors[i] - vectors[j])
                    distances[i, j] = d
                    distances[j, i] = d
            scores = []
            nb_count = max(1, len(vectors) - 2)
            for i in range(len(vectors)):
                sorted_row = np.sort(distances[i][distances[i] > 0])
                scores.append(np.sum(sorted_row[:nb_count]))
            best_idx = int(np.argmin(scores))
            accepted_mask = [i == best_idx for i in range(len(updates))]
        else:
            center = np.mean(np.stack(vectors, axis=0), axis=0)
            center_norm = np.linalg.norm(center) + 1e-12
            for i, v in enumerate(vectors):
                cos_dist = 1.0 - float(np.dot(v, center) / ((np.linalg.norm(v) + 1e-12) * center_norm))
                if cos_dist > ROBUST_COSINE_THRESHOLD:
                    accepted_mask[i] = False

        filtered: List[Dict[str, Any]] = []
        self.rejected_updates = []
        for keep, update in zip(accepted_mask, updates):
            if keep:
                filtered.append(update)
                if hasattr(self.blockchain, "mark_update_verified_by_hash"):
                    self.blockchain.mark_update_verified_by_hash(update["client_id"], self.compute_parameters_hash(update["parameters"]))
            else:
                reason = f"rejected_by_{ROBUST_FILTER_METHOD}"
                self.rejected_updates.append({
                    "client_id": update["client_id"],
                    "reason": reason,
                })
                logger.warning(f"Loại bỏ update của {update['client_id']} ({reason})")
        if not filtered:
            logger.warning("Robust filter đã loại bỏ toàn bộ updates, fallback dùng tập gốc.")
            return updates
        return filtered

    def _weighted_average(self, updates: List[Dict[str, Any]]) -> List[np.ndarray]:
        total_samples = max(1, sum(update["num_samples"] for update in updates))
        num_layers = len(updates[0]["parameters"])
        new_parameters = [np.zeros_like(updates[0]["parameters"][i]) for i in range(num_layers)]
        for update in updates:
            weight = update["num_samples"] / total_samples
            for i, param in enumerate(update["parameters"]):
                new_parameters[i] += weight * param
        return new_parameters

    def _aggregate_trimmed_mean(self, updates: List[Dict[str, Any]]) -> List[np.ndarray]:
        num_layers = len(updates[0]["parameters"])
        result = []
        trim_each_side = int(len(updates) * ROBUST_TRIM_RATIO)
        for i in range(num_layers):
            stacked = np.stack([u["parameters"][i] for u in updates], axis=0)
            if trim_each_side > 0 and stacked.shape[0] > 2 * trim_each_side:
                stacked = np.sort(stacked, axis=0)[trim_each_side:-trim_each_side]
            result.append(np.mean(stacked, axis=0))
        return result

    def _aggregate_decoupled(self, updates: List[Dict[str, Any]]) -> List[np.ndarray]:
        global_parameters = self.get_global_parameters()
        weighted = self._weighted_average(updates)
        for i, name in enumerate(self.parameter_names):
            if name.startswith(DECOUPLE_HEAD_PREFIX):
                weighted[i] = 0.5 * weighted[i] + 0.5 * global_parameters[i]
            elif name.startswith(DECOUPLE_BACKBONE_PREFIX):
                weighted[i] = 0.8 * weighted[i] + 0.2 * global_parameters[i]
        return weighted

    def _aggregate_by_strategy(self, updates: List[Dict[str, Any]]) -> List[np.ndarray]:
        strategy = FL_AGGREGATION_STRATEGY.lower()
        global_parameters = self.get_global_parameters()

        if strategy == "trimmed_mean":
            return self._aggregate_trimmed_mean(updates)
        if strategy == "krum":
            krum_candidate = self._robust_filter_updates()
            return self._weighted_average(krum_candidate)
        if strategy == "scaffold":
            avg = self._weighted_average(updates)
            return [(1.0 - SCAFFOLD_STEP_SIZE) * g + SCAFFOLD_STEP_SIZE * a for g, a in zip(global_parameters, avg)]
        if strategy == "fedprox":
            avg = self._weighted_average(updates)
            return [(1.0 - FEDPROX_MU) * a + FEDPROX_MU * g for g, a in zip(global_parameters, avg)]
        if strategy == "decoupled":
            return self._aggregate_decoupled(updates)
        return self._weighted_average(updates)

    def aggregate(self) -> bool:
        if not self.client_updates:
            logger.warning("Không có bản cập nhật nào để tổng hợp.")
            return False

        filtered_updates = self._robust_filter_updates()
        total_samples = sum(update["num_samples"] for update in filtered_updates)
        if total_samples == 0:
            logger.error("Tổng số mẫu = 0, không thể tổng hợp.")
            return False

        new_parameters = self._aggregate_by_strategy(filtered_updates)
        eps_values = [u.get("privacy_epsilon", 0.0) for u in filtered_updates]
        avg_eps = float(np.mean(eps_values)) if eps_values else 0.0

        new_state_dict = {}
        for (name, _), new_weight in zip(self.global_model.state_dict().items(), new_parameters):
            new_state_dict[name] = torch.tensor(new_weight, dtype=torch.float32)
        self.global_model.load_state_dict(new_state_dict)

        logger.info(
            f"Aggregation strategy={FL_AGGREGATION_STRATEGY}, "
            f"accepted={len(filtered_updates)}, rejected={len(self.rejected_updates)}, "
            f"avg_client_epsilon={avg_eps:.4f}"
        )
        self.client_updates = []
        self.round_number += 1
        logger.info(f"Đã hoàn thành tổng hợp mô hình toàn cục (Round {self.round_number})")
        return True

    @staticmethod
    def compute_parameters_hash(parameters: List[np.ndarray]) -> str:
        param_list = [p.tolist() for p in parameters]
        param_string = json.dumps(param_list, sort_keys=True)
        return hashlib.sha256(param_string.encode()).hexdigest()
