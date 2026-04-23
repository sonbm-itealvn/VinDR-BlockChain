import torch
from torch.utils.data import DataLoader, Dataset
import numpy as np
import sys
import os

# Thêm đường dẫn dự án vào sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from models.detection_model import VinDrFasterRCNN
from server.aggregator import FederatedServer
from client.trainer import FederatedClient
from config import (
    get_logger, NUM_CLASSES, NUM_FL_ROUNDS, 
    BLOCKCHAIN_MODE, GANACHE_URL, FL_AGGREGATION_STRATEGY
)

logger = get_logger("Main-Simulation")


def create_blockchain():
    """Tạo blockchain client dựa trên config."""
    if BLOCKCHAIN_MODE in {"ethereum_local", "ethereum_testnet", "consortium"}:
        try:
            from blockchain.ethereum_client import EthereumClient
            client = EthereumClient(provider_url=GANACHE_URL)
            logger.info(f"✅ Sử dụng blockchain mode={BLOCKCHAIN_MODE}")
            return client, BLOCKCHAIN_MODE
        except Exception as e:
            logger.warning(f"Không thể kết nối Ethereum: {e}")
            logger.info("⚠️ Fallback sang SimpleBlockchain (mô phỏng)")
    
    from blockchain.blockchain_node import SimpleBlockchain
    return SimpleBlockchain(), "simple"


def generate_dummy_data(num_samples=100, num_classes=NUM_CLASSES):
    """Tạo dữ liệu giả lập detection (image + bbox + label)."""
    class DummyDetectionDataset(Dataset):
        def __len__(self):
            return num_samples

        def __getitem__(self, idx):
            image = torch.randn(3, 224, 224)
            label = np.random.randint(1, num_classes + 1)
            target = {
                "boxes": torch.tensor([[10.0, 10.0, 200.0, 200.0]], dtype=torch.float32),
                "labels": torch.tensor([label], dtype=torch.int64),
                "image_id": torch.tensor([idx]),
                "area": torch.tensor([190.0 * 190.0], dtype=torch.float32),
                "iscrowd": torch.zeros((1,), dtype=torch.int64),
            }
            return image, target

    def collate_fn(batch):
        images, targets = zip(*batch)
        return list(images), list(targets)

    return DataLoader(DummyDetectionDataset(), batch_size=10, shuffle=True, collate_fn=collate_fn)


def main():
    logger.info("=" * 60)
    logger.info("  Federated Learning + Blockchain System")
    logger.info("=" * 60)
    logger.info(f"Aggregation strategy: {FL_AGGREGATION_STRATEGY}")
    
    # 1. Khởi tạo Blockchain
    blockchain, mode = create_blockchain()
    
    # 2. Khởi tạo Federated Server
    server = FederatedServer(lambda: VinDrFasterRCNN(num_classes=NUM_CLASSES), blockchain)
    logger.info("Federated Server đã sẵn sàng.")

    # 3. Khởi tạo các Client (3 Bệnh viện)
    clients = [
        FederatedClient(f"Hospital_{i}", lambda: VinDrFasterRCNN(num_classes=NUM_CLASSES), blockchain)
        for i in range(1, 4)
    ]
    logger.info(f"Đã kết nối {len(clients)} clients (Bệnh viện).")

    # 4. Federated Learning Loop
    num_rounds = NUM_FL_ROUNDS
    for round_idx in range(num_rounds):
        logger.info(f"\n{'='*40}")
        logger.info(f"  Vòng huấn luyện {round_idx + 1}/{num_rounds}")
        logger.info(f"{'='*40}")
        
        global_params = server.get_global_parameters()

        for client in clients:
            client.set_global_parameters(global_params)
            
            num_samples = np.random.randint(30, 80)
            train_loader = generate_dummy_data(num_samples=num_samples)
            client.train(train_loader, epochs=1)
            
            local_params = client.get_local_parameters()
            
            # Ghi hash lên blockchain
            if mode != "simple":
                # Ethereum: ghi on-chain transaction
                import hashlib, json
                param_list = [p.tolist() for p in local_params]
                param_string = json.dumps(param_list, sort_keys=True)
                model_hash = hashlib.sha256(param_string.encode()).hexdigest()
                
                blockchain.register_model_update(client.client_id, model_hash)
            else:
                # SimpleBlockchain
                model_hash = client.submit_to_blockchain(local_params)
                blockchain.mine()
            
            # Server xác thực và nhận update
            server.register_client_update(
                client.client_id, local_params, model_hash,
                num_samples=client.last_num_samples,
                dp_noise_multiplier=client.last_noise_multiplier,
                privacy_epsilon=client.last_privacy_epsilon,
            )

        # Aggregate (Weighted FedAvg + DP)
        server.aggregate()
        
        # Complete round on-chain
        if mode != "simple" and hasattr(blockchain, 'complete_round'):
            blockchain.complete_round()
    
    # 5. Hiển thị kết quả
    logger.info(f"\n{'='*60}")
    logger.info("  KẾT QUẢ")
    logger.info(f"{'='*60}")
    
    if mode != "simple":
        info = blockchain.get_chain_info()
        logger.info(f"Blockchain: Ethereum (Ganache)")
        logger.info(f"  Chain ID: {info['chain_id']}")
        logger.info(f"  Block number: {info['block_number']}")
        logger.info(f"  Contract: {info['contract_address']}")
        logger.info(f"  Total on-chain updates: {info['total_updates']}")
        logger.info(f"  Current round: {info['current_round']}")
        
        # Hiển thị tất cả updates on-chain
        updates = blockchain.get_all_updates()
        logger.info(f"\n  📋 Lịch sử Model Updates trên Blockchain:")
        for i, u in enumerate(updates):
            logger.info(f"    [{i}] {u['client_id']} | round {u['round_number']} | "
                       f"hash: {u['model_hash'][:20]}... | "
                       f"verified: {u['verified']}")
    else:
        is_valid = blockchain.is_valid_chain()
        logger.info(f"Blockchain: SimpleBlockchain (mô phỏng)")
        logger.info(f"  Chain valid: {is_valid}")
        logger.info(f"  Chain length: {len(blockchain.chain)}")
    
    logger.info(f"\n✅ Hoàn thành {num_rounds} vòng Federated Learning bảo mật!")


if __name__ == "__main__":
    main()
