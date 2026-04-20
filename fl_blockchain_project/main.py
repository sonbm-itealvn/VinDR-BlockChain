import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import sys
import os

# Thêm đường dẫn dự án vào sys.path để import được các module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

# Import các thành phần của hệ thống
from models.disease_model import VinDrResNet
from blockchain.blockchain_node import SimpleBlockchain
from server.aggregator import FederatedServer
from client.trainer import FederatedClient
from config import get_logger, NUM_CLASSES, NUM_FL_ROUNDS

logger = get_logger("Main-Simulation")

def generate_dummy_data(num_samples=100, num_classes=NUM_CLASSES):
    """
    Tạo dữ liệu giả lập cho việc nhận diện bệnh (ảnh X-quang giả).
    Multi-label: mỗi ảnh có thể có nhiều bệnh lý.
    """
    # Ảnh 3 kênh 224x224 (chuẩn ResNet-18)
    data = torch.randn(num_samples, 3, 224, 224)
    # Multi-label target: mỗi sample có vector 0/1 cho từng class
    target = torch.randint(0, 2, (num_samples, num_classes)).float()
    return DataLoader(TensorDataset(data, target), batch_size=10, shuffle=True)

def main():
    logger.info("--- Khởi tạo Hệ thống Federated Learning kết hợp Blockchain ---")
    
    # 1. Khởi tạo Blockchain
    blockchain = SimpleBlockchain()
    logger.info("Blockchain đã được thiết lập.")

    # 2. Khởi tạo Federated Server (dùng VinDrResNet)
    server = FederatedServer(lambda: VinDrResNet(num_classes=NUM_CLASSES), blockchain)
    logger.info("Federated Server đã sẵn sàng.")

    # 3. Khởi tạo các Client (Ví dụ: 3 Bệnh viện)
    clients = [
        FederatedClient(f"Hospital_{i}", lambda: VinDrResNet(num_classes=NUM_CLASSES), blockchain)
        for i in range(1, 4)
    ]
    logger.info(f"Đã kết nối {len(clients)} clients (Bệnh viện).")

    # 4. Giả lập quá trình Federated Learning
    num_rounds = NUM_FL_ROUNDS
    for round_idx in range(num_rounds):
        logger.info(f"\n--- Bắt đầu Vòng huấn luyện {round_idx + 1}/{num_rounds} ---")
        
        # Server lấy trọng số mô hình toàn cục hiện tại
        global_params = server.get_global_parameters()

        # Mỗi Client nhận mô hình từ Server và huấn luyện cục bộ
        for client in clients:
            client.set_global_parameters(global_params)
            
            # Tạo dữ liệu huấn luyện giả lập cho từng client (số lượng khác nhau)
            num_samples = np.random.randint(30, 80)  # Mỗi client có số lượng dữ liệu khác nhau
            train_loader = generate_dummy_data(num_samples=num_samples)
            client.train(train_loader, epochs=1)
            
            # Client lấy trọng số sau huấn luyện
            local_params = client.get_local_parameters()
            
            # Client đẩy hash lên Blockchain
            model_hash = client.submit_to_blockchain(local_params)
            
            # Blockchain 'đào' (xác thực) giao dịch
            blockchain.mine()
            
            # Server nhận bản cập nhật (verify qua Blockchain)
            server.register_client_update(
                client.client_id, local_params, model_hash,
                num_samples=client.last_num_samples
            )

        # 5. Server thực hiện tổng hợp mô hình (Weighted FedAvg + DP)
        server.aggregate()
    
    # 6. Xác thực blockchain
    is_valid = blockchain.is_valid_chain()
    logger.info(f"\nBlockchain valid: {is_valid}, Chain length: {len(blockchain.chain)}")
    
    logger.info("\n--- Hoàn thành quá trình Federated Learning ---")
    logger.info("Mô hình toàn cục đã được cập nhật thành công qua các vòng huấn luyện bảo mật.")

if __name__ == "__main__":
    main()
