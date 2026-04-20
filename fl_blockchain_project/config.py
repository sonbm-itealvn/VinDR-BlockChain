"""
Cấu hình tập trung cho hệ thống Federated Learning + Blockchain.
Tất cả hằng số và tham số hệ thống được quản lý tại đây.
"""
import os
import logging

# ==================== Logging Configuration ====================
LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
LOG_LEVEL = logging.INFO

def get_logger(name: str) -> logging.Logger:
    """Tạo logger chuẩn cho mỗi module."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
    logger.setLevel(LOG_LEVEL)
    return logger

# ==================== Model Configuration ====================
NUM_CLASSES = 14                    # Số lớp bệnh lý VinDr-SpineXR
MODEL_INPUT_SIZE = (224, 224)       # Kích thước ảnh đầu vào cho ResNet-18
MODEL_PRETRAINED = True             # Sử dụng pretrained weights (ImageNet)
LEARNING_RATE = 0.0001              # Learning rate cho Adam optimizer

# ==================== Federated Learning Configuration ====================
NUM_FL_ROUNDS = 5                   # Số vòng huấn luyện FL mặc định
DEFAULT_LOCAL_EPOCHS = 1            # Số epoch huấn luyện cục bộ mặc định
DEFAULT_BATCH_SIZE = 16             # Batch size mặc định
MIN_CLIENTS_FOR_AGGREGATION = 1     # Số client tối thiểu để thực hiện aggregation

# ==================== Security Configuration ====================
# Differential Privacy
DP_ENABLED = True                   # Bật/tắt Differential Privacy
DP_NOISE_MULTIPLIER = 0.1          # Hệ số nhân của Gaussian noise (σ)
DP_MAX_GRAD_NORM = 1.0             # Giá trị max norm cho gradient clipping

# TLS/HTTPS
TLS_ENABLED = False                 # Bật/tắt HTTPS (cần cung cấp cert/key)
TLS_CERTFILE = os.environ.get("FL_TLS_CERTFILE", "certs/server.crt")
TLS_KEYFILE = os.environ.get("FL_TLS_KEYFILE", "certs/server.key")

# ==================== Blockchain Configuration ====================
BLOCKCHAIN_DIFFICULTY = 2           # Số leading zeros cho Proof of Work
BLOCKCHAIN_VERIFY_UNCONFIRMED = True  # Cho phép verify cả transactions chưa mine

# ==================== Network Configuration ====================
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
SERVER_URL = os.environ.get("FL_SERVER_URL", "http://localhost:8000")

# ==================== Data Configuration ====================
DATA_DIR = os.environ.get("FL_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
