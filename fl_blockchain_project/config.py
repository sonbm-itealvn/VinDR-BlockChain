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
FL_AGGREGATION_STRATEGY = os.environ.get("FL_AGGREGATION_STRATEGY", "fedprox")
ROBUST_FILTER_ENABLED = os.environ.get("FL_ROBUST_FILTER_ENABLED", "1") == "1"
ROBUST_FILTER_METHOD = os.environ.get("FL_ROBUST_FILTER_METHOD", "cosine")
ROBUST_TRIM_RATIO = float(os.environ.get("FL_ROBUST_TRIM_RATIO", "0.1"))
ROBUST_COSINE_THRESHOLD = float(os.environ.get("FL_ROBUST_COSINE_THRESHOLD", "0.25"))
FEDPROX_MU = float(os.environ.get("FL_FEDPROX_MU", "0.01"))
SCAFFOLD_STEP_SIZE = float(os.environ.get("FL_SCAFFOLD_STEP_SIZE", "0.5"))
DECOUPLE_BACKBONE_PREFIX = os.environ.get("FL_DECOUPLE_BACKBONE_PREFIX", "resnet.")
DECOUPLE_HEAD_PREFIX = os.environ.get("FL_DECOUPLE_HEAD_PREFIX", "resnet.fc")

# ==================== Security Configuration ====================
# Differential Privacy
DP_ENABLED = True                   # Bật/tắt Differential Privacy
DP_NOISE_MULTIPLIER = 0.1          # Hệ số nhân của Gaussian noise (σ)
DP_MAX_GRAD_NORM = 1.0             # Giá trị max norm cho gradient clipping
DP_LOCAL_ENABLED = os.environ.get("FL_DP_LOCAL_ENABLED", "1") == "1"
DP_ADAPTIVE_ENABLED = os.environ.get("FL_DP_ADAPTIVE_ENABLED", "1") == "1"
DP_ADAPTIVE_MIN_MULTIPLIER = float(os.environ.get("FL_DP_ADAPTIVE_MIN_MULTIPLIER", "0.02"))
DP_ADAPTIVE_MAX_MULTIPLIER = float(os.environ.get("FL_DP_ADAPTIVE_MAX_MULTIPLIER", "0.2"))
DP_ADAPTIVE_WARMUP_ROUNDS = int(os.environ.get("FL_DP_ADAPTIVE_WARMUP_ROUNDS", "3"))
DP_ACCOUNTANT_DELTA = float(os.environ.get("FL_DP_ACCOUNTANT_DELTA", "1e-5"))

# TLS/HTTPS
TLS_ENABLED = False                 # Bật/tắt HTTPS (cần cung cấp cert/key)
TLS_CERTFILE = os.environ.get("FL_TLS_CERTFILE", "certs/server.crt")
TLS_KEYFILE = os.environ.get("FL_TLS_KEYFILE", "certs/server.key")

# ==================== Blockchain Configuration ====================
# Chế độ blockchain:
# - ethereum_local: private Ethereum dev chain (Ganache/Anvil)
# - ethereum_testnet: public testnet
# - consortium: consortium/private permissioned network
# - simple: mô phỏng in-memory
BLOCKCHAIN_MODE = os.environ.get("FL_BLOCKCHAIN_MODE", "ethereum_local")
BLOCKCHAIN_PUBLIC_NETWORK = os.environ.get("FL_BLOCKCHAIN_PUBLIC_NETWORK", "sepolia")

# SimpleBlockchain (fallback khi không có Ganache)
BLOCKCHAIN_DIFFICULTY = 2
BLOCKCHAIN_VERIFY_UNCONFIRMED = True

# Ethereum / Ganache
GANACHE_URL = os.environ.get("FL_GANACHE_URL", "http://127.0.0.1:7545")
SEPOLIA_URL = os.environ.get("FL_SEPOLIA_URL", "https://rpc.sepolia.org")

# Contract paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONTRACT_ABI_PATH = os.path.join(PROJECT_ROOT, "contracts", "ModelRegistry_abi.json")
CONTRACT_ADDRESS_FILE = os.path.join(PROJECT_ROOT, "contracts", "deployed_address.json")

# ==================== Network Configuration ====================
SERVER_HOST = "0.0.0.0"
SERVER_PORT = 8000
SERVER_URL = os.environ.get("FL_SERVER_URL", "http://localhost:8000")

# ==================== Data Configuration ====================
DATA_DIR = os.environ.get("FL_DATA_DIR", os.path.join(os.path.dirname(__file__), "data"))
