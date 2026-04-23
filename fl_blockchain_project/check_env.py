import sys
import os

# Thêm đường dẫn dự án vào sys.path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import torch
import torchvision
import fastapi
import uvicorn
import requests
import numpy as np

print(f"Torch: {torch.__version__}")
print(f"Torchvision: {torchvision.__version__}")
print(f"FastAPI: {fastapi.__version__}")
print(f"Uvicorn: {uvicorn.__version__}")
print(f"Requests: {requests.__version__}")
print(f"Numpy: {np.__version__}")

try:
    from models.disease_model import VinDrResNet
    model = VinDrResNet()
    print(f"VinDrResNet model initialized successfully. "
          f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
except Exception as e:
    print(f"Error initializing VinDrResNet model: {e}")

try:
    import httpx
    print(f"httpx: {httpx.__version__}")
except ImportError:
    print("httpx: NOT INSTALLED (required for async client)")
