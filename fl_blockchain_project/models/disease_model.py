import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np

class VinDrResNet(nn.Module):
    """
    Mô hình ResNet-18 cho VinDr-SpineXR (Multi-label Classification).
    Đầu ra là 14 lớp bệnh lý.
    """
    def __init__(self, num_classes=14, pretrained=True):
        super(VinDrResNet, self).__init__()
        # Khởi tạo ResNet-18 (sử dụng weights thay vì pretrained theo khuyến nghị mới)
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            self.resnet = models.resnet18(weights=weights)
        else:
            self.resnet = models.resnet18(weights=None)
        
        # Thay đổi lớp cuối cùng cho 14 lớp bệnh lý
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        # Khi dùng BCEWithLogitsLoss, output là raw logits (không cần Sigmoid).
        # Sigmoid sẽ được áp dụng bên trong BCEWithLogitsLoss tự động.
        # Khi inference, dùng torch.sigmoid(output) bên ngoài để lấy xác suất.
        return self.resnet(x)

    def get_parameter_groups(self):
        """
        Tách parameter groups để hỗ trợ decoupled aggregation/personalization.
        Với kiến trúc hiện tại: backbone là resnet.* trừ fc, head là fc.
        """
        backbone, head = [], []
        for name, param in self.named_parameters():
            if name.startswith("resnet.fc"):
                head.append((name, param))
            else:
                backbone.append((name, param))
        return {"backbone": backbone, "head": head}

def get_model_parameters(model):
    """Lấy trọng số mô hình dưới dạng list các numpy arrays."""
    return [val.cpu().detach().numpy() for val in model.state_dict().values()]

def set_model_parameters(model, parameters):
    """Cập nhật trọng số cho mô hình từ list các numpy arrays."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)

# Alias để tương thích ngược với main.py (offline simulation)
DiseaseCNN = VinDrResNet
