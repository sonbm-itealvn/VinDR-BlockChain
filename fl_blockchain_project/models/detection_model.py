import torch
import torch.nn as nn
import torchvision
import numpy as np


class VinDrFasterRCNN(nn.Module):
    """
    Faster R-CNN model for VinDr detection task.
    num_classes should include only pathology classes (background added internally).
    """
    def __init__(self, num_classes: int = 14, pretrained: bool = True):
        super().__init__()
        weights = (
            torchvision.models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            if pretrained
            else None
        )
        self.detector = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
        in_features = self.detector.roi_heads.box_predictor.cls_score.in_features
        self.detector.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features,
            num_classes + 1,  # +1 for background class
        )

    def forward(self, images, targets=None):
        return self.detector(images, targets)

    def get_parameter_groups(self):
        backbone, rpn, roi_heads = [], [], []
        for name, param in self.detector.named_parameters():
            if name.startswith("backbone."):
                backbone.append((name, param))
            elif name.startswith("rpn."):
                rpn.append((name, param))
            else:
                roi_heads.append((name, param))
        return {"backbone": backbone, "rpn": rpn, "roi_heads": roi_heads}


def get_model_parameters(model):
    return [val.cpu().detach().numpy() for val in model.state_dict().values()]


def set_model_parameters(model, parameters):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v, dtype=torch.float32) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)

