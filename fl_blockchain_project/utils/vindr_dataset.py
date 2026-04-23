import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
import cv2
from torchvision import transforms

from config import get_logger

logger = get_logger("Dataset")

class VinDrSpineDataset(Dataset):
    """
    Dataset class cho bộ dữ liệu VinDr-SpineXR.
    Hỗ trợ đọc file DICOM và nhãn từ CSV.
    """
    def __init__(self, csv_file, img_dir, transform=None, num_classes=14):
        self.annotations = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.num_classes = num_classes
        
        # Nhóm các nhãn theo image_id (vì một ảnh có thể có nhiều tổn thương)
        self.image_labels = self.annotations.groupby('image_id')['class_id'].apply(list).to_dict()
        self.image_ids = list(self.image_labels.keys())
        logger.info(f"Loaded dataset: {len(self.image_ids)} images, {num_classes} classes")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        img_id = self.image_ids[index]
        img_path = os.path.join(self.img_dir, f"{img_id}.dicom")
        
        # 1. Đọc file DICOM
        try:
            import pydicom
            ds = pydicom.dcmread(img_path)
            image = ds.pixel_array.astype(np.float64)
            
            # Xử lý độ tương phản (VOI LUT) nếu có
            if hasattr(ds, 'VOILUTSequence'):
                from pydicom.pixel_data_handlers.util import apply_voi_lut
                image = apply_voi_lut(image, ds)
                
            # Đảo ngược màu nếu PhotometricInterpretation là MONOCHROME1
            if hasattr(ds, 'PhotometricInterpretation') and ds.PhotometricInterpretation == "MONOCHROME1":
                image = np.amax(image) - image
                
            # Chuẩn hóa về [0, 255] — Fix: tránh division by zero
            img_min = np.min(image)
            img_max = np.max(image)
            if img_max - img_min > 0:
                image = (image - img_min) / (img_max - img_min) * 255.0
            else:
                # Ảnh đồng nhất (tất cả pixel giống nhau)
                image = np.zeros_like(image)
            image = image.astype(np.uint8)
            
        except Exception as e:
            logger.warning(f"Lỗi đọc file {img_id}: {e}. Trả về ảnh đen.")
            # Trả về ảnh đen nếu lỗi
            image = np.zeros((224, 224), dtype=np.uint8)

        # 2. Xử lý nhãn (Multi-label)
        label_indices = self.image_labels.get(img_id, [])
        label_vector = np.zeros(self.num_classes, dtype=np.float32)
        for idx in label_indices:
            if 0 <= idx < self.num_classes:
                label_vector[idx] = 1.0
        
        # 3. Apply Transforms
        if self.transform:
            # ResNet yêu cầu ảnh 3 kênh, copy ảnh xám ra 3 kênh
            if len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            image = self.transform(image)
        else:
            # Mặc định resize và tensor
            image = cv2.resize(image, (224, 224))
            if len(image.shape) == 2:
                image = np.stack([image] * 3, axis=0)  # 3-channel
            image = torch.from_numpy(image).float() / 255.0

        return image, torch.tensor(label_vector)

def get_vindr_transforms():
    """Các bước tiền xử lý chuẩn cho ResNet."""
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
