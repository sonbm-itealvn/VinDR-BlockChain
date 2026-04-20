# Thông tin bộ dữ liệu VinDr-SpineXR

## 1. Tổng quan
- **Số lượng:** 10,468 ảnh X-quang cột sống từ 5,000 nghiên cứu.
- **Định dạng:** DICOM (gốc), thường được chuyển đổi sang PNG/JPEG để huấn luyện.
- **Nhiệm vụ:** Phân loại (Classification) và Phát hiện vật thể (Detection).

## 2. Các lớp bệnh lý (13 loại tổn thương + 1 lớp Bình thường)
Dựa trên nghiên cứu, bộ nhãn bao gồm:
1.  **Osteophytes** (Gai xương)
2.  **Spondylolisthesis** (Trượt đốt sống)
3.  **Vertebral collapse** (Xẹp đốt sống)
4.  **Space narrowing** (Hẹp khe khớp)
5.  **Foraminal stenosis** (Hẹp lỗ liên hợp)
6.  **Scoliosis** (Cong vẹo cột sống)
7.  **Kyphosis** (Gù cột sống)
8.  **Lordosis** (Ưỡn cột sống)
9.  **Spondylosis** (Thoái hóa cột sống)
10. **Disc herniation** (Thoát vị đĩa đệm)
11. **Fracture** (Gãy xương)
12. **Other lesions** (Các tổn thương khác)
13. **Surgical implant** (Dụng cụ phẫu thuật)
14. **Normal** (Bình thường)

## 3. Cấu trúc file nhãn (CSV)
Thường bao gồm các cột:
- `image_id`: ID của ảnh.
- `class_name`: Tên lớp bệnh lý.
- `class_id`: ID tương ứng của lớp.
- `rad_id`: ID của bác sĩ chẩn đoán.
- `x_min, y_min, x_max, y_max`: Tọa độ khung bao (cho bài toán Detection).

## 4. Chiến lược triển khai cho Federated Learning
- **Mô hình:** ResNet-18 với đầu ra là 14 lớp (Multi-label classification).
- **Tiền xử lý:**
    - Đọc DICOM bằng thư viện `pydicom`.
    - Resize về 224x224 hoặc 512x512.
    - Chuẩn hóa (Normalization) theo chuẩn ImageNet hoặc dữ liệu y tế.
    - Chuyển đổi nhãn sang định dạng One-hot vector cho Multi-label.
