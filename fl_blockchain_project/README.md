# Federated Learning with Blockchain, ResNet, and FastAPI

Dự án này là phiên bản nâng cấp của hệ thống **Federated Learning (FL)** kết hợp với **Blockchain**, sử dụng kiến trúc **ResNet-18** cho mô hình AI và **FastAPI** cho giao tiếp Client-Server.

## 1. Các cải tiến chính
- **Mô hình ResNet-18:** Thay thế CNN đơn giản bằng kiến trúc ResNet-18 tùy chỉnh để xử lý ảnh y tế (như X-quang phổi) hiệu quả hơn.
- **Giao tiếp FastAPI:** Chuyển đổi từ mô phỏng nội bộ sang hệ thống phân tán thực thụ qua HTTP RESTful API.
- **Blockchain Verification:** Server tích hợp các endpoint để xác thực tính toàn vẹn của model updates thông qua chuỗi khối trước khi thực hiện tổng hợp (FedAvg).

## 2. Cấu trúc Dự án
- `server/fl_server.py`: Server trung tâm quản lý mô hình toàn cục và Blockchain.
- `client/fl_client.py`: Node của các bệnh viện thực hiện huấn luyện cục bộ.
- `models/disease_model.py`: Định nghĩa mô hình ResNet-18.
- `blockchain/blockchain_node.py`: Logic chuỗi khối để lưu trữ hash của model updates.
- `run_simulation.py`: Script tự động hóa việc chạy server và nhiều client để mô phỏng quy trình.

## 3. Hướng dẫn Chạy
1. **Cài đặt thư viện:**
   ```bash
   pip install torch torchvision fastapi uvicorn requests numpy
   ```
2. **Chạy Server:**
   ```bash
   python server/fl_server.py
   ```
3. **Chạy Client (mở terminal mới):**
   ```bash
   python client/fl_client.py Hospital_A 8001
   ```
4. **Quy trình hoạt động:**
   - Truy cập `http://localhost:8000/docs` để xem tài liệu API của Server.
   - Truy cập `http://localhost:8001/docs` để xem tài liệu API của Client.
   - Bạn có thể điều khiển quy trình qua các API endpoint (Pull -> Train -> Submit -> Mine -> Aggregate).

## 4. Bảo mật & Tính toàn vẹn
- Dữ liệu thô của bệnh nhân không bao giờ rời khỏi Client.
- Chỉ có trọng số mô hình được truyền tải.
- Mọi bản cập nhật đều được băm (hash) và ghi lại trên Blockchain để đảm bảo tính minh bạch và chống tấn công giả mạo (poisoning attacks).
