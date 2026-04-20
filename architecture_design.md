# Thiết kế Kiến trúc Hệ thống Federated Learning kết hợp Blockchain cho Nhận diện Bệnh

## 1. Tổng quan
Hệ thống sử dụng mô hình **Client-Server Federated Learning** kết hợp với **Blockchain** để đảm bảo tính toàn vẹn và bảo mật khi truyền tải các bản cập nhật mô hình (model updates/gradients).

## 2. Các thành phần chính
- **FL Server (Aggregator):**
    - Quản lý quá trình huấn luyện toàn cục.
    - Thực hiện thuật toán **FedAvg** để tổng hợp các trọng số từ Client.
    - Giao tiếp với Blockchain để kiểm tra tính xác thực của các bản cập nhật.
- **FL Client (Medical Institutions/Nodes):**
    - Lưu trữ dữ liệu bệnh nhân cục bộ (không chia sẻ).
    - Huấn luyện mô hình AI (ví dụ: CNN cho ảnh X-quang hoặc ResNet).
    - Mã hóa và gửi trọng số mô hình lên Blockchain/Server.
- **Blockchain Layer:**
    - Lưu trữ mã hash của các bản cập nhật mô hình.
    - Đảm bảo tính minh bạch và chống giả mạo (Audit trail).
    - Có thể sử dụng Smart Contract để tự động hóa việc xác thực và trả thưởng (nếu cần).

## 3. Quy trình hoạt động (Workflow)
1. **Khởi tạo:** Server gửi mô hình khởi tạo ban đầu cho các Client.
2. **Huấn luyện cục bộ:** Mỗi Client huấn luyện mô hình trên tập dữ liệu bệnh của mình.
3. **Mã hóa & Đẩy lên Blockchain:** Client tính toán bản cập nhật (gradients/weights), mã hóa chúng, và lưu trữ thông tin giao dịch lên Blockchain.
4. **Xác thực & Tổng hợp:** Server lấy các bản cập nhật từ Client, kiểm tra tính hợp lệ qua Blockchain, sau đó thực hiện FedAvg.
5. **Cập nhật toàn cục:** Server gửi mô hình đã cập nhật lại cho các Client cho vòng huấn luyện tiếp theo.

## 4. Công nghệ sử dụng (Dự kiến)
- **AI Framework:** PyTorch (linh hoạt cho FL).
- **Blockchain:** Giả lập Blockchain (Simple Blockchain) hoặc tích hợp qua thư viện Web3 (nếu cần phức tạp hơn). Trong base code này sẽ xây dựng một lớp Blockchain tối giản để minh họa.
- **Giao tiếp:** Flask/FastAPI cho RESTful API giữa Client và Server.
- **Mã hóa:** Sử dụng thư viện `cryptography` cho mã hóa đối xứng/bất đối xứng.
