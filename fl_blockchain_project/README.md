# Federated Learning Detection with Consortium-Ready Blockchain, Local-DP, and FastAPI

Hệ thống **Federated Learning (FL)** cho bài toán **Object Detection** trên VinDr, kết hợp blockchain riêng tư, Local DP phía client và robust aggregation phía server.

## 1. Kiến trúc hệ thống

```
Hospitals (Clients)                       FL Server                         Blockchain
┌───────────────────────────┐             ┌──────────────────────────────┐  ┌─────────────────────────────┐
│ Hospital_A (:8001)        │             │ FastAPI FL Server (:8000)    │  │ Consortium/Private Network  │
│ Hospital_B (:8002)        │  REST API   │ - verify hash on chain       │  │ - ModelRegistry.sol         │
│                           ├────────────►│ - robust update filter        ├─►│ - submitUpdate()            │
│ Faster R-CNN local train  │             │ - strategy aggregation        │  │ - verifyUpdate()            │
│ Local DP + model hashing  │◄────────────┤ - publish global model        │  │ - completeRound()           │
└───────────────────────────┘             └──────────────────────────────┘  └─────────────────────────────┘
```

## 2. Cấu trúc hệ thống chi tiết

```
fl_blockchain_project/
├── .gitignore
├── config.py
├── main.py
├── run_simulation.py
│
├── blockchain/
│   ├── ethereum_client.py
│   ├── blockchain_node.py
│   ├── deploy_contract.py
│   └── benchmark_blockchain.py
│
├── client/
│   ├── fl_client.py
│   └── trainer.py
│
├── server/
│   ├── fl_server.py
│   └── aggregator.py
│
├── models/
│   ├── detection_model.py
│   └── disease_model.py
│
├── utils/
│   └── vindr_dataset.py
│
├── contracts/
│   └── ModelRegistry.sol
│
└── experiments/
    └── ablation_runner.py
```

### 2.1 Vai trò các thư mục/module

- `models/detection_model.py`: định nghĩa `VinDrFasterRCNN` (ResNet50-FPN) cho detection.
- `client/fl_client.py`: API client, train local detector, Local DP, submit update.
- `client/trainer.py`: trainer offline cho mô phỏng FL.
- `server/fl_server.py`: API server (nhận update, aggregate, blockchain endpoints).
- `server/aggregator.py`: robust filtering + aggregation strategy (`fedavg/fedprox/scaffold/krum/...`).
- `blockchain/*`: tích hợp blockchain thật hoặc fallback in-memory.
- `utils/vindr_dataset.py`: dataset loader (bạn đang dùng bộ bbox+labels chuẩn sẵn có).
- `experiments/ablation_runner.py`: chạy các kịch bản ablation.

### 2.2 Luồng train detection trong một FL round

1. Client gọi `/pull_global_model`.
2. Client train Faster R-CNN trên dữ liệu local (images + bbox targets).
3. Client áp dụng Local DP vào model update.
4. Client băm hash update và đăng ký lên blockchain (`/register_transaction`).
5. Client gửi update đầy đủ qua `/submit_update`.
6. Server verify hash, robust-filter update độc hại, aggregate global model.
7. Server tăng round và phát model mới cho vòng tiếp theo.

### 2.3 Data contract cho detection target

Mỗi sample detection cần target dạng:

```python
{
    "boxes": FloatTensor[N, 4],    # x_min, y_min, x_max, y_max
    "labels": Int64Tensor[N],      # class ids (>=1), 0 dành cho background
    "image_id": Tensor[1],
    "area": FloatTensor[N],
    "iscrowd": Int64Tensor[N]
}
```

DataLoader detection nên dùng `collate_fn` trả về:
- `List[Tensor]` cho images
- `List[Dict]` cho targets

## 3. Đặc tả kỹ thuật cho nghiên cứu

### 3.1 Bài toán tối ưu trong FL detection

Gọi:
- \(K\): số client (bệnh viện)
- \(D_k\): dữ liệu detection cục bộ của client \(k\)
- \(w\): tham số mô hình global (Faster R-CNN)
- \(F_k(w)\): detection loss trên client \(k\)

Mục tiêu FL:

\[
\min_w F(w) = \sum_{k=1}^{K} p_k F_k(w), \quad p_k=\frac{|D_k|}{\sum_j |D_j|}
\]

Detection loss cục bộ:

\[
F_k(w) = \mathbb{E}_{(x,y)\sim D_k} \left[
\mathcal{L}_{cls} + \lambda_1\mathcal{L}_{box} + \lambda_2\mathcal{L}_{obj} + \lambda_3\mathcal{L}_{rpn}
\right]
\]

Trong code, các thành phần loss tương ứng với `loss_classifier`, `loss_box_reg`, `loss_objectness`, `loss_rpn_box_reg`.

### 3.2 Giao thức round-level

Mỗi round \(t\):
1. Server phát `w_t` qua `/global_model`.
2. Mỗi client train local \(E\) epoch với Faster R-CNN.
3. Client tạo update \(\Delta_k^t = w_k^t - w_t\).
4. Client áp dụng Local DP: clipping + Gaussian noise lên update.
5. Client gửi hash on-chain và submit update đầy đủ cho server.
6. Server verify integrity, robust-filter update bất thường.
7. Server aggregate tạo \(w_{t+1}\) và bắt đầu round mới.

### 3.3 Local Differential Privacy (client-side)

Với mỗi update vector \(\Delta_k^t\):

1) **Clipping**
\[
\bar{\Delta}_k^t = \Delta_k^t \cdot \min\left(1,\frac{C}{\|\Delta_k^t\|_2}\right)
\]

2) **Gaussian mechanism**
\[
\tilde{\Delta}_k^t = \bar{\Delta}_k^t + \mathcal{N}(0, \sigma_t^2 C^2 I)
\]

Trong đó:
- \(C\): `DP_MAX_GRAD_NORM`
- \(\sigma_t\): noise multiplier theo schedule adaptive (`FL_DP_ADAPTIVE_*`)

Adaptive DP giúp cân bằng privacy-utility: round đầu noise thấp để hội tụ, round sau tăng noise để tăng bảo vệ.

### 3.4 Robust aggregation và chống poisoning

Server lọc update trước khi aggregate:
- `cosine`: loại update có khoảng cách cosine vượt ngưỡng.
- `trimmed_mean`: cắt hai đầu phân phối trước khi lấy trung bình.
- `krum`: chọn update gần đa số nhất (Byzantine-resilient).

Sau lọc, aggregate theo strategy:
- `fedavg`: trung bình có trọng số.
- `fedprox`: regularize local drift về global.
- `scaffold`: hiệu chỉnh drift bằng control variates (phiên bản xấp xỉ trong code).
- `decoupled`: tách nhóm tham số backbone/head.

### 3.5 Hybrid policy cho detection head (non-IID-aware)

Đề xuất cho paper:
- **Stage 1 (warmup rounds):** aggregate backbone, giữ head local.
- **Stage 2:** mở dần global hóa RPN/ROI head theo hệ số trộn.

Lý do: localization head nhạy với non-IID anatomy/domain shift, nếu average mù quáng dễ giảm mAP localization.

### 3.6 Blockchain integrity layer

Blockchain chỉ làm **audit + integrity**, không thay thế FL optimizer:
- Client lưu `hash(update)` on-chain.
- Server verify hash trước khi nhận update.
- Round completion được ghi nhận on-chain.

Thiết lập phù hợp y tế:
- ưu tiên `consortium` / private chain cho latency thấp, phí gần 0, thành viên đã định danh.
- tránh claim phụ thuộc Ethereum mainnet khi báo cáo tính khả thi.

### 3.7 Threat model

Giả định:
- Server honest-but-curious.
- Một phần client có thể Byzantine hoặc bị compromise.
- Kênh truyền có thể bị nghe lén metadata nhưng payload có TLS/segmented network.

Biện pháp:
- Privacy: Local DP (server không thấy update raw không-noise).
- Integrity: hash on-chain.
- Robustness: robust filter + robust aggregation.

Giới hạn:
- Không chống hoàn toàn colluding adversaries số lượng lớn.
- Không thay thế secure aggregation/multi-party encryption.

### 3.8 Chỉ số đánh giá và protocol báo cáo

Chỉ số chính:
- Utility: `mAP@0.5`, `mAP@0.5:0.95`, per-class AP.
- Privacy: epsilon ước lượng theo round, noise multiplier schedule.
- Robustness: mAP drop dưới attack (label-flip, model poisoning).
- System: round latency, comm cost, blockchain write latency.

Ablation tối thiểu:
1. FL baseline (no DP, no robust, no blockchain)
2. + Local DP
3. + Robust aggregation
4. + Blockchain integrity
5. Full system

## 4. Mapping code-to-method (để viết paper)

- **Detector architecture**: `models/detection_model.py`
- **Client local train + Local DP**: `client/fl_client.py`, `client/trainer.py`
- **Server robust aggregation**: `server/aggregator.py`
- **FL API orchestration**: `server/fl_server.py`
- **Blockchain integration**: `blockchain/ethereum_client.py`, `contracts/ModelRegistry.sol`
- **Offline simulation**: `main.py`
- **Distributed simulation**: `run_simulation.py`
- **Ablation runner**: `experiments/ablation_runner.py`

## 5. Cài đặt

```bash
pip install torch torchvision fastapi uvicorn requests numpy httpx web3 py-solc-x
```

## 6. Chạy hệ thống

### Option A: Offline simulation

```bash
python main.py
```

### Option B: Distributed FastAPI

```bash
# Terminal 1
python server/fl_server.py

# Terminal 2
python client/fl_client.py Hospital_A 8001

# Terminal 3
python client/fl_client.py Hospital_B 8002

# Terminal 4
python run_simulation.py
```

## 7. Cơ chế bảo mật và ổn định

- Local DP ở client trước khi gửi update.
- On-chain hash verification cho integrity.
- Robust aggregation gate chống poisoning.
- Strategy aggregation thích nghi non-IID.

## 8. Cấu hình chính

```bash
# Aggregation
set FL_AGGREGATION_STRATEGY=fedprox
set FL_ROBUST_FILTER_ENABLED=1
set FL_ROBUST_FILTER_METHOD=cosine

# Local DP
set FL_DP_LOCAL_ENABLED=1
set FL_DP_ADAPTIVE_ENABLED=1
set FL_DP_ADAPTIVE_MIN_MULTIPLIER=0.02
set FL_DP_ADAPTIVE_MAX_MULTIPLIER=0.2
```

## 9. Blockchain modes

```bash
set FL_BLOCKCHAIN_MODE=ethereum_local
set FL_BLOCKCHAIN_MODE=ethereum_testnet
set FL_BLOCKCHAIN_MODE=consortium
set FL_BLOCKCHAIN_MODE=simple
```

## 10. Cách dùng VinDr dataset thật (DICOM + SHA256SUMS)

Cấu trúc dữ liệu khuyến nghị:

```text
<FL_DATA_DIR>/
├── annotations/
│   └── train.csv
├── train_images/
│   ├── *.dicom / *.dcm
├── test_images/
│   ├── *.dicom / *.dcm
└── SHA256SUMS.txt
```

Dataset loader detection hiện dùng:
- `utils/vindr_detection_dataset.py`
- hỗ trợ bbox columns: `x_min,y_min,x_max,y_max` hoặc `xmin,ymin,xmax,ymax`
- target format chuẩn Faster R-CNN (`boxes`, `labels`, `area`, `iscrowd`)

Thiết lập đường dẫn dữ liệu:

```bash
set FL_DATA_DIR=D:\path\to\VinDr-SpineXR
```

Luồng client sẽ ưu tiên đọc:
1. `annotations/train.csv`
2. fallback `train.csv` ở root `FL_DATA_DIR`
