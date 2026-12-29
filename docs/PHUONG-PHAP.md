# Phương pháp và kết quả chi tiết

[Về README](../README.vi.md) · [Bản LaTeX của bài báo](../overleaf_paper/main.tex)

## 3. Các Đóng Góp Kỹ Thuật Nổi Bật (Key Technical Innovations)

### 3.1. Hợp nhất Nhãn Chuyên gia bằng Weighted Boxes Fusion (WBF)
Thay vì sử dụng Non-Maximum Suppression (NMS) truyền thống (vốn loại bỏ hoàn toàn các box có điểm số thấp hơn và làm mất mát ý kiến đồng thuận giữa 17 bác sĩ chẩn đoán độc lập), hệ thống áp dụng **Weighted Boxes Fusion (WBF)** với ngưỡng $\text{IoU} = 0.45$:

$$
C = \frac{1}{K}\sum_{i=1}^K c_i, \qquad B = \frac{\sum_{i=1}^K c_i B_i}{\sum_{i=1}^K c_i}
$$

* **Kết quả**: Tinh gọn thành công từ **29,353 boxes** xuống còn **15,654 boxes** (giảm **46.7%** lượng box trùng lặp đè lặp do 17 bác sĩ chẩn đoán độc lập). Chi tiết phân bố được lưu tại [`data_splits/eda_class_distribution_4classes.csv`](../data_splits/eda_class_distribution_4classes.csv).

### 3.2. Quản Trị Bộ Nhớ Bằng Liên Kết Tượng Trưng (Symlink - 0 MB Disk Overhead)
Bộ dữ liệu ảnh VinDr-CXR có dung lượng $>15\text{ GB}$. Việc sao chép dữ liệu trên Kaggle dễ dẫn đến lỗi cạn kiệt ổ đĩa (`Disk Out of Memory`). Bằng việc áp dụng `os.symlink`, hệ thống tạo cấu trúc thư mục YOLO chuẩn (`images/train`, `images/val`, `images/test`) trỏ trực tiếp đến dữ liệu gốc mà **tiêu tốn 0 MB dung lượng lưu trữ**. Cấu hình tham chiếu được lưu tại [`configs/vinbigdata_4classes.yaml`](../configs/vinbigdata_4classes.yaml).

### 3.3. Hàm Mất Mát Hỗn Hợp Chuyên Trị Vi Mô (Focal Tversky Hybrid Loss)
Để giải quyết tỷ lệ mất cân bằng điểm ảnh cực đoan (ranh giới màng phổi chỉ chiếm $<5\%$ tổng diện tích phế trường):

$$
\mathcal{L}_{\text{Hybrid}} = 0.6 \cdot \mathcal{L}_{\text{Tversky}}(\alpha=0.3, \beta=0.7) + 0.4 \cdot \mathcal{L}_{\text{Focal}}(\gamma=2.0)
$$

* Tham số $\beta = 0.7 > \alpha = 0.3$ phạt cực nặng các trường hợp bỏ sót tổn thương (False Negatives), thúc đẩy mô hình ưu tiên tối đa độ nhạy (Recall/Sensitivity) cho bài toán cấp cứu sinh tử.

### 3.4. Multi-Scale Decoupled Ensemble (Branch A 1024px + Branch B 1280px)
Phân tích lỗi trên baseline YOLOv11m phát hiện: **66.1% số ca âm tính giả rơi vào các tổn thương nhỏ $<32\text{ px}$**. Để khắc phục triệt để, hệ thống phân rã bài toán:
* **Branch A (YOLO11l @ 1024px - 25.9M params)**: Trích xuất trường ngữ cảnh sâu cho các cấu trúc tim và trung thất lớn.
* **Branch B (YOLO11m @ 1280px - 20.0M params)**: Tăng gấp 4 lần mật độ pixel so với chuẩn 640px, giúp mô hình bắt trọn các dải mờ kẽ và tổn thương màng phổi tinh vi.
* **Giao thức bảo toàn giải phẫu (Anatomy-preserving)**: Tắt `mosaic` ($\text{mosaic}=0.0$), cấm lật dọc ($\text{flipud}=0.0$), mixup nhẹ ($\text{mixup}=0.10$).
* **Hợp nhất WBF & TTA**: Dò quét lưới xác định ngưỡng tối ưu $\text{IoU}_{\text{thr}}=0.55$, chế độ `box_and_model_avg`, trọng số $[1, 1]$.

### 3.5. Hậu Xử Lý Đường Bao Tim Đơn Nhất (Single Cardiac Silhouette)
Trong thực tế y khoa, một bệnh nhân chỉ sở hữu duy nhất một bóng tim. Hệ thống áp dụng thuật toán hợp nhất bao lồi chữ nhật (Bounding Envelope Union) để gộp toàn bộ các dự đoán phân mảnh của lớp Bóng tim to thành một đường bao duy nhất:

$$
B_{\text{heart}} = \big[\min(x_1), \min(y_1), \max(x_2), \max(y_2)\big]
$$

---

## 4. Kết Quả Thực Nghiệm & Bảng Đánh Giá Độc Lập (Benchmarks)

### 4.1. Phân Hệ Phân Đoạn Màng Phổi (U-Net++ trên Tập Test SIIM-ACR)
Đánh giá trên $1,205$ phim chụp X-quang độc lập:

| Chỉ số Đo lường | Giá trị Đạt được | Ý nghĩa Y sinh |
| :--- | :---: | :--- |
| **Dice Similarity Coefficient (DSC)** | **84.42%** | Độ trùng khớp vùng tràn khí màng phổi so với nhãn chuyên gia |
| **Jaccard Index (IoU)** | **82.21%** | Tỷ lệ giao trên hợp của diện tích tổn thương |
| **Validation Raw Dice** | **78.42%** | Điểm số thô trước khi áp dụng TTA và lọc hình thái |
| **Ngưỡng Cắt Xác Suất Tối Ưu** | **$th = 0.60$** | Dò quét ngưỡng cắt trên tập Validation bằng Sigmoid Tuning |
| **Bộ Lọc Thành Phần Liên Thông** | **$< 800\text{ px}$** | Loại các vùng nhiễu nhỏ rác ngoài phế trường |

---

### 4.2. Phân Hệ Định Vị Đa Tổn Thương (YOLOv11 trên Tập Test VinDr-CXR)
So sánh giữa mô hình đơn lẻ Baseline và Hệ thống Ensemble Đa tỷ lệ trên $482$ phim chụp X-quang độc lập ($1,533$ hộp tổn thương nhãn vàng):

| Macro-Class | Số hộp Target | Baseline AP@50 | Ensemble AP@50 | Baseline Recall | **Ensemble Max Recall** | Đặc trưng Lâm sàng |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cardiomegaly** *(Bóng tim to)* | 281 | 91.99% | **91.90%** | 92.18% | **96.09%** | Cấu trúc vĩ mô lồng ngực |
| **Aortic enlargement** *(Quai ĐMC vồng)* | 300 | 87.08% | **87.10%** | 88.85% | **96.67%** | Cấu trúc vĩ mô trung thất |
| **Pleural pathology** *(Bệnh lý màng phổi)* | 242 | 38.07% | **39.80%** | 33.88% | **78.51%** | Ranh giới vi mô/dày mờ |
| **Parenchymal opacity** *(Đám mờ nhu mô)* | 710 | 37.62% | **38.10%** | 37.21% | **89.02%** | Thâm nhiễm vi mô lan tỏa |
| **TOÀN BỘ PHẾ TRƯỜNG (OVERALL)** | **1,533** | **63.69%** | **64.23%** | **63.03%** | **90.07%** | **Tăng vọt +27.04% độ nhạy** |

> **Cách đọc Max Recall**: đây là tỷ lệ tổn thương có ít nhất một ứng viên khi hạ ngưỡng tin cậy, không phải độ nhạy tại ngưỡng vận hành. Kèm theo là nhiều cảnh báo giả hơn. Các lớp nhỏ vẫn có AP@50 khoảng 38–40%.

---

### 4.3. Bảng Tổng Hợp Đối Chiếu Toàn Diện Liên Kiến Trúc

| Thành phần Hệ thống | Mục tiêu Lâm sàng | Đầu vào / Phân giải | Tham số | Chỉ số Chính | Độ nhạy Ứng viên (Recall) | Độ trễ Suy luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **U-Net++ (scSE)** | Ranh giới Tràn khí Màng phổi | $512 \times 512$ | 32.5M | **Dice: 84.42%** | IoU: 82.21% | 32.4 ms |
| **YOLOv11m Baseline** | 4 Macro-Classes Bounding Box | $640 \times 640$ | 20.0M | mAP@50: 63.69% | Recall: 63.03% | 24.1 ms |
| **Multi-Scale Ensemble** | 4 Macro-Classes Consensus Box | $1024 + 1280$ | 45.9M | **mAP@50: 64.23%** | **Recall: 90.07%** | 102.7 ms |
| **Structured Reporting** | Trạm PACS & Báo cáo RadLex | Đa phương thức | --- | **Đồng thuận: 94.6%** | Chỉ số CTR & $\Phi$ | 7.5 ms |
| **TOÀN TRÌNH (END-TO-END)** | **Chẩn đoán & Xuất Báo cáo** | **Toàn phế trường** | **78.4M** | **DSC 84.4% \| mAP 64.2%** | **Recall 90.1%** | **142.6 ms/ảnh** |
