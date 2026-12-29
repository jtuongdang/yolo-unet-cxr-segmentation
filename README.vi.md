[English](README.md) | Tiếng Việt

[Notebook](Regional_diagnosis_based_on_X_ray.ipynb) · [Phương pháp chi tiết](docs/PHUONG-PHAP.md) · [Mã nguồn bài báo](overleaf_paper/main.tex)

# Phát hiện và phân đoạn tổn thương trên X-quang ngực

> **Tìm vùng bất thường, rồi khoanh đúng phần tràn khí.** YOLO11 định vị bốn nhóm tổn thương, U-Net++ phân đoạn tràn khí màng phổi theo từng điểm ảnh.

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)
![YOLO11](https://img.shields.io/badge/Detection-YOLO11-00b8d9)
![U-Net++](https://img.shields.io/badge/Segmentation-U--Net%2B%2B-blue)
![FastAPI](https://img.shields.io/badge/Demo-FastAPI-009688)
![Research only](https://img.shields.io/badge/Use-research%20only-red)

![Nhãn chuyên gia, hai nhánh phát hiện và kết quả hợp nhất trên một phim](overleaf_paper/figures/fig_ensemble_quad_case1.png)

> **Chỉ dùng cho nghiên cứu.** Đây không phải thiết bị y tế và không được dùng để chẩn đoán hay điều trị.

---

## Tổng quan

Cấu trúc lớn như bóng tim to hợp với khung chữ nhật. Tràn khí màng phổi lại là dải mỏng dọc mép phổi, đóng khung thì gần như không nói lên điều gì. Dự án dùng mỗi mô hình cho một việc và hiển thị kết quả chung trên một trang web nhỏ.

```
Phim X-quang ngực
  → YOLO11: khung cho tim, động mạch chủ, màng phổi và đám mờ phổi
  → U-Net++: vùng tràn khí màng phổi
  → Ước tính tỷ lệ tim/lồng ngực và diện tích bị ảnh hưởng
  → Lớp phủ và bản tóm tắt có cấu trúc trên trình duyệt
```

---

## Kết quả

Đo trên tập kiểm thử tách riêng. Kết quả chạy được lưu trong notebook.

| Mô hình | Tập kiểm thử | Kết quả |
| --- | --- | --- |
| U-Net++ với SE-ResNeXt-50 | SIIM-ACR, 1.205 ảnh | **Dice 84,4%**, IoU 82,2% |
| YOLO11m cơ sở, 640 px | VinDr-CXR, 482 ảnh | mAP@50 63,7% |
| YOLO11l + YOLO11m, hợp nhất | VinDr-CXR, 482 ảnh | **mAP@50 64,2%** |

| Tổn thương | Số khung kiểm thử | AP@50, bản hợp nhất |
| --- | ---: | ---: |
| Bóng tim to | 281 | 91,9% |
| Giãn quai động mạch chủ | 300 | 87,1% |
| Bệnh lý màng phổi | 242 | 39,8% |
| Đám mờ nhu mô phổi | 710 | 38,1% |

**Cách đọc:** mô hình làm tốt với tim và động mạch chủ, còn yếu với tổn thương nhỏ và mờ. Hợp nhất hai mô hình chỉ tăng mAP@50 thêm 0,5 điểm. Độ nhạy tối đa tăng từ 63% lên 90%, nhưng ở ngưỡng tin cậy rất thấp nên cũng kéo theo nhiều cảnh báo giả hơn.

![Tràn khí màng phổi: phim gốc, nhãn chuyên gia, dự đoán và bản đồ sai số](overleaf_paper/figures/fig_unet_test_case_1.png)

---

## Tính năng

- **Gộp nhãn chuyên gia thay vì bỏ bớt**: Weighted Boxes Fusion hợp nhất các khung chồng nhau của nhiều bác sĩ, từ 29.353 còn 15.654 khung
- **Hàm mất mát cho vùng mỏng**: kết hợp Focal và Tversky, phạt nặng hơn khi bỏ sót điểm ảnh
- **Hai độ phân giải**: 1024 px cho cấu trúc lớn, 1280 px cho tổn thương nhỏ
- **Chia tập dữ liệu tái lập được**: danh sách train, validation và test nằm trong `data_splits/`
- **Trang xem ảnh** có lớp phủ, năm ca mẫu và tải ảnh lên

---

## Cài đặt

Cần Python từ 3.10 và khoảng 260 MB cho trọng số.

**1. Tải mã nguồn và tạo môi trường**

```bash
git clone https://github.com/jtuongdang/yolo-unet-cxr-segmentation.git
cd yolo-unet-cxr-segmentation/pneumothorax-ai-service
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
```

**2. Tải trọng số**

```bash
mkdir -p weights
curl -L -o weights/best_unet_plus_plus.pth \
  https://huggingface.co/JTuong/EDAMachineLearningUNet/resolve/main/best_unet_plus_plus.pth
curl -L -o weights/best_B_m1280.pt \
  https://media.githubusercontent.com/media/jtuongdang/clinic_desktop/main/ai-services/cxr-pneumoai/weights/best_B_m1280.pt
```

**3. Mở trang xem ảnh**

```bash
./run.sh
```

Mở <http://localhost:8000>, chọn ca mẫu hoặc tải ảnh lên. <http://localhost:8000/health> cho biết hai mô hình đã nạp chưa.

> `run.sh` lắng nghe trên mọi giao diện mạng. Nếu dùng mạng chung, hãy chạy `./venv/bin/uvicorn main:app --host 127.0.0.1 --port 8000`.

Trang xem ảnh chỉ chạy một mô hình phát hiện là YOLO11m ở 1280 px. Bản hợp nhất trong bảng kết quả nằm ở notebook.

---

## Huấn luyện

Mở [notebook](Regional_diagnosis_based_on_X_ray.ipynb) bằng Jupyter, Colab hoặc Kaggle. Notebook gồm chuẩn bị dữ liệu, huấn luyện và đánh giá cả hai mô hình. Dữ liệu không kèm theo, bạn tải từ nơi công bố:

- [SIIM-ACR Pneumothorax Segmentation](https://www.kaggle.com/c/siim-acr-pneumothorax-segmentation)
- [VinBigData Chest X-ray Abnormalities Detection](https://www.kaggle.com/c/vinbigdata-chest-xray-abnormalities-detection)

---

## Cấu trúc thư mục

```
yolo-unet-cxr-segmentation/
├── Regional_diagnosis_based_on_X_ray.ipynb   # Huấn luyện và đánh giá
├── pneumothorax-ai-service/                  # Trang xem ảnh FastAPI và ảnh mẫu
├── configs/                                  # Cấu hình dữ liệu cho YOLO
├── data_splits/                              # Danh sách train, validation, test
├── metrics/                                  # Chỉ số mô hình cơ sở và nhật ký
├── overleaf_paper/                           # Bài báo LaTeX và hình
└── docs/                                     # Phương pháp chi tiết
```

---

## Xử lý sự cố

| Hiện tượng | Nguyên nhân | Cách xử lý |
|---------|-------|-----|
| `Virtual environment 'venv' not found` | `run.sh` không tự tạo môi trường | Làm bước 1 trước |
| `/health` báo mô hình chưa nạp | Thiếu hoặc tải dở tệp trọng số | Làm lại bước 2; hai tệp khoảng 213 MB và 41 MB |
| Lần phân tích đầu chậm | Đang nạp mô hình hoặc chạy bằng CPU | Chờ xong; các lần sau nhanh hơn |

---

## Ghi nhận

- **Dữ liệu**: VinDr-CXR (Nguyen và cộng sự, 2022) và SIIM-ACR Pneumothorax Segmentation (2019)
- **Phương pháp**: UNet++ (Zhou và cộng sự, 2018), scSE (Roy và cộng sự, 2018), Weighted Boxes Fusion (Solovyev và cộng sự, 2021) và Ultralytics YOLO11

## Giấy phép

Bản quyền © 2026 J Tuong. Phát hành theo [GNU Affero General Public License v3.0](LICENSE). Thành phần bên thứ ba giữ giấy phép riêng, liệt kê trong [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt).

Nếu bạn chia sẻ bản đã sửa, hoặc cho người khác dùng qua mạng, bạn phải cung cấp mã nguồn của bản đó theo cùng giấy phép.

Ảnh X-quang trong repo lấy từ các bộ dữ liệu nêu trên và không thuộc phạm vi AGPL; điều khoản của chủ sở hữu dữ liệu được áp dụng.
