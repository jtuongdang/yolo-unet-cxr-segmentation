# Trang xem X-quang

Ứng dụng web nhỏ để thử hai mô hình của dự án: U-Net++ phân đoạn tràn khí màng phổi, YOLO11m ở 1280 px định vị bốn nhóm tổn thương.

> **Chỉ dùng cho nghiên cứu.** Các con số và mức ưu tiên trên màn hình là ước tính của mô hình, không dùng để chẩn đoán hay quyết định điều trị.

## Cài đặt và chạy

Cách tải trọng số và cài đặt nằm trong [README chính](../README.vi.md#cài-đặt) ([English](../README.md#installation)). Sau khi có `venv/` và hai tệp trong `weights/`, chạy:

```bash
./run.sh
```

Mở <http://localhost:8000>. Trang <http://localhost:8000/health> cho biết hai mô hình đã nạp chưa.

## Chức năng

- Năm ca mẫu và tải ảnh của bạn lên
- Xem song song ảnh gốc và ảnh có lớp phủ, bật tắt từng lớp
- Ước tính tỷ lệ tim/lồng ngực (CTR) và phần trăm diện tích tràn khí
- Bản tóm tắt có cấu trúc kèm mức ưu tiên tham khảo

## API

| Đường dẫn | Tác dụng |
| --- | --- |
| `GET /health` | Trạng thái hai mô hình |
| `GET /api/demo-cases` | Danh sách ca mẫu |
| `POST /api/predict/demo` | Phân tích một ca mẫu |
| `POST /api/predict/upload` | Phân tích ảnh tải lên |

## Cấu trúc

```
pneumothorax-ai-service/
├── main.py           # Máy chủ FastAPI
├── run.sh            # Khởi động ở cổng 8000
├── app/core/         # Suy luận, chỉ số và vẽ lớp phủ
├── app/templates/    # Giao diện web
├── app/static/       # CSS và JavaScript
├── test_images/      # Năm ca mẫu
└── weights/          # Trọng số tự tải, không nằm trong repo
```

Giấy phép: [AGPL-3.0](../LICENSE). Ảnh X-quang mẫu giữ điều khoản của bộ dữ liệu gốc.
