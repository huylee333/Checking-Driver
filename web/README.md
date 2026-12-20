---
title: Giam Sat An Ninh AI
emoji: 🛡️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.25.0
python_version: "3.10"
app_file: app.py
pinned: false
license: other
short_description: AI phát hiện xô xát trong video camera (thử nghiệm)
---

# Giám sát an ninh bằng AI: phát hiện xô xát trong video camera (bản thử nghiệm)

Người trực thêm tối đa 6 video (đóng vai 6 camera). AI cắt mỗi video thành các đoạn 5 giây, chấm mức nghi ngờ **xô xát** từ cả hình ảnh lẫn âm thanh, gộp các đoạn liên tiếp thành **sự cố**. Người trực xem lại đúng đoạn bị báo, xác minh "có bạo lực" hoặc "báo nhầm", rồi xử lý theo các bước. Giao diện làm theo thiết kế ở slide của đồ án.

Model: **Dual Swin** (Video Swin-T Kinetics-400 cho hình, Swin-T trên phổ log-mel cho tiếng, nối hai nhánh rồi phân loại BÌNH THƯỜNG / CÃI VÃ / XÔ XÁT). Web chạy **ensemble 5 model** (5 lần chia dữ liệu), lấy trung bình xác suất. Mã huấn luyện và đánh giá ở project `violence_detection` của đồ án.

## Cấu trúc

| File | Vai trò |
|---|---|
| `app.py` | FastAPI: trang web, kiểm tra file khi upload, hàng đợi xử lý, hàm GPU cho ZeroGPU, tải model từ Hugging Face |
| `inference.py` | Nạp 5 model, chạy theo cửa sổ 5 giây, gộp thành đoạn báo động và mức nghi ngờ |
| `vdcore.py` | Lõi suy luận rút gọn từ `vd` của project huấn luyện: đọc video/âm thanh, dựng đầu vào, mạng Dual Swin |
| `static/index.html` | Giao diện (một file HTML + JavaScript thuần) |
| `tests/` | Test đơn vị, API, tấn công (`attack/`) và test image Docker (`system/`) |

## Chạy trên máy

```bash
cd web
pip install -r requirements-docker.txt
# đặt fold0.pt ... fold4.pt vào web/weights/violence/  (hoặc đặt HF_TOKEN để tải từ Hugging Face)
python app.py            # http://localhost:7860
```

Biến môi trường: `HF_TOKEN` (token đọc được model repo private), `WEIGHTS_REPO` (mặc định `huy-le/checking-driver-weights`), `WEIGHTS_SUBDIR` (mặc định `violence`), `WEIGHTS_DIR`, `PORT`.

## Giới hạn đầu vào

| Mục | Giới hạn |
|---|---|
| Định dạng | `.mp4 .mov .m4v .mkv .avi .webm` (trình duyệt chỉ phát được mp4 H.264, các định dạng khác vẫn phân tích được nhưng không xem lại được) |
| Dung lượng | 100 MB |
| Độ dài | 1 đến 300 giây (5 phút), vì đọc hết khung hình vào RAM nên phải giới hạn |
| Đồng thời | Xử lý lần lượt, tối đa 4 yêu cầu chờ; quá thì trả 429 |

Video chỉ nằm trong thư mục tạm lúc phân tích rồi bị xoá. Không có đường nào trả video về từ máy chủ; trình duyệt dùng bản trong máy người dùng để xem lại.

## Deploy lên Hugging Face Spaces

1. Space dùng **SDK Gradio**, phần cứng **ZeroGPU** (cùng cấu hình Space cũ). ZeroGPU luôn dùng Python 3.10, cần ít nhất 1 hàm `@spaces.GPU` và chỉ nhận một số bản torch (`requirements.txt` đã ghim 2.12.1). Không có `torchaudio` vì không có bản cho torch 2.12.
2. Model nằm ở model repo **private** `huy-le/checking-driver-weights`, thư mục `violence/` (5 file × 229 MB; cùng kho với model lái xe cũ để token `HF_TOKEN` sẵn có đọc được). Space tải về lúc khởi động bằng secret `HF_TOKEN`.
3. Upload code:

   ```bash
   hf upload huy-le/Checking-Driver web . --repo-type=space --exclude "tests/*" --exclude "weights/*" --exclude "__pycache__/*"
   ```

Hết hạn mức GPU thì web tự chuyển sang CPU và chỉ phân tích 8 cửa sổ rải đều trong video (chậm hơn, vài chục giây đến vài phút). Space miễn phí ngủ sau 48 giờ không có người dùng.

## Độ tin cậy: đọc trước khi dùng

Số liệu đo trên **306 video** của đồ án (5-fold chia theo sự kiện, khoảng tin cậy bootstrap), không phải trên camera thật của bạn:

| Chỉ số | Kết quả |
|---|---|
| Phát hiện bạo lực (xô xát so với còn lại), AUC | 0,949 (khoảng 0,924 đến 0,972) |
| Bỏ sót bạo lực | khoảng 10% |
| Báo nhầm khi không có bạo lực | khoảng 9%; riêng clip **cãi vã** bị báo nhầm 14/60 |
| Camera giám sát và điện thoại | Bỏ sót ở clip điện thoại nhiều hơn (10/66) so với camera cố định (1/44) |

- **Ngưỡng báo động 0,5 và các mức RẤT CAO (≥ 0,85) / CAO (≥ 0,65) / TRUNG BÌNH là đặt tay**, chưa hiệu chỉnh. Mức nghi ngờ không phải xác suất đã hiệu chỉnh.
- Model chưa được thử trên video tự quay độc lập với bộ dữ liệu. Một video thử không chứng minh được độ chính xác.
- Độ trễ tối thiểu bằng một cửa sổ 5 giây. Chưa đo tốc độ khi chạy luồng camera trực tiếp.
- Các nút ứng phó (gọi bảo vệ, 113, cứu thương, phát loa) **chỉ ghi nhật ký**, chưa gọi thật. Lý do chọn khi báo nhầm chỉ được ghi trong phiên làm việc, chưa dùng để huấn luyện lại.
- Dữ liệu huấn luyện gồm video lấy từ mạng, một phần là clip camera giám sát chỉ dùng nội bộ cho đồ án. Không phát tán lại video và model.
