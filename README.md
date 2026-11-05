# Đếm số hộc sầu riêng từ dữ liệu quét 3D (Stray Scanner)

Đếm **tổng số hộc (gồm cả hộc lép)** trên vỏ quả sầu riêng từ dữ liệu depth (LiDAR iPhone) xuất từ Stray Scanner App. Ý tưởng mượn từ bản đồ địa hình: dựng bản đồ độ cao (DEM) của vỏ quả, rồi đếm các dải múi chạy từ cuống xuống đít.

## Cách quét dữ liệu

- Quả treo bằng cuống trên kẹp, mô-tơ quay đều khoảng 20 s/vòng, quay khoảng 2 vòng.
- Hai iPhone đứng yên: `CAM_TREN` (nhìn từ trên) và `CAM_DUOI` (nhìn từ dưới).
- Cấu trúc thư mục: `DurianScan/<ngày>/<mã quả>/<session>/{CAM_TREN,CAM_DUOI}/` gồm `depth/`, `confidence/`, `frame_transforms.csv`, `camera_matrix.csv`, `rgb.mp4`, ...
- Không dùng pose ARKit: camera đứng yên nhưng pose vẫn trôi.

## Phương pháp hiện tại: "quét từng dải" (pushbroom)

1. **Trục quay trên ảnh:** ở mỗi cột ảnh, lấy trung điểm giữa mép trên và mép dưới của quả, trung bình qua cả vòng quay, rồi fit thành một đường thẳng.
2. **Dải quét:** mỗi frame lấy depth trên đường trục. Đây là phần vỏ đang đối diện camera.
3. **Thời gian quay:** tìm đoạn đang quay dựa vào mức thay đổi depth, rồi tìm chu kỳ bằng tự tương quan (18–22 s). Góc quay = 360·(t − t0)/P.
4. **DEM:** h(góc, vị trí dọc trục) = −depth. Giữ các hài bậc k = 2..10 để bỏ hình dạng tổng thể và gai.
5. **Đếm:** trên dải giữa thân quả (25–75%), tìm hài trội trong k = 3, 4, 5 (phổ nhân với k). Một hộc lép vẫn chiếm một "ô" trong chu kỳ lặp, nên cách này đếm cả hộc lép. Script cũng xuất thêm kết quả đếm đỉnh lồi theo các ngưỡng prominence để so sánh.

## Kết quả thử nghiệm (17 quả có số hộc thật)

| Cách đếm | CAM_TREN | CAM_DUOI |
|---|---|---|
| Đếm đỉnh lồi (prominence 1 mm) | 10/17 | 4/17 |
| Hài trội FFT k = 3..5 | **12/17** | 10/17 |

Nếu đoán tất cả là 4 hộc thì đúng 7/17. Cách FFT được chọn sau khi đã xem kết quả trên chính 17 quả này, nên con số này có thể lạc quan; cần kiểm tra trên các quả còn lại. Lỗi chủ yếu là quả 5 hộc bị đếm thiếu, do quả treo lệch hoặc nghiêng so với trục quay.

Kết quả chi tiết: `outputs/thu_nghiem/ket_qua.csv`. Ảnh DEM của từng quả: `outputs/thu_nghiem/*.png`. Trong ảnh, trục ngang là góc 0–360°, trục dọc là vị trí dọc trục; màu đỏ là lồi, xanh là lõm.

## Chạy

```bash
pip install -r requirements.txt
python thu_nghiem_pushbroom.py                 # 17 quả mặc định
python thu_nghiem_pushbroom.py N1V3C1 N1V12C2  # chạy riêng một số quả
```

Đường dẫn dữ liệu nằm ở đầu file `thu_nghiem_pushbroom.py`, sửa nếu máy bạn khác:
- `ROOT`: thư mục `DurianScan`.
- `GT_XLSX`: file `Fruit-list-collecting-data-nhóm bổ quả.xlsx`, sheet `Fruit-list (2)`, cột "Số lượng hộc".

## Hướng tiếp theo

- Chạy trên toàn bộ ~43 quả có số hộc thật, giữ nguyên tham số, để có con số khách quan.
- Làm DEM từ toàn bộ pixel và tính theo trục cuống → đít của chính quả (thay vì trục quay), để bỏ méo do quả treo lệch.
