# Plan 2: học đặc trưng hộc từ nhãn tô vùng

Hướng làm thứ hai sau `plan_1`. Plan_1 dùng thuật toán tự thiết kế: FFT trên DEM depth, và đường viền, vết tối, đổi kiểu gai trên RGB. Cách này đạt khoảng 64% (CAM_TREN, 48/75 lần quét) và hầu như không bắt được hộc nhỏ. Plan 2 để người **tô vùng từng hộc** trên khung hình gốc, rồi cho mô hình CNN tự học đặc trưng của hộc và ranh giữa các hộc.

Code plan_1 chỉ được *import* để dùng lại hình học (trục quay, mô hình góc nhìn, phép chiếu ảnh ↔ vỏ). Plan 2 không sửa và không ghi gì vào `plan_1/`. Chạy mọi lệnh từ thư mục `plan_2/`.

## Ý tưởng

1. Mỗi khung chỉ thấy 2–3 hộc, nên mô hình không đếm trên một khung. Nó phân vùng từng khung thành 3 lớp: **nền / thân hộc / ranh giới** giữa 2 hộc. Lớp ranh giới được sinh tự động từ chỗ hai vùng có số hộc khác nhau chạm nhau.
2. Xác suất "ranh giới" của khoảng 360 khung (2 vòng quay) được chiếu về tọa độ trên vỏ (hàng dọc trục × góc 2°) và cộng dồn thành bản đồ ranh. Đếm số ranh trên bản đồ này ra số hộc, đồng thời chia vỏ thành từng hộc để vẽ màu lên video kiểm tra.
3. Train trên Google Colab (GPU miễn phí), dự đoán trên laptop bằng onnxruntime.

## Các bước

| Bước | Lệnh | Trạng thái |
|---|---|---|
| Chép cache hình học plan_1 | `python hinh_hoc.py --chep` | xong (43 camera) |
| Tính cache còn thiếu (cần cắm ổ DurianScan, ~1 phút/camera) | `python hinh_hoc.py [--toi-da 10]` | còn 57 camera CAM_TREN |
| Chia tập theo quả (cố định, seed 2026) | `python chia_tap.py --xem` | xong |
| Tô vùng | `python to_vung.py --danh-sach --dot 1` | **việc tiếp theo** |
| Xuất dữ liệu train → zip cho Colab | `python xuat_du_lieu.py` | sẵn sàng |
| Train (Colab), dự đoán + đếm | sẽ viết khi có nhãn đợt 1 | — |

### Chia tập (`outputs/chia_tap.csv`)

- **Train:** 65 quả / 76 lần quét, chia 5 fold theo quả. Các lần quét lại cùng một quả luôn nằm chung fold.
- **Kiểm tra cuối:** 15 quả / 16 lần quét, chọn trong các quả chưa từng gán nhãn ở plan_1, phân tầng theo số hộc và theo việc có hộc nhỏ hay không. Không tô nhãn, không xem trong lúc chỉnh, chỉ chạy **một lần** khi mọi thứ đã chốt. `to_vung.py` và `xuat_du_lieu.py` đều từ chối các quả này.
- **Loại:** 6 lần quét trong `bo_qua.csv` của plan_1 (treo ngang, nứt, mốc nặng).
- **Hàng đợi tô** `outputs/danh_sach_gan.csv` (CAM_TREN):
  - Đợt 1: 27 lần quét đã có nhãn rãnh ở plan_1 (được điền sẵn) và 20 lần quét mới.
  - Đợt 2: 29 lần quét còn lại.
  - Thứ tự có thể đổi. Cột `da_gan` được ghi tự động.

## Hướng dẫn tô vùng (`to_vung.py`)

```
python to_vung.py --danh-sach --dot 1        # tô lần lượt theo hàng đợi (chạy lại thì tiếp tục từ chỗ dừng)
python to_vung.py N1V11C2 --ngay 27082026    # mở 1 lần quét
```

**Cửa sổ duyệt** hiện khung hình với các hộc đã tô (tô màu, chiếu từ những khung đã tô khác) và các đường chia đã biết (trắng = đã tô, xanh lơ = nhãn rãnh plan_1). Dải dưới cùng là 0–360°:
- màu xanh: phần vỏ đã được một khung tô nhìn thấy gần giữa ảnh (±45°)
- vạch đen: khung đã tô
- vạch cam: góc nên tô tiếp
- vạch đỏ: góc đang xem

Phím:
- `g`: nhảy tới góc nên tô (mặc định 0°, 90°, 180°, 270° ở vòng 1, tức **4 khung mỗi lần quét** là phủ hết vỏ)
- `Enter`: tô khung này
- `a`/`d`, `A`/`D`, lăn chuột, click dải dưới: xoay
- `v`: đổi vòng
- `e` (bấm 2 lần): xóa nhãn khung đang xem
- `q`: thoát

Ở chế độ danh sách có thêm:
- `x`: xong lần quét. Nếu chưa phủ hết vỏ hoặc số hộc đã thấy khác GT, công cụ cảnh báo và cần bấm 2 lần.
- `b`: để sau
- `t` (bấm 2 lần): loại lần quét này (treo ngang, nứt...)

**Cửa sổ tô** (ảnh gốc độ phân giải đầy đủ, cắt quanh quả; quả được tự tách khỏi nền nên **không cần vẽ viền ngoài**):
1. **Vẽ đường chia giữa 2 hộc** (tức rãnh): click trái từng điểm dọc rãnh, `n` hoặc `Space` để xong đường. Hai đầu đường tự kéo thẳng tới mép quả hoặc tới đường chia khác (vệt vàng mảnh). Click phải xóa điểm cuối, `Backspace` xóa đường gần con trỏ.
2. **Gán số hộc:** bấm `1`…`9` rồi click vào một vùng. Nên dùng số mực viết trên vỏ. Quan trọng nhất là **cùng một hộc phải mang cùng một số ở mọi khung** của lần quét. Bấm `0` + click để đánh dấu vùng *không chắc* (bỏ qua khi train), `x` + click để xóa số. Vùng xám là chưa gán; vùng sọc đỏ là *xung đột* (một vùng có 2 số khác nhau, tức còn thiếu đường chia).
3. **Tô mực:** bấm `m` để chuyển sang cọ, kéo chuột trái tô lên chữ số / vết mực, kéo chuột phải để xóa; `[` `]` đổi cỡ cọ. Mực đen trùng màu với bóng tối giữa các gai nên không tách tự động được. Ảnh train sẽ được xóa mực ở đúng chỗ đã tô, để mô hình không "ăn gian" bằng chữ số (quả thật không có mực).
4. Các phím khác:
   - `s`: lưu; `Esc`: bỏ (bấm 2 lần nếu đã sửa)
   - `u`: hoàn tác; `r`: tự điền số cho vùng chưa gán (theo các khung đã tô)
   - lăn chuột, `+`, `-`: phóng to; `c`: tăng tương phản; `h`: ẩn/hiện màu vùng

Khung sau của cùng một lần quét được **điền sẵn** đường chia và số hộc (chiếu từ những khung đã tô). Với 27 lần quét cũ, đường chia được điền sẵn từ nhãn rãnh plan_1. Đường xanh lơ là gợi ý: đúng thì giữ, sai thì `Backspace`. Cuống quả nếu bị tính vào quả thì vẽ một đường cắt ngang chân cuống rồi bấm `0` + click vào phần cuống.

Kết quả lưu ở:
- `outputs/nhan_vung/<quả>_<ngày>_<camera>.json`: đường chia theo pixel và theo tọa độ vỏ, hạt số hộc, nét mực, bán kính mép.
- `outputs/nhan_vung/khung/<..>_g<góc>_v<vòng>_{anh.jpg, nhan.png, muc.png, xem.jpg}`. `nhan.png` có giá trị 0 = nền, 1..9 = số hộc, 255 = bỏ qua (kích thước 960×720).

## Xuất dữ liệu (`xuat_du_lieu.py`)

Lệnh này xuất ảnh đã xóa mực và nhãn 3 lớp:
- 0 = nền
- 1 = thân hộc
- 2 = ranh giới: dải ±5 px quanh chỗ 2 số hộc khác nhau gặp nhau
- 255 = bỏ qua

Kết quả gồm `outputs/du_lieu/`, file `meta.csv` (có cột fold) và gói `outputs/du_lieu.zip` để tải lên Google Drive. Kiểm tra bằng mắt ở `outputs/du_lieu/xem.jpg`.

## Kiểm tra đã làm

- Phép chiếu ảnh → vỏ được vector hóa bằng nghịch đảo giải tích của `dem_ghep.f_of_phi` (sai số 1e-11°). Kết quả trùng `ranh_video.pixel_ve_vo` (góc lệch ≤ 0.001°, hàng lệch 0), và đi vòng ảnh → vỏ → ảnh khớp tuyệt đối.
- Công cụ tô đã chạy thử với phím/chuột giả lập trên ảnh khung plan_1: vẽ, gán số, tô mực, lưu, điền sẵn khung sau, xuất dữ liệu. Chưa chạy được với video thật vì ổ dữ liệu chưa cắm.
