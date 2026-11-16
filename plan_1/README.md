# Đếm số hộc sầu riêng từ dữ liệu quét 3D (Stray Scanner)

Đếm **tổng số hộc (gồm cả hộc lép)** trên vỏ quả sầu riêng từ dữ liệu depth (LiDAR iPhone) xuất từ Stray Scanner App. Ý tưởng mượn từ bản đồ địa hình: dựng bản đồ độ cao (DEM) của vỏ quả, rồi đếm các dải múi chạy từ cuống xuống đít.

> Toàn bộ code, kết quả (`outputs/`) và nhãn của hướng làm này nằm trong thư mục `plan_1/` (gom lại ngày 16/11/2026). Chạy các lệnh trong README từ thư mục này: `cd plan_1`. Các script tự tìm `outputs/` nằm cạnh chúng.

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

## Kết quả thử nghiệm (17 lần quét, 16 quả có số hộc thật)

| Cách đếm | CAM_TREN | CAM_DUOI |
|---|---|---|
| Đếm đỉnh lồi (prominence 1 mm) | 7/16 | 5/16 |
| Hài trội FFT k = 3..5 | **11/16** | 7/16 |

Nếu đoán tất cả là 4 hộc thì đúng 8/16, nên CAM_DUOI hiện chưa hơn mức đoán. N1V4C2_BONUS chưa khớp được với quả nào trong bảng số hộc nên không tính. Cách FFT được chọn sau khi đã xem kết quả trên chính các quả này, nên con số này có thể lạc quan; cần kiểm tra trên các quả còn lại. Lỗi chủ yếu là quả 5 hộc bị đếm thiếu, do quả treo lệch hoặc nghiêng so với trục quay.

Kết quả chi tiết: `outputs/thu_nghiem/ket_qua.csv`. Ảnh DEM của từng quả: `outputs/thu_nghiem/*.png`. Trong ảnh, trục ngang là góc 0–360°, trục dọc là vị trí dọc trục; màu đỏ là lồi, xanh là lõm.

## Kết quả trên bộ kiểm tra (chạy một lần, 2026-11-10)

Bộ kiểm tra gồm 77 lần quét của 69 quả có số hộc thật, không trùng các quả dev. Tham số giữ nguyên như đã chọn trên dev. Ngoài ra có 5 lần quét lại chính các quả dev vào ngày khác; nhóm này báo riêng và không tính vào bộ kiểm tra.

| Cách đếm | Đúng | Quả có hộc nhỏ | Quả không có |
|---|---|---|---|
| **FFT camera trên (phương pháp chính)** | **49/77 (64%)** | 15/28 | 34/49 |
| FFT camera dưới | 37/77 (48%) | 5/28 | 32/49 |
| FFT cộng phổ 2 camera | 45/77 (58%) | 9/28 | 36/49 |
| Mốc so sánh: đoán mọi quả 5 hộc | 51/77 (66%) | | |
| Quét lại quả dev, FFT camera trên | 2/5 | | |

- Tổng thể, FFT **chưa hơn mức đoán "5 hộc"**. Phân bố số hộc thật trong bộ kiểm tra là 4 hộc: 25, 5 hộc: 51, 6 hộc: 1.
- Lỗi gần như toàn là **đếm thiếu** (5→4, 5→3, 4→3).
- Khi FFT trả về 5, kết quả đúng 35/38. Khi trả về 4, chỉ đúng 14/26. Khi trả về 3 thì sai cả 13 lần, vì bộ kiểm tra không có quả 3 hộc nào.
- Xem sau khi đã có kết quả (chưa kiểm chứng trên dữ liệu mới): với nửa số lần quét có phổ chênh rõ giữa hài bậc trội nhất và bậc thứ hai, FFT đúng 31/38 (đoán 5 đúng 27/38). Nửa còn lại FFT chỉ đúng 18/39.
- Quét lại cùng một quả cho cùng kết quả ở 8/12 quả.

Chi tiết: `outputs/kiem_tra/ket_qua.csv`. DEM từng vòng của các lần quét này được lưu ở `outputs/kiem_tra/cache`. Chạy lại: `python kiem_tra.py` (bỏ qua camera đã xong) hoặc `python kiem_tra.py --tong-ket`.

## Thử đếm cả hộc nhỏ (chưa thành công)

Hộc nhỏ được định nghĩa là hộc dài < 0,6 × hộc dài nhất, hoặc có khối lượng cơm < 0,25 × hộc nặng nhất (theo bảng số liệu từng hộc). FFT bỏ sót hộc nhỏ: trên dev, FFT chỉ đúng 2/10 lần quét của quả có hộc nhỏ.

- `dem_theo_vet.py`: đếm theo vệt gờ dọc quả, với ngưỡng tính theo nhiễu của chính lần quét và điều kiện phải lặp lại ở cả 2 vòng quay. Đã quét 270 cấu hình trên dev; không cấu hình nào hơn FFT.
- `dem_hai_camera.py`: chỉ giữ vệt mà cả 2 camera cùng thấy ở cùng một góc. Cách này cũng không hơn FFT.
- Nguyên nhân (`python dem_hai_camera.py --do-khop`): chi tiết DEM hẹp hơn khoảng 60° (cỡ hộc nhỏ) lặp lại giữa 2 vòng của cùng một camera (tương quan 0,5–0,7). Nhưng giữa 2 camera, mức khớp không hơn so với một quả khác. Ngược lại, cấu trúc cỡ hộc lớn thì khớp tốt giữa 2 camera. Vậy chi tiết nhỏ của DEM phụ thuộc góc nhìn (gai, xử lý depth), không phải hình dạng vỏ. Với depth iPhone 256×192, hộc nhỏ nhiều khả năng không tách được.

## Chạy

```bash
pip install -r requirements.txt
python thu_nghiem_pushbroom.py                 # 17 quả mặc định
python thu_nghiem_pushbroom.py N1V3C1 N1V12C2  # chạy riêng một số quả
```

### Ảnh gốc đặt cạnh DEM để đối chiếu

```bash
python so_sanh_anh_goc.py                      # 17 quả, khoảng 35 s mỗi camera
python so_sanh_anh_goc.py N1V12C2              # một quả
```

Mỗi camera cho một ảnh `outputs/so_sanh/<mã quả>_<ngày>_<camera>.jpg`:

- Hàng trên: 8 frame RGB gốc ở các góc quay 0°, 45°, …, 315°.
  - Đường vàng: đường quét (trục quay).
  - Đoạn xanh lá: khúc 25–75% dùng để đếm.
  - Viền xanh dương: viền quả lấy từ depth.
- Hàng dưới: DEM, chung trục góc với các frame trên, có vạch trắng ở đúng 8 góc đó.
  - Mép trên/dưới của DEM ứng với đầu A/B của đường quét.
  - Lưu ý: ở CAM_TREN cuống nằm ở đầu B, còn ở CAM_DUOI cuống nằm ở đầu A.

### Video phủ DEM lên vỏ quả

```bash
python video_phu_dem.py N1V12C2               # một quả, cả hai camera (~75 s mỗi camera)
python video_phu_dem.py N1V12C2 --cam CAM_TREN --nhanh 2 --rong 960
```

Mỗi camera cho một video `outputs/video/<mã quả>_<ngày>_<camera>.mp4` (H.264, khoảng 7 MB) và một ảnh bìa `.jpg`:

- Bên trái là video gốc, có đường quét. Bên phải là cùng khung hình, có DEM phủ màu lên vỏ (đỏ = lồi, xanh = lõm), màu bám theo vỏ khi quả quay. Chấm trắng là đỉnh lồi, thường là sống lưng hộc.
- Dải dưới là DEM: vạch trắng là góc đang nằm trên đường quét; phần sáng là nửa vỏ đang nhìn thấy (±90°).
- Cách chiếu: pixel lệch khỏi trục một đoạn `d` thì đang cho thấy góc `θ + σ·φ(d/R)`, với `R` là bán kính viền quả. Mỗi camera tự hiệu chỉnh: dựng DEM trên các đường lệch `d/R = ±0,15…0,75` rồi tìm độ lệch góc khớp nhất với DEM trên trục. Từ đó suy ra chiều quay `σ` và đường cong `φ(d/R)`, fit theo mô hình phối cảnh (`rho`). Log in ra độ lệch góc đo được và tương quan để kiểm tra.
- Cần `imageio-ffmpeg` (kèm libx264) để ra file nhẹ, xem được trên trình duyệt. Nếu thiếu, script lùi về bộ mã của OpenCV và file sẽ nặng hơn nhiều.

Đường dẫn dữ liệu nằm ở đầu file `thu_nghiem_pushbroom.py`, sửa nếu máy bạn khác:
- `ROOT`: thư mục `DurianScan`. Script tự tìm trên các ổ E:, F:, … (ổ ngoài đổi ký tự mỗi lần cắm); có thể đặt biến môi trường `DURIAN_ROOT`.
- `GT_XLSX`: file `Fruit-list-collecting-data.xlsx`. Số hộc thật **chỉ lấy ở trang `Thông tin từng hộc (2)`** (các trang khác không chính xác): mỗi quả là một khối hàng, số hộc = số hàng có cột LoculeNo. Quả `( Bonus)` được giữ riêng với hậu tố `_BONUS`.

## Hướng tiếp theo

- Ảnh màu: `rgb_trai_vo.py` trải phẳng vỏ từ video RGB theo góc quay (cùng trục góc với DEM). Đã thử trên 5 quả × 2 camera:
  - Ảnh lặp lại tốt giữa 2 vòng quay.
  - N1V11C2 thấy được vài đường nối (chỗ đổi kiểu gai). Quả 5 hộc đều N1V12C2 thì không thấy rõ.
  - Cả độ sáng lẫn đặc trưng đường nối đều không khớp giữa 2 camera, kể cả ở cỡ hộc lớn.
  - Chưa xác nhận được đó là cấu trúc vỏ. Ảnh để xem bằng mắt: `outputs/rgb_trai_vo/xem_*.jpg`.
- Tìm rãnh trên chính video RGB, không trải phẳng (`ranh_video.py`). Mỗi frame được nắn cho trục quay nằm ngang, và quả được tách khỏi nền theo độ bão hòa màu (rất sạch). Đã thử trên 5 quả × 2 camera:
  - **Đường viền** (bán kính mép trên và mép dưới, xếp theo góc quay) lặp lại rất tốt giữa 2 vòng.
    - Ở cỡ hộc lớn, đường viền khớp giữa 2 camera 0,83 (so với 0,47 khi ghép với quả khác), tốt hơn DEM depth (0,79 so với 0,65).
    - Rãnh tìm từ đường viền trùng rãnh của DEM.
    - Nhưng đường viền chỉ thấy "bao lồi" của vỏ. Hộc nhỏ không tạo chỗ lõm riêng: N1V11C2 (5 hộc, 2 nhỏ) chỉ ra 3 rãnh.
  - **Mặt quả** (vệt tối, đổi kiểu gai, cộng dồn theo tọa độ vỏ qua mọi frame): ở cỡ hộc nhỏ không khớp hơn mức ngẫu nhiên.
  - **Video vẽ rãnh lên video gốc** để kiểm tra bằng mắt: `outputs/ranh_video/<mã quả>_<ngày>_<camera>.mp4`. Chạy `python ranh_video.py --video N1V11C2`.
    - Dải dưới là bản đồ đường viền theo góc. Đầu video có ghi góc đang ở giữa ảnh, nên nếu thấy rãnh bị sót thì ghi lại góc đó.
  - **Gán nhãn rãnh bị sót** (`gan_nhan.py`, cửa sổ OpenCV trên máy). Chạy `python gan_nhan.py N1V11C2 [--cam CAM_DUOI] [--goc 200]`.
    - **Duyệt:** chọn góc (giống góc trên đầu video) bằng cách click hoặc kéo trên dải bản đồ, lăn chuột, hoặc `a`/`d` (±2°), `A`/`D` (±10°). Phím `v` đổi vòng.
      - Không dùng thanh trượt: chúng chiếm khoảng 190 điểm chiều cao trên màn hình 864 điểm và giữ mất bàn phím.
      - Rãnh thuật toán và nhãn đã lưu đều được vẽ sẵn. Bấm `Enter` để gán nhãn frame đang xem.
    - **Gán nhãn:** cửa sổ mở frame gốc độ phân giải đầy đủ, cắt quanh quả.
      - Click trái để thêm điểm dọc rãnh, click phải để xóa điểm. Lăn chuột để phóng to.
      - `n` để vẽ rãnh khác.
      - Phím `1`–`9` đánh dấu rãnh thuật toán số đó là sai cho cả quả: rãnh chuyển xám và không được tính. Bấm lại ở frame nào cũng bỏ được đánh dấu. Sau đó tự vẽ rãnh đúng.
      - `c` để tăng tương phản, `s` để lưu.
      - Backspace xóa cả nét gần con trỏ.
    - **Xóa nhãn đã lưu**, có 2 cách:
      - Ở cửa sổ duyệt, click phải vào nét trắng N.. (ở frame nào cũng được); nét chuyển đỏ. Click phải lần nữa để xóa, click trái để hủy. Sau đó vẽ lại.
      - Bằng lệnh `python gan_nhan.py N1V10C3 --ngay 28082026 --liet-ke` để xem các nhãn, rồi `--xoa N1` để xóa. Cửa sổ đang mở tự đọc lại.
      - Mọi click và phím bấm được ghi vào `outputs/ranh_video/nhan/nhat_ky.txt` để dò lỗi.
    - **Lưu:** mỗi nét được đổi sang tọa độ vỏ (hàng DEM, góc vỏ), dùng phép ngược của phép chiếu vẽ rãnh. Điểm sát mép quả bị bỏ.
    - **Kết quả:** nhãn ở `outputs/ranh_video/nhan/<quả>_<ngày>_<camera>.json`, ảnh khung ở `outputs/ranh_video/nhan/khung/`. `ranh_video.py --video` vẽ thêm nhãn (trắng nét đứt, N1, N2…).
    - **Tự kiểm:** `python gan_nhan.py N1V11C2 --tu-kiem` chiếu rồi đổi ngược: sai số 0°, lệch 0,03° nếu điểm click lệch ±0,5 px.
    - **Gán theo danh sách:** `python gan_nhan.py --danh-sach` mở lần lượt 36 lần quét mà FFT camera trên đếm sai, theo thứ tự trong `outputs/ranh_video/nhan/can_gan_nhan.csv`. Danh sách xếp theo nhóm: đếm thiếu có hộc nhỏ, đếm thiếu không có hộc nhỏ, rồi đếm thừa.
      - `x`: xong quả này, sang quả tiếp (ghi vào cột `da_gan`). `b`: để sau (không ghi gì, lần sau hiện lại). `q`: thoát; chạy lại lệnh thì tiếp tục từ quả chưa xong.
      - `t`: **loại hẳn quả này**, ví dụ quả treo ngang hoặc nghiêng, hay quả nứt không xác định được hộc. Lần quét được ghi vào `outputs/ranh_video/nhan/bo_qua.csv` (sửa cột `ly_do` nếu cần), các lần sau không hiện lại, và phân tích nhãn cũng bỏ qua nó.
      - Quả kế tiếp được nạp sẵn ở nền, kể cả tạo cache.
- **Quả treo ngang** (2026-11-11). Mọi cách ở trên (DEM quét dải, rãnh từ đường viền, gán nhãn) đều giả thiết trục cuống → đít của quả trùng trục quay, nên rãnh chạy dọc trục. Có quả treo móc bị treo ngang, nên giả thiết này sai.
  - `python kiem_treo.py` đo trên bóng quả ở video camera trên, tính phần trăm khung có trục dài của bóng lệch hơn 45° so với trục quay (nằm ngang trên ảnh). Quả treo đúng cho 0–7 %. Kết quả ghi ở `outputs/kiem_treo.csv`.
  - Kết quả trên 16 lần quét treo móc:
    - **Treo ngang:** N1V4C2-MOC 92 % (người gán nhãn phát hiện), N1V1C2_MOC 82 %, N1V12C3-MOC 59 %, N1V9C1_MOC 51 %. Bốn lần quét này đã ghi vào `bo_qua.csv`.
    - **Có thể nghiêng, cần xem lại:** N2V13C1_MOC 31 %, N2V5C1-MOC 17 %.
  - Ảnh hưởng tới kết quả cũ: N1V12C3-MOC và N1V9C1_MOC nằm trong 17 lần quét phát triển, N1V1C2_MOC nằm trong bộ kiểm tra. FFT camera trên đếm đúng cả ba lần này.
- **Quả nứt:** N2V3C1 (27/08) bị nứt, không xác định hộc chính xác được (người gán nhãn báo). Lần quét này cũng đã ghi vào `bo_qua.csv`.
- **Quả mốc:** N1V9C2 (27/08) bị mốc nặng (người gán nhãn báo).
  - Mốc xám có độ bão hòa màu thấp, nên bước tách quả khỏi nền hỏng ở 64 % frame. Ở các frame đó, đường viền, rãnh thuật toán và phép đổi nét vẽ sang tọa độ vỏ đều sai. Nét đã lưu ở góc 80° không đổi được.
  - Lần quét này đã ghi vào `bo_qua.csv` và chỉ bị loại khỏi phần ảnh màu. Depth không phụ thuộc màu, nên kết quả FFT vẫn giữ.
  - `gan_nhan.py` giờ tự kiểm: nếu một frame có hơn 40 % hàng mà bán kính mép bị NaN hoặc nhỏ hơn 0,7 trung vị thì frame đó bị coi là hỏng.
    - Khi mở quả, nếu hơn 5 % frame hỏng thì có cảnh báo.
    - Đầu cửa sổ báo đỏ khi đang ở frame hỏng.
    - Sau khi lưu, cửa sổ báo nét nào không đổi được.
  - Trên 3 quả sạch đã thử, không frame nào hỏng (tối đa 29 % hàng).
- **Kết quả gán nhãn** (2026-11-12, `python phan_tich_nhan.py`, kết quả ở `outputs/ranh_video/nhan/tong_ket.csv` và `phan_tich.txt`). Đã gán 27 lần quét (không tính các lần trong `bo_qua.csv`). Mẫu là các lần FFT đếm sai, và GT bộ kiểm tra đã dùng, nên số liệu dưới đây chỉ để chẩn đoán.
  - Rãnh thuật toán còn giữ cộng rãnh người vẽ thêm bằng GT ở 19/27 lần quét. Thiếu 5, thừa 3.
  - Thuật toán tìm 89 rãnh, trong đó 49 bị đánh sai. Người gán vẽ thêm 82 rãnh.
  - Rãnh bị đánh sai phần lớn nằm sát một rãnh thật: trung vị 13°, 37 % cách dưới 10°. Có thể thuật toán bắt đúng rãnh nhưng vẽ lệch đường.
  - Xem trên khung hình bằng `python xem_ranh_sai.py` (8 ví dụ) hoặc `python xem_ranh_sai.py <quả> --ngay <ngày> [--phien 1]` (mọi rãnh bị đánh sai của lần quét). Ảnh ở `outputs/ranh_video/nhan/xem_sai/`: frame gốc, rãnh sai (đỏ) với nhãn (trắng), và bản đồ DEM cùng bản đồ viền thẳng hàng với frame. Đã so 41 rãnh sai với nhãn gần nhất (không tính N1V2C1_MOC, chưa gán xong):
    - 18 rãnh lệch ≤ 10° ở đoạn giữa trục. Cùng một rãnh, nhưng một đầu bị dò đi lệch sang cực tiểu khác. Ví dụ N1V12C1 104°, N2V1C2 150°, N1V11C2 32°.
    - Khoảng 12 rãnh lệch 18–28° suốt chiều dài. Ở đó cả DEM lẫn đường viền đều lõm dưới đường đỏ, không dưới nhãn. Ví dụ N1V6C2_MOC 170°, N1V8C1 28°. Nguyên nhân không phải phép đổi tọa độ: nhãn hầu như đều vẽ gần giữa ảnh (|φ| trung vị 5–7°), và độ lệch không phụ thuộc chỗ vẽ (tương quan −0,1).
      - Người gán đã xem lại (16/11). Ở N1V6C2_MOC 170°, nhãn mới là rãnh thật. DEM sai ở đây vì hộc nhỏ lồi lên, đẩy rãnh giữa nó với hộc bên cạnh lên cao, nên chỗ thấp nhất lệch khỏi đường nối hộc. Kết luận: chỗ lõm của DEM và đường viền chỉ cho biết *có* rãnh gần đó, không cho biết rãnh nằm *đúng chỗ nào*.
      - Ở N1V8C1 28°, cả đường đỏ lẫn nhãn đều chưa đúng, nên cần vẽ lại nhãn.
    - Đếm lại, coi rãnh bị đánh sai là cùng một rãnh khi nó nằm trong vòng 20–25° quanh một nhãn vẽ thêm (ghép một-một; 26 lần quét, không tính N1V2C1_MOC):
      - 30–36/41 rãnh bị đánh sai thực ra là rãnh thật bị đặt lệch. Chỉ 5–11 rãnh là thừa thật.
      - Thuật toán bắt được 70–76/121 rãnh thật và sót 45–51 rãnh.
      - Lỗi chính là **sót rãnh**, không phải báo rãnh thừa. Khi so vị trí với nhãn, nên cho dung sai khoảng 25°.
    - Rãnh đặt giữa một vùng lõm rộng chứa hai nhãn (hộc nhỏ nằm giữa), ví dụ N1V10C3 28/08 252°. Rãnh ở chỗ không có nhãn nào gần, ví dụ N2V7C3 28/08 36°.
  - Lỗi vẽ đã sửa (`ranh_video.ve_ranh`): một hàng không đo được bán kính mép từng làm mất cả đoạn rãnh trên frame. Lỗi này ảnh hưởng cả video lẫn cửa sổ `gan_nhan`.
  - Tín hiệu dưới rãnh, đo bằng hạng xếp so với cùng đường rãnh dịch sang các góc khác (0 = lõm rõ, 0,5 = như ngẫu nhiên). Ô ghi trung vị, trong ngoặc là tỉ lệ rãnh có hạng < 0,1:

    | Nhóm | Đường viền | DEM | Vệt tối nửa 0 | Đổi kiểu gai |
    |---|---|---|---|---|
    | Rãnh đúng | 0,00 (97 %) | 0,07 (61 %) | 0,20 (39 %) | không có |
    | Rãnh sót | 0,11 (46 %) | 0,07 (55 %) | 0,15 (43 %) | không có |
    | Rãnh sai | 0,00 (96 %) | 0,12 (43 %) | 0,42 (17 %) | không có |

    DEM có ở rãnh sót gần như ngang rãnh đúng. Vệt tối giúp tách rãnh thật khỏi rãnh sai.
  - Đếm bằng ngưỡng độ nổi của cực tiểu trên profile thì không đủ: đường viền đúng 9/27, DEM đúng 11/27 (bỏ-một-quả 8/27). Rãnh thật có cực tiểu ở gần (±12°) là 69/122 với đường viền, 94/122 với DEM.
  - Bước tiếp: một bộ dò gộp các tín hiệu. Ứng viên lấy từ cực tiểu của đường viền và DEM, chấm điểm bằng đường viền, DEM và vệt tối, học bỏ-một-quả trên nhãn. Muốn khẳng định độ chính xác thì cần dữ liệu quét mới.
- Trên bộ kiểm tra, bỏ N1V1C2_MOC (FFT đúng) và N2V3C1 (FFT 3, GT 5) thì camera trên đúng 48/75, thay cho 49/77.
- Kiểm chứng trên dữ liệu mới quy tắc "FFT chỉ đáng tin khi phổ chênh rõ, còn lại báo kiểm tra tay hoặc mặc định 5". Quy tắc này mới chỉ thấy sau khi xem bộ kiểm tra.
- Làm DEM từ toàn bộ pixel và tính theo trục cuống → đít của chính quả (thay vì trục quay), để bỏ méo do quả treo lệch.
