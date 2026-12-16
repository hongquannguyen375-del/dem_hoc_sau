# Plan 2: học đặc trưng hộc từ nhãn tô vùng

Hướng làm thứ hai sau `plan_1`. Plan_1 dùng thuật toán tự thiết kế: FFT trên DEM depth, và đường viền, vết tối, đổi kiểu gai trên RGB. Cách này đạt khoảng 64% (CAM_TREN, 48/75 lần quét) và hầu như không bắt được hộc nhỏ. Plan 2 để người **tô vùng từng hộc** trên khung hình gốc, rồi cho mô hình CNN tự học đặc trưng của hộc và ranh giữa các hộc.

Code plan_1 chỉ được *import* để dùng lại hình học (trục quay, mô hình góc nhìn, phép chiếu ảnh ↔ vỏ). Plan 2 không sửa và không ghi gì vào `plan_1/`. Chạy mọi lệnh từ thư mục `plan_2/`.

## Ý tưởng

1. Mỗi khung chỉ thấy 2–3 hộc, nên mô hình không đếm trên một khung. Nó phân vùng từng khung thành 3 lớp: **nền / thân hộc / ranh giới** giữa 2 hộc. Lớp ranh giới được sinh tự động từ chỗ hai vùng có số hộc khác nhau chạm nhau, cộng với khe hẹp (≤ 40 px) mà người gán để trống giữa 2 hộc khác số, tức chính là rãnh.
2. Xác suất "ranh giới" của khoảng 360 khung (2 vòng quay) được chiếu về tọa độ trên vỏ (hàng dọc trục × góc 2°) và cộng dồn thành bản đồ ranh. Đếm số ranh trên bản đồ này ra số hộc, đồng thời chia vỏ thành từng hộc để vẽ màu lên video kiểm tra.
3. Train trên Google Colab (GPU miễn phí), dự đoán trên laptop bằng onnxruntime.

## Các bước

| Bước | Lệnh | Trạng thái |
|---|---|---|
| Chép cache hình học plan_1 | `python hinh_hoc.py --chep` | xong (43 camera) |
| Tính cache còn thiếu (cần cắm ổ DurianScan, ~1 phút/camera) | `python hinh_hoc.py [--cam CAM_DUOI] [--toi-da 10]` | CAM_TREN đợt 1 + 2 xong; CAM_DUOI đang tính; tập kiểm tra chưa |
| Chia tập theo quả (cố định, seed 2026) | `python chia_tap.py --xem` | xong |
| Đo độ lệch phép chiếu vỏ ↔ ảnh | `python do_moc.py`, `python do_lech_chieu.py` | xong: lệch ~13 px ở 10°, ~31 px ở 30° → chỉ train trên khung tự khoanh |
| Đồng bộ 2 camera (cạnh đèn + độ sâu) | `python dong_bo.py` (chạy tiếp từ chỗ dừng) | cạnh đèn xong 76/76 (71 có) |
| Góc quay thật (0° = lúc quả bắt đầu xoay) | `python goc_quay.py --danh-sach` (chạy tiếp từ chỗ dừng), rồi `python goc_quay.py --sua`, rồi `python dong_bo.py --tong-hop` | xong 154/154 camera; Δ = 8,5° |
| Gán nhãn trên web | `python web_to_vung.py` | đợt 1 (20 quả, 40 camera) xong 07/12 |
| Xuất dữ liệu train → zip cho Colab | nút "Xuất dữ liệu" trên web, hoặc `python xuat_du_lieu.py` | 07/12: 288 khung / 40 camera / 20 quả, `outputs/du_lieu.zip` 49 MB |
| Train trên Colab | `train_colab.ipynb` (tạo lại: `python tao_notebook.py`) | xong 08/12: `outputs/mo_hinh/u34_dot1` |
| Đếm hộc bằng mô hình (trên máy) | `python dem_hoc_ml.py --mo-hinh outputs/mo_hinh/u34_dot1` | xong 09/12: 17/20 quả đúng GT, 19/20 đúng số hộc nhìn thấy |

### Chia tập (`outputs/chia_tap.csv`)

- **Train:** 65 quả / 76 lần quét, chia 5 fold theo quả. Các lần quét lại cùng một quả luôn nằm chung fold.
- **Kiểm tra cuối:** 15 quả / 16 lần quét, chọn trong các quả chưa từng gán nhãn ở plan_1, phân tầng theo số hộc và theo việc có hộc nhỏ hay không. Không tô nhãn, không xem trong lúc chỉnh, chỉ chạy **một lần** khi mọi thứ đã chốt. `to_vung.py` và `xuat_du_lieu.py` đều từ chối các quả này.
- **Loại:** 6 lần quét trong `bo_qua.csv` của plan_1 (treo ngang, nứt, mốc nặng) và N1V2C1_MOC 27/08 trong `outputs/bo_qua.csv` (quả chỉ xoay tới ~19 s rồi đứng yên vì móc quay trượt, không đủ 1 vòng).
- **Hàng đợi** còn loại riêng N2V17C1 27/08 `CAM_DUOI` (`da_gan = loai`): quả bị cắt ở mép khung, QC yêu cầu quay lại. `CAM_TREN` của lần quét này vẫn dùng.
- **Thêm 06/12:** thư mục `28082026/N1V4C2_BONUS` thực ra là quả N1V4C1_MOC_BONUS (`sync.json`, người dùng xác nhận), GT N1V4C1_BONUS = 2 hộc, quả 2 hộc duy nhất. `chung.DOI_TEN_GT` đổi khóa GT. Trước đây không tra được GT nên quả này nằm ngoài tập. Đã thêm vào train fold 4 (cùng fold với N1V4C1) và cuối hàng đợi (stt 153–154, đợt 2 cũ, nay là đợt 3); tập kiểm tra không đổi.
- **Hàng đợi tô** `outputs/danh_sach_gan.csv`: tô **cả 2 camera**. Mỗi lần quét có 2 dòng: `CAM_TREN` (nhìn từ trên), rồi `CAM_DUOI` (nhìn từ dưới) ngay sau, mỗi camera 6 khung train. Nhãn không chép chính xác sang camera kia được nên phải khoanh riêng; số hộc giữ theo chữ số mực trên vỏ. Thêm dòng `CAM_DUOI` vào hàng đợi cũ bằng `python chia_tap.py --hai-camera` (không đổi tập / fold).
  - **Xếp lại 07/12:** đợt 1 bây giờ là **20 quả train đầu tiên** (40 dòng), đủ để chạy thử train lần đầu. Đợt 1 gồm 9 quả đã tô trước đó và 11 quả mới:
    - Mỗi fold đúng 4 quả.
    - Số hộc theo GT: 8 quả 4 hộc, 11 quả 5 hộc, 1 quả 3 hộc. Tỉ lệ quả 4 hộc gần với tập kiểm tra (7/16).
    - 8 quả có hộc nhỏ.
    - Mỗi quả 1 lần quét, không có cờ chất lượng, góc hay đồng bộ.
  - Quả N2V7C3 28/08 có 2 lần quét. Dùng bản quay lại 123612 (`dkey 28082026-1`), là bản QC chọn.
  - N2V4C3 27/08 đã được thay bằng N2V7C2 27/08 (cùng fold 3, GT 5) vì quả bị nứt, khó xác định hộc. N2V4C3 quay về đợt 2. QC vẫn ghi PASS cho quả này, tức QC không phát hiện được quả nứt.
  - Đợt 2 là phần còn lại của đợt 1 cũ (62 dòng). Đợt 3 là đợt 2 cũ (52 dòng).
  - `stt` giữ nguyên vì web dùng `stt` làm khóa. Chỉ cột `dot` và thứ tự dòng thay đổi.
  - Bản trước khi xếp lưu ở `outputs/sao_luu_hang_doi/`.
  - `chia_tap.py --lam-lai` sẽ tạo lại hàng đợi theo cách cũ.
  - Cột `da_gan` được ghi tự động.

## Gán nhãn trên web (`web_to_vung.py`): công cụ chính

```
python web_to_vung.py          # tự mở http://127.0.0.1:5000 (cần cắm ổ DurianScan)
```

Mỗi quả làm trọn trong một phiên: tua hoặc phát video quanh 360°, dừng ở khung nào thì khoanh đa giác quanh từng hộc ở khung đó rồi tích số hộc.

- **Khung train:** mỗi quả cần **6 khung train, mỗi 60°**. Đó là các khung bạn đã khoanh **đủ mọi hộc nhìn thấy**, phủ ≥ 95% phần quả. Chỉ các khung này được xuất để train, với nhãn là chính các đa giác vẽ trên khung đó, chính xác tới pixel.
- **Bản đồ vỏ** (hàng dọc trục × góc 0,5°) ghép các khung đã khoanh qua hình học trục quay. Ô nào có nhiều khung vẽ thì lấy theo khung nhìn ô đó thẳng nhất. Bản đồ chỉ dùng để:
  - tô màu gợi ý khi tua video
  - xem chỗ vỏ chưa phủ
  - giữ số hộc thống nhất giữa các khung
- Bản đồ vỏ **chỉ gần đúng**. Đo bằng mốc thật trên vỏ (`do_moc.py`), màu chiếu sang khung khác lệch ~13 px khi cách 10°, ~31 px khi cách 30°, trong khi dải ranh chỉ ±5 px. Vì vậy nó không dùng làm nhãn train.

- **Cột trái:** hàng đợi theo đợt, làm lần lượt từng quả. Lần quét kế tiếp được nạp sẵn trong lúc bạn đang tô.
- **Giữa:**
  - video, có nút phát/dừng và thanh tua 0–360°; chọn vòng 1/2
  - **bản đồ vỏ mở phẳng**: ngang = góc, dọc = dọc trục. Chỗ trắng là chưa gán; vạch đỏ là góc đang xem; click để tua.
  - khi dừng trên một khung, web tự tải ảnh độ phân giải gốc
- **Khoanh** (phím K): click từng điểm quanh 1 hộc, hoặc nhấn giữ rồi kéo để vẽ tự do. Enter / double-click để khép, xong **tích số hộc** trong ô hiện ra.
  - Phần vẽ lố ra ngoài quả tự bị cắt theo mép quả.
  - Phần chồng lên hộc đã khoanh **trên cùng khung** tự cắt theo mép hộc đó, trừ khi bật **Đè**. Chỉ cần vẽ kỹ phía rãnh một lần.
  - **Không cần khoanh kín khe** giữa hai hộc, tức dải rãnh tối: mục tiêu là mô hình nhận ra từng hộc. Khi tính % khoanh, khe ≤ 40 px giữa hai hộc khác số được coi như đã phủ. Khi xuất, khe là "bỏ qua", và mỗi hộc là một polygon riêng trong `nhan.json`.
  - Bấm số 1–9 (0 = không chắc) trước khi vẽ thì vùng khoanh **kế tiếp** được gán luôn số đó, không hỏi lại. Số này chỉ dùng cho 1 vùng, hiện thành nhãn vàng trên thanh công cụ (click hoặc Esc để bỏ) và tự bỏ khi mở lần quét khác.
  - Màu **đậm** là nhãn của chính khung đang xem. Màu **nhạt** là gợi ý chiếu từ các khung khác: dùng để biết số hộc, không dùng để train.
- **Chọn** (L): click vào vùng màu để chọn hộc, rồi đổi số hoặc xóa hộc đó.
- **Tẩy** (E): kéo cọ để xóa nhãn của khung đang xem.
- **Mực** (M): tô lên chữ số / vết mực trên vỏ (kéo chuột phải để xóa). Cần tô trên **từng khung train** có mực. Khi xuất, phần mực bị xóa khỏi ảnh để mô hình không "học" chữ số.
- **Lịch sử thao tác:** từng lần khoanh, có nút tới khung đã vẽ và nút bỏ. Hoàn tác / làm lại bằng U / Ctrl+Z / Ctrl+Y.
- **Khung train** (nút bên phải, phím **T**): đánh dấu hoặc bỏ đánh dấu khung đang xem.
  - Web báo % quả đã khoanh của khung; dưới 95% thì cần xác nhận.
  - Ảnh của khung được lưu lại để xuất dữ liệu mà không cần cắm ổ.
  - "Còn thiếu góc" và nút **⤳ Góc train tiếp** (phím **F**) dẫn tới góc 0/60/…/300° chưa có khung train.
  - Trên dải bản đồ vỏ: tam giác xanh là khung train, tam giác cam là góc còn thiếu.
- **Hộc lép** (thêm 07/12): hộc lép là hộc không có múi. Trên vỏ vẫn nhìn thấy nên vẫn khoanh như hộc thường, nhưng **GT trong sheet chỉ đếm hộc có múi**.
  - Cách đánh dấu: chọn hộc (click vào hộc trong bảng Hộc, hoặc chế độ Chọn rồi click lên vùng), rồi bấm **Hộc lép (không có múi)**. Bấm lại để bỏ.
  - Hộc lép hiện nhãn "lép" và ô màu có sọc trong bảng Hộc.
  - Nếu camera kia đã đánh dấu số đó là lép thì bảng Hộc hiện gợi ý "lép?". Mỗi camera vẫn phải đánh dấu riêng.
  - Đánh dấu được lưu thành thao tác `lep {so, lep}`, nên hoàn tác / làm lại được. Đổi số hộc thì dấu lép đi theo số mới.
  - Dữ liệu xuất có `lep` cho từng polygon và `hoc_lep` cho từng lần quét.
  - **Không biết hộc nào lép:** để nguyên, không đánh dấu (vd. N1V4C1-MOC, N1V11C3 27/08).
    - Khi xuất, lần quét đó có `lep_ro = false`, vì số hộc thấy trừ hộc lép ≠ GT.
    - Lúc train, bỏ qua thuộc tính lép của lần quét đó. Polygon vẫn dùng để học xác định hộc, và số đếm vẫn so được với GT.
    - Không nên đoán, vì đoán sai sẽ dạy mô hình nhận sai hộc lép.
- **Xong lần quét:** web cảnh báo nếu các khung train chưa phủ đủ vòng quả, có khung khoanh chưa đủ, hoặc **số hộc có múi** (số hộc thấy trong các khung train trừ hộc lép) ≠ GT.
  - Số hộc khác GT là **cố ý**: người dùng khoanh mọi hộc **nhìn thấy trên vỏ**, đã xác nhận ngày 07/12. Hộc dư là **hộc lép**, không có múi, nên không có trong GT.
  - Tới 07/12, 4/18 lần quét như vậy (lúc đó chưa có nút lép), và lần nào cũng nhiều hơn GT:

    | Lần quét | Đã đánh | GT |
    |---|---|---|
    | N1V12C1 27/08 | 6 | 5 |
    | N1V4C1-MOC 27/08 | 6 | 5 |
    | N2V7C3 28/08 | 5 | 4 |
    | N1V11C3 27/08 | trên 6, dưới 5 | 4 |

  - Cần mở lại 4 lần quét này (cả 2 camera) và đánh dấu hộc lép.
  - Khi đánh giá đếm cần tách hai con số:
    - đếm mọi hộc nhìn thấy, so với số hộc đã đánh (đo mô hình);
    - đếm hộc có múi, so với GT (mục tiêu cuối; mô hình phải nhận ra được hộc lép).
- Bảng phím tắt đầy đủ: nút **⌨ Phím tắt** trên web.

Nhãn được lưu sau **mỗi thao tác** vào `outputs/nhan_vo/<quả>_<ngày>_<cam>.json` (`nhan_vo.py`). File này là danh sách thao tác, mỗi thao tác ghi khung nó được vẽ. Ảnh khung train nằm ở `outputs/nhan_vo/khung/`.

### Đánh số hộc giống nhau giữa 2 camera

Hộc số k ở `CAM_TREN` phải cũng là hộc số k ở `CAM_DUOI` của cùng lần quét. Web giúp giữ việc này nhờ biết góc tương ứng giữa hai camera (`dong_bo.py`):

- **Đồng bộ thời gian:** lúc quay, đèn được tắt rồi bật lại một lần (`sync.json`: `manual_light_flash`). Cạnh sáng/tối đó có trong cả hai video. Thời gian tắt đèn ở hai camera khớp nhau tới ~0,05 s.
- **Góc 0° (`goc_quay.py`):** tư thế quả đứng yên ngay trước khi xoay, tìm lại ở vòng 2 bằng cách so ảnh; đoạn tăng tốc (~3 s) và giảm tốc (~4 s) đo từng khung.
  - Góc cũ của plan_1 tính từ lúc depth bắt đầu đổi, hay rơi vào lúc chớp đèn hoặc có người thao tác. Hai camera lệch góc 0 tới 124°.
  - Kiểm: hai camera quay cùng một motor nên đường góc theo thời gian phải trùng nhau (đồng hồ đồng bộ bằng đèn, độc lập với cách đo từ ảnh). 74/77 lần quét trùng (cả lượt quay lệch tối đa 0,9°); 69 lần có đèn chớp: góc 0 lệch trung vị 0,26°, lớn nhất 0,90°.
  - Motor không phải lúc nào cũng quay đúng 720° (N1V9C3, N2V14C1, N1V8C1 ~712–717°; N1V2C2_MOC 651°), hai camera đo trùng nhau.
  - Hai đường không trùng: một camera đạt thì camera kia mượn góc của nó (N1V13C1 28/08 `CAM_DUOI`), còn lại ghi "góc không chắc": N1V2C1_MOC 27/08 (quả chỉ xoay tới ~19 s rồi đứng yên, móc quay trượt: không đủ 1 vòng) và N2V5C1-MOC 27/08 (treo lệch, hai camera đã quy chung một góc 0).
- **Góc tương ứng:** ψ_DUOI = ψ_TREN + Δ. Với góc thật, Δ là một hằng số của giá quay: **8,5°** (từ độ sâu, 75 lần quét; lệch trung vị 3,6°, 64/75 trong 15°). Nhãn thật hai camera khớp nhất ở +8..+17° (N1V11C1), +10..+18° (N1V11C2) và +15..+27° (N1V10C3); ở 8,5° mức khớp thấp hơn đỉnh tối đa vài %.
  - Chiều dọc trục của `CAM_DUOI` bị lật.
- **Trên web**, khi tô camera thứ hai của một quả:
  - Chỗ chưa khoanh hiện viền nét đứt và số **"≈k"**, là hộc k của camera kia chiếu sang.
  - Khép đa giác thì ô chọn số tô sáng số gợi ý ("Gợi ý: hộc 3 (theo camera trên)"); bấm Enter lần nữa là nhận số đó.
  - Bảng Hộc có dòng "So với camera trên: khớp x%".
  - Dải bản đồ vỏ có thêm một băng là bản đồ camera kia (đã căn).
  - **Xong** cảnh báo khi khớp < 65% (nhãn thật đánh số đúng khớp 74–82%), hoặc khi một hộc trùng chỗ một số khác của camera kia.
- Gợi ý chỉ để giữ số thống nhất. Nhãn train vẫn là đa giác vẽ trên chính khung đó.

## Công cụ cũ `to_vung.py` (cửa sổ OpenCV, tô riêng từng ảnh)

Vẫn chạy được nhưng không còn dùng: nhãn của nó (`outputs/nhan_vung/`) khác định dạng nên **không được xuất**.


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

## Xuất dữ liệu (`xuat_du_lieu.py`, hoặc nút trên web)

Xuất mọi lần quét đã **Xong** thuộc tập train, gồm các **khung train** (~6 khung mỗi quả). Nhãn là các đa giác vẽ trên chính khung đó. Phần quả chưa khoanh hoặc khoanh "không chắc" thành "bỏ qua".
- `outputs/du_lieu/anh/*.jpg`: ảnh 960×720 đã xóa mực (các nét mực tô trên khung đó)
- `nhan/*.png`: 0 = nền, 1 = thân hộc, 2 = ranh giới, 255 = bỏ qua. Ranh giới gồm dải ±5 px nơi 2 số hộc chạm nhau và khe hẹp ≤ 40 px để trống giữa 2 hộc khác số (từ 07/12).
- `vo/<lần quét>.png`: bản đồ vỏ **gần đúng** (hàng × 720 ô 0,5°; 0 = chưa gán, 1..9 = số hộc, 255 = không chắc). Chỉ để tham khảo, không dùng làm nhãn pixel.
- `meta.csv`: có cột `fold` và `phu_khoanh` (% quả đã khoanh của khung)
- `nhan.json`: theo khung COCO. Có polygon từng hộc kèm `so_hoc`, vùng bỏ qua, GT, fold, và vị trí ranh trên vỏ (gần đúng).
- Gói `outputs/du_lieu.zip` để tải lên Google Drive. Kiểm tra bằng mắt ở `du_lieu/xem.jpg`.

## Train trên Colab (`train_colab.ipynb`)

Notebook được sinh từ `tao_notebook.py`. Sửa notebook thì sửa file này rồi chạy `python tao_notebook.py`.

- **Mô hình:** U-Net, encoder ResNet34 ImageNet (`segmentation_models_pytorch`).
  - Ảnh 960×720 thu về 512×384.
  - 3 lớp: nền / thân hộc / ranh.
  - Hàm mất: cross-entropy có trọng số (lớp ranh hiếm, khoảng 1% điểm ảnh) cộng Dice.
  - 60 epoch, AdamW, OneCycle, AMP.
  - Tăng cường: xoay ±20°, co giãn 0,8–1,2, lật, sáng / tương phản / cân bằng trắng, nhòe, nhiễu.
- **Các mô hình:**
  - `fold0..4`: mỗi mô hình không thấy các quả của fold đó, nên đếm thử được công bằng trên chính các quả đã tô.
  - `toan_bo`: train trên toàn bộ dữ liệu, dùng cho quả mới và tập kiểm tra.
  - Số đo theo fold: IoU từng lớp, và precision / recall của ranh với dung sai 3 px.
- **Đầu ra ONNX:**
  - Vào: `anh` N×3×384×512, RGB 0..255 (chuẩn hóa nằm trong mô hình).
  - Ra: `xac_suat` N×3×384×512.
  - Mỗi file khoảng 98 MB.
- **Kết quả lưu ở** `MyDrive/dem_hoc_sau/mo_hinh/<tên lần chạy>/`:
  - `fold*.onnx`, `toan_bo.onnx`;
  - `nhat_ky.json` (cấu hình, lịch sử loss, số đo);
  - `fold*_xem.jpg` (hàng trên là nhãn, hàng dưới là dự đoán).
  - Tải thư mục này về `plan_2/outputs/mo_hinh/`.
- **Đã chạy thử 07/12 trên CPU:** 1 epoch, ảnh 256×192, 20 khung, fold0 và toàn bộ. Train, đánh giá, xuất ONNX và kiểm ONNX bằng onnxruntime (lệch < 1e-3) đều qua.

## Đếm hộc bằng mô hình (`dem_hoc_ml.py`)

- **Cách đếm mỗi camera:**
  1. Đọc video, mặc định 1 khung mỗi 4° trên cả 2 vòng.
  2. Chạy mô hình của fold chứa quả, nên mô hình chưa thấy quả đó. Không có fold thì dùng `toan_bo`.
  3. Chiếu xác suất ranh lên vỏ (hàng × 180 ô 2°), chỉ lấy phần nhìn gần thẳng (mặc định |φ| < 15°), lấy trung bình có trọng số cos φ. Xác suất ranh của từng khung lưu ở `khung/` (khoảng 4 MB mỗi camera).
  4. Đếm số đỉnh ranh trên vỏ.
- **Ba cách đếm**, chọn cách tốt nhất trên kết quả ngoài fold (`luat.csv`):
  - `tb` (mặc định, độ nổi 0,05, cách nhau ≥ 26°): đếm đỉnh trên profile trung bình của dải 20–80% chiều dài;
  - `hang`: trung vị số đỉnh của từng hàng;
  - `vung`: đếm số vùng giữa các ranh.
- **Chiếu lại không cần chạy mô hình:** `--chieu-lai --phi 25 [--vong 1]`, mất khoảng 0,5 s mỗi camera. Kết quả ghi vào `dem_ml/<tên>_phi25/`.
- **So sánh:** với số hộc nhìn thấy đã khoanh (gồm hộc lép) và với GT (hộc có múi). Vị trí ranh so với ranh trên bản đồ vỏ nhãn, dung sai 8°.
- **Kết quả:** `outputs/dem_ml/<tên mô hình>/`, gồm `dem.csv`, `luat.csv`, `ban_do/*.npz` và `*.png` (trên là xác suất ranh trên vỏ kèm vạch đỉnh đếm được, dưới là bản đồ vỏ nhãn).
- **Thời gian:** CPU laptop khoảng 70 s mỗi camera (180 khung, `--lo 4`, RAM tối đa khoảng 0,8 GB), 40 camera khoảng 50 phút. `--tong-hop` chỉ đếm lại từ bản đồ đã lưu nên không cần chạy lại mô hình.
  - Máy 7,9 GB RAM: Claude Code đã dừng lần chạy nền 2 lần vì thiếu RAM. Nên chạy trực tiếp theo từng nhóm quả (`--qua ... --ngay ...`) hoặc tự chạy trong terminal. Script tự bỏ qua camera đã có bản đồ.
- **Tập kiểm tra cuối:** script từ chối, trừ khi có `--tap-kiem-tra` (chỉ chạy 1 lần cuối).
- **Đã thử 07/12:**
  - Toàn bộ quy trình chạy được trên 1 camera thật với mô hình chạy thử chưa học: nạp 360 khung trong 17 s, chạy mô hình, chiếu lên vỏ, đếm, xuất bảng.
  - Kiểm phần đếm trên bản đồ "lý tưởng" dựng từ nhãn: cách `hang` đúng 31/40. Bản đồ nhãn ghép nhiều khung qua phép chiếu nên tự nó cũng nhiễu. Chọn luật đếm trên kết quả mô hình thật.

### Kết quả lần 1 (`u34_dot1`, 09/12/2026)

Thiết lập: 20 quả đợt 1, 40 camera. Mỗi quả được đếm bằng mô hình fold chưa từng thấy quả đó. Tập kiểm tra cuối chưa đụng tới.

- **Pixel (ngoài fold, trung bình 5 fold):**
  - Thân hộc: IoU 0,90.
  - Ranh: IoU 0,16, F1 0,46 với dung sai 3 px (precision 0,42, recall 0,50).
  - Số đo không tăng sau epoch 10.
- **Đếm theo camera:**

  | Cách | Đúng số hộc nhìn thấy | Đúng GT |
  |---|---|---|
  | Đối chứng "luôn 5 hộc" | 22/40 | 22/40 (55%) |
  | Luật cũ: `hang`, φ < 35° | 28/40 | 32/40 |
  | Mặc định mới: `tb` 0,05 / 26°, φ < 15° | 34/40 | 34/40 (85%) |
  | Chọn luật + φ ngoài fold (chọn trên 4 fold, đo trên fold còn lại) | 33/40 | 34/40 |

  Khi chọn ngoài fold, 4/5 fold chọn đúng luật mặc định mới, nên luật này không phải may mắn của một fold.
- **Góc nhìn:**
  - Với φ < 35°, một rãnh thường hiện thành 2 đường song song hoặc bắt chéo, nên đếm dư. Đây là sai số phép chiếu ở khung nhìn xiên.
  - Với φ < 12–15°, rãnh sắc và gọn. Thử φ = 8, 12, 15, 20, 25, 35 thì 12–15 tốt nhất.
- **Theo quả:**
  - Với luật mới, 2 camera cho cùng số ở cả 20/20 quả.
  - Đúng GT 17/20; đúng số hộc nhìn thấy 19/20.
  - Ba quả sai:
    - **N1V13C1** (3 hộc) đếm 4 ở cả 2 camera. Mô hình thấy thêm đường giống rãnh trong vùng khoanh là 1 hộc. Đây là lỗi mô hình; cần thêm quả 3 hộc hoặc quả có rãnh giả.
    - **N1V4C1-MOC** (nhìn thấy 6, GT 5) đếm 6. Đúng số nhìn thấy; sai GT vì có hộc lép chưa biết là hộc nào.
    - **N2V7C3** (nhìn thấy 5 có 1 lép, GT 4) đếm 5. Cũng đúng số nhìn thấy.
- **Hộc lép:**
  - N1V12C1 (6 → 5) và N1V11C3 (5 → 4) lại ra đúng GT, nhưng không phải vì mô hình nhận ra hộc lép (xem `xem_mo_hinh`): hộc 4 của N1V12C1 nằm ngoài dải hàng 20–80%; ranh 1|2 của N1V11C3 chạy ngang nên cách đếm theo góc không tính.
  - Hai quả lép còn lại thì không. Mô hình chưa học lép.
- **Giới hạn:** 20 quả là ít. Chênh 1–3 camera giữa các luật vẫn nằm trong mức ngẫu nhiên. Con số cuối chỉ có sau khi chạy tập kiểm tra một lần.
- **Phân tích lại:** `dem_ml/u34_dot1/dem.csv` và `luat.csv`; ảnh `ban_do/*.png` (trên: xác suất ranh trên vỏ kèm vạch đỉnh đếm được; dưới: bản đồ vỏ nhãn).

### Chạy thử trên toàn bộ hàng đợi (12/12/2026, `--tat-ca`, `danh_gia_tat_ca.py`)
Phạm vi: 151 camera / 76 lần quét của hàng đợi (trừ quả loại). Tập kiểm tra cuối không chạy.

Cách chạy:
- `python dem_hoc_ml.py --mo-hinh outputs/mo_hinh/u34_dot1 --tat-ca [--het-gio 400]`.
- Chọn mô hình: quả chưa train dùng `toan_bo`; lần quét khác của quả đã train dùng fold chưa thấy quả đó.
- Kết quả ghi vào `dem_ml/u34_dot1/dem_tat_ca.csv`; `dem.csv` của đợt 1 giữ nguyên.
- `python danh_gia_tat_ca.py` in bảng tổng hợp và ghi `danh_gia_tat_ca.csv` (mỗi lần quét 1 dòng).
- Ảnh các lần quét đếm sai: `dem_ml/u34_dot1/anh_sai/trang_*.jpg` (4 khung và bản đồ rãnh của 2 camera).

| Nhóm | Camera đúng GT | Luôn 5 | FFT plan_1 (mô hình trên cùng camera) |
|---|---|---|---|
| Đợt 1 (đã tô, ngoài fold) | 34/40 (85%) | 55% | 13/34 (30/34) |
| Quét lại quả đã train | 7/16 (44%) | 50% | 7/12 (7/12) |
| Quả chưa train (`toan_bo`) | 80/95 (84%) | 69% | 50/79 (70/79) |
| **Tất cả** | **121/151 (80%)** | 64% | 70/125 (107/125) |

- **2 camera cho cùng số:** 60/75 lần quét; 53/60 (88%) đúng GT, riêng quả chưa train 34/35.
- **2 camera lệch nhau:** 15 lần quét; 14 có 1 camera đúng. Chọn số lớn hơn chỉ đúng 7, nên coi đây là "cần xem lại".
- **Treo móc (MOC):** 11/20 camera; không MOC: 110/131.
- **Quét nhiều lần:** 6/10 quả quét ≥ 2 lần cho cùng số ở mọi camera.
- **22 lần quét có camera sai**, xem ảnh và chia nhóm:
  - **Hộc lép, đếm số hộc nhìn thấy (6):** N1V4C1 (2 lần quét), N2V7C3 (3 lần quét). N1V4C2 28/08 nghi lép: 2 camera đều ra 5, GT 4.
  - **Quả đặc biệt (8):**
    - N2V3C3_MOC vỡ dọc rãnh; N2V4C3 nứt; N1V4C2_BONUS 2 hộc, méo.
    - N1V13C1 3 hộc, có mảng lạ; N1V10C3 28/08, N1V14C1 28/08 méo nhiều thùy.
    - N2V5C3 lõm sâu, 3 hộc nhỏ; N2V5C1-MOC méo, treo lệch.
  - **Treo hoặc quay lỗi (2):** N1V2C2_MOC chỉ quay 651°; N1V6C2_MOC dư rãnh cạnh dây treo.
  - **Quả bình thường, chỉ 1 camera sai (6):** N1V8C1, N2V1C1, N1V7C1, N2V13C3, N2V17C2, N2V6C2_MOC.
  - Cách chia nhóm này chỉ soi trên các quả sai, nên chưa ra được tỷ lệ đúng trên "quả bình thường".

### Xem mô hình tô hộc (`xem_mo_hinh.py`)
Trang `outputs/xem_mo_hinh/index.html` (mở thẳng bằng trình duyệt). Gồm 9 quả đợt 1 (đúng, sai, lép) và 4 quả chưa tô (đợt 2–3). Mỗi quả có:
- ảnh khung: nhãn của bạn | hộc mô hình tô, kèm rãnh đỏ;
- bản đồ vỏ: nhãn | hộc mô hình | xác suất rãnh;
- video 1 vòng quay.

Quả đợt 1 dùng mô hình fold chưa thấy quả đó; quả mới dùng `toan_bo`. Nhận xét lấy từ `outputs/xem_mo_hinh/ghi_chu.json`.
- `python xem_mo_hinh.py`: chạy các quả chưa có (thêm `--qua ...`, `--lam-lai`).
- `python xem_mo_hinh.py --trang`: chỉ dựng lại trang.
Script chỉ đọc nhãn, không ghi vào `outputs/nhan_vo/`, và từ chối quả thuộc tập kiểm tra.
- Quả chưa tô, 12 quả (11/12/2026): đúng GT ở 20/24 camera (FFT plan_1 10/18 camera có FFT, mô hình 16/18 trên cùng các camera đó; luôn 5: 14/24).
  - Chọn quả: 4 quả chọn tay; 6 quả rút ngẫu nhiên theo nhóm (seed 2026); 2 ca khó (quả 2 hộc N1V4C2_BONUS, quả nứt N2V4C3).
  - 8 quả 2 camera cùng số: đúng cả 8. 4 quả 2 camera lệch nhau (N1V8C1, N1V6C2_MOC, N1V4C2_BONUS, N2V4C3): luôn có 1 camera đúng.
  - Lỗi: thiếu rãnh ở hộc hẹp hoặc rãnh nông (3 camera); dư 1 rãnh cạnh dây treo (1 camera).

## Kiểm tra đã làm

- Phép chiếu ảnh → vỏ được vector hóa bằng nghịch đảo giải tích của `dem_ghep.f_of_phi` (sai số 1e-11°). Kết quả trùng `ranh_video.pixel_ve_vo` (góc lệch ≤ 0.001°, hàng lệch 0), và đi vòng ảnh → vỏ → ảnh khớp tuyệt đối.
- Công cụ cũ `to_vung.py` đã chạy thử với phím/chuột giả lập trên ảnh khung plan_1.
- Web (2026-11-28, video thật N1V10C3, thư mục nhãn tạm), qua hết các mục:
  - **Mô hình nhãn:** khoanh chồng cắt đúng mép hộc cũ (lệch ≤ 1 px do làm tròn); khung train (đủ / thiếu cần xác nhận); gợi ý góc; điều kiện Xong; bản đồ vỏ lấy khung nhìn thẳng nhất; đổi số, mực, tẩy, hoàn tác; đọc lại JSON trùng tuyệt đối.
  - **API:** Flask test client; từ chối quả tập kiểm tra; Xong tự sang lần quét kế tiếp đã nạp sẵn.
  - **Xuất:** polygon trong `nhan.json` vẽ lại khớp mask (IoU 0,997).
  - **Trình duyệt:** khoanh, chọn số, phát video, không có lỗi console.
- Độ lệch phép chiếu: `do_moc.py` (mốc thật trên vỏ, 257 vết / 6 quả) và `do_lech_chieu.py` (vân gai). Kết quả ở `outputs/do_moc_tong.csv`, `outputs/do_lech_chieu.json`.
