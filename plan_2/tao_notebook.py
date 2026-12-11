"""Tao plan_2/train_colab.ipynb (notebook train tren Google Colab) tu cac o code ben duoi.

Mo hinh: U-Net (encoder ResNet34 ImageNet, segmentation_models_pytorch), 3 lop / pixel: 0 nen, 1 than hoc, 2 ranh
(ranh giua 2 hoc khac so), 255 bo qua. Du lieu = outputs/du_lieu.zip (xuat_du_lieu.py). 5 fold theo QUA (cot fold
trong chia_tap.csv) -> moi fold 1 mo hinh (du doan "ngoai fold" de chon luat dem cong bang) + 1 mo hinh tren toan bo
du lieu. Xuat ONNX (dau vao RGB 0..255, dau ra xac suat 3 lop) de dem tren may bang onnxruntime (dem_hoc_ml.py).

  python tao_notebook.py          # ghi train_colab.ipynb
"""
import json
import os

O = []


def md(s):
    O.append(dict(cell_type="markdown", metadata={}, source=s.strip("\n").splitlines(True)))


def code(s):
    O.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip("\n").splitlines(True)))


md("""
# Train mô hình tìm rãnh hộc sầu riêng (plan_2)

Mô hình U-Net (ResNet34) học 3 lớp cho từng điểm ảnh: **nền / thân hộc / rãnh giữa 2 hộc**. Dữ liệu là các khung train bạn đã khoanh trên web (`outputs/du_lieu.zip`).

Notebook train **5 mô hình theo fold** (mỗi mô hình không thấy 4 quả của fold đó, dùng để đếm thử công bằng trên chính 20 quả đã tô) và **1 mô hình trên toàn bộ dữ liệu**.

**Cách chạy**
1. `Runtime → Change runtime type → T4 GPU` (GPU miễn phí là đủ).
2. Tải `du_lieu.zip` lên Google Drive, vào thư mục `MyDrive/dem_hoc_sau/` (tạo thư mục nếu chưa có).
3. `Runtime → Run all`. Colab sẽ hỏi quyền đọc Google Drive, bấm cho phép.
4. Mất khoảng 45–60 phút. Mỗi mô hình xong được lưu ngay vào `MyDrive/dem_hoc_sau/mo_hinh/<tên lần chạy>/`. Nếu Colab bị ngắt giữa chừng, chạy lại thì các fold đã xong được bỏ qua.
5. Tải cả thư mục `mo_hinh/<tên lần chạy>` về máy, đặt vào `plan_2/outputs/mo_hinh/`.
""")

code(r'''
# ---------------- CAU HINH ----------------
import os, sys
THU_MUC_DRIVE = "/content/drive/MyDrive/dem_hoc_sau"   # noi dat du_lieu.zip va luu mo hinh
TEN_ZIP = "du_lieu.zip"
TEN_LAN_CHAY = "u34_dot1"        # ten thu muc ket qua (doi ten khi chay lai voi cau hinh khac)
ENCODER = "resnet34"
KICH_THUOC = (512, 384)          # (rong, cao) anh dua vao mo hinh; anh goc 960x720
SO_EPOCH = 60
BATCH = 8
LR = 3e-4
FOLDS = [0, 1, 2, 3, 4]
TRAIN_TOAN_BO = True             # them 1 mo hinh tren toan bo du lieu (dung cho qua moi / tap kiem tra)
TIEP_TUC = True                  # bo qua fold da co file .onnx trong thu muc ket qua
SEED = 2026

# chay thu tren may (khong phai Colab): python tao_notebook.py --thu ... dat cac bien moi truong nay
CHAY_THU = os.environ.get("DEM_HOC_CHAY_THU") == "1"
if CHAY_THU:
    THU_MUC_DRIVE = os.environ["DEM_HOC_THU_MUC"]
    KICH_THUOC, SO_EPOCH, BATCH, FOLDS = (256, 192), 1, 2, [0]
    TRAIN_TOAN_BO = os.environ.get("DEM_HOC_TOAN_BO") == "1"
print("chay thu" if CHAY_THU else "cau hinh:", ENCODER, KICH_THUOC, SO_EPOCH, "epoch, batch", BATCH)
''')

code(r'''
# ---------------- CAI DAT + DU LIEU ----------------
import subprocess, zipfile, shutil, glob, json, time
try:
    import google.colab  # noqa
    TREN_COLAB = True
except ImportError:
    TREN_COLAB = False

if TREN_COLAB:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "onnx", "onnxscript",
                    "onnxruntime"], check=True)
    from google.colab import drive
    drive.mount("/content/drive")
    os.makedirs(THU_MUC_DRIVE, exist_ok=True)
    LAM_VIEC = "/content"
else:
    LAM_VIEC = THU_MUC_DRIVE

zp = os.path.join(THU_MUC_DRIVE, TEN_ZIP)
if not os.path.exists(zp) and TREN_COLAB:
    print(f"khong thay {zp} -> chon file du_lieu.zip tu may de tai len")
    from google.colab import files
    up = files.upload()
    zp = os.path.join(LAM_VIEC, next(iter(up)))
DL = os.path.join(LAM_VIEC, "du_lieu")
if os.path.isdir(DL):
    shutil.rmtree(DL)
with zipfile.ZipFile(zp) as z:
    z.extractall(DL)
J = json.load(open(os.path.join(DL, "nhan.json"), encoding="utf-8"))
OUT = os.path.join(THU_MUC_DRIVE, "mo_hinh", TEN_LAN_CHAY)
os.makedirs(OUT, exist_ok=True)
print(len(J["images"]), "khung,", len(J["lan_quet"]), "lan quet,", len({l["key"] for l in J["lan_quet"]}), "qua; tao luc",
      J["info"]["tao_luc"], "->", OUT)
''')

code(r'''
# ---------------- DOC ANH + NHAN VAO RAM ----------------
import numpy as np, cv2
cv2.setNumThreads(0)
LQ = {l["id"]: l for l in J["lan_quet"]}
W, H = KICH_THUOC


def doc(im):
    a = cv2.imread(os.path.join(DL, im["file_name"]))[:, :, ::-1]          # RGB
    m = cv2.imread(os.path.join(DL, im["mask"]), cv2.IMREAD_UNCHANGED)
    return (cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA),
            cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST))


IM = J["images"]
if CHAY_THU:
    IM = [im for f in range(5) for im in [x for x in J["images"] if x["fold"] == f][:4]]
A, M = map(np.stack, zip(*[doc(im) for im in IM]))
FOLD = np.array([im["fold"] for im in IM])
QUA = np.array([LQ[im["lan_quet_id"]]["key"] for im in IM])
dem = np.array([(M == k).sum() for k in (0, 1, 2)], np.float64)
TAN_SUAT = dem / dem.sum()
W_LOP = np.sqrt(TAN_SUAT.max() / TAN_SUAT)                                  # lop hiem (ranh) nang hon
print(A.shape, "| ti le nen / than hoc / ranh:", np.round(TAN_SUAT, 4), "-> trong so", np.round(W_LOP, 2))
for f in sorted(set(FOLD)):
    print(f"fold {f}: {int((FOLD == f).sum())} khung, qua:", ", ".join(sorted(set(QUA[FOLD == f]))))
''')

code(r'''
# ---------------- TANG CUONG + DATASET ----------------
import torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
THIET_BI = "cuda" if torch.cuda.is_available() else "cpu"


def tang_cuong(a, m, rng):
    a = a.astype(np.float32)
    s, r = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
    T = cv2.getRotationMatrix2D((W / 2, H / 2), r, s)
    T[:, 2] += rng.uniform(-0.08, 0.08, 2) * (W, H)
    a = cv2.warpAffine(a, T, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    m = cv2.warpAffine(m, T, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    if rng.random() < 0.5:
        a, m = a[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5:
        a, m = a[::-1], m[::-1]
    a = a * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)                   # tuong phan / do sang
    a = a * rng.uniform(0.9, 1.1, 3)                                           # can bang trang
    if rng.random() < 0.3:
        a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:
        a = a + rng.normal(0, rng.uniform(2, 8), a.shape)
    return np.clip(a, 0, 255), m


class TapAnh(torch.utils.data.Dataset):
    def __init__(self, idx, tang):
        self.idx, self.tang = np.asarray(idx), tang

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        a, m = A[self.idx[i]], M[self.idx[i]]
        if self.tang:
            rng = np.random.default_rng((SEED, int(self.idx[i]), int(torch.randint(1 << 30, (1,)))))
            a, m = tang_cuong(a, m, rng)
        a = torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32).transpose(2, 0, 1))
        return a, torch.from_numpy(np.ascontiguousarray(m)).long()


class MoHinh(nn.Module):
    """Dau vao: anh RGB 0..255 (N, 3, H, W) float32 -> logit 3 lop. Chuan hoa ImageNet nam trong mo hinh."""

    def __init__(self, trong_so="imagenet"):
        super().__init__()
        self.net = smp.Unet(ENCODER, encoder_weights=trong_so, in_channels=3, classes=3)
        self.register_buffer("tb", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("lc", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, x):
        return self.net((x - self.tb) / self.lc)


class XacSuat(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return torch.softmax(self.m(x), 1)
''')

code(r'''
# ---------------- HAM MAT, DANH GIA, TRAIN ----------------
def ham_mat(lg, y, w_lop):
    lg = lg.float()
    ce = F.cross_entropy(lg, y, weight=w_lop, ignore_index=255)
    ok = (y != 255)[:, None].float()
    oh = F.one_hot(torch.where(y == 255, torch.zeros_like(y), y), 3).permute(0, 3, 1, 2).float() * ok
    p = lg.softmax(1) * ok
    dice = 1 - (2 * (p * oh).sum((0, 2, 3)) + 1) / (p.sum((0, 2, 3)) + oh.sum((0, 2, 3)) + 1)
    return ce + dice[1:].mean()


@torch.no_grad()
def du_doan(m, idx, bs=8):
    m.eval()
    out = []
    for i in range(0, len(idx), bs):
        x = torch.from_numpy(A[idx[i:i + bs]].astype(np.float32).transpose(0, 3, 1, 2)).to(THIET_BI)
        with torch.autocast("cuda", enabled=THIET_BI == "cuda"):
            out.append(torch.softmax(m(x).float(), 1).cpu().numpy())
    return np.concatenate(out)


def danh_gia(P, idx, tol=3):
    """IoU tung lop + ranh: precision / recall voi dung sai tol px (o kich thuoc KICH_THUOC)."""
    Y = M[idx]
    pr = P.argmax(1)
    ok = Y != 255
    iou = [float(((pr == k) & (Y == k) & ok).sum() / max(1, (((pr == k) | (Y == k)) & ok).sum())) for k in range(3)]
    tp_p = n_p = tp_r = n_r = 0
    for y, p, o in zip(Y, pr, ok):
        gt, pd = (y == 2), (p == 2) & o
        d_gt = cv2.distanceTransform((~gt).astype(np.uint8), cv2.DIST_L2, 3)
        d_pd = cv2.distanceTransform((~pd).astype(np.uint8), cv2.DIST_L2, 3)
        tp_p += int((pd & (d_gt <= tol)).sum()); n_p += int(pd.sum())
        tp_r += int((gt & (d_pd <= tol)).sum()); n_r += int(gt.sum())
    pre, rec = tp_p / max(1, n_p), tp_r / max(1, n_r)
    return dict(iou_nen=round(iou[0], 4), iou_than=round(iou[1], 4), iou_ranh=round(iou[2], 4),
                ranh_precision=round(pre, 4), ranh_recall=round(rec, 4),
                ranh_f1=round(2 * pre * rec / max(1e-9, pre + rec), 4))


def train(idx_tr, idx_val, ten):
    torch.manual_seed(SEED)
    m = MoHinh(None if CHAY_THU else "imagenet").to(THIET_BI)
    dl = torch.utils.data.DataLoader(TapAnh(idx_tr, True), batch_size=BATCH, shuffle=True, drop_last=True,
                                     num_workers=0 if CHAY_THU else 2, persistent_workers=not CHAY_THU)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=1e-4)
    tong_buoc = SO_EPOCH * len(dl)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=tong_buoc, pct_start=min(0.5, max(0.1, 3 / tong_buoc)))
    scaler = torch.amp.GradScaler("cuda", enabled=THIET_BI == "cuda")
    w_lop = torch.tensor(W_LOP, dtype=torch.float32, device=THIET_BI)
    lich_su, t0 = [], time.time()
    for ep in range(1, SO_EPOCH + 1):
        m.train()
        tong = 0.0
        for x, y in dl:
            x, y = x.to(THIET_BI, non_blocking=True), y.to(THIET_BI, non_blocking=True)
            with torch.autocast("cuda", enabled=THIET_BI == "cuda"):
                loss = ham_mat(m(x), y, w_lop)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tong += float(loss)
        dong = dict(epoch=ep, loss=round(tong / len(dl), 4), giay=round(time.time() - t0))
        if len(idx_val) and (ep % 10 == 0 or ep == SO_EPOCH):
            dong.update(danh_gia(du_doan(m, idx_val), idx_val))
        lich_su.append(dong)
        if ep % 5 == 0 or ep == SO_EPOCH or ep == 1:
            print(f"  [{ten}] " + ", ".join(f"{k} {v}" for k, v in dong.items()))
    return m, lich_su
''')

code(r'''
# ---------------- XUAT ONNX + ANH XEM ----------------
def xuat_onnx(m, duong_dan, idx_kt):
    m = m.eval().float().cpu()
    w = XacSuat(m).eval()
    x = torch.from_numpy(A[idx_kt[:2]].astype(np.float32).transpose(0, 3, 1, 2))
    kw = dict(input_names=["anh"], output_names=["xac_suat"], opset_version=17,
              dynamic_axes={"anh": {0: "n"}, "xac_suat": {0: "n"}})
    try:
        torch.onnx.export(w, x[:1], duong_dan, dynamo=False, **kw)
    except TypeError:                                                          # torch cu khong co tham so dynamo
        torch.onnx.export(w, x[:1], duong_dan, **kw)
    import onnxruntime as ort
    s = ort.InferenceSession(duong_dan, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = w(x).numpy()
    lech = float(np.abs(s.run(None, {"anh": x.numpy()})[0] - ref).max())
    assert lech < 1e-3, f"ONNX lech torch {lech}"
    m.to(THIET_BI)
    return lech


def anh_xem(P, idx, duong_dan, n=6):
    """Hang tren: nhan (do = ranh, xanh = than hoc); hang duoi: du doan (do = xac suat ranh)."""
    o = []
    for i in range(min(n, len(idx))):
        a = A[idx[i]][:, :, ::-1].astype(np.float32)
        y = M[idx[i]]
        g = a.copy()
        g[y == 1] = 0.6 * g[y == 1] + 0.4 * np.array([0, 200, 0])
        g[y == 2] = (0, 0, 255)
        p = a.copy()
        r = P[i, 2][..., None]
        p = (1 - r) * p + r * np.array([0, 0, 255])
        o.append(np.vstack([g, p]))
    cv2.imwrite(duong_dan, np.hstack(o).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
''')

code(r'''
# ---------------- 5 FOLD + TOAN BO ----------------
nhat_ky_p = os.path.join(OUT, "nhat_ky.json")
NK = json.load(open(nhat_ky_p, encoding="utf-8")) if os.path.exists(nhat_ky_p) else {}
NK["cau_hinh"] = dict(encoder=ENCODER, kich_thuoc=KICH_THUOC, so_epoch=SO_EPOCH, batch=BATCH, lr=LR, seed=SEED,
                      w_lop=W_LOP.round(3).tolist(), tan_suat=TAN_SUAT.round(5).tolist(), du_lieu_tao_luc=J["info"]["tao_luc"],
                      so_khung=len(IM), torch=torch.__version__, smp=smp.__version__, onnx_vao="anh: N x 3 x H x W, RGB 0..255",
                      onnx_ra="xac_suat: N x 3 x H x W (0 nen, 1 than hoc, 2 ranh)")
NK.setdefault("fold", {})
viec = [(f"fold{f}", np.flatnonzero(FOLD != f), np.flatnonzero(FOLD == f)) for f in FOLDS]
if TRAIN_TOAN_BO:
    viec.append(("toan_bo", np.arange(len(IM)), np.array([], int)))
for ten, i_tr, i_val in viec:
    p_onnx = os.path.join(OUT, ten + ".onnx")
    if TIEP_TUC and os.path.exists(p_onnx) and ten in NK["fold"]:
        print(f"{ten}: da co -> bo qua")
        continue
    print(f"{ten}: train {len(i_tr)} khung, kiem {len(i_val)} khung ({', '.join(sorted(set(QUA[i_val])))})")
    m, ls = train(i_tr, i_val, ten)
    lech = xuat_onnx(m, p_onnx, i_val if len(i_val) else i_tr)
    kq = dict(lich_su=ls, qua_kiem=sorted(set(QUA[i_val])), onnx=os.path.basename(p_onnx), onnx_lech=lech)
    if len(i_val):
        P = du_doan(m, i_val)
        kq["cuoi"] = danh_gia(P, i_val)
        anh_xem(P, i_val, os.path.join(OUT, ten + "_xem.jpg"))
    NK["fold"][ten] = kq
    json.dump(NK, open(nhat_ky_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{ten}: xong -> {p_onnx}" + (f" | {kq['cuoi']}" if 'cuoi' in kq else ""))
    del m
    if THIET_BI == "cuda":
        torch.cuda.empty_cache()
''')

code(r'''
# ---------------- TOM TAT ----------------
cuoi = {k: v["cuoi"] for k, v in NK["fold"].items() if "cuoi" in v}
for k, v in cuoi.items():
    print(k, v)
if cuoi:
    tb = {c: round(float(np.mean([v[c] for v in cuoi.values()])), 4) for c in next(iter(cuoi.values()))}
    print("trung binh cac fold:", tb)
    NK["trung_binh_fold"] = tb
    json.dump(NK, open(nhat_ky_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("ket qua trong", OUT, ":", sorted(os.listdir(OUT)))
if TREN_COLAB:
    from IPython.display import Image, display
    for f in sorted(glob.glob(os.path.join(OUT, "fold*_xem.jpg")))[:2]:
        display(Image(f, width=1200))
''')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--thu", help="chay thu cac o code tren may (can torch + smp): thu muc chua du_lieu.zip")
    a = ap.parse_args()
    if a.thu:
        os.environ.update(DEM_HOC_CHAY_THU="1", DEM_HOC_THU_MUC=a.thu)
        g = {"__name__": "__main__"}
        for i, ce in enumerate(O):
            if ce["cell_type"] == "code":
                print(f"===== o {i}")
                exec(compile("".join(ce["source"]), f"o{i}", "exec"), g)
        return
    nb = dict(cells=O, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4"),
                                     kernelspec=dict(name="python3", display_name="Python 3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=0)
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_colab.ipynb")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(nb, fh, ensure_ascii=False, indent=1)
    print("ghi", p, len(O), "o")


if __name__ == "__main__":
    main()
