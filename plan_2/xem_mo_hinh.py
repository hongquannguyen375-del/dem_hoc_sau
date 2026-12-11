"""XEM MO HINH TO HOC: cho mo hinh tu "to" hoc tren mot so qua dai dien de xem bang mat (trang HTML).

Qua dot 1 (da to): mo hinh fold CHUA TUNG THAY qua -> dat canh nhan cua nguoi to.
  - anh khung: dung cac khung train (outputs/du_lieu: anh + polygon), trai = nhan nguoi, phai = mo hinh to
    (moi vung lien cua lop "than hoc" bi ranh cat = 1 hoc, ghep so voi hoc nguoi bang Hungarian theo IoU);
  - ban do vo ca qua: nhan nguoi | hoc mo hinh (watershed cua xac suat ranh R, hat giua 2 dinh dem) | R;
  - video vong 1 (4 do / khung): trai = nhan nguoi chieu tu vo, phai = hoc mo hinh + xac suat ranh tung khung.
Qua chua to (dot 2-3, khong co trong dot 1): mo hinh toan_bo tu to (chay ca 180 khung), so voi GT.
Khong ghi vao outputs/nhan_vo, khong dung tap kiem tra cuoi.

  python xem_mo_hinh.py [--qua N2V7C2 ...] [--lam-lai]     # tinh tung camera -> outputs/xem_mo_hinh/cam/*.json
  python xem_mo_hinh.py --trang                             # chi dung lai index.html (doc ghi_chu.json)
  python xem_mo_hinh.py --kiem-vung                         # kiem: so vung hoc mo hinh = so dem (40 camera dot 1)
"""
import argparse
import csv
import html
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

import chung as c
import dem_hoc_ml as dm
import nhan_vo as nv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(c.OUT, "xem_mo_hinh")
DL = os.path.join(c.OUT, "du_lieu")
TEN_MH = "u34_dot1"
MH_DIR = os.path.join(c.OUT, "mo_hinh", TEN_MH)
DEM_DIR = os.path.join(dm.DEM_ML, TEN_MH)
FFT_CSV = os.path.join(HERE, "..", "plan_1", "outputs", "kiem_tra", "ket_qua.csv")   # chi doc
MAU = np.array(c.bang_mau(9), np.uint8)          # BGR, MAU[k - 1] = hoc k
LA = 100                                          # vung mo hinh khong ghep duoc voi hoc nao ("?")
VUNG_MIN = 1500                                   # px (960x720): vung than hoc nho hon -> bo
NGUONG_RANH = 0.25                                # xac suat ranh de cat hoc tren 1 khung
W_VO = 1080                                       # be rong anh ban do vo (6 px / o 2 do)
PW, PH = 480, 360                                 # 1 o anh (khung / video)

NHOM = [
    ("dung", "Đếm đúng, rãnh rõ", [("N2V7C2", None)]),
    ("dung4", "Đếm đúng, quả 4 hộc", [("N1V5C3", None)]),
    ("mo", "Đếm đúng nhưng rãnh mờ", [("N2V5C1", None)]),
    ("goc", "Sửa được nhờ chỉ dùng khung nhìn thẳng (±15° thay vì ±35°)", [("N1V3C3", None)]),
    ("sai", "Đếm sai", [("N1V13C1", None)]),
    ("lep_gt", "Có hộc lép: mô hình ra đúng GT (bỏ qua hộc lép)", [("N1V12C1", None)]),
    ("lep_thay", "Có hộc lép: mô hình đếm cả hộc lép", [("N2V7C3", None)]),
    ("lep_chua_ro", "Hộc lép chưa biết là hộc nào", [("N1V11C3", None), ("N1V4C1-MOC", None)]),
    ("moi", "Quả chưa tô: mô hình toan_bo tự tô (chưa từng thấy các quả này)",
     [("N2V13C2", "27082026"), ("N1V5C2", "27082026"), ("N1V8C1", "27082026"), ("N2V17C3", "27082026")]),
    # 11/12: kiem them. 6 qua rut ngau nhien (random.Random(2026)) theo nhom 4 hoc / 5 hoc / 5 hoc co hoc nho,
    # loai lan quet MOC cua qua dot 1 (cung qua) va qua loi goc quay; them 2 ca kho chon rieng.
    ("moi2", "Quả chưa tô, kiểm thêm: rút ngẫu nhiên theo nhóm 4 hộc / 5 hộc / 5 hộc có hộc nhỏ",
     [("N1V3C1", "28082026"), ("N2V10C2", "27082026"), ("N2V6C3", "27082026"), ("N1V6C2_MOC", "27082026"),
      ("N1V8C2", "27082026"), ("N2V9C1", "27082026")]),
    ("kho", "Quả chưa tô, ca khó: quả 2 hộc duy nhất và quả nứt",
     [("N1V4C2_BONUS", "28082026"), ("N2V4C3", "27082026")]),
]


# ---------------------------------------------------------------- du lieu
def cac_camera(qua, dkey=None):
    """(hang danh_sach_gan TREN, DUOI) cua 1 lan quet: dot 1 = lan quet da to xong; khac = theo dkey."""
    rows = c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv"))
    if dkey is None:
        rr = [r for r in rows if r["qua"] == qua and r["dot"] == "1" and r["da_gan"].startswith("xong")]
    else:
        rr = [r for r in rows if r["qua"] == qua and r["dkey"] == dkey]
    tap = {(r["qua"], r["dkey"]): r for r in c._doc_csv(c.CHIA_TAP)}
    for r in rr:
        if tap.get((r["qua"], r["dkey"]), {}).get("tap") == "kiem_tra":
            raise SystemExit(f"{qua} {r['dkey']} thuoc TAP KIEM TRA CUOI -> khong xem")
    return sorted(rr, key=lambda r: c.CAMS.index(r["cam"]))


def s_cua(r):
    return dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"], gt=int(r["GT"]))


_NJ = None


def nhan_json():
    global _NJ
    if _NJ is None:
        _NJ = json.load(open(os.path.join(DL, "nhan.json"), encoding="utf-8"))
    return _NJ


def khung_train(name, n=4):
    """Toi da n khung train cua camera (anh + polygon tung hoc), cach deu theo (vong, goc)."""
    J = nhan_json()
    imgs = sorted([im for im in J["images"] if os.path.basename(im["file_name"]).startswith(name + "_")],
                  key=lambda im: (im["vong"], im["theta"]))
    if len(imgs) > n:
        imgs = [imgs[i] for i in np.round(np.linspace(0, len(imgs) - 1, n)).astype(int)]
    out = []
    for im in imgs:
        anns = [a for a in J["annotations"] if a["image_id"] == im["id"]]
        out.append((im, anns))
    return out


def doc_fft():
    """FFT plan_1 (khong dung nhan): {(qua, ngay, phien, cam): n_fft}."""
    out = {}
    if os.path.exists(FFT_CSV):
        for r in csv.DictReader(open(FFT_CSV, encoding="utf-8-sig")):
            out.setdefault((r["sample_id"], r["day"], r["session"], r["cam"]), int(r["n_fft"]))
    return out


# ---------------------------------------------------------------- hoc mo hinh tren vo
def phan_vung(R, pk):
    """Hoc mo hinh tren vo (n x NB): watershed cua R (do cao), hat o giua 2 dinh ranh lien nhau, dai hang 45-55 %."""
    n, NB = R.shape
    ok = np.isfinite(R)
    K = len(pk)
    if K < 2:
        return np.where(ok, 1, 0).astype(np.int32)
    E = np.where(ok, np.clip(np.nan_to_num(R), 0, 1) * 254, 255).astype(np.uint8)
    E3 = np.hstack([E, E, E])
    m = np.zeros(E3.shape, np.int32)
    j0 = int(0.45 * n)
    j1 = max(j0 + 1, int(0.55 * n))
    for i in range(K):
        a, b = pk[i], pk[(i + 1) % K]
        mid = (a + ((b - a) % 360.0) / 2) % 360.0
        col = int(mid / dm.DA) % NB
        for t in range(3):
            m[j0:j1, t * NB + col] = i + 1
    L = ndimage.watershed_ift(E3, m)[:, NB:2 * NB].astype(np.int32)
    L[~ok] = 0
    return L


def ghep_so_vo(Lmh, L):
    """So vung mo hinh -> so hoc nguoi (Hungarian theo IoU tren dai hang 20-80 %). -> (bang doi, {k: (so, iou)})."""
    n = L.shape[0]
    j0, j1 = int(dm.DAI[0] * n), int(dm.DAI[1] * n)
    A = np.repeat(Lmh, L.shape[1] // Lmh.shape[1], axis=1)[j0:j1]
    B = L[j0:j1]
    ks = [k for k in np.unique(A) if k > 0]
    ss = [s for s in np.unique(B) if 1 <= s <= 9]
    doi = np.zeros(max(ks + [0]) + 1, np.int32)
    tt = {}
    if ks and ss:
        I = np.array([[np.sum((A == k) & (B == s)) for s in ss] for k in ks], np.float64)
        U = np.array([[np.sum((A == k) & (B >= 1) & (B <= 9)) + np.sum(B == s) for s in ss] for k in ks]) - I
        iou = I / np.maximum(U, 1)
        ri, ci = linear_sum_assignment(-iou)
        for i, j in zip(ri, ci):
            if iou[i, j] > 0.2:
                doi[ks[i]] = ss[j]
                tt[int(ks[i])] = (int(ss[j]), round(float(iou[i, j]), 3))
    for k in ks:
        if doi[k] == 0:
            doi[k] = LA
            tt[int(k)] = (None, 0.0)
    return doi, tt


# ---------------------------------------------------------------- ve
def ghi_so(out, lab, nho=200):
    h = out.shape[0]
    fs = 0.5 if h <= 400 else 0.9
    for v in np.unique(lab):
        if v == 0 or v == nv.BO:
            continue
        m = (lab == v).astype(np.uint8)
        if m.sum() < nho:
            continue
        dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        t = str(int(v)) if 1 <= v <= 9 else "?"
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        p = (int(x - tw / 2), int(y + th / 2))
        cv2.putText(out, t, p, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, t, p, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)


def to_mau(img, lab, alpha=0.42, lep=(), so=True, vien=True):
    """Phu mau hoc len anh: lab 0 = khong, 1..9 = so hoc, LA = '?' (xam soc), nv.BO = khong chac (xam soc).
    Hoc lep: soc toi."""
    out = img.astype(np.float32)
    h, w = lab.shape
    soc = ((np.add.outer(np.arange(h), np.arange(w)) // 6) % 2) == 0
    for v in np.unique(lab):
        if v == 0:
            continue
        m = lab == v
        col = MAU[v - 1].astype(np.float32) if 1 <= v <= 9 else np.array([150, 150, 150], np.float32)
        out[m] = out[m] * (1 - alpha) + col * alpha
        if v in lep or not 1 <= v <= 9:
            mm = m & soc
            out[mm] *= 0.5
    out = np.clip(out, 0, 255).astype(np.uint8)
    if vien:
        b = np.zeros((h, w), bool)
        b[:, 1:] |= (lab[:, 1:] != lab[:, :-1]) & ((lab[:, 1:] > 0) | (lab[:, :-1] > 0))
        b[1:, :] |= (lab[1:, :] != lab[:-1, :]) & ((lab[1:, :] > 0) | (lab[:-1, :] > 0))
        out[b] = (255, 255, 255)
    if so:
        ghi_so(out, lab)
    return out


def phu_ranh(img, pr, a_max=0.85):
    a = np.clip(pr * a_max, 0, a_max)[..., None]
    return (img.astype(np.float32) * (1 - a) + np.array([0, 0, 255], np.float32) * a).astype(np.uint8)


def nho(x, interp=cv2.INTER_NEAREST):
    if x.dtype == np.int32 or x.dtype == np.int64:
        return cv2.resize(x.astype(np.float32), (PW, PH), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    return cv2.resize(x, (PW, PH), interpolation=interp)


# ---------------------------------------------------------------- mo hinh tren 1 khung
def du_doan_khung(sess, img):
    """-> (lop 720x960: 0 nen / 1 than / 2 ranh, xac suat ranh 720x960, vung hoc 1..k phu kin qua, k).
    Ranh (xac suat > NGUONG_RANH) duoc noi rong ~10 px de khep cac khe ho nho; moi loi lien con lai (>= VUNG_MIN) la 1 hoc,
    roi lan ra phu kin qua theo xac suat ranh (watershed) -> ranh khong khep kin van co the lam 2 hoc dinh nhau."""
    P = dm.du_doan(sess, [img])[0]
    up = cv2.resize(np.ascontiguousarray(P.transpose(1, 2, 0)), (c.WW, c.WH), interpolation=cv2.INTER_LINEAR)
    lop = up.argmax(-1)
    pr = up[..., 2]
    qua = lop != 0
    ranh = cv2.dilate((pr > NGUONG_RANH).astype(np.uint8), np.ones((5, 5), np.uint8), iterations=2).astype(bool)
    comp, k = ndimage.label(qua & ~ranh)
    dt = np.bincount(comp.ravel(), minlength=k + 1)
    giu = np.zeros(k + 1, np.int32)
    j = 0
    for i in range(1, k + 1):
        if dt[i] >= VUNG_MIN:
            j += 1
            giu[i] = j
    mk = giu[comp]
    mk[~qua] = -1
    E = (np.clip(pr, 0, 1) * 254).astype(np.uint8)[::2, ::2]           # nua do phan giai cho nhanh
    lab = ndimage.watershed_ift(E, np.ascontiguousarray(mk[::2, ::2]))
    lab = cv2.resize(lab.astype(np.float32), (c.WW, c.WH), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    lab = np.where(qua & (lab > 0), lab, 0).astype(np.int32)
    return lop, pr, lab, j


def ghep_khung(comp, k, user):
    """Vung mo hinh (1..k) <-> hoc nguoi {so: mask}. -> (lab mo hinh theo so nguoi / LA, bang tung hoc, so vung '?')."""
    ss = sorted(user)
    lab = np.zeros(comp.shape, np.int32)
    hoc = {s: dict(so=s, iou=0.0, vung=0, tach=False) for s in ss}
    if k == 0:
        return lab, hoc, 0
    dt = np.bincount(comp.ravel(), minlength=k + 1)
    I = np.array([[np.sum((comp == i) & user[s]) for s in ss] for i in range(1, k + 1)], np.float64)
    U = dt[1:, None] + np.array([user[s].sum() for s in ss])[None] - I
    iou = I / np.maximum(U, 1)
    gan = {}
    if ss:
        ri, ci = linear_sum_assignment(-iou)
        for i, j in zip(ri, ci):
            if iou[i, j] > 0.3:
                gan[i + 1] = ss[j]
    la = 0
    for i in range(1, k + 1):
        if i in gan:
            s = gan[i]
        else:
            j = int(np.argmax(I[i - 1])) if ss else -1
            if j >= 0 and I[i - 1, j] / dt[i] > 0.5 and any(v == ss[j] for v in gan.values()):
                s = ss[j]
                hoc[s]["tach"] = True
            else:
                s = LA
                la += 1
        lab[comp == i] = s
        if s != LA:
            hoc[s]["vung"] += 1
    for s in ss:
        m = lab == s
        inter = np.sum(m & user[s])
        hoc[s]["iou"] = round(float(inter / max(1, np.sum(m | user[s]))), 3)
    return lab, hoc, la


def mask_poly(segs, shape=(c.WH, c.WW)):
    m = np.zeros(shape, np.uint8)
    for p in segs:
        q = np.round(np.asarray(p, np.float64).reshape(-1, 2)).astype(np.int32)
        if len(q) >= 3:
            cv2.fillPoly(m, [q], 1)
    return m.astype(bool)


# ---------------------------------------------------------------- chieu vo -> khung
def chieu(hh, f, L, buoc=2):
    """Ban do vo L (n x m o, m = 720 hoac 180) -> nhan tren anh (720/buoc x 960/buoc), nhu NhanVo.anh_nhan."""
    J, PSI, PHI, GAN = hh.ban_do_vo(f["theta"], f["ru"], f["rd"], buoc=buoc)
    with np.errstate(invalid="ignore"):
        trong = ~GAN & (np.abs(PHI) < nv.PHI_HIEN)
    j = np.clip(np.round(np.nan_to_num(J)), 0, hh.n_rows - 1).astype(np.int64)
    a = (np.nan_to_num(PSI) / (360.0 / L.shape[1])).astype(np.int64) % L.shape[1]
    return np.where(trong, L[j, a], 0)


# ---------------------------------------------------------------- 1 camera
def lam_camera(r, mh, toan_bo, nhom, fft, lam_lai=False):
    s = s_cua(r)
    cam = r["cam"]
    name = c.ten(s, cam)
    p_json = os.path.join(OUT, "cam", name + ".json")
    if os.path.exists(p_json) and not lam_lai:
        return json.load(open(p_json, encoding="utf-8"))
    t0 = time.time()
    print(f"[{name}]", flush=True)
    ten_mh = "toan_bo" if toan_bo else mh.ten_cho(r.get("fold"))
    sess = mh.phien(ten_mh)
    lq = c.LanQuet(s, cam, buoc=4)
    keys = sorted(lq.frames)
    # --- ban do ranh tren vo
    if toan_bo:
        p_kh = os.path.join(OUT, "khung", name + ".npz")
        p_R = os.path.join(OUT, "khung", name + "_R.npz")
        os.makedirs(os.path.dirname(p_kh), exist_ok=True)
        if os.path.exists(p_kh) and os.path.exists(p_R):        # da chay mo hinh 180 khung: dung lai
            R = np.load(p_R)["R"]
        else:
            R, _, _ = dm.ban_do_ranh(lq, sess, lo=4, luu_khung=p_kh)
            np.savez_compressed(p_R, R=R.astype(np.float32), mo_hinh=ten_mh)
    else:
        R = np.load(os.path.join(DEM_DIR, "ban_do", name + ".npz"))["R"]
        p_kh = os.path.join(DEM_DIR, "khung", name + ".npz")
    with np.load(p_kh) as z:
        KH = {k: z[k] for k in z.files}
    lech = float(np.max(np.abs(c.wrap180(KH["theta"] - np.array([lq.frames[k]["theta"] for k in keys]))))) \
        if len(KH["theta"]) == len(keys) else 999.0
    if lech > 0.1:
        raise SystemExit(f"{name}: khung video khong khop khung da luu (lech {lech})")
    so, pk, _ = dm.dem(R, **dm.LUAT_MAC_DINH)
    Lmh = phan_vung(R, pk)
    nh = None if toan_bo else dm.nhan_cua(name, s, cam, lq)
    if nh is not None:
        doi, tt = ghep_so_vo(Lmh, nh["L"])
        Ld = doi[Lmh]
        lep = set(int(v) for v in nh["lep"])
    else:
        Ld, tt, lep = Lmh, {}, set()
    os.makedirs(os.path.join(OUT, "anh"), exist_ok=True)
    # --- anh ban do vo: nhan nguoi | hoc mo hinh | R
    n = R.shape[0]
    hh2 = n * 2
    dai = []
    if nh is not None:
        dai.append(to_mau(np.full((hh2, W_VO, 3), 235, np.uint8),
                          cv2.resize(nh["L"].astype(np.uint8), (W_VO, hh2), interpolation=cv2.INTER_NEAREST).astype(np.int32),
                          alpha=0.9, lep=lep))
    dai.append(to_mau(np.full((hh2, W_VO, 3), 235, np.uint8),
                      cv2.resize(Ld.astype(np.int32).astype(np.float32), (W_VO, hh2), interpolation=cv2.INTER_NEAREST).astype(np.int32),
                      alpha=0.9))
    a = cv2.applyColorMap((np.clip(np.nan_to_num(R), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = cv2.resize(a, (W_VO, hh2), interpolation=cv2.INTER_NEAREST)
    for g in pk:
        x = int(g / 360.0 * W_VO)
        cv2.line(a, (x, 0), (x, hh2 - 1), (0, 255, 0), 1)
    for y in (int(dm.DAI[0] * n) * 2, int(dm.DAI[1] * n) * 2):
        cv2.line(a, (0, y), (W_VO - 1, y), (255, 255, 255), 1)
    dai.append(a)
    ke = np.full((8, W_VO, 3), 40, np.uint8)
    vo = []
    for d in dai:
        vo += [d, ke]
    truc = np.full((22, W_VO, 3), 40, np.uint8)
    for g in range(0, 360, 45):
        x = int(g / 360.0 * W_VO)
        cv2.line(truc, (x, 0), (x, 5), (200, 200, 200), 1)
        cv2.putText(truc, f"{g}", (x + 2, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1, cv2.LINE_AA)
    f_vo = f"anh/{name}_vo.jpg"
    cv2.imwrite(os.path.join(OUT, f_vo), np.vstack(vo + [truc]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    # --- anh khung: trai nhan nguoi (hoac anh goc), phai mo hinh to
    khung = []
    hang = []
    if nh is not None:
        ds = [(cv2.imread(os.path.join(DL, im["file_name"])), im, anns) for im, anns in khung_train(name)]
    else:
        ds = []
        for g in (0, 90, 180, 270):
            k = lq.tim(1, g)
            if k not in [d[1] for d in ds]:
                ds.append((lq.anh(k), k, None))
    for img, im, anns in ds:
        lop, pr, comp, kc = du_doan_khung(sess, img)
        if anns is not None:
            user = {}
            lep_k = set()
            for an in anns:
                m = mask_poly(an["segmentation"])
                user[an["so_hoc"]] = user.get(an["so_hoc"], np.zeros_like(m)) | m
                if an.get("lep"):
                    lep_k.add(an["so_hoc"])
            lab_u = np.zeros((c.WH, c.WW), np.int32)
            for so_, m in user.items():
                lab_u[m] = so_
            lab_m, hoc, la = ghep_khung(comp, kc, user)
            trai = to_mau(nho(img, cv2.INTER_AREA), nho(lab_u), lep=lep_k)
            mo_ta = dict(goc=round(float(im["theta"]), 1), vong=im["vong"], la=la,
                         hoc=[dict(hoc[s_], lep=s_ in lep_k) for s_ in sorted(hoc)])
        else:
            f = lq.frames[im]
            Lp = chieu(lq, f, Ld, buoc=1)
            lab_m = np.zeros((c.WH, c.WW), np.int32)
            for i in range(1, kc + 1):
                v = Lp[comp == i]
                v = v[v > 0]
                lab_m[comp == i] = np.bincount(v).argmax() if len(v) else LA
            trai = nho(img, cv2.INTER_AREA)
            mo_ta = dict(goc=round(float(f["theta"]), 1), vong=f["vong"], la=int(np.sum(np.unique(lab_m) == LA)),
                         so_vung=int(kc))
        phai = phu_ranh(to_mau(nho(img, cv2.INTER_AREA), nho(lab_m), so=False), nho(pr, cv2.INTER_AREA))
        ghi_so(phai, nho(lab_m))
        hang.append(np.hstack([trai, np.full((PH, 6, 3), 255, np.uint8), phai]))
        khung.append(mo_ta)
    f_kh = f"anh/{name}_khung.jpg"
    cach = np.full((6, 2 * PW + 6, 3), 255, np.uint8)
    xs = []
    for h_ in hang:
        xs += [h_, cach]
    cv2.imwrite(os.path.join(OUT, f_kh), np.vstack(xs[:-1]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    # --- video vong 1
    import imageio_ffmpeg
    f_vid = f"video/{name}.mp4"
    os.makedirs(os.path.join(OUT, "video"), exist_ok=True)
    w = imageio_ffmpeg.write_frames(os.path.join(OUT, f_vid), (2 * PW, PH), fps=10, codec="libx264", quality=7,
                                    macro_block_size=8, pix_fmt_in="rgb24")
    w.send(None)
    for i, k in enumerate(keys):
        if k[0] != 0:
            continue
        f = lq.frames[k]
        img = nho(lq.anh(k), cv2.INTER_AREA)
        if nh is not None:
            trai = to_mau(img, chieu(lq, f, nh["L"]).astype(np.int32), lep=lep)
        else:
            trai = img
        pr = cv2.resize(KH["ranh"][i].astype(np.float32) / 255.0, (PW, PH), interpolation=cv2.INTER_AREA)
        lm = chieu(lq, f, Ld).astype(np.int32)
        phai = phu_ranh(to_mau(img, lm, alpha=0.3, so=False), pr)
        ghi_so(phai, lm, nho=600)
        fr = np.hstack([trai, phai])
        cv2.putText(fr, f"{f['theta']:.0f} do", (8, PH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        w.send(np.ascontiguousarray(fr[:, :, ::-1]).tobytes())
    w.close()
    del lq
    kq = dict(ten=name, qua=r["qua"], ngay=r["ngay"], dkey=r["dkey"], phien=r["phien"], cam=cam, nhom=nhom,
              fold=r.get("fold", ""), mo_hinh=ten_mh, GT=int(r["GT"]), hoc_nho=r.get("hoc_nho", ""),
              so_hoc_nhan=None if nh is None else nh["so_hoc"], hoc_lep=sorted(lep), dem=so, goc_ranh=pk,
              vung_vo={str(k): v for k, v in tt.items()}, khung=khung, fft=fft.get((r["qua"], r["ngay"], r["phien"], cam)),
              anh_vo=f_vo, anh_khung=f_kh, video=f_vid, giay=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(p_json), exist_ok=True)
    json.dump(kq, open(p_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"    dem {so} (GT {kq['GT']}, nhan {kq['so_hoc_nhan']}) {kq['giay']}s", flush=True)
    return kq


# ---------------------------------------------------------------- kiem
def kiem_vung():
    rows = c._doc_csv(os.path.join(DEM_DIR, "dem.csv"))
    sai = 0
    for r in rows:
        R = np.load(os.path.join(DEM_DIR, "ban_do", r["ten"] + ".npz"))["R"]
        so, pk, _ = dm.dem(R, **dm.LUAT_MAC_DINH)
        L = phan_vung(R, pk)
        n = R.shape[0]
        k = len([v for v in np.unique(L[int(dm.DAI[0] * n):int(dm.DAI[1] * n)]) if v > 0])
        if k != int(r["dem"]):
            sai += 1
            print(f"  {r['ten']}: so vung {k} != dem {r['dem']}")
    print(f"kiem vung: {len(rows) - sai}/{len(rows)} camera so vung = so dem")


# ---------------------------------------------------------------- trang HTML
CSS = """
:root{--nen:#f6f5f2;--the:#fff;--chu:#1d1d1b;--mo:#6b6a65;--vien:#e2e0da;--xanh:#1f7a4d;--do:#b3261e;--vang:#946200;
--xanh-n:#e3f2ea;--do-n:#fbe7e5;--vang-n:#fbf0d6}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--nen:#171716;--the:#222220;--chu:#ecebe6;--mo:#a3a29c;
--vien:#3a3936;--xanh:#6fd19c;--do:#ff8a80;--vang:#f2c14e;--xanh-n:#1d3328;--do-n:#3d2221;--vang-n:#3a3020}}
*{box-sizing:border-box}body{margin:0;background:var(--nen);color:var(--chu);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:24px 16px 80px}h1{font-size:26px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 12px;
padding-top:12px;border-top:1px solid var(--vien)}h3{font-size:17px;margin:0}.mo{color:var(--mo)}
.the{background:var(--the);border:1px solid var(--vien);border-radius:10px;padding:16px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:6px 10px;border-bottom:1px solid var(--vien);
text-align:left}th{font-weight:600;color:var(--mo);font-size:13px}.so{text-align:right}
.chip{display:inline-block;padding:2px 9px;border-radius:99px;font-size:13px;font-weight:600;margin-left:8px}
.ok{background:var(--xanh-n);color:var(--xanh)}.sai{background:var(--do-n);color:var(--do)}.vua{background:var(--vang-n);color:var(--vang)}
.dau{display:flex;flex-wrap:wrap;align-items:baseline;gap:6px 16px}.kv{display:flex;flex-wrap:wrap;gap:4px 18px;margin:8px 0;font-size:14px}
.kv b{font-variant-numeric:tabular-nums}.cam{margin-top:14px}.cam h4{margin:10px 0 6px;font-size:15px}
img,video{max-width:100%;height:auto;border-radius:6px;display:block}.chu-thich{font-size:13px;color:var(--mo);margin:4px 0 10px}
.nx{background:var(--nen);border-left:3px solid var(--mo);padding:8px 12px;margin:10px 0;border-radius:4px}
.luoi{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:12px 0}
.o{background:var(--the);border:1px solid var(--vien);border-radius:8px;padding:10px 12px}.o .lon{font-size:24px;font-weight:700}
.bang{max-width:640px;margin:8px 0 16px}.bang td.d{color:var(--xanh);font-weight:700}.bang td.s{color:var(--do);font-weight:700}
h2+h3,.luoi+h3,div+h3{margin-top:18px}
details summary{cursor:pointer;color:var(--mo);font-size:14px;margin:6px 0}.chu-giai span{display:inline-block;margin-right:14px}
"""


def ty_le(a, b):
    return f"{a}/{b} ({100 * a / max(1, b):.0f}%)"


def tong_hop_dot1(fft):
    """So lieu dau trang: 40 camera dot 1 (dem.csv) + FFT plan_1 cung lan quet + do pixel (nhat_ky.json)."""
    rows = c._doc_csv(os.path.join(DEM_DIR, "dem.csv"))
    ds = {(r["qua"], r["ngay"]): r for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv")) if r["dot"] == "1"}
    n = len(rows)
    md = sum(int(r["dem"]) == int(r["GT"]) for r in rows)
    mn = sum(int(r["dem"]) == int(r["so_hoc_nhan"]) for r in rows)
    l5 = sum(int(r["GT"]) == 5 for r in rows)
    ff = []
    for r in rows:
        d = ds.get((r["qua"], r["ngay"]))
        v = fft.get((r["qua"], r["ngay"], d["phien"] if d else "", r["cam"]))
        if v is not None:
            ff.append((v == int(r["GT"]), int(r["dem"]) == int(r["GT"])))
    by = {}
    for r in rows:
        by.setdefault(r["qua"], {})[r["cam"]] = r
    qd = sum(all(int(v["dem"]) == int(v["GT"]) for v in m.values()) for m in by.values())
    qn = sum(all(int(v["dem"]) == int(v["so_hoc_nhan"]) for v in m.values()) for m in by.values())
    nk = json.load(open(os.path.join(MH_DIR, "nhat_ky.json"), encoding="utf-8"))["trung_binh_fold"]
    return dict(n=n, md=md, mn=mn, l5=l5, ff=sum(a for a, _ in ff), mff=sum(b for _, b in ff), nff=len(ff), nq=len(by),
                qd=qd, qn=qn, nk=nk)


def chip_cam(k):
    if k["so_hoc_nhan"] is None:
        return ("ok", "đúng GT") if k["dem"] == k["GT"] else ("sai", f"GT {k['GT']}")
    if k["dem"] == k["GT"]:
        return "ok", "đúng GT"
    if k["dem"] == k["so_hoc_nhan"]:
        return "vua", "đúng số nhìn thấy, khác GT"
    return "sai", "sai"


def mo_ta_khung(m, co_nhan):
    if co_nhan:
        ps = []
        for h in m["hoc"]:
            t = f"hộc {h['so']}{' (lép)' if h['lep'] else ''}: "
            t += "bỏ sót" if h["vung"] == 0 else f"IoU {h['iou']:.2f}" + (", bị tách" if h["tach"] else "")
            ps.append(t)
        if m["la"]:
            ps.append(f"{m['la']} vùng thừa (?)")
        return f"Góc {m['goc']:.0f}°, vòng {m['vong']}: " + "; ".join(ps)
    return f"Góc {m['goc']:.0f}°, vòng {m['vong']}: mô hình thấy {m['so_vung']} vùng hộc" + \
        (f", {m['la']} vùng không khớp bản đồ vỏ (?)" if m["la"] else "")


def tong_hop_moi(cams):
    """Qua chua to (mo hinh toan_bo): dung GT theo camera / theo qua, so voi FFT va 'luon 5'."""
    n = md = l5 = nff = ff = mff = qd = nq = 0
    hang = []
    for nid, _, ds in NHOM:
        for qua, dkey in ds:
            if dkey is None or (qua, dkey) not in cams:
                continue
            m = cams[(qua, dkey)]
            gt = next(iter(m.values()))["GT"]
            nq += 1
            qd += all(m[cm]["dem"] == gt for cm in m)
            for cm in c.CAMS:
                if cm not in m:
                    continue
                k = m[cm]
                n += 1
                md += k["dem"] == gt
                l5 += gt == 5
                if k["fft"] is not None:
                    nff += 1
                    ff += k["fft"] == gt
                    mff += k["dem"] == gt
            hang.append((qua, gt, [m[cm]["dem"] if cm in m else None for cm in c.CAMS],
                         [m[cm]["fft"] if cm in m else None for cm in c.CAMS]))
    return dict(n=n, md=md, l5=l5, nff=nff, ff=ff, mff=mff, qd=qd, nq=nq, hang=hang)


def trang():
    fft = doc_fft()
    T = tong_hop_dot1(fft)
    gc_p = os.path.join(OUT, "ghi_chu.json")
    gc = json.load(open(gc_p, encoding="utf-8")) if os.path.exists(gc_p) else {}
    cams = {}
    for f in sorted(os.listdir(os.path.join(OUT, "cam"))):
        k = json.load(open(os.path.join(OUT, "cam", f), encoding="utf-8"))
        cams.setdefault((k["qua"], k["dkey"]), {})[k["cam"]] = k
    e = html.escape
    nk = T["nk"]
    o = [f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Mô hình tô hộc</title><style>{CSS}</style></head><body><main>
<h1>Mô hình tự tô hộc sầu riêng</h1>
<p class="mo">Mô hình {TEN_MH} (U-Net ResNet34, 3 lớp: nền / thân hộc / rãnh), học từ 288 khung bạn đã khoanh của 20 quả đợt 1.
Mỗi quả đợt 1 dưới đây được tô bằng mô hình <b>fold chưa từng thấy quả đó</b>. Quả chưa tô dùng mô hình toan_bo.
Tập kiểm tra cuối chưa đụng tới.</p>
<h2>Nhãn có giúp thuật toán nhìn đúng hộc không?</h2>
<p>Cùng 40 camera / {T['nq']} quả đợt 1, so số đếm với GT (số hộc có múi):</p>
<div class="luoi">
<div class="o"><div class="mo">Đoán "luôn 5 hộc"</div><div class="lon">{ty_le(T['l5'], T['n'])}</div></div>
<div class="o"><div class="mo">FFT plan_1 (không dùng nhãn)*</div><div class="lon">{ty_le(T['ff'], T['nff'])}</div></div>
<div class="o"><div class="mo">Mô hình học từ nhãn</div><div class="lon">{ty_le(T['md'], T['n'])}</div></div>
<div class="o"><div class="mo">Theo quả (2 camera cùng đúng)</div><div class="lon">{T['qd']}/{T['nq']}</div></div>
</div>
<p class="mo">* FFT plan_1 chỉ có kết quả cho {T['nff']}/{T['n']} camera (3 quả chưa từng chạy FFT). Trên đúng
{T['nff']} camera đó, mô hình đúng {ty_le(T['mff'], T['nff'])}.</p>
<p>So với số hộc <b>nhìn thấy</b> bạn đã khoanh (gồm hộc lép): mô hình đúng {ty_le(T['mn'], T['n'])} camera,
{T['qn']}/{T['nq']} quả. Ở mức điểm ảnh (khung của quả mô hình chưa thấy): thân hộc IoU {nk['iou_than']:.2f};
rãnh F1 {nk['ranh_f1']:.2f} với dung sai 3 px (precision {nk['ranh_precision']:.2f}, recall {nk['ranh_recall']:.2f}).</p>
{('<div class="nx">' + e(gc['tong']) + '</div>') if gc.get('tong') else ''}
{bang_moi(tong_hop_moi(cams), e)}
<details><summary>Cách đọc hình</summary><div class="chu-thich">
<p><b>Ảnh khung</b> (mỗi hàng 1 khung): trái là hộc bạn khoanh, phải là hộc mô hình tô. Mô hình tô bằng cách lấy mỗi vùng liền
của lớp "thân hộc" (bị rãnh cắt ra) làm 1 hộc, rồi ghép với hộc của bạn theo độ chồng (IoU) để cùng số, cùng màu.
Vệt đỏ là xác suất rãnh của mô hình. Sọc tối là hộc lép. Xám sọc "?" là vùng mô hình tô mà không khớp hộc nào.</p>
<p><b>Bản đồ vỏ</b> (cả vòng quả, trục ngang là góc 0–360°, trục dọc là dọc thân quả): dải trên là nhãn của bạn, dải giữa là hộc
mô hình (chia vỏ theo các rãnh mô hình tìm được), dải dưới là xác suất rãnh trên vỏ (vạch xanh = rãnh được đếm, 2 vạch trắng
= dải 20–80% chiều dài dùng để đếm). Bản đồ chỉ lấy phần vỏ nhìn gần thẳng (±15°).</p>
<p><b>Video</b> (vòng 1, 4°/khung): trái là nhãn của bạn chiếu từ bản đồ vỏ (gần đúng, lệch vài px), phải là hộc mô hình
chiếu từ bản đồ vỏ cộng xác suất rãnh của chính khung đó.</p></div></details>"""]
    for nid, tieu_de, ds in NHOM:
        o.append(f"<h2>{e(tieu_de)}</h2>")
        for qua, dkey in ds:
            m = next((v for (q, d), v in cams.items() if q == qua and (dkey is None or d == dkey)), None)
            if not m:
                o.append(f'<div class="the"><h3>{e(qua)}</h3><p class="mo">chưa tính</p></div>')
                continue
            k0 = next(iter(m.values()))
            dem = " / ".join(f"{m[cm]['dem']}" for cm in c.CAMS if cm in m)
            fft_s = " / ".join("–" if m[cm]["fft"] is None else str(m[cm]["fft"]) for cm in c.CAMS if cm in m)
            lep = k0["hoc_lep"]
            o.append(f'<div class="the"><div class="dau"><h3>{e(qua)} <span class="mo">({k0["ngay"]})</span></h3>')
            for cm in c.CAMS:
                if cm in m:
                    cl, t = chip_cam(m[cm])
                    o.append(f'<span class="chip {cl}">{"trên" if cm == "CAM_TREN" else "dưới"}: {e(t)}</span>')
            o.append('</div><div class="kv">')
            o.append(f"<span>GT (hộc có múi) <b>{k0['GT']}</b></span>")
            if k0["so_hoc_nhan"] is not None:
                o.append(f"<span>Bạn khoanh (nhìn thấy) <b>{k0['so_hoc_nhan']}</b></span>")
                o.append(f"<span>Hộc lép đã đánh dấu <b>{', '.join(map(str, lep)) if lep else 'không'}</b></span>")
            o.append(f"<span>Mô hình đếm (trên / dưới) <b>{dem}</b></span><span>FFT plan_1 <b>{fft_s}</b></span>")
            if k0.get("hoc_nho") not in ("", None, "0"):
                o.append(f"<span>Hộc nhỏ (sheet) <b>{k0['hoc_nho']}</b></span>")
            o.append(f"<span class='mo'>mô hình {e(k0['mo_hinh'])}</span></div>")
            if gc.get(qua):
                o.append(f'<div class="nx">{e(gc[qua])}</div>')
            for cm in c.CAMS:
                if cm not in m:
                    continue
                k = m[cm]
                co = k["so_hoc_nhan"] is not None
                ten_cam = "trên" if cm == "CAM_TREN" else "dưới"
                them = f", bạn khoanh {k['so_hoc_nhan']}" if co else ""
                o.append(f'<div class="cam"><h4>Camera {ten_cam}: mô hình đếm {k["dem"]}{them}</h4>')
                o.append(f'<img loading="lazy" src="{k["anh_khung"]}" alt="khung {e(k["ten"])}">')
                o.append('<div class="chu-thich">' + "<br>".join(e(mo_ta_khung(x, co)) for x in k["khung"]) + "</div>")
                o.append(f'<img loading="lazy" src="{k["anh_vo"]}" alt="ban do vo {e(k["ten"])}">')
                vv = []
                for kk, (so_, iou) in sorted(k["vung_vo"].items(), key=lambda x: int(x[0])):
                    vv.append(f"vùng {kk} → hộc {so_} (IoU {iou:.2f})" if so_ else f"vùng {kk} → không khớp hộc nào")
                o.append('<div class="chu-thich">Bản đồ vỏ: ' + ("trên: nhãn của bạn; giữa: hộc mô hình; dưới: xác suất rãnh. "
                         if co else "trên: hộc mô hình; dưới: xác suất rãnh. ") +
                         f"Rãnh đếm được ở {', '.join(f'{g:.0f}°' for g in k['goc_ranh'])}. " + e("; ".join(vv)) + "</div>")
                o.append(f'<video src="{k["video"]}" controls loop muted playsinline preload="metadata"></video>'
                         '<div class="chu-thich">Video vòng 1: trái ' + ("nhãn của bạn" if co else "ảnh gốc") +
                         ", phải hộc mô hình + rãnh (đỏ).</div></div>")
            o.append("</div>")
    o.append(f'<p class="mo">Tạo bởi xem_mo_hinh.py, {time.strftime("%d/%m/%Y %H:%M")}.</p></main></body></html>')
    p = os.path.join(OUT, "index.html")
    open(p, "w", encoding="utf-8").write("\n".join(o))
    print("ghi", p)


def bang_moi(M, e):
    if not M["n"]:
        return ""
    def o_(v, gt):
        if v is None:
            return '<td class="mo">–</td>'
        return f'<td class="{"d" if v == gt else "s"}">{v}</td>'
    tr = "".join(f"<tr><td>{e(q)}</td><td>{gt}</td>{o_(d[0], gt)}{o_(d[1], gt)}{o_(f[0], gt)}{o_(f[1], gt)}</tr>"
                 for q, gt, d, f in M["hang"])
    return f"""<h3>Quả chưa tô (mô hình toan_bo, chưa từng thấy các quả này)</h3>
<div class="luoi">
<div class="o"><div class="mo">Đoán "luôn 5 hộc"</div><div class="lon">{ty_le(M['l5'], M['n'])}</div></div>
<div class="o"><div class="mo">FFT plan_1</div><div class="lon">{ty_le(M['ff'], M['nff'])}</div></div>
<div class="o"><div class="mo">Mô hình học từ nhãn</div><div class="lon">{ty_le(M['md'], M['n'])}</div></div>
<div class="o"><div class="mo">Theo quả (2 camera cùng đúng)</div><div class="lon">{M['qd']}/{M['nq']}</div></div>
</div>
<p class="mo">Trên {M['nff']} camera có FFT, mô hình đúng {ty_le(M['mff'], M['nff'])}. Xanh = đúng GT, đỏ = sai.</p>
<table class="bang"><tr><th>Quả</th><th>GT</th><th>Mô hình trên</th><th>Mô hình dưới</th><th>FFT trên</th><th>FFT dưới</th></tr>
{tr}</table>"""


# ---------------------------------------------------------------- chay
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qua", nargs="*", help="chi cac qua nay (trong danh sach NHOM)")
    ap.add_argument("--lam-lai", action="store_true")
    ap.add_argument("--trang", action="store_true", help="chi dung lai index.html")
    ap.add_argument("--kiem-vung", action="store_true")
    a = ap.parse_args()
    if a.kiem_vung:
        return kiem_vung()
    if not a.trang:
        mh = dm.MoHinh(MH_DIR)
        fft = doc_fft()
        for nid, _, ds in NHOM:
            for qua, dkey in ds:
                if a.qua and qua not in a.qua:
                    continue
                rr = cac_camera(qua, dkey)
                if len(rr) != 2:
                    print(f"!! {qua}: {len(rr)} camera, bo qua")
                    continue
                for r in rr:
                    lam_camera(r, mh, dkey is not None, nid, fft, a.lam_lai)
    trang()


if __name__ == "__main__":
    sys.exit(main())
