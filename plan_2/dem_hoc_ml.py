"""DEM HOC bang mo hinh tim ranh (train_colab.ipynb -> ONNX), chay tren may bang onnxruntime.

Moi camera:
  1. doc video (chung.LanQuet: moi 2 do / vong, 2 vong, goc that goc_quay.py);
  2. mo hinh cho xac suat RANH tung pixel cua moi frame;
  3. chieu len BAN DO VO (hang doc truc x 180 o 2 do), chi lay phan nhin gan thang (|phi| < PHI), trung binh qua
     cac frame (trong so cos phi) -> R (xac suat ranh tren vo). Xac suat tung frame luu o khung/ -> --chieu-lai;
  4. dem: tim dinh ranh theo vong tron (scipy find_peaks, cach nhau >= khoang_cach, do noi >= do_noi) -> so ranh =
     so hoc nhin thay. Mac dinh "tb": dinh cua profile trung binh dai hang giua (DAI); "hang": trung vi so dinh tung
     hang; "vung": so vung giua cac ranh.
Mo hinh: fold<k>.onnx cua fold qua (chua tung thay qua nay khi train -> dem cong bang) neu co, khong thi toan_bo.onnx.
Tap kiem tra cuoi (chia_tap.csv): tu choi tru khi --tap-kiem-tra (CHI chay 1 lan cuoi, khi luat dem da chot).

So sanh: so hoc NHIN THAY da khoanh (nhan web, gom ca hoc lep) va GT (chi hoc co mui). Ranh nhan tu ban do vo nhan
(nhan_vo.L) -> precision / recall vi tri ranh (dung sai DUNG_SAI do).

  python dem_hoc_ml.py --mo-hinh outputs/mo_hinh/u34_dot1           # cac camera da to xong (~2 phut / camera, CPU)
  python dem_hoc_ml.py --mo-hinh ... --qua N1V10C3 [--cam CAM_TREN] [--vong 1]
  python dem_hoc_ml.py --mo-hinh ... --tong-hop                     # chi dem lai tu ban do da luu (doi luat)
  python dem_hoc_ml.py --mo-hinh ... --chieu-lai --phi 15 [--vong 1] # chieu lai tu xac suat tung frame da luu (khung/)
  python dem_hoc_ml.py --mo-hinh ... --tat-ca [--het-gio 400]        # moi camera trong hang doi (tru loai, tap kiem tra)
      qua chua dung de train -> toan_bo; lan quet khac cua qua da train -> fold chua thay qua do. Ghi dem_tat_ca.csv
      (khong de dem.csv). --het-gio: khong bat dau camera moi sau N giay (chay tung dot ngan, chay lai la tiep).
Ket qua: outputs/dem_ml/<ten mo hinh>/ ban_do/<ten>.npz + .png, dem.csv, luat.csv
"""
import argparse
import glob
import os
import re
import shutil
import sys
import time

import cv2
import numpy as np

import chung as c
import nhan_vo as nv
from chung import wrap180

DA = 2.0                       # do / o ban do ranh
NB = int(round(360 / DA))
PHI = 15.0                     # chi lay phan vo nhin gan thang (35 -> ranh bi nhan doi do sai so phep chieu; 15 tot nhat)
DAI = (0.2, 0.8)               # dai hang dem (2 dau qua: ranh hoi tu, kho nhin)
DUNG_SAI = 8.0                 # do: dinh ranh khop ranh nhan
LUAT_MAC_DINH = dict(do_noi=0.05, khoang_cach=26.0, cach="tb")   # chon ngoai fold tren 40 camera dot 1 (12/2026)
LUOI_LUAT = ([dict(do_noi=p, khoang_cach=d, cach=k) for k in ("hang", "tb") for p in (0.05, 0.1, 0.15, 0.2, 0.3)
              for d in (14.0, 20.0, 26.0)] +
             [dict(do_noi=p, khoang_cach=0.0, cach="vung") for p in (0.2, 0.3, 0.4, 0.5)])
DEM_ML = os.path.join(c.OUT, "dem_ml")


# ---------------------------------------------------------------- mo hinh
class MoHinh:
    def __init__(self, thu_muc):
        import onnxruntime as ort
        self.dir = thu_muc
        self.ort = ort
        self.s = {}
        self.so = ort.SessionOptions()
        self.so.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)

    def ten_cho(self, fold):
        p = os.path.join(self.dir, f"fold{fold}.onnx")
        return f"fold{fold}" if fold not in ("", None) and os.path.exists(p) else "toan_bo"

    def phien(self, ten):
        if ten not in self.s:
            p = os.path.join(self.dir, ten + ".onnx")
            if not os.path.exists(p):
                raise FileNotFoundError(f"khong co {p}")
            self.s = {ten: self.ort.InferenceSession(p, self.so, providers=["CPUExecutionProvider"])}   # giu 1 cai (RAM)
        return self.s[ten]


def du_doan(sess, imgs):
    """imgs: list anh BGR 960x720 -> xac suat (N, 3, h, w) o kich thuoc dau vao mo hinh."""
    _, _, h, w = sess.get_inputs()[0].shape
    x = np.stack([cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)[:, :, ::-1] for a in imgs]).astype(np.float32)
    return sess.run(None, {"anh": np.ascontiguousarray(x.transpose(0, 3, 1, 2))})[0]


# ---------------------------------------------------------------- ban do ranh tren vo
def _luoi(n):
    jj, aa = np.meshgrid(np.arange(n, dtype=np.float64), (np.arange(NB) + 0.5) * DA, indexing="ij")
    return jj.ravel(), aa.ravel()


def _cong(hh, jf, psi, theta, ru, rd, lop, phi, tong):
    """Cong xac suat 1 frame (lop: list anh xac suat h x w) vao ban do vo (tong: list mang cung so lop + trong so)."""
    gan = np.flatnonzero(np.abs(wrap180(psi - theta)) < phi + 5)
    x, y, vis, ph = nv.vo_ve_anh(hh, jf[gan], psi[gan], theta, ru, rd)
    ok = vis & np.isfinite(x) & np.isfinite(y) & (np.abs(ph) < phi)
    h, w = lop[0].shape
    xi = np.clip(np.round(x[ok] * w / c.WW).astype(np.int64), 0, w - 1)
    yi = np.clip(np.round(y[ok] * h / c.WH).astype(np.int64), 0, h - 1)
    g, wt = gan[ok], np.cos(np.radians(ph[ok]))
    for a, S in zip(lop, tong[:-1]):
        np.add.at(S, g, wt * a[yi, xi])
    np.add.at(tong[-1], g, wt)


def ban_do_ranh(lq, sess, vong=None, phi=PHI, lo=4, log=print, luu_khung=None):
    """Chay mo hinh tren cac frame -> (R ranh, T than hoc, Wt) tren vo. luu_khung: file .npz luu xac suat ranh tung
    frame (uint8, kich thuoc dau vao mo hinh) + goc / ban kinh -> chieu lai voi phi khac khong can chay mo hinh."""
    n = lq.n_rows
    jf, psi = _luoi(n)
    tong = [np.zeros(n * NB) for _ in range(3)]
    keys = sorted(k for k in lq.frames if vong is None or k[0] == vong - 1)
    kh = []
    t0 = time.time()
    for i in range(0, len(keys), lo):
        kk = keys[i:i + lo]
        P = du_doan(sess, [lq.anh(k) for k in kk])
        for k, p in zip(kk, P):
            f = lq.frames[k]
            _cong(lq, jf, psi, f["theta"], f["ru"], f["rd"], [p[2], p[1]], phi, tong)
            if luu_khung:
                kh.append(np.round(p[2] * 255).astype(np.uint8))
        if i == 0 or (i // lo) % 10 == 0:
            log(f"    {i + len(kk)}/{len(keys)} frame ({time.time() - t0:.0f}s)")
    if luu_khung:
        np.savez_compressed(luu_khung, ranh=np.stack(kh), vong=np.array([k[0] for k in keys]),
                            theta=np.array([lq.frames[k]["theta"] for k in keys]),
                            ru=np.stack([lq.frames[k]["ru"] for k in keys]), rd=np.stack([lq.frames[k]["rd"] for k in keys]))
    S, St, Wt = tong
    with np.errstate(invalid="ignore"):
        R, T = S / Wt, St / Wt
    return R.reshape(n, NB), T.reshape(n, NB), Wt.reshape(n, NB)


def chieu_lai(hh, p_khung, phi, vong=None):
    """Ban do ranh tu xac suat tung frame da luu (khong chay mo hinh) -> (R, Wt)."""
    with np.load(p_khung) as f:
        z = {k: f[k] for k in f.files}          # doc 1 lan (moi lan f[k] giai nen lai ca mang)
    n = hh.n_rows
    jf, psi = _luoi(n)
    tong = [np.zeros(n * NB) for _ in range(2)]
    for i in range(len(z["theta"])):
        if vong is None or z["vong"][i] == vong - 1:
            _cong(hh, jf, psi, float(z["theta"][i]), z["ru"][i], z["rd"][i], [z["ranh"][i].astype(np.float32) / 255],
                  phi, tong)
    with np.errstate(invalid="ignore"):
        R = tong[0] / tong[1]
    return R.reshape(n, NB), tong[1].reshape(n, NB)


# ---------------------------------------------------------------- dem
def dinh_vong(p, do_noi, khoang_cach):
    """Dinh tren profile vong tron (NB o) -> chi so o."""
    from scipy.signal import find_peaks
    if not np.isfinite(p).all():
        return np.array([], int)
    k = NB // 2
    q = np.concatenate([p[-k:], p, p[:k]])
    pk, _ = find_peaks(q, prominence=do_noi, distance=max(1, int(round(khoang_cach / DA))))
    pk = pk - k
    return np.unique(pk[(pk >= 0) & (pk < NB)])


def hang_dem(R, n):
    j0, j1 = int(DAI[0] * n), int(DAI[1] * n)
    return [j for j in range(j0, j1) if np.isfinite(R[j]).all()]


def lam_muot(p, s=1.0):
    k = np.exp(-0.5 * (np.arange(-3, 4) / s) ** 2)
    k /= k.sum()
    return np.convolve(np.concatenate([p[-3:], p, p[:3]]), k, "valid")


def dem_vung(R, hs, nguong, dt_min=0.02):
    """So vung KHONG phai ranh (R < nguong) trong dai hang, noi vong theo goc; bo vung < dt_min dai."""
    from scipy import ndimage
    Rb = np.nan_to_num(R[hs[0]:hs[-1] + 1], nan=1.0).astype(np.float32)
    Rs = cv2.GaussianBlur(np.hstack([Rb, Rb, Rb]), (0, 0), 1.0)[:, NB:2 * NB]
    nen = Rs < nguong
    lab, k = ndimage.label(nen)
    cha = list(range(k + 1))

    def goc(v):
        while cha[v] != v:
            cha[v] = cha[cha[v]]
            v = cha[v]
        return v
    for j in range(lab.shape[0]):
        if lab[j, 0] and lab[j, -1]:
            cha[goc(lab[j, 0])] = goc(lab[j, -1])
    lab = np.array([goc(v) for v in range(k + 1)])[lab]
    return int((np.bincount(lab.ravel())[1:] >= dt_min * nen.size).sum())


def dem(R, do_noi, khoang_cach, cach="hang"):
    """-> (so hoc, goc cac dinh (profile trung binh hoac hang giua), so hang dung).
    cach: hang = trung vi so dinh tung hang; tb = dinh profile trung binh; vung = so vung giua cac ranh (do_noi = nguong)."""
    n = R.shape[0]
    hs = hang_dem(R, n)
    if not hs:
        return None, [], 0
    if cach == "vung":
        return dem_vung(R, hs, do_noi), [], len(hs)
    if cach == "tb":
        pk = dinh_vong(lam_muot(R[hs].mean(0)), do_noi, khoang_cach)
        return len(pk), ((pk + 0.5) * DA).round(1).tolist(), len(hs)
    so = [len(dinh_vong(lam_muot(R[j]), do_noi, khoang_cach)) for j in hs]
    jm = hs[len(hs) // 2]
    pk = dinh_vong(lam_muot(R[jm]), do_noi, khoang_cach)
    return int(np.median(so)), ((pk + 0.5) * DA).round(1).tolist(), len(hs)


def lap_khe_hang(L, max_khe=40):
    """O chua gan (0) giua 2 hoc tren cung hang, khe <= max_khe o (20 do) -> gan theo hoc gan nhat (ranh = giua khe)."""
    L = L.copy()
    idx = np.arange(L.shape[1])
    for j in range(L.shape[0]):
        r = L[j]
        co = np.flatnonzero((r >= 1) & (r <= 9))
        if len(co) < 2:
            continue
        dt = (idx[:, None] - co[None]) % len(r)
        dp = (co[None] - idx[:, None]) % len(r)
        m = (r == 0) & (dt.min(1) + dp.min(1) <= max_khe)
        r[m] = np.where(dt.min(1) <= dp.min(1), r[co[dt.argmin(1)]], r[co[dp.argmin(1)]])[m]
    return L


def ranh_nhan(L, n):
    """Ranh nhan (cho 2 hoc khac so ke nhau, khe hep da lap) tren ban do vo nhan (n x 720 o 0.5 do) -> {hang: [goc]}."""
    L = lap_khe_hang(L)
    nxt = np.roll(L, -1, axis=1)
    m = (L != nxt) & (L >= 1) & (L <= 9) & (nxt >= 1) & (nxt <= 9)
    out = {}
    for j in range(int(DAI[0] * n), int(DAI[1] * n)):
        a = (np.flatnonzero(m[j]) + 1) * nv.DA % 360.0
        if len(a):
            out[j] = a
    return out


def so_vi_tri(R, L, do_noi, khoang_cach):
    """Precision / recall vi tri ranh tung hang (dung sai DUNG_SAI do) so voi ranh nhan."""
    n = R.shape[0]
    rn = ranh_nhan(L, n)
    tp_p = n_p = tp_r = n_r = 0
    for j in hang_dem(R, n):
        if j not in rn:
            continue
        pk = (dinh_vong(lam_muot(R[j]), do_noi, khoang_cach) + 0.5) * DA
        g = rn[j]
        if len(pk):
            d = np.abs(wrap180(pk[:, None] - g[None]))
            tp_p += int((d.min(1) <= DUNG_SAI).sum())
            tp_r += int((d.min(0) <= DUNG_SAI).sum())
        n_p += len(pk)
        n_r += len(g)
    return tp_p / max(1, n_p), tp_r / max(1, n_r)


# ---------------------------------------------------------------- chay
def ds_camera(a):
    tap = {(r["qua"], r["dkey"]): r for r in c._doc_csv(c.CHIA_TAP)}
    rows = c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv"))
    out = []
    if a.tat_ca:
        out = [dict(r, tap=tap.get((r["qua"], r["dkey"]), {}).get("tap", "")) for r in rows if r["da_gan"] != "loai"]
    elif a.qua:
        for r in tap.values():
            if r["qua"] in a.qua and (not a.ngay or r["ngay"] == a.ngay):
                for cam in c.CAMS:
                    out.append(dict(r, cam=cam))
    else:
        out = [dict(r, tap=tap[(r["qua"], r["dkey"])]["tap"]) for r in rows if r["da_gan"].startswith("xong")]
    if a.cam:
        out = [r for r in out if r["cam"] == a.cam]
    kt = [r for r in out if r.get("tap") == "kiem_tra"]
    if kt and not a.tap_kiem_tra:
        raise SystemExit(f"{len(kt)} camera thuoc TAP KIEM TRA CUOI -> chi chay 1 lan cuoi voi --tap-kiem-tra")
    return out


def qua_goc(qua):
    """Ten qua khong ke cach treo: N2V5C1-MOC / N2V6C2_MOC -> N2V5C1 / N2V6C2 (cung 1 qua, khac lan quet)."""
    return re.sub(r"[-_](MOC|BONUS)$", "", qua)


def nhan_cua(name, s, cam, hh):
    """Nhan web (neu co): ban do vo L, so hoc thay (khung train), hoc lep, lep_ro."""
    p = os.path.join(nv.NHAN_VO, name + ".json")
    if not os.path.exists(p):
        return None
    d = c.doc_json(p)
    if d.get("trang_thai") != "xong":
        return None
    n = nv.NhanVo(hh, s, cam)
    tk = n.thong_ke()
    return dict(L=n.L, so_hoc=len(tk["hoc_train"]), lep=tk["hoc_lep"], co_mui=tk["co_mui_train"])


def anh_ban_do(R, L, pk, p):
    """Anh xem: tren = xac suat ranh tren vo (hang x goc), duoi = ban do vo nhan; vach = dinh dem duoc."""
    n = R.shape[0]
    a = cv2.applyColorMap((np.nan_to_num(R, nan=0) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    a = cv2.resize(a, (NB * 4, n * 2), interpolation=cv2.INTER_NEAREST)
    for g in pk:
        cv2.line(a, (int(g / DA * 4), 0), (int(g / DA * 4), n * 2 - 1), (0, 255, 0), 1)
    for y in (int(DAI[0] * n) * 2, int(DAI[1] * n) * 2):
        cv2.line(a, (0, y), (NB * 4 - 1, y), (255, 255, 255), 1)
    o = [a]
    if L is not None:
        mau = np.array([[245, 245, 245]] + [list(c.bang_mau(9)[i]) for i in range(9)], np.uint8)
        b = np.full(L.shape + (3,), 120, np.uint8)
        k = (L <= 9)
        b[k] = mau[L[k]]
        o.append(cv2.resize(b, (NB * 4, n * 2), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(p, np.vstack(o))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mo-hinh", required=True, help="thu muc chua fold0..4.onnx / toan_bo.onnx")
    ap.add_argument("--qua", nargs="*")
    ap.add_argument("--ngay")
    ap.add_argument("--cam", choices=c.CAMS)
    ap.add_argument("--vong", type=int, choices=(1, 2), help="chi dung 1 vong (nhanh gap doi)")
    ap.add_argument("--buoc", type=float, default=4.0, help="do giua 2 frame dung (2 = moi frame da nap; CPU ~0.56 s/frame)")
    ap.add_argument("--lo", type=int, default=4, help="so frame / lan chay mo hinh (nho = it RAM)")
    ap.add_argument("--phi", type=float, default=PHI, help="chi lay phan vo nhin gan thang |phi| < PHI do")
    ap.add_argument("--chieu-lai", action="store_true",
                    help="dung xac suat tung frame da luu (khung/) chieu lai voi --phi / --vong, khong chay mo hinh")
    ap.add_argument("--tong-hop", action="store_true", help="khong chay mo hinh, dem lai tu ban do da luu")
    ap.add_argument("--lam-lai", action="store_true", help="tinh lai ca ban do da co")
    ap.add_argument("--tap-kiem-tra", action="store_true", help="cho phep tap kiem tra cuoi (CHI 1 lan cuoi)")
    ap.add_argument("--tat-ca", action="store_true", help="moi camera trong hang doi (tru loai); ghi dem_tat_ca.csv")
    ap.add_argument("--het-gio", type=float, help="giay: sau moc nay khong chay mo hinh cho camera moi nua")
    a = ap.parse_args()
    T0 = time.time()
    mh_dir = os.path.abspath(a.mo_hinh)
    goc_out = os.path.join(DEM_ML, os.path.basename(mh_dir.rstrip("\\/")))
    out = goc_out + ("" if a.phi == PHI and not a.vong else f"_phi{a.phi:g}" + (f"_v{a.vong}" if a.vong else ""))
    bd, kd = os.path.join(out, "ban_do"), os.path.join(goc_out, "khung")
    os.makedirs(bd, exist_ok=True)
    os.makedirs(kd, exist_ok=True)
    mh = None if a.tong_hop or a.chieu_lai else MoHinh(mh_dir)
    ds = ds_camera(a)
    print(f"{len(ds)} camera -> {out}")
    # qua da dung de train (nhan xong): lan quet khac cua chung phai dung fold chua thay qua; qua khac dung toan_bo
    p_xuat = os.path.join(c.OUT, "du_lieu", "nhan.json")     # danh sach lan quet da xuat de train
    da_hoc = {qua_goc(x["qua"]) for x in c.doc_json(p_xuat)["lan_quet"]} if os.path.exists(p_xuat) else \
        {qua_goc(r["qua"]) for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv")) if r["da_gan"].startswith("xong")}
    xm_dir = os.path.join(c.OUT, "xem_mo_hinh", "khung")
    rows, chi_tiet, con = [], [], 0
    for i, r in enumerate(ds):
        s = dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"], gt=int(r["GT"]))
        name = c.ten(s, r["cam"])
        p_npz = os.path.join(bd, name + ".npz")
        p_kh = os.path.join(kd, name + ".npz")
        ten_mh = mh.ten_cho(r.get("fold")) if mh else None
        if mh and a.tat_ca and qua_goc(r["qua"]) not in da_hoc:
            ten_mh = "toan_bo"
        p_xm = os.path.join(xm_dir, name + ".npz")      # xem_mo_hinh.py da chay toan_bo 180 khung cho camera nay
        if a.chieu_lai and (a.lam_lai or not os.path.exists(p_npz)):
            if not os.path.exists(p_kh):
                continue
            hh = c.HinhHoc(name)
            R, Wt = chieu_lai(hh, p_kh, a.phi, a.vong)
            ten_mh = str(np.load(os.path.join(goc_out, "ban_do", name + ".npz"))["mo_hinh"]) \
                if os.path.exists(os.path.join(goc_out, "ban_do", name + ".npz")) else "?"
            np.savez_compressed(p_npz, R=R.astype(np.float32), Wt=Wt.astype(np.float32), mo_hinh=ten_mh,
                                vong=a.vong or 0, phi=a.phi)
        elif a.tong_hop or a.chieu_lai or (os.path.exists(p_npz) and (a.vong or os.path.exists(p_kh)) and not a.lam_lai):
            if not os.path.exists(p_npz):
                continue
            z = np.load(p_npz)
            R, ten_mh = z["R"], str(z["mo_hinh"])
            hh = c.HinhHoc(name)
        elif not a.lam_lai and not a.vong and ten_mh == "toan_bo" and (os.path.exists(p_kh) or os.path.exists(p_xm)):
            if not os.path.exists(p_kh):
                shutil.copyfile(p_xm, p_kh)
            print(f"[{i + 1}/{len(ds)}] {name}: dung lai xac suat tung khung da luu", flush=True)
            hh = c.HinhHoc(name)
            R, Wt = chieu_lai(hh, p_kh, a.phi)
            np.savez_compressed(p_npz, R=R.astype(np.float32), Wt=Wt.astype(np.float32), mo_hinh=ten_mh, vong=0, buoc=4.0)
        elif a.het_gio and time.time() - T0 > a.het_gio:
            con += 1
            continue
        else:
            print(f"[{i + 1}/{len(ds)}] {name} (mo hinh {ten_mh})", flush=True)
            t = time.time()
            lq = c.LanQuet(s, r["cam"], buoc=a.buoc)
            R, T, Wt = ban_do_ranh(lq, mh.phien(ten_mh), vong=a.vong, phi=a.phi, lo=a.lo,
                                   luu_khung=None if a.vong else p_kh)
            np.savez_compressed(p_npz, R=R.astype(np.float32), T=T.astype(np.float32), Wt=Wt.astype(np.float32),
                                mo_hinh=ten_mh, vong=a.vong or 0, buoc=a.buoc)
            hh = lq
            del lq
            print(f"    xong {time.time() - t:.0f}s", flush=True)
        nh = nhan_cua(name, s, r["cam"], hh)
        so, pk, nh_dung = dem(R, **LUAT_MAC_DINH)
        anh_ban_do(R, None if nh is None else nh["L"], pk, os.path.join(bd, name + ".png"))
        pre, rec = so_vi_tri(R, nh["L"], LUAT_MAC_DINH["do_noi"], LUAT_MAC_DINH["khoang_cach"]) if nh else (None, None)
        rows.append(dict(ten=name, qua=r["qua"], ngay=r["ngay"], cam=r["cam"], fold=r.get("fold", ""), mo_hinh=ten_mh,
                         GT=int(r["GT"]), so_hoc_nhan=nh and nh["so_hoc"], hoc_lep=nh and ",".join(map(str, nh["lep"])),
                         dem=so, goc_ranh=" ".join(map(str, pk)), hang_dem=nh_dung,
                         ranh_precision=None if pre is None else round(pre, 3), ranh_recall=None if rec is None else round(rec, 3)))
        for L_ in LUOI_LUAT:
            chi_tiet.append(dict(ten=name, qua=r["qua"], cam=r["cam"], GT=int(r["GT"]), so_hoc_nhan=nh and nh["so_hoc"],
                                 dem=dem(R, **L_)[0], **L_))
    if not rows:
        raise SystemExit("chua co ban do nao")
    duoi = "_tat_ca" if a.tat_ca else ""
    c.ghi_csv(os.path.join(out, f"dem{duoi}.csv"), rows)
    tong_ket(rows, chi_tiet, out, duoi)
    if con:
        print(f"\n!! het gio: con {con} camera chua chay -> chay lai lenh nay de tiep")


def tong_ket(rows, chi_tiet, out, duoi=""):
    co = [r for r in rows if r["so_hoc_nhan"]]
    print(f"\n{'camera':34s} {'GT':>3s} {'nhan':>4s} {'dem':>4s}  ranh P/R")
    for r in rows:
        print(f"{r['ten']:34s} {r['GT']:3d} {str(r['so_hoc_nhan'] or '-'):>4s} {str(r['dem']):>4s}  "
              f"{r['ranh_precision']}/{r['ranh_recall']}")
    if co:
        dn = np.mean([r["dem"] == r["so_hoc_nhan"] for r in co])
        dg = np.mean([r["dem"] == r["GT"] for r in co])
        print(f"\nluat mac dinh {LUAT_MAC_DINH}: dung so hoc nhin thay {100 * dn:.0f}%, dung GT {100 * dg:.0f}% "
              f"({len(co)} camera)")
    # luoi luat: chon tren du doan ngoai fold (so voi so hoc nhin thay)
    bang = {}
    for d in chi_tiet:
        k = (d["cach"], d["do_noi"], d["khoang_cach"])
        b = bang.setdefault(k, dict(cach=d["cach"], do_noi=d["do_noi"], khoang_cach=d["khoang_cach"], n=0, dung_nhan=0, dung_gt=0, sai_tb=0.0))
        if d["so_hoc_nhan"] and d["dem"] is not None:
            b["n"] += 1
            b["dung_nhan"] += int(d["dem"] == d["so_hoc_nhan"])
            b["dung_gt"] += int(d["dem"] == d["GT"])
            b["sai_tb"] += abs(d["dem"] - d["so_hoc_nhan"])
    L = list(bang.values())
    for b in L:
        b["sai_tb"] = round(b["sai_tb"] / max(1, b["n"]), 3)
    L.sort(key=lambda b: (-b["dung_nhan"], b["sai_tb"]))
    c.ghi_csv(os.path.join(out, f"luat{duoi}.csv"), L)
    print("5 luat tot nhat (so voi so hoc nhin thay):")
    for b in L[:5]:
        print(f"  {b}")


if __name__ == "__main__":
    sys.exit(main())
