"""Thu nghiem dem hoc sau rieng bang cach "quet tung dai" (pushbroom).

Qua treo quay deu quanh truc, camera dung yen. Moi frame chi lay dai pixel nam
tren hinh chieu cua truc quay (phan vo doi dien camera). Qua quay 1 vong thi dai
nay quet het vo -> ban do do cao h(goc, vi tri doc truc), giong DEM dia hinh.

Chay:  python thu_nghiem_pushbroom.py [sample_id ...]
Ket qua: outputs/thu_nghiem/ket_qua.csv va anh DEM *.png
"""
import csv
import glob
import json
import os
import re
import sys
import time
import zipfile

import cv2
import numpy as np
from scipy.signal import find_peaks

def _find_root():
    """O ngoai doi ky tu o (E:, F:, ...) moi lan cam -> tu tim, hoac dat bien moi truong DURIAN_ROOT."""
    if os.environ.get("DURIAN_ROOT"):
        return os.environ["DURIAN_ROOT"]
    for d in "EFGHIJD":
        p = d + r":\DurianScan"
        if os.path.isdir(p):
            return p
    print("[canh bao] khong tim thay thu muc DurianScan tren o nao - chua cam o du lieu?", file=sys.stderr)
    return r"E:\DurianScan"


ROOT = _find_root()
GT_XLSX = r"C:\Users\ADMIN\Downloads\Fruit-list-collecting-data.xlsx"
GT_SHEET = "Thông tin từng hộc (2)"   # chi lay so hoc o trang nay, cac trang khac khong chinh xac
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "thu_nghiem")

DEPTH_MIN, DEPTH_MAX = 100, 380   # mm: qua o 200-300 mm, nen >= 400 mm
ANG_STEP = 2.0                    # do / o luoi theo goc
K_MIN, K_MAX = 2, 10              # giu cac hai bac k trong [K_MIN, K_MAX]
PROMS = (0.5, 1.0, 1.5, 2.0)      # nguong prominence (mm) de dem dinh
LEP_GAP = 1.6                     # khoang goc > LEP_GAP * trung vi -> nghi co hoc lep
PERIOD_RANGE = (18.0, 22.0)       # giay / vong (mo-to ~20 s/vong)


# ---------------------------------------------------------------- ground truth
def _sheet_xml(z, name):
    """Tim file xml cua sheet theo ten (khong phu thuoc thu tu sheet)."""
    wb = z.read("xl/workbook.xml").decode("utf8")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf8")
    target = {}
    for tag in re.findall(r"<Relationship [^>]*>", rels):
        i, t = re.search(r'Id="([^"]+)"', tag), re.search(r'Target="([^"]+)"', tag)
        if i and t:
            target[i.group(1)] = t.group(1)
    for tag in re.findall(r"<sheet [^>]*>", wb):
        n, rid = re.search(r'name="([^"]+)"', tag), re.search(r'r:id="([^"]+)"', tag)
        if n and rid and n.group(1) == name:
            t = target[rid.group(1)].lstrip("/")
            return z.read(t if t.startswith("xl/") else "xl/" + t).decode("utf8")
    raise KeyError(f"khong thay sheet {name!r} trong {z.filename}")


SMALL_LEN, SMALL_MASS = 0.6, 0.25   # hoc nho: dai < 0.6*hoc dai nhat hoac com < 0.25*hoc nang nhat


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_gt_detail(path=GT_XLSX, sheet=GT_SHEET):
    """Trang 'Thong tin tung hoc (2)': moi qua la mot khoi hang.

    Hang dau khoi co cot A = Fruit-ID (vd 'TAN-N1-V12-C3-F', 'TAN-N1-V4-C1-F( Bonus)'),
    moi hang co cot B (LoculeNo) la mot hoc; cot E = dai hoc (cm), cot F = khoi luong com (g).
    Tra ve {khoa: [(dai_cm, com_g), ...]} (moi hoc mot phan tu), khoa dang 'N1V12C3' / 'N1V4C1_BONUS'.
    """
    z = zipfile.ZipFile(path)
    x = z.read("xl/sharedStrings.xml").decode("utf8")
    ss = [re.sub("<[^>]+>", "", m) for m in re.findall(r"<si>(.*?)</si>", x, re.S)]
    x = _sheet_xml(z, sheet)
    gt, cur = {}, None
    for rn, r in re.findall(r'<row [^>]*r="(\d+)"[^>]*>(.*?)</row>', x, re.S):
        if rn == "1":
            continue
        row = {}
        for ref, attrs, inner in re.findall(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(.*?)</c>)', r, re.S):
            v = re.search(r"<v>(.*?)</v>", inner or "")
            val = v.group(1) if v else re.sub("<[^>]+>", "", inner or "")
            if 't="s"' in attrs and v:
                val = ss[int(val)]
            row[ref] = val.strip()
        if row.get("A"):
            m = re.match(r"TAN-(N\d)-(V\d+)-(C\d+)-F(.*)", row["A"])
            cur = None
            if m:
                cur = m.group(1) + m.group(2) + m.group(3) + ("_BONUS" if "bonus" in m.group(4).lower() else "")
                gt[cur] = []
        if cur and row.get("B"):
            gt[cur].append((_num(row.get("E")), _num(row.get("F"))))
    return gt


def read_gt(path=GT_XLSX, sheet=GT_SHEET):
    """{khoa: so hoc} = so hang hoc trong khoi cua qua (xem read_gt_detail)."""
    return {k: len(v) for k, v in read_gt_detail(path, sheet).items()}


def small_count(locules):
    """So hoc nho trong qua theo dai/khoi luong com so voi hoc lon nhat (thieu so lieu -> khong tinh)."""
    L = [l for l, _ in locules if l]
    M = [m for _, m in locules if m]
    n = 0
    for l, m in locules:
        if (l and L and l < SMALL_LEN * max(L)) or (m and M and m < SMALL_MASS * max(M)):
            n += 1
    return n


def gt_key(sample_id):
    """'N1V12C3-MOC' -> 'N1V12C3'; qua 'Bonus' giu hau to _BONUS (la qua khac)."""
    m = re.match(r"(N\dV\d+C\d+)", sample_id)
    if not m:
        return None
    return m.group(1) + ("_BONUS" if "BONUS" in sample_id.upper() else "")


# ---------------------------------------------------------------- doc du lieu
def list_pngs(d):
    return sorted(f for f in glob.glob(os.path.join(d, "*.png")) if not os.path.basename(f).startswith("._"))


def imread_retry(path, tries=4):
    """O ngoai doi khi loi doc tam thoi -> doc lai vai lan."""
    for i in range(tries):
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is not None:
            return im
        time.sleep(0.5 * (i + 1))
    return None


def load_cam(camdir):
    t = np.genfromtxt(os.path.join(camdir, "frame_transforms.csv"), delimiter=",", skip_header=1, usecols=1)
    files = list_pngs(os.path.join(camdir, "depth"))
    n = min(len(t), len(files))
    D = np.full((n, 192, 256), np.nan, np.float32)
    bad = 0
    for i, f in enumerate(files[:n]):
        d = imread_retry(f)
        c = imread_retry(f.replace(os.sep + "depth" + os.sep, os.sep + "confidence" + os.sep))
        if d is None or c is None or d.shape != D.shape[1:]:
            bad += 1                      # frame hong -> de NaN
            continue
        d = d.astype(np.float32)
        d[(c < 1) | (d < DEPTH_MIN) | (d > DEPTH_MAX)] = np.nan
        D[i] = d
    if bad:
        print(f"  [canh bao] {camdir}: {bad} frame khong doc duoc, da bo qua", flush=True)
    return t[:n] - t[0], D


# ---------------------------------------------------------------- truc quay
def axis_line(D):
    """Hinh chieu truc quay tren anh: y = a*x + b.

    Voi moi cot x, trung diem (mep tren + mep duoi) cua qua, lay trung binh qua
    ca vong quay, chinh la vi tri truc (chieu truc giao). Fit duong thang.
    """
    valid = ~np.isnan(D)
    T, H, W = D.shape
    rows = np.arange(H)[None, :, None]
    any_ = valid.any(1)
    top = np.where(valid, rows, H).min(1).astype(float)
    bot = np.where(valid, rows, -1).max(1).astype(float)
    ext = np.where(any_, bot - top, 0)
    mid = np.where(any_, (top + bot) / 2, np.nan)
    ext_med = np.median(ext, 0)
    cols = np.where(ext_med > 0.5 * ext_med.max())[0]       # cot thuoc than qua (bo kep/cuong)
    y = np.nanmedian(mid[:, cols], 0)
    ok = ~np.isnan(y)
    a, b = np.polyfit(cols[ok], y[ok], 1)
    res = y[ok] - (a * cols[ok] + b)
    keep = np.abs(res) < 3 * np.median(np.abs(res)) + 1
    a, b = np.polyfit(cols[ok][keep], y[ok][keep], 1)
    return a, b, cols


def slit_signal(D, a, b, cols, half=2):
    """v[t, j] = depth tren duong truc tai cot cols[j] (trung vi +-half pixel)."""
    T, H, W = D.shape
    v = np.full((T, len(cols)), np.nan, np.float32)
    for j, x in enumerate(cols):
        y = int(round(a * x + b))
        y0, y1 = max(0, y - half), min(H, y + half + 1)
        with np.errstate(all="ignore"):
            v[:, j] = np.nanmedian(D[:, y0:y1, x], 1)
    return v


# ---------------------------------------------------------------- thoi gian quay
def estimate_timing(t, v):
    """Tim doan dang quay va chu ky (giay)."""
    dt = np.median(np.diff(t))
    with np.errstate(all="ignore"):
        e = np.nanmedian(np.abs(np.diff(v, axis=0)), 1)   # trung vi: chong nhieu dot bien vai cot
    e = np.nan_to_num(e)
    w = max(1, int(round(1.0 / dt)))
    e = np.convolve(e, np.ones(w) / w, mode="same")
    thr = 0.5 * np.median(e)              # phan lon thoi gian qua dang quay -> median ~ muc "dang quay"
    on = e > thr
    # lap cac khoang nghi ngan (< 1.5 s) roi lay doan dang quay dai nhat
    idx = np.where(on)[0]
    best = (0, len(t))
    if len(idx):
        segs, s0, prev = [], idx[0], idx[0]
        for i in idx[1:]:
            if i - prev > 1.5 / dt:
                segs.append((s0, prev + 1))
                s0 = i
            prev = i
        segs.append((s0, prev + 1))
        best = max(segs, key=lambda s: s[1] - s[0])
    a_, b_ = best
    lags = np.arange(int(PERIOD_RANGE[0] / dt), int(PERIOD_RANGE[1] / dt) + 1)
    err = []
    for L in lags:
        if b_ - L - a_ < 30:
            err.append(np.inf)
            continue
        with np.errstate(all="ignore"):
            err.append(np.nanmean(np.abs(v[a_:b_ - L] - v[a_ + L:b_])))
    err = np.array(err)
    i = int(np.argmin(err))
    L = float(lags[i])
    if 0 < i < len(err) - 1 and np.all(np.isfinite(err[i - 1:i + 2])):   # noi suy parabol
        d = err[i - 1] - 2 * err[i] + err[i + 1]
        if d > 0:
            L += 0.5 * (err[i - 1] - err[i + 1]) / d
    return t[a_], t[min(b_, len(t)) - 1], L * dt


def manifest_timing(sample_id, session, cam):
    p = os.path.join(ROOT, "28082026", "processed_multiview_v1", "samples", sample_id, session, "manifest.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return m["camera_timing"][cam], m["revolution_period_sec"]


# ---------------------------------------------------------------- DEM va dem
def build_dem(t, v, t0, t1, P):
    A = np.arange(0, 360, ANG_STEP)
    n_rev = int(np.floor((t1 - t0) / P + 0.02))
    revs = []
    for r in range(max(1, n_rev)):
        ang = (t - t0 - r * P) / P * 360.0
        G = np.full((v.shape[1], len(A)), np.nan, np.float32)
        for j in range(v.shape[1]):
            m = (ang >= 0) & (ang < 360) & ~np.isnan(v[:, j])
            if m.sum() > 0.6 * (P / np.median(np.diff(t))):
                G[j] = np.interp(A, ang[m], -v[m, j], period=360)   # do cao = -depth
        revs.append(G)
    return A, revs


def bandpass(G, kmin=K_MIN, kmax=K_MAX):
    out = np.full_like(G, np.nan)
    for j, g in enumerate(G):
        if np.isnan(g).any():
            continue
        F = np.fft.rfft(g - g.mean())
        F[:kmin] = 0
        F[kmax + 1:] = 0
        out[j] = np.fft.irfft(F, len(g))
    return out


def circ_peaks(h, prom):
    n = len(h)
    p, _ = find_peaks(np.concatenate([h, h, h]), prominence=prom)
    return np.sort(p[(p >= n) & (p < 2 * n)] - n)


def count_rows(H, prom):
    """Dem dinh tung hang (moi hang = 1 vong quanh truc) -> mode, kem uoc luong hoc lep."""
    counts, leps = [], []
    for h in H:
        if np.isnan(h).any():
            continue
        p = circ_peaks(h, prom)
        counts.append(len(p))
        if len(p) >= 2:
            gaps = np.diff(np.r_[p, p[0] + len(h)])
            leps.append(int(np.sum(gaps > LEP_GAP * np.median(gaps))))
        else:
            leps.append(0)
    if not counts:
        return -1, -1, 0.0
    counts = np.array(counts)
    mode = int(np.bincount(counts).argmax())
    lep = int(np.round(np.median(np.array(leps)[counts == mode])))
    return mode, lep, float(np.mean(counts == mode))


def fft_count(Hm, ks=(3, 4, 5)):
    """So lan lap lai quanh vong (hai bac k troi nhat trong 3..5, pho nhan k).

    Hoc lep van chiem 1 'o' trong chu ky lap nen cach nay dem ca hoc lep.
    Tra ve (so hoc, pho chuan hoa cua k=3,4,5).
    """
    B = Hm[~np.isnan(Hm).any(1)]
    if len(B) == 0:
        return -1, [np.nan] * len(ks)
    s = np.mean(np.abs(np.fft.rfft(B, axis=1)), 0)
    s = s * np.arange(len(s))
    v = np.array([s[k] for k in ks])
    v = v / v.sum()
    return ks[int(np.argmax(v))], [round(float(x), 3) for x in v]


def save_dem_png(H, A, peaks_prom, path, title):
    h = H.copy()
    lo, hi = np.nanpercentile(h, 2), np.nanpercentile(h, 98)
    img = np.clip((h - lo) / (hi - lo + 1e-6) * 255, 0, 255)
    img = np.nan_to_num(img).astype(np.uint8)
    img = cv2.applyColorMap(img, cv2.COLORMAP_JET)
    img = cv2.resize(img, (len(A) * 4, H.shape[0] * 4), interpolation=cv2.INTER_NEAREST)
    for j, row in enumerate(H):
        if np.isnan(row).any():
            continue
        for p in circ_peaks(row, peaks_prom):
            cv2.circle(img, (int(p * 4 + 2), int(j * 4 + 2)), 2, (255, 255, 255), -1)
    bar = np.full((28, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, np.vstack([bar, img]))


# ---------------------------------------------------------------- 1 camera
def analyze_cam(camdir):
    """Doc 1 camera -> truc quay, thoi gian quay, DEM. Tra ve dict cac buoc trung gian."""
    t, D = load_cam(camdir)
    a, b, cols = axis_line(D)
    v = slit_signal(D, a, b, cols)
    t0, t1, P = estimate_timing(t, v)
    A, revs = build_dem(t, v, t0, t1, P)
    Hs = [bandpass(G) for G in revs]
    corr = np.nan
    if len(Hs) >= 2:
        x1, x2 = Hs[0].ravel(), Hs[1].ravel()
        ok = ~np.isnan(x1) & ~np.isnan(x2)
        if ok.sum() > 100:
            corr = float(np.corrcoef(x1[ok], x2[ok])[0, 1])
    with np.errstate(all="ignore"):
        H = bandpass(np.nanmean(np.stack(revs), 0))
    # dai giua than qua theo chieu doc truc (25-75%)
    n = H.shape[0]
    Hm = H[int(0.25 * n):int(0.75 * n)]
    return dict(t=t, D=D, a=a, b=b, cols=cols, t0=t0, t1=t1, P=P, A=A, revs=revs, H=H, Hm=Hm, corr=corr)


# ---------------------------------------------------------------- 1 session
def run_session(day, sample_id, session_dir, gt):
    session = os.path.basename(session_dir.rstrip("\\/"))
    rows = []
    for cam in ("CAM_TREN", "CAM_DUOI"):
        camdir = os.path.join(session_dir, cam)
        if not os.path.isdir(camdir):
            continue
        r = analyze_cam(camdir)
        a, t0, t1, P, A, revs, H, Hm, corr = (r[k] for k in ("a", "t0", "t1", "P", "A", "revs", "H", "Hm", "corr"))
        man = manifest_timing(sample_id, session, cam)
        P_man = man[1] if man else None
        res = {p: count_rows(Hm, p) for p in PROMS}
        n_fft, spec = fft_count(Hm)
        row = dict(day=day, sample_id=sample_id, session=session, cam=cam, gt=gt, n_fft=n_fft,
                   spec_k3=spec[0], spec_k4=spec[1], spec_k5=spec[2],
                   period=round(P, 3), period_manifest=round(P_man, 3) if P_man else "",
                   active_s=round(t1 - t0, 1), n_rev=len(revs), axis_slope=round(a, 3),
                   rev_corr=round(corr, 3) if corr == corr else "")
        for p in PROMS:
            c, lep, agree = res[p]
            row[f"n_p{p}"] = c
            row[f"lep_p{p}"] = lep
            row[f"agree_p{p}"] = round(agree, 2)
        rows.append(row)
        os.makedirs(OUT, exist_ok=True)
        save_dem_png(H, A, 1.0, os.path.join(OUT, f"{sample_id}_{day}_{cam}.png"),
                     f"{sample_id} {cam}  GT={gt if gt is not None else '?'}  FFT={n_fft}  dinh(p=1mm)={res[1.0][0]}  corr={row['rev_corr']}")
        np.save(os.path.join(OUT, f"{sample_id}_{day}_{cam}_dem.npy"), H)
    return rows


DEFAULT_SAMPLES = [
    # 28/08 (co manifest de doi chieu chu ky)
    ("28082026", "N1V10C1"), ("28082026", "N1V10C3"), ("28082026", "N1V12C2"), ("28082026", "N1V13C1"),
    ("28082026", "N1V1C3"), ("28082026", "N1V3C1"), ("28082026", "N1V4C1"), ("28082026", "N1V4C2"),
    ("28082026", "N1V4C2_BONUS"),
    # 27/08 (gom ca 3 qua 3 hoc)
    ("27082026", "N1V9C1_MOC"), ("27082026", "N1V2C2_MOC"), ("27082026", "N1V10C2"),
    ("27082026", "N1V11C2"), ("27082026", "N1V5C3"), ("27082026", "N1V7C1"), ("27082026", "N1V8C1"),
    ("27082026", "N1V12C3-MOC"),
]


def main():
    gt = read_gt()
    targets = DEFAULT_SAMPLES
    if len(sys.argv) > 1:
        targets = [(d, s) for d, s in DEFAULT_SAMPLES if s in sys.argv[1:]]
    all_rows = []
    for day, sid in targets:
        for sd in sorted(glob.glob(os.path.join(ROOT, day, sid, "*") + os.sep)):
            if os.path.basename(sd.rstrip("\\/")).startswith("._"):
                continue
            rows = run_session(day, sid, sd, gt.get(gt_key(sid)))
            for r in rows:
                print(f"{r['sample_id']:14s} {r['day']} {r['cam']:8s} GT={r['gt']}  FFT={r['n_fft']}  "
                      f"P={r['period']}s (manifest {r['period_manifest'] or '-'})  vong={r['n_rev']}  corr={r['rev_corr']}  "
                      + "  ".join(f"p{p}:{r[f'n_p{p}']}(lep{r[f'lep_p{p}']},{r[f'agree_p{p}']})" for p in PROMS),
                      flush=True)
            all_rows += rows
    if all_rows:
        with open(os.path.join(OUT, "ket_qua.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)


if __name__ == "__main__":
    main()
