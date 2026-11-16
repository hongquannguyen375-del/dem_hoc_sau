"""Tim ranh giua cac hoc tren chinh video RGB (khong trai phang vo).

Y chinh: tren video, ranh that quay cung vo, con bong do / cho phan chieu dung yen theo camera va
den. Moi diem anh duoc dua ve toa do tren vo (goc quay, vi tri doc truc) bang mo hinh goc nhin da
hieu chinh (dem_ghep.calibrate_view: pixel lech d khoi truc dang cho thay goc theta + sigma*phi(d/R)),
roi cong don qua moi frame: moi diem vo duoc nhin ~100 lan tu nhieu goc -> thu gi gan voi vo thi
cong don lai, thu gi gan voi den thi nhoe di.

Moi frame (960x720) duoc nan thang de truc quay nam ngang (hang = khoang cach d toi truc, cot = vi
tri doc truc u). Hai nguon dau hieu, doc video 1 luot moi camera:
  1. Duong vien: tach qua khoi nen (tuong sang, it mau -> nguong do bao hoa), ban kinh mep tren /
     mep duoi tung cot -> xep theo goc nhu DEM -> "ban do ban kinh" cua tung mep. Mep qua cho thay
     vo o goc theta -/+ phi_s, nen 2 mep la 2 lan do doc lap cung mot vo. Goc mep doi theo vi tri
     doc truc (qua to nho khac nhau, camera o gan) -> fit_warp nan tung hang theo DEM depth hai bac 2..5.
  2. Mat qua (|phi| <= PHI_MAX, anh nan thang 1/2): vet toi (do sang tru nen cuc bo) va doi kieu gai
     (khac biet tensor cau truc giua 2 phia theo huong vuong goc truc), cong don theo toa do vo,
     tach theo vong va theo nua tren / nua duoi mat qua (2 goc nhin khac nhau cua cung vo).

Ket qua thu nghiem (2026-11-11, 5 qua x 2 camera, --do-khop):
  - tach qua khoi nen rat sach (do bao hoa: nen ~10, vo ~120); ~45-60 s / camera
  - duong vien: lap lai giua 2 vong 0.95 (k2-5); o co hoc lon khop giua 2 camera 0.83 (qua khac 0.47),
    tot hon DEM depth (0.79 / 0.65). Ranh tu duong vien trung ranh DEM (N1V12C2: 6, 94, 142, 238, 302 do)
  - nhung o co hoc nho (k6-18) khong khop giua 2 mep / 2 camera hon muc ngau nhien; duong vien chi thay
    "bao loi" cua vo -> N1V11C2 (5 hoc, 2 nho) chi ra 3 ranh, N1V8C1 (5, 2 nho) ra 4 / 3
  - mat qua: "doi kieu gai" khop giua 2 nua mat qua o co hoc lon (0.60, goc lech ~0) nhung o co hoc
    nho va giua 2 camera thi khong; "vet toi" khong dung duoc
  Video de nguoi xem kiem tra: outputs/ranh_video/<qua>_<ngay>_<camera>.mp4

Chay:  python ranh_video.py [ma qua ...] [--cam CAM_TREN]   # mac dinh 5 qua cua rgb_trai_vo.SAMPLES
       python ranh_video.py --do-khop                       # phep thu "co gan voi vo khong"
       python ranh_video.py --video [ma qua ...]            # video ve ranh (mac dinh N1V11C2, N1V12C2)
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

import dem_hai_camera as h2
import dem_theo_vet as dtv
import so_sanh_anh_goc as ss
import thu_nghiem_pushbroom as tn
import video_phu_dem as vp
from dem_ghep import AxisGeo, calibrate_view, f_of_phi, median_radii, phi_table, shift_rows, wrap180
from rgb_trai_vo import SAMPLES

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "ranh_video")
CACHE = os.path.join(OUT, "cache")
WW, WH = 960, 720             # do phan giai lam viec (1/2 video)
SAT_THR = 60                  # do bao hoa HSV: nen tuong ~10 (p90 < 30), vo qua ~120 (p10 > 90)
PHI_MAX = 60.0                # chi cong don mat qua khi |phi| <= PHI_MAX (gan mep bi nen qua manh)
NA = int(round(360 / tn.ANG_STEP))
FEATS = ("toi", "noi")        # vet toi (do sang da loc), duong noi (doi kieu gai)
# cac thong so duoi day tinh tren anh nan thang 1/2 (= 1/4 do phan giai video, gai ~10 px)
SIG_SPINE = 3.0               # px: cua so tensor cau truc ~ 1 gai
SEAM_W = 7                    # px: nua khoang cach 2 cua so so sanh 2 phia
DOG = (1.5, 10.0)             # px: vet toi = blur(1.5) - blur(10)


def rect_maps(geo, D0):
    """Ban do remap: anh 960x720 -> anh nan thang (hang = d + D0, cot = u - u_cols[0]), truc nam ngang."""
    u = np.arange(int(np.ceil(geo.u_cols[-1] - geo.u_cols[0])) + 1, dtype=np.float64) + geo.u_cols[0]
    d = np.arange(-D0, D0 + 1, dtype=np.float64)
    x, y = geo.to_xy(u[None, :], d[:, None])
    return x.astype(np.float32), y.astype(np.float32), u


def edges(rect):
    """Mask qua tren anh nan thang (do bao hoa > SAT_THR, thanh phan lien thong cat truc) ->
    (hang mep tren, hang mep duoi) tung cot (NaN neu cot khong co qua), mask."""
    hsv = cv2.cvtColor(rect, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > SAT_THR).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    nl, lab = cv2.connectedComponents(m, connectivity=8)
    if nl <= 1:
        return None, None, None
    mid = rect.shape[0] // 2
    ov = np.bincount(lab[mid - 3:mid + 4].ravel(), minlength=nl)
    ov[0] = 0
    m = lab == int(np.argmax(ov))
    has = m.any(0)
    top = np.where(has, np.argmax(m, 0), np.nan).astype(np.float32)
    bot = np.where(has, m.shape[0] - 1 - np.argmax(m[::-1], 0), np.nan).astype(np.float32)
    return top, bot, m


def seam_feats(L):
    """Hai dac trung mat qua tu kenh sang L (anh nan thang 1/2): vet toi, duong noi.

    Duong noi: khac biet tensor cau truc / do sang giua 2 cua so cach nhau 2*SEAM_W theo huong
    vuong goc truc (= huong vo di chuyen khi quay; tren anh nan thang la theo cot).
    """
    toi = cv2.GaussianBlur(L, (0, 0), DOG[0]) - cv2.GaussianBlur(L, (0, 0), DOG[1])
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    sm = lambda x: cv2.GaussianBlur(x, (0, 0), SIG_SPINE)
    jxx, jyy, jxy = sm(gx * gx), sm(gy * gy), sm(gx * gy)
    tr = jxx + jyy + 1e-3
    F = [(jxx - jyy) / tr, 2 * jxy / tr, np.log(tr) / 4, sm(L) / 40, sm(toi) / 10]
    w = SEAM_W
    noi = np.zeros_like(L)
    for f in F:
        p = np.pad(f, ((w, w), (0, 0)), mode="edge")
        noi += (p[:-2 * w] - p[2 * w:]) ** 2
    return toi, np.sqrt(noi)


def process_cam(camdir, debug_path=None):
    """Doc 1 camera: depth (truc, thoi gian, DEM, hieu chinh goc nhin) + video RGB 1 luot."""
    r = tn.analyze_cam(camdir)
    t, D, a, b, cols, t0, t1, P, H = (r[k] for k in ("t", "D", "a", "b", "cols", "t0", "t1", "P", "H"))
    geo_d = AxisGeo(a, b, cols, D.shape[1:])
    sigma, rho, meas = calibrate_view(D, t, t0, t1, P, H, geo_d)
    tab_f, tab_phi, phi_s = phi_table(rho)
    s = WW / 256.0
    Ru, Rd = median_radii(D, t, t0, t1, geo_d)
    D0 = int(min(WH // 2, 1.3 * s * np.nanmax(np.r_[Ru, Rd])))
    del D, r["D"]
    geo = AxisGeo(a, b * s, cols.astype(np.float64) * s, (WH, WW))
    mx, my, u = rect_maps(geo, D0)
    n = len(cols)
    jcol = np.clip(np.round(np.interp(u, geo.u_cols, np.arange(n))), 0, n - 1).astype(np.int64)
    ucol = np.clip(np.round(geo.u_cols - geo.u_cols[0]).astype(int), 0, len(u) - 1)   # cot nan thang cua hang DEM
    jq = jcol[::2]                                       # luoi 1/2 cho mat qua
    dq = (np.arange(0, 2 * D0 + 1, 2) - D0).astype(np.float32)
    n_rev = int(np.floor((t1 - t0) / P + 0.02))
    acc = np.zeros((max(1, n_rev), 2, len(FEATS) + 1, n * NA), np.float64)   # (vong, nua, [dem, dac trung], o)
    cap = cv2.VideoCapture(os.path.join(camdir, "rgb.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    tt_all, Rup, Rdn = [], [], []
    dbg, vi = [], 0
    while True:
        if not cap.grab():
            break
        di = min(len(t) - 1, int(round(vi * (len(t) - 1) / max(1, n_vid - 1))))
        vi += 1
        tt = float(t[di])
        if tt < t0 or tt >= t1:
            continue
        fr = cap.retrieve()[1]
        img = cv2.resize(fr, (WW, WH), interpolation=cv2.INTER_AREA)
        rect = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        top, bot, m = edges(rect)
        if top is None:
            continue
        ru = median_filter(D0 - top, size=9, mode="nearest")      # ban kinh mep tren / duoi (px 960x720)
        rd = median_filter(bot - D0, size=9, mode="nearest")
        tt_all.append(tt)
        Rup.append(ru[ucol])
        Rdn.append(rd[ucol])
        if debug_path and len(dbg) < 4 and tt >= t0 + len(dbg) * P / 4:
            dbg.append(_debug_tile(rect, top, bot, tt, t0, P))
        rev = int((tt - t0) // P)
        if rev >= acc.shape[0]:
            continue
        # mat qua: anh nan thang 1/2, toa do vo cua tung pixel
        q = cv2.resize(rect, (len(jq), len(dq)), interpolation=cv2.INTER_AREA)
        L = cv2.cvtColor(q, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        feats = seam_feats(L)
        inq = m[::2, ::2]
        Rq = np.where(dq[:, None] < 0, ru[::2][None, :], rd[::2][None, :])
        with np.errstate(all="ignore"):
            f = dq[:, None] / Rq
        use = inq & np.isfinite(f) & (np.abs(f) < 0.999)
        phi = np.interp(f[use], tab_f, tab_phi)
        keep = np.abs(phi) <= PHI_MAX
        theta = 360.0 * (tt - t0) / P
        k = np.round((theta + sigma * phi[keep]) / tn.ANG_STEP).astype(np.int64) % NA
        idx = np.broadcast_to(jq[None, :], use.shape)[use][keep] * NA + k
        half = phi[keep] > 0
        vals = [F[use][keep] for F in feats]
        for h in (0, 1):
            sel = half == bool(h)
            acc[rev, h, 0] += np.bincount(idx[sel], minlength=n * NA)
            for fi, v in enumerate(vals):
                acc[rev, h, fi + 1] += np.bincount(idx[sel], weights=v[sel], minlength=n * NA)
    cap.release()
    tt_all = np.array(tt_all)
    # ban do ban kinh cua tung mep: build_dem lay -v lam do cao -> truyen -R de do cao = ban kinh
    _, rev_up = tn.build_dem(tt_all, -np.array(Rup), t0, t1, P)
    _, rev_dn = tn.build_dem(tt_all, -np.array(Rdn), t0, t1, P)
    acc = acc.reshape(acc.shape[0], 2, len(FEATS) + 1, n, NA)
    if debug_path and dbg:
        cv2.imwrite(debug_path, np.vstack(dbg), [cv2.IMWRITE_JPEG_QUALITY, 85])
    meta = dict(sigma=sigma, rho=rho, phi_s=phi_s, t0=t0, t1=t1, P=P, a=a, b=b, n_vid=n_vid, D0=D0,
                meas=[(float(f), None if x is None else float(x), None if c is None else float(c)) for f, x, c in meas])
    return dict(vien_tren=np.stack(rev_up), vien_duoi=np.stack(rev_dn), mat=acc.astype(np.float32),
                dem=np.stack(r["revs"]), H=H, cols=cols, meta=json.dumps(meta))


def _debug_tile(rect, top, bot, tt, t0, P):
    vis = rect.copy()
    x = np.arange(len(top))
    for e in (top, bot):
        ok = np.isfinite(e)
        pts = np.stack([x[ok], e[ok]], 1).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], False, (0, 255, 0), 1)
    cv2.line(vis, (0, rect.shape[0] // 2), (rect.shape[1] - 1, rect.shape[0] // 2), ss.YELLOW, 1)
    ss.text(vis, f"goc {360 * (tt - t0) / P:.0f} do (anh nan thang; xanh la = mep)", (6, 20), 0.5,
            ss.WHITE, 1, bg=ss.BLACK)
    return vis


# ---------------------------------------------------------------- ban do tu cache
def load(path):
    with np.load(path) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


def face_maps(z, fi, half=None):
    """Ban do dac trung mat qua (hang x goc) theo tung vong; half = 0/1 chi lay 1 nua mat qua."""
    A = z["mat"]
    hs = [0, 1] if half is None else [half]
    cnt = A[:, hs, 0].sum(1)
    val = A[:, hs, fi + 1].sum(1)
    with np.errstate(all="ignore"):
        M = val / cnt
    M[cnt < 3] = np.nan
    return M


def _bp(M, lo, hi):
    with np.errstate(all="ignore"):
        return tn.bandpass(M if M.ndim == 2 else np.nanmean(M, 0), lo, hi)


def _rows(G, flip=False):
    return h2.grid_rows(G, flip=flip)


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 50 else np.nan


def best_shift(A, B, step=tn.ANG_STEP):
    """max theo goc lech s cua tuong quan A(a) ~ B(a - s): (s, corr). A, B cung so hang."""
    ss_ = np.arange(0, 360, step)
    cs = [_corr(A, shift_rows(B, s)) for s in ss_]
    i = int(np.nanargmax(cs))
    return float(ss_[i]), float(cs[i])


def fit_warp(Href, M, s1max=120.0, s2max=60.0):
    """Goc lech theo tung hang s(j) = s0 + s1*x + s2*(x^2 - 1/3), x in [-1, 1] doc truc, sao cho
    M(j, a - s(j)) ~ Href(j, a). Mep qua khong ung voi cung mot goc vo o moi vi tri doc truc (qua to
    nho khac nhau, camera o gan) -> vet tren ban do vien bi xien; can theo DEM depth o co hoc lon.
    Tra ve (s theo hang, diem trung binh).
    """
    ok = ~np.isnan(Href).any(1) & ~np.isnan(M).any(1)
    j = np.where(ok)[0]
    A, B = Href[ok], M[ok]
    c = np.fft.irfft(np.fft.rfft(A, axis=1) * np.conj(np.fft.rfft(B, axis=1)), A.shape[1], axis=1)
    c /= (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1))[:, None] + 1e-12
    n = Href.shape[0]
    x = (j - (n - 1) / 2) / ((n - 1) / 2)
    na = A.shape[1]
    best = (-np.inf, 0.0, 0.0, 0.0)
    for s2 in np.arange(-s2max, s2max + 1e-9, 4.0):
        for s1 in np.arange(-s1max, s1max + 1e-9, 4.0):
            base = s1 * x + s2 * (x * x - 1 / 3)
            k = np.round((np.arange(0, 360, tn.ANG_STEP)[:, None] + base[None, :]) / tn.ANG_STEP).astype(int) % na
            sc = c[np.arange(len(j))[None, :], k].mean(1)
            i = int(np.argmax(sc))
            if sc[i] > best[0]:
                best = (float(sc[i]), i * tn.ANG_STEP, s1, s2)
    _, s0, s1, s2 = best
    xa = (np.arange(n) - (n - 1) / 2) / ((n - 1) / 2)
    return s0 + s1 * xa + s2 * (xa * xa - 1 / 3), best[0]


def limb_angles(z):
    """Goc vo cua mep tren / mep duoi theo tung hang (do, duong), suy tu fit_warp:
    mep tren o goc thoi gian theta cho thay vo o theta - sigma*phi_tren, mep duoi o theta + sigma*phi_duoi."""
    sg = z["meta"]["sigma"]
    Href = _bp(z["dem"], 2, 5)
    s_up, _ = fit_warp(Href, _bp(z["vien_tren"], 2, 5))
    s_dn, _ = fit_warp(Href, _bp(z["vien_duoi"], 2, 5))
    phi_up = np.abs(wrap180(-sg * s_up))
    phi_dn = np.abs(wrap180(sg * s_dn))
    return np.clip(phi_up, 20.0, 89.0), np.clip(phi_dn, 20.0, 89.0)


def warp_rows(M, s):
    """M'(j, a) = M(j, a - s[j]) (noi suy tuan hoan)."""
    A = np.arange(M.shape[1]) * tn.ANG_STEP
    out = np.full_like(M, np.nan)
    for j, g in enumerate(M):
        if not np.isnan(g).any():
            out[j] = np.interp((A - s[j]) % 360.0, A, g, period=360.0)
    return out


def signals(z):
    """Cac ban do (theo vong) cua 1 camera, cung he goc vo voi DEM: vien tren, vien duoi (da nan
    theo fit_warp voi DEM hai bac 2..5), mat qua tung dac trung / tung nua."""
    Href = _bp(z["dem"], 2, 5)
    out = {}
    for key in ("vien_tren", "vien_duoi"):
        s, _ = fit_warp(Href, _bp(z[key], 2, 5))
        out[key] = [warp_rows(R, s) for R in z[key]]
    for fi, f in enumerate(FEATS):
        for h in (0, 1):
            out[f"{f}_{h}"] = list(face_maps(z, fi, h))
    return out


def do_khop(bands=((2, 5), (6, 10), (11, 18))):
    """Phep thu "co gan voi vo khong", theo dai hai bac (trung vi cac camera / cac qua):

    - giua 2 vong (cung camera, cung tin hieu): co lap lai khong
    - mep tren vs mep duoi; mat qua nua tren vs nua duoi: cung vo, khac goc nhin va huong den
      (tuong quan lon nhat khi do goc lech) so voi muc ngau nhien (ghep voi qua khac)
    - camera tren vs camera duoi (lat truc)
    """
    caches = {}
    for p in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        rest, c1, c2 = os.path.basename(p)[:-4].rsplit("_", 2)
        sid, day = rest.rsplit("_", 1)
        caches[(sid, day, f"{c1}_{c2}")] = signals(load(p))
    keys = sorted(caches)
    print(f"{len(keys)} camera: " + " ".join(f"{s}/{c[4:]}" for s, _, c in keys))
    pairs = [("vien_tren", "vien_duoi")] + [(f"{f}_0", f"{f}_1") for f in FEATS]
    for lo, hi in bands:
        print(f"\n=== hai bac {lo}-{hi} ===")
        for a, b in pairs:
            rev, same, other, sh = [], [], [], []
            G = {k: (_rows(_bp(np.stack(caches[k][a]), lo, hi)), _rows(_bp(np.stack(caches[k][b]), lo, hi))) for k in keys}
            for k in keys:
                for sig in (a, b):
                    R = caches[k][sig]
                    if len(R) >= 2:
                        rev.append(_corr(_bp(R[0], lo, hi), _bp(R[1], lo, hi)))
                s, c = best_shift(*G[k])
                same.append(c)
                sh.append(s)
                ko = keys[(keys.index(k) + len(keys) // 2 + 1) % len(keys)]
                other.append(best_shift(G[k][0], G[ko][1])[1])
            print(f"  {a:10s} vs {b:10s}: giua 2 vong {np.nanmedian(rev):.2f} | cung qua {np.nanmedian(same):.2f}"
                  f" | qua khac {np.nanmedian(other):.2f} | goc lech: " + " ".join(f"{x:.0f}" for x in sh))
        # giua 2 camera: moi tin hieu, camera duoi lat truc
        fruits = sorted({(s, d) for s, d, c in keys if (s, d, "CAM_TREN") in caches and (s, d, "CAM_DUOI") in caches})
        for sig in ("vien_tren", "vien_duoi") + tuple(f"{f}_0" for f in FEATS):
            same, other = [], []
            for i, (s, d) in enumerate(fruits):
                A = _rows(_bp(np.stack(caches[(s, d, "CAM_TREN")][sig]), lo, hi))
                B = _rows(_bp(np.stack(caches[(s, d, "CAM_DUOI")][sig]), lo, hi), flip=h2.FLIP_AX)
                so, do = fruits[(i + 1) % len(fruits)]
                Bo = _rows(_bp(np.stack(caches[(so, do, "CAM_DUOI")][sig]), lo, hi), flip=h2.FLIP_AX)
                same.append(best_shift(A, B)[1])
                other.append(best_shift(A, Bo)[1])
            print(f"  2 camera, {sig:10s}: cung qua {np.nanmedian(same):.2f} ({' '.join(f'{x:.2f}' for x in same)})"
                  f" | qua khac {np.nanmedian(other):.2f}")


# ---------------------------------------------------------------- dem ranh
def ban_do_vien(sig, K=18, S=6.0):
    """Ban do vien gop 2 mep (da nan theo DEM, chuan hoa, lam muot doc truc): cao = loi, thap = ranh."""
    ms = []
    for key in ("vien_tren", "vien_duoi"):
        B = dtv.smooth_rows(_bp(np.stack(sig[key]), 2, K), S)
        ms.append(B / (np.nanstd(B) + 1e-9))
    with np.errstate(all="ignore"):
        return np.nanmean(np.stack(ms), 0)


def lan_ranh(C, prom_frac=0.05, tol_deg=8.0, lo=0.25, hi=0.75, max_dev=30.0):
    """Ranh = cuc tieu cua profile trung binh doan [lo, hi] doc truc (prominence >= prom_frac * bien do),
    roi lan theo tung hang tu giua ra hai dau: moi hang lay cuc tieu gan nhat trong +-tol_deg, dung khi
    khong con cuc tieu gan hoac lech qua max_dev so voi goc ban dau.
    Tra ve [{'rows', 'ang' (do), 'goc' (do, o profile), 'prom' (ti le bien do)}] theo goc."""
    n, na = C.shape
    valid = ~np.isnan(C).any(1)
    with np.errstate(all="ignore"):
        q = -np.nanmean(C[int(lo * n):int(hi * n)], 0)
    pk, pr = find_peaks(np.r_[q, q, q], prominence=prom_frac * np.ptp(q))
    sel = (pk >= na) & (pk < 2 * na)
    rpk = dtv.row_peaks(-C, 1e-3)
    tol = tol_deg / tn.ANG_STEP
    vj = np.where(valid)[0]
    jm = int(vj[np.argmin(np.abs(vj - n // 2))])
    out = []
    for a0, pm in zip(pk[sel] - na, pr["prominences"][sel] / np.ptp(q)):
        got = {}
        for js in (range(jm, -1, -1), range(jm + 1, n)):
            a = float(a0)
            for j in js:
                if rpk[j] is None or not len(rpk[j]):
                    break
                d = np.array([dtv.cdist(a, p) for p in rpk[j]])
                a_new = float(rpk[j][int(np.argmin(d))])
                if d.min() > tol or dtv.cdist(a_new, a0) > max_dev / tn.ANG_STEP:
                    break
                a = a_new
                got[j] = a
        rows = np.array(sorted(got))
        ang = np.degrees(np.unwrap(np.radians(np.array([got[j] for j in rows]) * tn.ANG_STEP)))
        if len(ang) >= 5:
            ang = gaussian_filter1d(ang, 4.0, mode="nearest")
        out.append(dict(rows=rows, ang=ang % 360.0, goc=float(a0 * tn.ANG_STEP), prom=float(pm)))
    return out


# ---------------------------------------------------------------- video ve ranh
COLORS = [(0, 0, 255), (0, 200, 255), (255, 0, 255), (255, 128, 0), (0, 255, 0), (255, 255, 0), (128, 0, 255), (0, 128, 255)]


def frame_times(camdir):
    """Thoi gian tung frame depth (giay, tu 0) - chi doc csv, khong doc anh depth."""
    t = np.genfromtxt(os.path.join(camdir, "frame_transforms.csv"), delimiter=",", skip_header=1, usecols=1)
    n = min(len(t), len(tn.list_pngs(os.path.join(camdir, "depth"))))
    return t[:n] - t[0]


def map_strip(M, grooves, width, nhan=()):
    """Ban do (hang doc truc x goc) to mau + cac ranh (trang, so) + ranh nhan (den, N1...), rong `width`."""
    lim = np.nanpercentile(np.abs(M), 98) + 1e-9
    x = np.clip((np.nan_to_num(M) / lim + 1) * 127.5, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(x, cv2.COLORMAP_JET)
    h = int(round(width * 0.22))
    img = cv2.resize(img, (width, h), interpolation=cv2.INTER_LINEAR)
    sx, sy = width / M.shape[1], h / M.shape[0]
    for d in range(0, 360, 30):
        x0 = int(round(d / 360 * width))
        cv2.line(img, (x0, 0), (x0, h - 1), (235, 235, 235), 1)
        ss.text(img, str(d), (x0 + 2, h - 6), 0.4, ss.WHITE, 1, bg=ss.BLACK)
    for lst, col, fg, bg, pre in ((grooves, ss.WHITE, ss.WHITE, ss.BLACK, ""), (nhan, ss.BLACK, ss.BLACK, ss.WHITE, "N")):
        for gi, g in enumerate(lst):
            if len(g["rows"]) < 1:
                continue
            pts = np.stack([np.asarray(g["ang"]) / tn.ANG_STEP * sx, (np.asarray(g["rows"]) + 0.5) * sy], 1)
            for seg in _split_wrap(pts, width):
                cv2.polylines(img, [seg.astype(np.int32).reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
            x0, y0 = pts[len(pts) // 2]
            ss.text(img, f"{pre}{gi + 1}", (int(x0) + 4, int(y0)), 0.5, fg, 1, bg=bg)
    return img


def strip_cursor(strip, theta, phi_s):
    """Dai ban do cua 1 frame: vach trang = goc dang o giua anh, vung toi = nua vo khong thay."""
    st = strip.copy()
    W = st.shape[1]
    dark = np.abs(wrap180(np.arange(W) / W * 360.0 - theta)) > phi_s
    st[:, dark] = (st[:, dark] * 0.45).astype(np.uint8)
    xc = int(round(theta / 360.0 * W))
    cv2.line(st, (xc, 0), (xc, st.shape[0]), ss.BLACK, 4)
    cv2.line(st, (xc, 0), (xc, st.shape[0]), ss.WHITE, 2)
    return st


def do_mep(img, mx, my, ucol, D0):
    """Ban kinh mep tren / duoi (px 960x720) tai tung hang DEM cua 1 frame 960x720; (None, None) neu khong thay qua."""
    top, bot, _ = edges(cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    if top is None:
        return None, None
    ru = median_filter(D0 - top, size=9, mode="nearest")[ucol]
    rd = median_filter(bot - D0, size=9, mode="nearest")[ucol]
    return ru, rd


def chieu_ranh(g, theta, ru, rd, geo, sigma, phi_up, phi_dn):
    """Vi tri tren anh 960x720 cua ranh g ({'rows', 'ang'}) o frame goc theta: (pts Nx2, vis N).

    Diem (hang j, goc psi) hien o d = R * f_of_phi(phi, cos(lim)), phi = sigma * (psi - theta),
    R / lim = ban kinh / goc mep (tren neu phi < 0, duoi neu phi > 0) cua hang j."""
    js = np.asarray(g["rows"], dtype=np.int64)
    ph = sigma * wrap180(np.asarray(g["ang"], dtype=np.float64) - theta)
    lim = np.where(ph > 0, phi_dn[js], phi_up[js])
    vis = np.abs(ph) < lim - 2
    R = np.where(ph > 0, rd[js], ru[js])
    x, y = geo.to_xy(geo.u_cols[js], R * f_of_phi(np.clip(ph, -lim, lim), np.cos(np.radians(lim))))
    return np.stack([x, y], 1), vis


def _net(img, pl, col, dashed, period=12):
    if not dashed:
        cv2.polylines(img, [pl], False, ss.BLACK, 4, cv2.LINE_AA)
        cv2.polylines(img, [pl], False, col, 2, cv2.LINE_AA)
        return
    p = pl.reshape(-1, 2)
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p.astype(np.float64), axis=0).T))]
    on = (s // period) % 2 == 0
    for w, c in ((4, ss.BLACK), (2, col)):
        for i in np.where(on[:-1])[0]:
            cv2.line(img, tuple(int(v) for v in p[i]), tuple(int(v) for v in p[i + 1]), c, w, cv2.LINE_AA)


def ve_ranh(img, grooves, theta, ru, rd, geo, sigma, phi_up, phi_dn, names=None, colors=None,
            text_color=ss.WHITE, dashed=False, tf=None):
    """Ve cac ranh len anh tai frame goc theta (phan dang nhin thay). tf: doi toa do 960x720 -> anh `img`."""
    for gi, g in enumerate(grooves):
        if len(g["rows"]) < 2:
            continue
        pts, vis = chieu_ranh(g, theta, ru, rd, geo, sigma, phi_up, phi_dn)
        if vis.sum() < 2:
            continue
        if tf is not None:
            pts = tf(pts)
        col = colors[gi] if colors is not None else COLORS[gi % len(COLORS)]
        ok = vis & np.isfinite(pts).all(1)          # hang ban kinh mep NaN chi cat net o do, khong bo ca doan
        runs = np.split(np.arange(len(pts)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1)
        for rr in runs:
            if ok[rr[0]] and len(rr) >= 2:
                _net(img, pts[rr].astype(np.int32).reshape(-1, 1, 2), col, dashed)
        vv = np.where(ok)[0]
        if len(vv):
            xm, ym = pts[vv[len(vv) // 2]]
            ss.text(img, names[gi] if names is not None else str(gi + 1), (int(xm) + 6, int(ym) - 6), 0.7,
                    text_color, 2, bg=col)


def pixel_ve_vo(x, y, geo, ru, rd, sigma, theta, phi_up, phi_dn, mep=5.0):
    """Phep nguoc cua chieu_ranh: pixel (960x720) cua frame goc theta -> (hang DEM j (so thuc), goc vo psi
    (do), gan_mep). gan_mep = diem sat mep qua (|phi| > lim - mep), ngoai qua hoac ngoai doan truc:
    goc kem chinh xac, nen bo."""
    x, y = np.atleast_1d(np.asarray(x, np.float64)), np.atleast_1d(np.asarray(y, np.float64))
    u = ((x - geo.cx) + geo.a * (y - geo.cy)) * geo.c
    d = ((y - geo.cy) - geo.a * (x - geo.cx)) * geo.c
    n = len(geo.u_cols)
    jf = np.interp(u, geo.u_cols, np.arange(n, dtype=np.float64))
    j = np.clip(np.round(jf), 0, n - 1).astype(np.int64)
    lim = np.where(d > 0, phi_dn[j], phi_up[j])
    with np.errstate(all="ignore"):
        f = d / np.where(d > 0, rd[j], ru[j])
    ph = np.full(len(x), np.nan)
    base = np.linspace(-1.0, 1.0, 721)
    for i in np.where(np.isfinite(f) & (np.abs(f) <= 1.0))[0]:
        tab = lim[i] * base
        ph[i] = np.interp(f[i], f_of_phi(tab, np.cos(np.radians(lim[i]))), tab)
    psi = (theta + sigma * ph) % 360.0
    with np.errstate(invalid="ignore"):
        gan = ~np.isfinite(ph) | (np.abs(ph) > lim - mep) | (u < geo.u_cols[0]) | (u > geo.u_cols[-1])
    return jf, psi, gan


def goc_tb(a):
    """Trung binh vong tron (do)."""
    a = np.radians(np.asarray(a, np.float64))
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360.0)


NHAN = os.path.join(OUT, "nhan")


def nhan_path(sid, day, cam):
    return os.path.join(NHAN, f"{sid}_{day}_{cam}.json")


def doc_nhan(sid, day, cam, tol=8.0, bo_vi=None):
    """Nhan do nguoi gan (gan_nhan.py) -> (ranh nhan [{'rows', 'ang', 'goc', 'so_lan', 'lech'}],
    goc cac ranh thuat toan bi danh dau sai). Cac lan ve cung 1 ranh (goc lech < tol) duoc gop.
    bo_vi: bo qua cac net ve tren frame video nay (dang sua frame do)."""
    p = nhan_path(sid, day, cam)
    if not os.path.exists(p):
        return [], []
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    lines = [r for k in d["khung"] if k["vi"] != bo_vi for r in k["ranh"] if r.get("goc") is not None and len(r["rows"]) >= 2]
    groups = []
    for r in sorted(lines, key=lambda r: r["goc"]):
        for g in groups:
            if abs(wrap180(r["goc"] - goc_tb([q["goc"] for q in g]))) < tol:
                g.append(r)
                break
        else:
            groups.append([r])
    out = []
    for g in groups:
        maps = [dict(zip(r["rows"], r["ang"])) for r in g]
        rows = sorted({j for m_ in maps for j in m_})
        ang = [goc_tb([m_[j] for m_ in maps if j in m_]) for j in rows]
        gc = goc_tb([r["goc"] for r in g])
        out.append(dict(rows=np.array(rows), ang=np.array(ang), goc=gc, so_lan=len(g),
                        lech=float(max(abs(wrap180(r["goc"] - gc)) for r in g))))
    out.sort(key=lambda r: r["goc"])
    sai = []                                            # theo ca qua (ban cu: theo tung frame)
    for s_ in d.get("sai", []) + [s_ for k in d["khung"] for s_ in k.get("sai", [])]:
        if all(abs(wrap180(s_["goc"] - a)) >= tol for a in sai):
            sai.append(float(s_["goc"]))
    return out, sai


def _split_wrap(pts, width):
    """Tach polyline khi nhay qua mep 0/360 do."""
    if len(pts) < 2:
        return [pts]
    cut = np.where(np.abs(np.diff(pts[:, 0])) > width / 2)[0] + 1
    return np.split(pts, cut)


def render_video(day, sid, sd, cam, grooves, M, title, legend, nhan=()):
    """Video goc (960x720) co ve ranh: moi ranh = {'rows': [...], 'ang': [...] (do, he goc vo)}.

    Diem (hang j, goc psi) dang hien o d = R * f_of_phi(sigma * (psi - theta)) tren anh, R = ban kinh
    mep qua (do lai tung frame), giong cach ve cham dinh trong video_phu_dem (xem chieu_ranh).
    nhan: ranh do nguoi gan (doc_nhan), ve trang net dut, ten N1, N2...
    """
    camdir = os.path.join(sd, cam)
    z = load(os.path.join(CACHE, f"{sid}_{day}_{cam}.npz"))
    m = z["meta"]
    cols = z["cols"]
    sigma, phi_s, t0, t1, P, D0 = (m[k] for k in ("sigma", "phi_s", "t0", "t1", "P", "D0"))
    phi_up, phi_dn = limb_angles(z)                     # goc mep theo tung hang (thay cho phi_s chung)
    t = frame_times(camdir)
    s = WW / 256.0
    geo = AxisGeo(m["a"], m["b"] * s, cols.astype(np.float64) * s, (WH, WW))
    mx, my, u = rect_maps(geo, D0)
    ucol = np.clip(np.round(geo.u_cols - geo.u_cols[0]).astype(int), 0, len(u) - 1)
    strip = map_strip(M, grooves, WW, nhan)
    head_h = 50
    out_h = head_h + WH + strip.shape[0]
    out_h += out_h % 2
    cap = cv2.VideoCapture(os.path.join(camdir, "rgb.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    path = os.path.join(OUT, f"{sid}_{day}_{cam}.mp4")
    write, close, _ = vp.open_writer(path, fps, (WW, out_h))
    vi, poster = 0, None
    while cap.grab():
        di = min(len(t) - 1, int(round(vi * (len(t) - 1) / max(1, n_vid - 1))))
        vi += 1
        tt = float(t[di])
        if tt < t0 or tt >= t1:
            continue
        img = cv2.resize(cap.retrieve()[1], (WW, WH), interpolation=cv2.INTER_AREA)
        ru, rd = do_mep(img, mx, my, ucol, D0)
        theta = 360.0 * (tt - t0) / P % 360.0
        if ru is not None:
            ve_ranh(img, grooves, theta, ru, rd, geo, sigma, phi_up, phi_dn)
            if len(nhan):
                ve_ranh(img, nhan, theta, ru, rd, geo, sigma, phi_up, phi_dn, names=[f"N{i + 1}" for i in range(len(nhan))],
                        colors=[ss.WHITE] * len(nhan), text_color=ss.BLACK, dashed=True)
        st = strip_cursor(strip, theta, phi_s)
        head = np.full((head_h, WW, 3), 255, np.uint8)
        ss.text(head, f"{title}   goc {theta:.0f} do   vong {int((tt - t0) // P) + 1}", (8, 20), 0.55, ss.BLACK, 2)
        ss.text(head, legend, (8, 42), 0.42, (60, 60, 60))
        frame = np.vstack([head, img, st])
        if frame.shape[0] < out_h:
            frame = np.vstack([frame, np.full((out_h - frame.shape[0], WW, 3), 255, np.uint8)])
        write(frame)
        if poster is None and theta > 30:
            poster = frame
    cap.release()
    close()
    if poster is not None:
        cv2.imwrite(path[:-4] + ".jpg", poster, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path


def run_cam(day, sid, sd, cam):
    camdir = os.path.join(sd, cam)
    if not os.path.isdir(camdir):
        return None
    t_run = time.time()
    name = f"{sid}_{day}_{cam}"
    os.makedirs(CACHE, exist_ok=True)
    z = process_cam(camdir, debug_path=os.path.join(OUT, name + "_mask.jpg"))
    tmp = os.path.join(CACHE, name + ".tmp.npz")          # ghi tam roi doi ten: dung giua chung khong de lai file hong
    np.savez_compressed(tmp, **z)
    os.replace(tmp, os.path.join(CACHE, name + ".npz"))
    m = json.loads(z["meta"])
    rc = []
    for key in ("vien_tren", "vien_duoi"):
        R = z[key]
        if len(R) >= 2:
            x1, x2 = tn.bandpass(R[0], 2, 18).ravel(), tn.bandpass(R[1], 2, 18).ravel()
            ok = np.isfinite(x1) & np.isfinite(x2)
            rc.append(float(np.corrcoef(x1[ok], x2[ok])[0, 1]) if ok.sum() > 100 else np.nan)
    return dict(sec=time.time() - t_run, sigma=m["sigma"], rho=m["rho"], phi_s=m["phi_s"], rc=rc,
                n_rev=len(z["vien_tren"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="*")
    ap.add_argument("--cam", choices=("CAM_TREN", "CAM_DUOI"))
    ap.add_argument("--lam-lai", action="store_true", help="chay lai ca camera da co cache")
    ap.add_argument("--do-khop", action="store_true", help="phep thu 'co gan voi vo khong' tren cache")
    ap.add_argument("--video", action="store_true", help="video goc co ve ranh tim tu duong vien (mac dinh N1V11C2, N1V12C2)")
    args = ap.parse_args()
    if args.do_khop:
        do_khop()
        return
    if args.video:
        gtd = tn.read_gt_detail()
        for day, sid in SAMPLES:
            if sid not in (args.samples or ["N1V11C2", "N1V12C2"]):
                continue
            for sd in sorted(glob.glob(os.path.join(tn.ROOT, day, sid, "*") + os.sep)):
                for cam in ([args.cam] if args.cam else ["CAM_TREN", "CAM_DUOI"]):
                    p = os.path.join(CACHE, f"{sid}_{day}_{cam}.npz")
                    if os.path.basename(sd.rstrip("\\/")).startswith("._") or not os.path.exists(p):
                        continue
                    C = ban_do_vien(signals(load(p)))
                    gr = lan_ranh(C)
                    nh, _ = doc_nhan(sid, day, cam)
                    loc = gtd.get(tn.gt_key(sid))
                    gt = f"GT={len(loc)} hoc (nho {tn.small_count(loc)})" if loc else "GT=?"
                    title = f"{sid} {day} {cam}  {gt}  ranh tim tu duong vien: {len(gr)}"
                    legend = ("mau = ranh (so = thu tu); dai duoi: ban do vien gop 2 mep (do = loi, xanh = lom), "
                              "vach trang = goc dang o giua anh, vung toi = nua vo khong thay")
                    if nh:
                        title += f"  nhan: {len(nh)}"
                        legend = "trang net dut N1.. = ranh nguoi gan nhan; " + legend
                    t_run = time.time()
                    path = render_video(day, sid, sd, cam, gr, C, title, legend, nh)
                    print(f"{sid} {cam}: {gt}, {len(gr)} ranh: "
                          + "  ".join(f"{i + 1}:{g['goc']:.0f}do({g['prom']:.2f}, {len(g['rows'])} hang)" for i, g in enumerate(gr))
                          + f"  -> {path} ({time.time() - t_run:.0f}s)", flush=True)
        return
    for day, sid in SAMPLES:
        if args.samples and sid not in args.samples:
            continue
        for sd in sorted(glob.glob(os.path.join(tn.ROOT, day, sid, "*") + os.sep)):
            if os.path.basename(sd.rstrip("\\/")).startswith("._"):
                continue
            for cam in ([args.cam] if args.cam else ["CAM_TREN", "CAM_DUOI"]):
                if not args.lam_lai and os.path.exists(os.path.join(CACHE, f"{sid}_{day}_{cam}.npz")):
                    continue
                res = run_cam(day, sid, sd, cam)
                if res:
                    print(f"{sid:10s} {day} {cam:8s} vong={res['n_rev']} sigma={res['sigma']:+d} rho={res['rho']:.2f}"
                          f" phi_s={res['phi_s']:.0f}  tuong quan 2 vong (vien tren, duoi; k2-18)="
                          + ",".join(f"{x:.2f}" for x in res["rc"]) + f"  {res['sec']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
