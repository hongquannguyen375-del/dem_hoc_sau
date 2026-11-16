"""Thu nghiem: trai phang vo qua tu video RGB (slit-scan) de xem ranh giua cac hoc co hien ro khong.

Depth iPhone (256x192) khong tach duoc hoc nho: chi tiet hep hon ~60 do phu thuoc goc nhin (xem
dem_hai_camera.py --do-khop). Video RGB 1920x1440 chi tiet hon ~50 lan. Cach lam giong DEM: moi
frame lay dai pixel RGB nam tren hinh chieu truc quay (phan vo doi dien camera), xep theo goc quay
-> anh vo trai phang (hang = doc truc A->B, cot = goc 0-360, 1.2 do/frame o 15 fps).

Anh ket qua (outputs/rgb_trai_vo/<qua>_<ngay>_<camera>.jpg), cung truc goc:
  1-2. anh vo trai phang vong 1, vong 2 (kiem tra lap lai)
  3.   do sang da loc: tru nen theo goc (Gauss 25 do), lam muot doc truc -> ranh lom thuong toi hon
       (xanh = toi hon xung quanh, do = sang hon)
  4.   DEM tu depth (do = loi, xanh = lom) de doi chieu

Ket qua thu nghiem (2026-11-11, 5 qua x 2 camera):
  - anh trai phang lap lai tot giua 2 vong (tuong quan do sang loc 0.65-0.90)
  - N1V11C2 camera tren thay "duong khoa keo" (doi kich thuoc/huong gai) o ~60 va ~300 do, trung ranh
    tim tu DEM; nhung o qua 5 hoc deu N1V12C2 khong chi ra duoc 5 duong noi
  - --do-khop: do sang RGB va dac trung duong noi (khac biet ket cau 2 ben) KHONG khop giua 2 camera,
    ke ca khi do moi goc lech, ke ca o co hoc lon (DEM depth thi khop o co nay) -> ve ngoai vo tren
    anh mau phu thuoc manh vao huong nhin / huong den cua tung camera.
  Anh xem nhanh do phan giai goc: outputs/rgb_trai_vo/xem_<qua>_<ngay>_<camera>.jpg

Chay:  python rgb_trai_vo.py [sample ...] [--cam CAM_TREN]
       python rgb_trai_vo.py --do-khop      # do sang RGB giua 2 camera theo dai hai bac
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

import so_sanh_anh_goc as ss
import thu_nghiem_pushbroom as tn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "rgb_trai_vo")
BAND = 3                     # lay trung binh +-BAND pixel vuong goc voi truc
DEG = 1.2                    # do / cot (15 fps, 20 s/vong)
SAMPLES = [("27082026", "N1V11C2"), ("27082026", "N1V8C1"), ("28082026", "N1V10C3"),
           ("28082026", "N1V12C2"), ("28082026", "N1V3C1")]
SHOW_W, SHOW_H = 1080, 360   # kich thuoc hien thi moi bang


def slit_maps(a, b, cols, s):
    """Toa do RGB cua dai +-BAND pixel quanh doan truc A->B (y = a*x + b tren luoi depth, nhan s)."""
    x0, x1 = cols[0] * s, cols[-1] * s
    y0, y1 = (a * cols[0] + b) * s, (a * cols[-1] + b) * s
    L = int(np.hypot(x1 - x0, y1 - y0))
    u = np.arange(L, dtype=np.float32)
    dx, dy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -dy, dx
    d = np.arange(-BAND, BAND + 1, dtype=np.float32)
    mx = (x0 + u[:, None] * dx + d[None, :] * nx).astype(np.float32)
    my = (y0 + u[:, None] * dy + d[None, :] * ny).astype(np.float32)
    return mx, my


def unwrap(camdir, r):
    """Tra ve list anh trai phang theo vong: (L, 360/DEG, 3) uint8 (cot thieu da noi suy)."""
    t, a, b, cols, t0, t1, P = (r[k] for k in ("t", "a", "b", "cols", "t0", "t1", "P"))
    cap = cv2.VideoCapture(os.path.join(camdir, "rgb.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    mx = my = None
    nb = int(round(360 / DEG))
    acc, cnt = {}, {}
    vi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        tt = float(np.interp(vi * (len(t) - 1) / max(1, n_vid - 1), np.arange(len(t)), t))
        vi += 1
        if tt < t0 or tt >= t1:
            continue
        if mx is None:
            mx, my = slit_maps(a, b, cols, fr.shape[1] / 256.0)
        col = cv2.remap(fr, mx, my, cv2.INTER_LINEAR).astype(np.float32).mean(1)    # (L, 3)
        rev = int((tt - t0) // P)
        k = int(round(((tt - t0) % P) / P * nb)) % nb
        if rev not in acc:
            acc[rev] = np.zeros((col.shape[0], nb, 3), np.float32)
            cnt[rev] = np.zeros(nb, np.float32)
        acc[rev][:, k] += col
        cnt[rev][k] += 1
    cap.release()
    out = []
    for rev in sorted(acc):
        c = cnt[rev]
        if (c > 0).mean() < 0.8:                     # vong khong du (dung giua chung)
            continue
        img = acc[rev] / np.maximum(c, 1)[None, :, None]
        have = np.where(c > 0)[0]
        for k in np.where(c == 0)[0]:                # noi suy vong tron cac cot thieu
            img[:, k] = _interp_col(img, have, k, nb)
        out.append(np.clip(img, 0, 255).astype(np.uint8))
    return out


def _interp_col(img, have, k, nb):
    xs = np.r_[have - nb, have, have + nb]
    i = np.searchsorted(xs, k)
    xa, xb = xs[i - 1], xs[i]
    w = (k - xa) / (xb - xa)
    return (1 - w) * img[:, xa % nb] + w * img[:, xb % nb]


def groove_map(imgs, axial_sigma_frac=0.03, ang_sigma_deg=25.0):
    """Do sang tru nen theo goc, lam muot doc truc: (L, nb) float (am = toi hon xung quanh)."""
    g = np.mean([cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) for im in imgs], 0)
    bg = gaussian_filter1d(g, ang_sigma_deg / DEG, axis=1, mode="wrap")
    hp = g - bg
    return gaussian_filter(hp, (axial_sigma_frac * g.shape[0], 1.5 / DEG), mode=("nearest", "wrap"))


def colorize(M, lim=None):
    lim = lim or np.nanpercentile(np.abs(M), 98) + 1e-6
    x = np.clip((np.nan_to_num(M) / lim + 1) * 127.5, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(x, cv2.COLORMAP_JET)


def panel(img, label, w=SHOW_W, h=SHOW_H):
    p = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    for deg in range(0, 360, 45):
        x = int(deg / 360 * w)
        cv2.line(p, (x, 0), (x, h - 1), (255, 255, 255), 1)
    ss.text(p, label, (6, 20), 0.55, ss.WHITE, 1, bg=ss.BLACK)
    return p


def ruler(w=SHOW_W):
    r = np.full((22, w, 3), 255, np.uint8)
    for deg in range(0, 360, 45):
        ss.text(r, f"{deg}", (int(deg / 360 * w) + 2, 16), 0.5, ss.BLACK, 1)
    return r


def run_cam(day, sid, sd, cam, gtd):
    camdir = os.path.join(sd, cam)
    if not os.path.isdir(camdir):
        return None
    t_run = time.time()
    r = tn.analyze_cam(camdir)
    n_fft, _ = tn.fft_count(r["Hm"])
    imgs = unwrap(camdir, r)
    if not imgs:
        return None
    loc = gtd.get(tn.gt_key(sid))
    gt = len(loc) if loc else "?"
    nsm = tn.small_count(loc) if loc else "?"
    G = groove_map(imgs)
    H = r["H"]
    rows = [ruler()]
    for i, im in enumerate(imgs[:2]):
        rows.append(panel(im, f"RGB trai phang vong {i + 1} (hang: doc truc A->B, cot: goc)"))
    rows.append(panel(colorize(G), "do sang da loc (xanh = toi hon xung quanh ~ ranh lom, do = sang hon)"))
    rows.append(panel(colorize(np.where(np.isnan(H), 0, H)), "DEM tu depth (do = loi, xanh = lom)"))
    head = np.full((34, SHOW_W, 3), 255, np.uint8)
    ss.text(head, f"{sid} {day} {cam}   GT={gt} hoc (nho {nsm})   FFT depth={n_fft}   L={imgs[0].shape[0]} px doc truc",
            (8, 24), 0.62, ss.BLACK, 2)
    os.makedirs(OUT, exist_ok=True)
    cv2.imwrite(os.path.join(OUT, f"{sid}_{day}_{cam}.jpg"), np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    np.savez_compressed(os.path.join(OUT, f"{sid}_{day}_{cam}.npz"), revs=np.stack(imgs), H=H)
    # tuong quan 2 vong cua anh do sang da loc (lap lai duoc khong)
    rc = np.nan
    if len(imgs) >= 2:
        g1, g2 = groove_map(imgs[:1]), groove_map(imgs[1:2])
        rc = float(np.corrcoef(g1.ravel(), g2.ravel())[0, 1])
    return dict(gt=gt, nsm=nsm, n_fft=n_fft, n_rev=len(imgs), L=imgs[0].shape[0], rc=rc, sec=time.time() - t_run)


def bandpass_ang(M, lo, hi):
    F = np.fft.rfft(M - M.mean(1, keepdims=True), axis=1)
    F[:, :lo] = 0
    F[:, hi + 1:] = 0
    return np.fft.irfft(F, M.shape[1], axis=1)


def shift_deg(M, s):
    """M'(a) = M(a - s) theo goc (tuan hoan, noi suy bang FFT)."""
    k = np.arange(M.shape[1] // 2 + 1)
    return np.fft.irfft(np.fft.rfft(M, axis=1) * np.exp(-2j * np.pi * k * s / 360.0), M.shape[1], axis=1)


def _corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def do_khop(bands=((2, 5), (6, 10), (11, 18), (19, 30))):
    """Do sang RGB (kenh L, trung binh cac vong) co khop giua 2 camera khong, theo dai hai bac.

    Goc lech giua 2 camera lay tu DEM depth (dem_hai_camera.align) -> doc lap voi anh mau.
    Muc ngau nhien = ghep camera tren voi camera duoi cua qua khac (cung goc lech do).
    """
    import dem_hai_camera as h2
    import dem_theo_vet as v
    shifts = {(k[0], k[1]): h2.align(zT, zD)[0] for k, zT, zD in h2.pairs_of(v.load_caches(("slit",)))}
    L = {}
    for p in sorted(glob.glob(os.path.join(OUT, "*.npz"))):
        name = os.path.basename(p)[:-4]                       # <sid>_<ngay>_CAM_TREN
        rest, c1, c2 = name.rsplit("_", 2)
        sid, day = rest.rsplit("_", 1)
        cam = f"{c1}_{c2}"
        z = np.load(p)
        L[(sid, day, cam)] = [cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) for im in z["revs"]]
    fruits = sorted({(s, d) for s, d, _ in L if (s, d, "CAM_TREN") in L and (s, d, "CAM_DUOI") in L and (s, d) in shifts})
    print(f"{len(fruits)} qua co du 2 camera:", " ".join(f"{s}(lech {shifts[(s, d)]:.0f} do)" for s, d in fruits))

    def rows(M, flip=False):
        n = M.shape[0]
        y = np.linspace(0.15 * (n - 1), 0.85 * (n - 1), 64)
        out = np.stack([np.interp(y, np.arange(n), M[:, c]) for c in range(M.shape[1])], 1)
        return out[::-1] if flip else out

    for lo, hi in bands:
        rev, same, other = [], [], []
        g = {}
        for s, d in fruits:
            for cam in ("CAM_TREN", "CAM_DUOI"):
                R = L[(s, d, cam)]
                if len(R) >= 2:
                    rev.append(_corr(bandpass_ang(R[0], lo, hi), bandpass_ang(R[1], lo, hi)))
                g[(s, d, cam)] = rows(bandpass_ang(np.mean(R, 0), lo, hi), flip=cam == "CAM_DUOI")
        for s, d in fruits:
            A = g[(s, d, "CAM_TREN")]
            same.append(_corr(A, shift_deg(g[(s, d, "CAM_DUOI")], shifts[(s, d)])))
            for s2, d2 in fruits:
                if (s2, d2) != (s, d):
                    other.append(_corr(A, shift_deg(g[(s2, d2, "CAM_DUOI")], shifts[(s, d)])))
        print(f"hai bac {lo:2d}-{hi:2d}: giua 2 vong {np.median(rev):.2f} | giua 2 camera (goc lech tu depth) "
              + " ".join(f"{x:+.2f}" for x in same) + f"  trung vi {np.median(same):+.2f}"
              + f" | qua khac: trung vi {np.median(other):+.2f}, |lon nhat| {np.max(np.abs(other)):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("samples", nargs="*")
    ap.add_argument("--cam", choices=("CAM_TREN", "CAM_DUOI"))
    ap.add_argument("--do-khop", action="store_true", help="do khop do sang RGB giua 2 camera theo dai hai bac")
    args = ap.parse_args()
    if args.do_khop:
        do_khop()
        return
    gtd = tn.read_gt_detail()
    for day, sid in SAMPLES:
        if args.samples and sid not in args.samples:
            continue
        for sd in sorted(glob.glob(os.path.join(tn.ROOT, day, sid, "*") + os.sep)):
            if os.path.basename(sd.rstrip("\\/")).startswith("._"):
                continue
            for cam in ([args.cam] if args.cam else ["CAM_TREN", "CAM_DUOI"]):
                res = run_cam(day, sid, sd, cam, gtd)
                if res:
                    print(f"{sid:12s} {day} {cam:8s} GT={res['gt']} (nho {res['nsm']}) FFT={res['n_fft']}  vong={res['n_rev']}"
                          f"  L={res['L']}px  tuong quan 2 vong (do sang loc)={res['rc']:.2f}  {res['sec']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
