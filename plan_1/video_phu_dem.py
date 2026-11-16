"""Phu ban do do cao (DEM) len video quay cua qua de nhin truc quan.

Tai thoi diem t, phan vo nam ngay tren duong truc dang o goc theta(t) = 360*(t - t0)/P.
Mot pixel vo lech khoi truc mot doan d (vuong goc voi truc) dang cho thay goc
theta + sigma*phi(d / R), voi R la ban kinh vien qua ve phia do (lay tu depth cua chinh
frame do). Tra mau DEM o goc nay -> mau dinh theo vo khi qua quay.

phi(f) khong lay bang asin(f) vi camera o gan (phoi canh) va gai lam R lon hon vo that.
Moi camera tu hieu chinh: dung DEM tren cac duong lech f = +-0.15..0.75 so voi truc, tim
goc lech toi khop voi DEM tren truc -> do duoc phi(f) va chieu quay sigma, roi fit mo hinh
phoi canh  f = sin(phi) * sqrt(1 - rho^2) / (1 - rho*cos(phi))  (rho = 0 la asin).

Khung hinh:  [RGB goc | RGB phu mau DEM]
             [DEM: vach = goc hien tai, vung sang = nua vo dang thay (theta +- 90 do)]

Chay:  python video_phu_dem.py [sample_id ...] [--cam CAM_TREN] [--nhanh N] [--rong W]
Ket qua: outputs/video/<sample>_<day>_<cam>.mp4 va anh bia .jpg cung ten.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import so_sanh_anh_goc as ss
from dem_ghep import AxisGeo, calibrate_view, f_of_phi, fruit_mask, phi_table, wrap180
import thu_nghiem_pushbroom as tn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "video")
TW, TH = 640, 480                 # moi o video (ti le 4:3 nhu depth 256x192)
HEAD_H = 52
ALPHA0 = 0.55                     # do dam lop mau o giua qua
PEAK_PROM = 1.0                   # mm, giong cham trang trong anh DEM
PEAK_MAX_PHI = 75.0               # chi ve cham khi con nhin thay ro (|phi| < 75 do)
CRF = 28                          # chat luong H.264 (cang lon cang nhe)
LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv2.COLORMAP_JET).reshape(256, 3)


class DemStrip:
    """Anh DEM (giong anh so sanh) co con tro o goc hien tai."""

    def __init__(self, H, width):
        base = ss.make_dem_panel(H)
        self.sc = width / base.shape[1]
        h = int(round(base.shape[0] * self.sc))
        self.img = cv2.resize(base, (width, h), interpolation=cv2.INTER_AREA)
        self.x0 = 22 * self.sc                     # cot nhan A/B ben trai
        self.y0 = int(round(24 * self.sc))         # thuoc goc phia tren
        self.ppd = ss.DEM_PX * self.sc / tn.ANG_STEP   # pixel / do
        xs = np.arange(width)
        self.dem_cols = xs >= self.x0
        self.ang_of_x = (xs - self.x0) / self.ppd

    def draw(self, theta):
        im = self.img.copy()
        dark = self.dem_cols & (np.abs(wrap180(self.ang_of_x - theta)) > 90)
        im[self.y0:, dark] = (im[self.y0:, dark] * 0.4).astype(np.uint8)
        xc = int(round(self.x0 + (theta % 360) * self.ppd))
        cv2.line(im, (xc, self.y0), (xc, im.shape[0]), ss.BLACK, 4)
        cv2.line(im, (xc, self.y0), (xc, im.shape[0]), ss.WHITE, 2)
        cv2.fillPoly(im, [np.array([(xc - 7, 0), (xc + 7, 0), (xc, self.y0 - 2)], np.int32)], ss.BLACK)
        return im


def open_writer(path, fps, size):
    """H.264 (libx264, CRF) qua imageio-ffmpeg: nhe, trinh duyet xem duoc. Khong co thi dung cv2."""
    try:
        import imageio_ffmpeg
        gen = imageio_ffmpeg.write_frames(
            path, size, pix_fmt_in="bgr24", pix_fmt_out="yuv420p", fps=fps, quality=None,
            codec="libx264", macro_block_size=1, ffmpeg_log_level="error",
            output_params=["-crf", str(CRF), "-preset", "medium", "-movflags", "+faststart"])
        gen.send(None)
        return (lambda im: gen.send(np.ascontiguousarray(im))), gen.close, f"libx264 crf{CRF}"
    except ImportError:
        pass
    for api, cc in ((cv2.CAP_MSMF, "avc1"), (cv2.CAP_ANY, "mp4v")):
        w = cv2.VideoWriter(path, api, cv2.VideoWriter_fourcc(*cc), fps, size)
        if w.isOpened():
            return w.write, w.release, cc
        w.release()
    raise RuntimeError(f"khong mo duoc VideoWriter cho {path}")


def render_cam(day, sid, session_dir, cam, gt, nhanh=1, rong=1280):
    camdir = os.path.join(session_dir, cam)
    video = os.path.join(camdir, "rgb.mp4")
    if not os.path.isdir(camdir) or not os.path.exists(video):
        return None
    t_run = time.time()
    gt = gt if gt is not None else "?"
    r = tn.analyze_cam(camdir)
    t, D, a, b, cols, t0, t1, P, H, Hm = (r[k] for k in ("t", "D", "a", "b", "cols", "t0", "t1", "P", "H", "Hm"))
    n_fft, _ = tn.fft_count(Hm)
    n_csv = len(np.genfromtxt(os.path.join(camdir, "frame_transforms.csv"), delimiter=",", skip_header=1, usecols=1))
    geo = AxisGeo(a, b, cols, D.shape[1:])
    sigma, rho, meas = calibrate_view(D, t, t0, t1, P, H, geo)
    tab_f, tab_phi, phi_s = phi_table(rho)

    # DEM chuan hoa giong make_dem_panel (bach phan vi 2-98, JET)
    lo, hi = np.nanpercentile(H, 2), np.nanpercentile(H, 98)
    Hn = np.clip((np.nan_to_num(H, nan=lo) - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    Hok = ~np.isnan(H).any(1)
    nA = H.shape[1]
    pj, pa = [], []
    for j in range(0, H.shape[0], 2):
        if Hok[j]:
            for p in tn.circ_peaks(H[j], PEAK_PROM):
                pj.append(j)
                pa.append(p * tn.ANG_STEP)
    pj, pa = np.array(pj, int), np.array(pa, float)

    W = 2 * TW
    strip = DemStrip(H, W)
    out_h = HEAD_H + TH + strip.img.shape[0]
    out_h += out_h % 2
    ow = int(round(rong / 2)) * 2
    oh = int(round(out_h * ow / W / 2)) * 2
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    os.makedirs(OUT, exist_ok=True)
    name = f"{sid}_{day}_{cam}"
    path = os.path.join(OUT, name + ".mp4")
    write, close, codec = open_writer(path, fps, (ow, oh))

    s = TW / 256.0
    n = len(cols)
    corr = r["corr"]
    title = (f"{sid}  {day}  {cam}   GT={gt}  FFT={n_fft}   chu ky={P:.2f}s"
             + (f"   corr 2 vong={corr:.2f}" if corr == corr else ""))
    legend = "trai: anh goc   phai: DEM phu len vo (do=loi, xanh=lom, cham trang=dinh)   duoi: vach = goc dang o giua, vung sang = nua vo dang thay"
    vi, written, poster = 0, 0, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if vi % nhanh:
            vi += 1
            continue
        di = min(len(t) - 1, int(round(vi * (n_csv - 1) / max(1, n_vid - 1))))
        tt = t[di]
        theta = 360.0 * (np.clip(tt, t0, t1) - t0) / P % 360.0
        dep = D[di]
        left = ss.make_tile(fr, dep, a, b, cols, int(round(theta)) % 360, size=(TW, TH))
        right = cv2.resize(fr, (TW, TH), interpolation=cv2.INTER_AREA)
        m = fruit_mask(dep) & geo.inside
        if m.sum() > 50:
            Ru, Rd = geo.radii(m)
            if Ru is not None:
                R = np.where(geo.d < 0, Ru[geo.ub], Rd[geo.ub])
                with np.errstate(all="ignore"):
                    f = np.clip(geo.d / R, -1, 1)
                use = m & Hok[geo.j] & np.isfinite(f)
                f = np.nan_to_num(f)
                phi = np.interp(f, tab_f, tab_phi)
                k = np.round((theta + sigma * phi) / tn.ANG_STEP).astype(np.int32) % nA
                color = LUT[Hn[geo.j, k]]
                alpha = np.where(use, ALPHA0 * (1 - f * f) ** 0.25, 0).astype(np.float32)
                alpha = cv2.GaussianBlur(alpha, (3, 3), 0)
                color = cv2.resize(color, (TW, TH), interpolation=cv2.INTER_LINEAR).astype(np.float32)
                alpha = cv2.resize(alpha, (TW, TH), interpolation=cv2.INTER_LINEAR)[..., None]
                right = (right * (1 - alpha) + color * alpha).astype(np.uint8)
                # cham trang = dinh loi cua DEM, ve tai vi tri dang nhin thay
                if len(pj):
                    ph = sigma * wrap180(pa - theta)
                    sel = np.abs(ph) < min(PEAK_MAX_PHI, phi_s - 5)
                    uu = geo.u_cols[pj[sel]]
                    ib = geo.ub_cols[pj[sel]]
                    ph = ph[sel]
                    rr = np.where(ph > 0, Rd[ib], Ru[ib])
                    x, y = geo.to_xy(uu, rr * f_of_phi(ph, rho))
                    for xx, yy in zip(x * s, y * s):
                        cv2.circle(right, (int(round(xx)), int(round(yy))), 2, ss.WHITE, -1, cv2.LINE_AA)
        p = lambda xq: (int(round(xq * s)), int(round((a * xq + b) * s)))
        cv2.line(right, p(cols[0]), p(cols[-1]), ss.YELLOW, 1, cv2.LINE_AA)
        state = "chua quay" if tt < t0 else ("da dung" if tt > t1 else f"vong {int((tt - t0) // P) + 1}")
        ss.text(right, f"DEM phu len vo   goc {theta:.0f} do   {state}", (6, 22), 0.6, ss.WHITE, 1, bg=ss.BLACK)
        head = np.full((HEAD_H, W, 3), 255, np.uint8)
        ss.text(head, title + f"   t={tt:5.1f}s", (8, 20), 0.6, ss.BLACK, 2)
        ss.text(head, legend, (8, 43), 0.42, (60, 60, 60))
        frame = np.vstack([head, np.hstack([left, right]), strip.draw(theta)])
        if frame.shape[0] < out_h:
            frame = np.vstack([frame, np.full((out_h - frame.shape[0], W, 3), 255, np.uint8)])
        if (ow, oh) != (W, out_h):
            frame = cv2.resize(frame, (ow, oh), interpolation=cv2.INTER_AREA)
        write(frame)
        written += 1
        if poster is None and tt >= t0:
            poster = frame
        vi += 1
    cap.release()
    close()
    if poster is not None:
        cv2.imwrite(os.path.join(OUT, name + ".jpg"), poster, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dict(path=path, codec=codec, sigma=sigma, rho=rho, meas=meas,
                frames=written, n_vid=n_vid, n_csv=n_csv, fps=fps, size=(ow, oh),
                mb=os.path.getsize(path) / 1e6, sec=time.time() - t_run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="*", help="ma qua, bo trong = 17 qua mac dinh")
    ap.add_argument("--cam", choices=("CAM_TREN", "CAM_DUOI"), help="chi lam 1 camera")
    ap.add_argument("--nhanh", type=int, default=1, help="tua nhanh N lan (lay 1 frame moi N frame)")
    ap.add_argument("--rong", type=int, default=1280, help="chieu rong video ra (pixel)")
    args = ap.parse_args()
    gt = tn.read_gt()
    targets = tn.DEFAULT_SAMPLES
    if args.samples:
        targets = [(d, s) for d, s in tn.DEFAULT_SAMPLES if s in args.samples]
    cams = (args.cam,) if args.cam else ("CAM_TREN", "CAM_DUOI")
    for day, sid in targets:
        for sd in sorted(glob.glob(os.path.join(tn.ROOT, day, sid, "*") + os.sep)):
            if os.path.basename(sd.rstrip("\\/")).startswith("._"):
                continue
            for cam in cams:
                res = render_cam(day, sid, sd, cam, gt.get(tn.gt_key(sid)), args.nhanh, args.rong)
                if res:
                    m = " ".join(f"{f:+.2f}:{sft:+.0f}({c:.2f})" for f, sft, c in res["meas"])
                    print(f"{sid:14s} {day} {cam:8s} sigma={res['sigma']:+d} rho={res['rho']:.2f}  goc lech do duoc f:do(tq) {m}", flush=True)
                    print(f"{'':14s} {res['frames']} frame"
                          f" (video {res['n_vid']}, depth {res['n_csv']}, {res['fps']:.1f} fps)  {res['size'][0]}x{res['size'][1]}"
                          f" {res['codec']}  {res['mb']:.1f} MB  {res['sec']:.0f}s -> {os.path.basename(res['path'])}",
                          flush=True)


if __name__ == "__main__":
    main()
