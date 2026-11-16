"""Ghep anh goc (RGB) voi ban do DEM de doi chieu bang mat.

Moi camera cua moi qua -> outputs/so_sanh/<sample>_<day>_<cam>.jpg gom:
- 8 frame RGB o goc quay 0, 45, ..., 315 do (vong quay dau tien). Tren moi frame:
    vang      = duong quet (hinh chieu truc quay) - dai vo duoc lay vao DEM o goc do
    xanh la   = doan 25-75% cua duong quet, doan dung de dem hoc
    xanh duong= vien qua lay tu anh depth cung thoi diem (kiem tra RGB va depth khop nhau)
    A / B     = hai dau duong quet, tuong ung mep tren / mep duoi cua DEM
- Ban do DEM (cung truc goc): vach trang o 8 goc tren, cham trang = dinh loi (prominence 1 mm),
  2 vach ngang xanh la = doan 25-75%. Do = loi, xanh = lom.

Chay:  python so_sanh_anh_goc.py [sample_id ...]
"""
import glob
import os
import sys

import cv2
import numpy as np

import thu_nghiem_pushbroom as tn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "so_sanh")
ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
NCOL = 4
TILE_W, TILE_H = 360, 270          # cung ti le 4:3 voi depth 256x192
DEM_PX = TILE_W * NCOL // 180      # pixel / o goc 2 do
DEM_ROW_PX = 4
FONT = cv2.FONT_HERSHEY_SIMPLEX

YELLOW, GREEN, BLUE, WHITE, BLACK = (0, 255, 255), (0, 220, 0), (255, 160, 0), (255, 255, 255), (0, 0, 0)


def text(img, s, org, scale=0.5, color=BLACK, thick=1, bg=None):
    if bg is not None:
        (w, h), base = cv2.getTextSize(s, FONT, scale, thick)
        x, y = org
        cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + base), bg, -1)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def read_video_frames(path, idxs):
    """Doc cac frame theo chi so. Tat tu xoay theo metadata de giu dung huong cam bien nhu depth."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = {}
    for i in sorted(set(idxs)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        out[i] = fr if ok else None
    cap.release()
    return n, out


def video_frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def make_tile(frame, depth, a, b, cols, ang, size=(TILE_W, TILE_H)):
    tw, th = size
    s = tw / 256.0
    if frame is None:
        tile = np.full((th, tw, 3), 80, np.uint8)
        text(tile, "khong doc duoc frame", (10, th // 2), color=WHITE)
    else:
        tile = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    # vien qua tu depth
    mask = (~np.isnan(depth)).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        cv2.polylines(tile, [np.round(c * s).astype(np.int32)], True, BLUE, 1, cv2.LINE_AA)
    # duong quet
    n = len(cols)
    p = lambda x: (int(round(x * s)), int(round((a * x + b) * s)))
    cv2.line(tile, p(cols[0]), p(cols[-1]), YELLOW, 2, cv2.LINE_AA)
    cv2.line(tile, p(cols[int(0.25 * n)]), p(cols[int(0.75 * n) - 1]), GREEN, 3, cv2.LINE_AA)
    xa, ya = p(cols[0])
    xb, yb = p(cols[-1])
    text(tile, "A", (max(2, xa - 16), ya + 5), 0.55, YELLOW, 2)
    text(tile, "B", (min(tw - 14, xb + 4), yb + 5), 0.55, YELLOW, 2)
    text(tile, f"goc {ang} do", (6, 22), 0.6, WHITE, 1, bg=BLACK)
    return tile


def make_dem_panel(H, peaks=True):
    h = H
    lo, hi = np.nanpercentile(h, 2), np.nanpercentile(h, 98)
    img = np.clip((h - lo) / (hi - lo + 1e-6) * 255, 0, 255)
    img = cv2.applyColorMap(np.nan_to_num(img).astype(np.uint8), cv2.COLORMAP_JET)
    img[np.isnan(h)] = (60, 60, 60)
    img = cv2.resize(img, (H.shape[1] * DEM_PX, H.shape[0] * DEM_ROW_PX), interpolation=cv2.INTER_NEAREST)
    for j, row in enumerate(H):
        if not peaks or np.isnan(row).any():
            continue
        for pk in tn.circ_peaks(row, 1.0):
            cv2.circle(img, (int(pk * DEM_PX + DEM_PX // 2), int(j * DEM_ROW_PX + DEM_ROW_PX // 2)), 2, WHITE, -1)
    n = H.shape[0]
    for frac in (0.25, 0.75):
        y = int(int(frac * n) * DEM_ROW_PX)
        cv2.line(img, (0, y), (img.shape[1], y), GREEN, 1)
    for ang in ANGLES:
        x = int(ang / tn.ANG_STEP * DEM_PX)
        cv2.line(img, (x, 0), (x, img.shape[0]), WHITE, 1)
    # thuoc goc + nhan A/B
    ruler = np.full((24, img.shape[1], 3), 255, np.uint8)
    for ang in ANGLES:
        x = int(ang / tn.ANG_STEP * DEM_PX)
        text(ruler, f"{ang}", (x + 3, 17), 0.5)
    side = np.full((img.shape[0] + 24, 22, 3), 255, np.uint8)
    text(side, "A", (4, 24 + 16), 0.55, BLACK, 2)
    text(side, "B", (4, side.shape[0] - 6), 0.55, BLACK, 2)
    return np.hstack([side, np.vstack([ruler, img])])


def compare_cam(day, sid, session_dir, cam, gt):
    gt = gt if gt is not None else "?"      # qua chua co so hoc that
    camdir = os.path.join(session_dir, cam)
    video = os.path.join(camdir, "rgb.mp4")
    if not os.path.isdir(camdir) or not os.path.exists(video):
        return None
    r = tn.analyze_cam(camdir)
    t, D, a, b, cols, t0, P, H, Hm = (r[k] for k in ("t", "D", "a", "b", "cols", "t0", "P", "H", "Hm"))
    n_fft, _ = tn.fft_count(Hm)
    n_csv = len(np.genfromtxt(os.path.join(camdir, "frame_transforms.csv"), delimiter=",", skip_header=1, usecols=1))
    n_vid = video_frame_count(video)
    # frame depth gan nhat voi tung goc, roi doi sang chi so frame video theo ti le
    di = [int(np.argmin(np.abs(t - (t0 + ang / 360.0 * P)))) for ang in ANGLES]
    vi = [int(round(i * (n_vid - 1) / max(1, n_csv - 1))) for i in di]
    _, frames = read_video_frames(video, vi)
    tiles = [make_tile(frames[v], D[d], a, b, cols, ang) for d, v, ang in zip(di, vi, ANGLES)]
    grid = np.vstack([np.hstack(tiles[k:k + NCOL]) for k in range(0, len(tiles), NCOL)])
    dem = make_dem_panel(H)
    W = max(grid.shape[1], dem.shape[1])
    pad = lambda im: np.hstack([im, np.full((im.shape[0], W - im.shape[1], 3), 255, np.uint8)]) if im.shape[1] < W else im
    head = np.full((52, W, 3), 255, np.uint8)
    corr = r["corr"]
    text(head, f"{sid}  {day}  {cam}   GT={gt}  FFT={n_fft}   chu ky={P:.2f}s   corr 2 vong={corr:.2f}" if corr == corr
         else f"{sid}  {day}  {cam}   GT={gt}  FFT={n_fft}   chu ky={P:.2f}s", (8, 20), 0.6, BLACK, 2)
    text(head, "vang: duong quet (truc quay)   xanh la: doan 25-75% dung de dem   xanh duong: vien qua tu depth"
         "   DEM: ngang=goc quay (do), doc=A->B, do=loi, xanh=lom, cham trang=dinh", (8, 43), 0.45, (60, 60, 60))
    gap = np.full((10, W, 3), 255, np.uint8)
    out = np.vstack([head, pad(grid), gap, pad(dem)])
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{sid}_{day}_{cam}.jpg")
    cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path, n_csv, n_vid


def main():
    gt = tn.read_gt()
    targets = tn.DEFAULT_SAMPLES
    if len(sys.argv) > 1:
        targets = [(d, s) for d, s in tn.DEFAULT_SAMPLES if s in sys.argv[1:]]
    for day, sid in targets:
        for sd in sorted(glob.glob(os.path.join(tn.ROOT, day, sid, "*") + os.sep)):
            if os.path.basename(sd.rstrip("\\/")).startswith("._"):
                continue
            for cam in ("CAM_TREN", "CAM_DUOI"):
                res = compare_cam(day, sid, sd, cam, gt.get(tn.gt_key(sid)))
                if res:
                    path, n_csv, n_vid = res
                    print(f"{sid:14s} {day} {cam:8s} frame csv={n_csv} video={n_vid} -> {os.path.basename(path)}", flush=True)


if __name__ == "__main__":
    main()
