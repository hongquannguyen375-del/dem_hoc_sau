"""Xuat khung hinh de xem ranh thuat toan bi danh SAI nam the nao so voi nhan nguoi ve.

  python xem_ranh_sai.py                                  # cac vi du chon san (VI_DU)
  python xem_ranh_sai.py N1V12C1 --ngay 27082026 [--phien 0] [--vong 1]   # moi ranh bi danh sai cua lan quet

Moi ranh bi danh sai -> 1 anh outputs/ranh_video/nhan/xem_sai/<qua>_<ma ngay>_sai<goc>_v<vong>.jpg:
  hang tren: frame goc (cat quanh qua) o goc giua ranh sai va nhan gan nhat | cung frame + ranh sai (DO, net
             lien, "TTk") + nhan cua nguoi ve (TRANG, net dut, N1..)
  hang duoi: ban do DEM do sau | ban do vien (thuat toan tim ranh tren ban do nay, ranh = vung XANH DUONG);
             cot ngang = vi tri doc truc, thang hang voi frame phia tren; truc doc = goc vo quanh truc (tren =
             phia tren anh), cung 2 duong ranh.
Chi doc rgb.mp4 (o du lieu ngoai) 1 luot moi lan quet; khong doc depth.
"""
import argparse
import os

import cv2
import numpy as np

import gan_nhan as gn
import ranh_video as rv
import so_sanh_anh_goc as ss
from dem_ghep import wrap180

OUT = os.path.join(rv.NHAN, "xem_sai")
RED = (0, 0, 255)
PH = 50.0                 # do: ban do hien +-PH quanh goc cua frame
MAX_W = 2200              # px: rong toi da cua anh ghep

# (qua, ngay, phien, goc ranh thuat toan bi danh sai): ranh sat nhan (lech < 7 do o giua truc), lech ~20 do, xa
VI_DU = [
    ("N1V12C1", "27082026", "0", 104), ("N2V1C2", "27082026", "0", 150), ("N1V11C2", "27082026", "0", 32),
    ("N2V7C3", "28082026", "1", 198), ("N1V10C3", "28082026", "0", 252), ("N1V8C1", "27082026", "0", 28),
    ("N1V6C2_MOC", "27082026", "0", 170), ("N2V7C3", "28082026", "1", 36),
]


def cd(a, b):
    return abs(float(wrap180(a - b)))


def goc_giua(a, b):
    return float(np.degrees(np.arctan2(np.sin(np.radians(a)) + np.sin(np.radians(b)),
                                       np.cos(np.radians(a)) + np.cos(np.radians(b))))) % 360.0


def lech_duong(g, h, n):
    """Lech goc (do) giua 2 duong ranh tren cac hang chung: (trung vi |lech| hang 25-75 %, max hang 25-75 %, max)."""
    mg = dict(zip(np.asarray(g["rows"]).tolist(), np.asarray(g["ang"], float).tolist()))
    mh = dict(zip(np.asarray(h["rows"]).tolist(), np.asarray(h["ang"], float).tolist()))
    com = sorted(set(mg) & set(mh))
    if not com:
        return np.nan, np.nan, np.nan
    d = np.array([cd(mg[j], mh[j]) for j in com])
    mid = np.array([0.25 * n <= j <= 0.75 * n for j in com])
    dm = d[mid] if mid.any() else d
    return float(np.median(dm)), float(dm.max()), float(d.max())


class PhienXem(gn.Phien):
    """Phien chi giu cac frame can xem (muc_tieu = [(vong, goc)]), kem frame do phan giai goc."""

    def __init__(self, sid, day, sd, cam, muc_tieu):
        self.muc_tieu = muc_tieu
        super().__init__(sid, day, sd, cam)

    def nap_frame(self):
        t = rv.frame_times(self.camdir)
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        best = {}
        for vi in range(n_vid):                       # cung anh xa frame -> goc nhu gan_nhan / render_video
            tt = float(t[min(len(t) - 1, int(round(vi * (len(t) - 1) / max(1, n_vid - 1))))])
            if tt < self.t0 or tt >= self.t1:
                continue
            rev = int((tt - self.t0) // self.P)
            if rev >= self.n_rev:
                continue
            theta = 360.0 * (tt - self.t0) / self.P % 360.0
            for i, (vong, goc) in enumerate(self.muc_tieu):
                dd = cd(theta, goc)
                if vong == rev + 1 and (i not in best or dd < best[i][0]):
                    best[i] = (dd, vi, tt, theta, rev + 1)
        can = {}
        for i, b in best.items():
            can.setdefault(b[1], []).append(i)
        self.frames, self.full = {}, {}
        vi, vmax = 0, max(can) if can else -1
        while vi <= vmax and cap.grab():
            if vi in can:
                full = cap.retrieve()[1]
                img = cv2.resize(full, (rv.WW, rv.WH), interpolation=cv2.INTER_AREA)
                ru, rd = rv.do_mep(img, self.mx, self.my, self.ucol, self.D0)
                if ru is not None:
                    for i in can[vi]:
                        dd, _, tt, theta, vong = best[i]
                        self.frames[i] = dict(dist=dd, fi=vi, tt=tt, theta=theta, vong=vong, ru=ru, rd=rd,
                                              jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
                        self.full[i] = full
            vi += 1
        cap.release()
        self.n_vid = n_vid


def ban_do_panel(M, theta, sigma, x_of_row, width, height):
    """Ban do (hang x goc) ve lai: cot = vi tri x doc truc (thang hang frame), hang = phi tu -PH (tren) toi +PH."""
    n, na = M.shape
    ok = np.isfinite(x_of_row)
    order = np.argsort(x_of_row[ok])
    xs, js = x_of_row[ok][order], np.arange(n)[ok][order]
    lim = np.nanpercentile(np.abs(M), 98) + 1e-9
    ph = np.linspace(-PH, PH, height)
    psi = (theta + ph / sigma) % 360.0
    k = psi / (360.0 / na)
    k0 = np.floor(k).astype(int) % na
    w = k - np.floor(k)
    img = np.full((height, width, 3), 90, np.uint8)
    for x in range(width):
        if x < xs[0] or x > xs[-1]:
            continue
        j = int(js[np.argmin(np.abs(xs - x))])
        v = M[j, k0] * (1 - w) + M[j, (k0 + 1) % na] * w
        if np.isnan(v).all():
            continue
        c = np.clip((np.nan_to_num(v) / lim + 1) * 127.5, 0, 255).astype(np.uint8)
        img[:, x] = cv2.applyColorMap(c.reshape(-1, 1), cv2.COLORMAP_JET)[:, 0]
    for p in range(-int(PH) // 10 * 10, int(PH) + 1, 10):        # vach moi 10 do
        y = int(round((p + PH) / (2 * PH) * (height - 1)))
        cv2.line(img, (0, y), (12 if p else 30, y), ss.WHITE, 1)
        if p % 20 == 0:
            ss.text(img, f"{p:+d}", (14 if p else 34, y + 5), 0.4, ss.WHITE, 1, bg=ss.BLACK)
    return img


def ve_duong_panel(img, g, theta, sigma, x_of_row, col, dashed=False, ten=None):
    h = img.shape[0]
    rows = np.asarray(g["rows"], int)
    ph = sigma * wrap180(np.asarray(g["ang"], float) - theta)
    ok = (np.abs(ph) <= PH) & np.isfinite(x_of_row[rows])
    if ok.sum() < 2:
        return
    pts = np.stack([x_of_row[rows], (ph + PH) / (2 * PH) * (h - 1)], 1)
    runs = np.split(np.arange(len(pts)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1)
    for rr in runs:
        if ok[rr[0]] and len(rr) >= 2:
            rv._net(img, pts[rr].astype(np.int32).reshape(-1, 1, 2), col, dashed, period=8)
    if ten:
        vv = np.where(ok)[0]
        x, y = pts[vv[len(vv) // 2]]
        ss.text(img, ten, (int(x) + 6, int(y) - 6), 0.55, ss.BLACK if col == ss.WHITE else ss.WHITE, 1, bg=col)


def xuat(ph, z, g, gi, nhan, i_frame):
    f = ph.frames[i_frame]
    ctx = ph.chuan_bi_gan(i_frame, full=ph.full[i_frame])
    raw = ctx["crop"]
    ov = raw.copy()
    args = (f["theta"], f["ru"], f["rd"], ph.geo, ph.sigma, ph.phi_up, ph.phi_dn)
    if nhan:
        rv.ve_ranh(ov, nhan, *args, names=[f"N{i + 1}" for i in range(len(nhan))], colors=[ss.WHITE] * len(nhan),
                   text_color=ss.BLACK, dashed=True, tf=ctx["tf"])
    rv.ve_ranh(ov, [g], *args, names=[f"TT{gi + 1} sai"], colors=[RED], tf=ctx["tf"])
    H, W = raw.shape[:2]
    n = ph.n_rows
    xa, ya = ph.geo.to_xy(ph.geo.u_cols, np.zeros(n))
    x_of_row = ctx["tf"](np.stack([xa, ya], 1))[:, 0]
    hp = max(160, int(0.4 * H))
    panels = []
    for ten, M in (("DEM do sau (bandpass 2-18)", rv._bp(z["dem"], 2, 18)), ("ban do vien (thuat toan tim ranh o day)", ph.C)):
        p = ban_do_panel(M, f["theta"], ph.sigma, x_of_row, W, hp)
        for k, h in enumerate(nhan):
            ve_duong_panel(p, h, f["theta"], ph.sigma, x_of_row, ss.WHITE, dashed=True, ten=f"N{k + 1}")
        ve_duong_panel(p, g, f["theta"], ph.sigma, x_of_row, RED, ten=f"TT{gi + 1}")
        ss.text(p, ten + " | doc: goc vo +-50 do quanh giua anh", (40, 18), 0.5, ss.WHITE, 1, bg=ss.BLACK)
        panels.append(p)
    ss.text(raw, "frame goc", (10, 26), 0.7, ss.WHITE, 2, bg=ss.BLACK)
    ss.text(ov, "DO = ranh thuat toan bi danh sai | TRANG net dut = nhan ban ve", (10, 26), 0.7, ss.WHITE, 2, bg=ss.BLACK)
    body = np.vstack([np.hstack([raw, ov]), np.hstack(panels)])
    h0 = min(nhan, key=lambda h: cd(h["goc"], g["goc"])) if nhan else None
    head = np.full((64, body.shape[1], 3), 255, np.uint8)
    l1 = (f"{ph.sid} {ph.day} {ph.cam}  {ph.gt}   frame goc {f['theta']:.0f} do, vong {f['vong']}   "
          f"TT{gi + 1} (bi danh sai): goc {g['goc']:.0f}, hang {g['rows'][0]}-{g['rows'][-1]} / {n}")
    ss.text(head, l1, (10, 24), 0.75, ss.BLACK, 2)
    if h0 is not None:
        k0 = next(k for k, h in enumerate(nhan) if h is h0)
        med, mx_mid, mx = lech_duong(g, h0, n)
        l2 = (f"nhan gan nhat N{k0 + 1}: goc {h0['goc']:.0f} (lech {float(wrap180(g['goc'] - h0['goc'])):+.0f} do), "
              f"hang {h0['rows'][0]}-{h0['rows'][-1]}   |   lech duong: giua truc (25-75%) trung vi {med:.0f}, max "
              f"{mx_mid:.0f} do; ca doan chung max {mx:.0f} do")
        ss.text(head, l2, (10, 52), 0.65, (0, 0, 160), 1)
    out = np.vstack([head, body])
    if out.shape[1] > MAX_W:
        s = MAX_W / out.shape[1]
        out = cv2.resize(out, (MAX_W, int(round(out.shape[0] * s))), interpolation=cv2.INTER_AREA)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f"{ph.sid}_{ph.day}_sai{int(round(g['goc'])) % 360:03d}_v{f['vong']}.jpg")
    cv2.imwrite(fn, out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return fn


def mot_lan_quet(sid, ngay, phien, gocs, vong, cam="CAM_TREN"):
    """gocs: goc cac ranh bi danh sai can xem (None = tat ca)."""
    day, dkey, sd = gn.phan_giai(sid, ngay, phien)
    cache = os.path.join(rv.CACHE, f"{sid}_{dkey}_{cam}.npz")
    if not os.path.exists(cache):
        print(f"  [bo] {sid} {dkey}: chua co cache")
        return []
    z = rv.load(cache)
    gr = rv.lan_ranh(rv.ban_do_vien(rv.signals(z)))
    nhan, sai = rv.doc_nhan(sid, dkey, cam)
    bi = [(i, g) for i, g in enumerate(gr) if len(g["rows"]) >= 2 and any(cd(g["goc"], s) < 5 for s in sai)]
    if gocs is not None:
        bi = [(i, g) for i, g in bi if any(cd(g["goc"], a) < 5 for a in gocs)]
    if not bi:
        print(f"  {sid} {dkey}: khong co ranh bi danh sai can xem")
        return []
    muc = []
    for i, g in bi:
        h = min(nhan, key=lambda h: cd(h["goc"], g["goc"])) if nhan else None
        muc.append((vong, goc_giua(g["goc"], h["goc"]) if h is not None and cd(h["goc"], g["goc"]) < 60 else g["goc"]))
    print(f"{sid} {dkey}: doc rgb.mp4 ({len(bi)} ranh)...", flush=True)
    ph = PhienXem(sid, dkey, sd, cam, muc)
    out = []
    for k, (i, g) in enumerate(bi):
        if k not in ph.frames:
            print(f"  khong lay duoc frame cho ranh {g['goc']:.0f}")
            continue
        fn = xuat(ph, z, ph.gr[i], i, ph.nhan, k)
        print("  ->", fn, flush=True)
        out.append(fn)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qua", nargs="?")
    ap.add_argument("--ngay")
    ap.add_argument("--phien", default="0")
    ap.add_argument("--vong", type=int, default=1)
    ap.add_argument("--cam", default="CAM_TREN")
    a = ap.parse_args()
    if a.qua:
        mot_lan_quet(a.qua, a.ngay, a.phien, None, a.vong, a.cam)
        return
    nhom = {}
    for sid, ngay, phien, goc in VI_DU:
        nhom.setdefault((sid, ngay, phien), []).append(goc)
    for (sid, ngay, phien), gocs in nhom.items():
        mot_lan_quet(sid, ngay, phien, gocs, a.vong, a.cam)


if __name__ == "__main__":
    main()
