"""Hinh hoc truc quay va DEM ghep nhieu duong quet.

- AxisGeo: toa do (u doc truc, d vuong goc voi truc) tren luoi depth 256x192.
- offset_lines: DEM tren cac duong song song voi truc, lech d = f*R (R = ban kinh vien qua
  ve phia do), kem goc lech do duoc so voi DEM tren truc (tuong quan vong).
- calibrate_view: tu cac goc lech -> chieu quay sigma va mo hinh phoi canh rho (dung cho video).
- fused_dem: doi DEM cua cac duong lech ve cung goc, khop he so khuech dai, lay trung vi
  -> DEM it nhieu hon (gai va nhieu depth bi trung binh), tinh rieng tung vong quay.
"""
import cv2
import numpy as np
from scipy.ndimage import median_filter

import thu_nghiem_pushbroom as tn

KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
FS = (-0.75, -0.6, -0.45, -0.3, -0.15, 0.15, 0.3, 0.45, 0.6, 0.75)   # cac duong lech (phan cua R)
K_WIDE = 30                       # DEM ghep giu hai bac 2..30; loc hep hon o buoc dem


def wrap180(x):
    return (x + 180.0) % 360.0 - 180.0


def fruit_mask(depth):
    """Mask qua trong 1 frame depth: thanh phan lien thong lon nhat, da va lo nho."""
    m = (~np.isnan(depth)).astype(np.uint8)
    if not m.any():
        return m.astype(bool)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL)
    nl, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if nl <= 1:
        return np.zeros(depth.shape, bool)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


class AxisGeo:
    """Toa do theo truc quay tren luoi depth: u doc truc, d vuong goc (duong = phia duoi anh)."""

    def __init__(self, a, b, cols, shape):
        self.a, self.b, self.cols = a, b, cols
        self.c = 1.0 / np.sqrt(1.0 + a * a)
        self.cx = float(np.mean(cols))
        self.cy = a * self.cx + b
        self.u_cols = (cols - self.cx) / self.c
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
        self.u = ((xx - self.cx) + a * (yy - self.cy)) * self.c
        self.d = ((yy - self.cy) - a * (xx - self.cx)) * self.c
        self.u0 = float(np.floor(self.u.min()))
        self.ub = np.round(self.u - self.u0).astype(np.int32)
        self.nb = int(self.ub.max()) + 1
        self.inside = (self.u >= self.u_cols[0]) & (self.u <= self.u_cols[-1])
        n = len(cols)
        self.j = np.clip(np.round(np.interp(self.u, self.u_cols, np.arange(n))), 0, n - 1).astype(np.int32)
        self.ub_cols = np.round(self.u_cols - self.u0).astype(np.int32)

    def radii(self, mask):
        """Ban kinh vien qua ve phia tren (d<0) va phia duoi (d>0) cho tung vi tri u."""
        ub, d = self.ub[mask], self.d[mask]
        dmin = np.full(self.nb, np.inf, np.float32)
        dmax = np.full(self.nb, -np.inf, np.float32)
        np.minimum.at(dmin, ub, d)
        np.maximum.at(dmax, ub, d)
        out = []
        for r in (-dmin, dmax):
            r = np.where(np.isfinite(r) & (r > 2), r, np.nan)
            ok = ~np.isnan(r)
            if ok.sum() < 2:
                return None, None
            idx = np.arange(self.nb)
            r = np.interp(idx, idx[ok], r[ok])
            out.append(median_filter(r, size=9, mode="nearest").astype(np.float32))
        return out

    def to_xy(self, u, d):
        return self.cx + (u - self.a * d) * self.c, self.cy + (self.a * u + d) * self.c


def line_signal(D, xs, ys, half=2):
    """Giong tn.slit_signal nhung theo mot duong bat ky: v[t, j] = depth tai (xs[j], ys[j])."""
    T, H, W = D.shape
    v = np.full((T, len(xs)), np.nan, np.float32)
    for j, (x, y) in enumerate(zip(xs, ys)):
        x, y = int(round(x)), int(round(y))
        y0, y1 = max(0, y - half), min(H, y + half + 1)
        if 0 <= x < W and y1 > y0:
            with np.errstate(all="ignore"):
                v[:, j] = np.nanmedian(D[:, y0:y1, x], 1)
    return v


def f_of_phi(phi_deg, rho):
    """Mo hinh phoi canh: do lech tren anh (chia cho do lech cua vien qua) khi nhin goc phi."""
    p = np.radians(phi_deg)
    return np.sin(p) * np.sqrt(1 - rho * rho) / (1 - rho * np.cos(p))


def phi_table(rho):
    phi_s = float(np.degrees(np.arccos(rho)))       # goc cua vien qua
    phis = np.linspace(-phi_s, phi_s, 721)
    return f_of_phi(phis, rho), phis, phi_s


def median_radii(D, t, t0, t1, geo):
    """Ban kinh vien qua (trung vi theo thoi gian) tai tung cot cua duong truc: (R_tren, R_duoi)."""
    act = np.where((t >= t0) & (t <= t1))[0]
    Ru, Rd = [], []
    for i in act[::max(1, len(act) // 24)]:
        m = fruit_mask(D[i]) & geo.inside
        if m.sum() < 50:
            continue
        r_up, r_dn = geo.radii(m)
        if r_up is not None:
            Ru.append(r_up)
            Rd.append(r_dn)
    return np.median(Ru, 0)[geo.ub_cols], np.median(Rd, 0)[geo.ub_cols]


def circ_shift(H, G, rows):
    """Goc lech s (do) sao cho G(a) ~ H(a + s), kem tuong quan chuan hoa. Thieu du lieu -> (None, None)."""
    ok = rows & ~np.isnan(G).any(1)
    if ok.sum() < 0.2 * len(rows):
        return None, None
    A, B = H[ok], G[ok]
    ks = np.arange(-45, 46)                          # +-90 do
    sc = np.array([np.sum(np.roll(A, -k, axis=1) * B) for k in ks]) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-9)
    i = int(np.argmax(sc))
    k = float(ks[i])
    if 0 < i < len(ks) - 1:
        den = sc[i - 1] - 2 * sc[i] + sc[i + 1]
        if den < 0:
            k += 0.5 * (sc[i - 1] - sc[i + 1]) / den
    return k * tn.ANG_STEP, float(sc[i])


def offset_lines(D, t, t0, t1, P, H, geo, fs=FS):
    """DEM (tho, tung vong) tren cac duong lech f*R, va goc lech so voi H (DEM tren truc, da bandpass)."""
    Ru, Rd = median_radii(D, t, t0, t1, geo)
    n = H.shape[0]
    rows = np.zeros(n, bool)
    rows[int(0.15 * n):int(0.85 * n)] = True
    rows &= ~np.isnan(H).any(1)
    out = []
    for f in fs:
        d = f * (Rd if f > 0 else Ru)
        xs, ys = geo.to_xy(geo.u_cols, d)
        _, revs = tn.build_dem(t, line_signal(D, xs, ys), t0, t1, P)
        with np.errstate(all="ignore"):
            G = tn.bandpass(np.nanmean(np.stack(revs), 0))
        s, c = circ_shift(H, G, rows)
        out.append(dict(f=f, revs=revs, shift=s, corr=c))
    return out


def calibrate_view(D, t, t0, t1, P, H, geo, lines=None):
    """Do phi(f) that bang cach so DEM tren duong lech f*R voi DEM tren truc.

    Tra ve (sigma, rho, bang do [(f, goc lech do duoc, tuong quan)]).
    """
    if lines is None:
        lines = offset_lines(D, t, t0, t1, P, H, geo)
    meas = [(l["f"], l["shift"], l["corr"]) for l in lines if l["shift"] is not None]
    good = [(f, sft) for f, sft, c in meas if c > 0.3]
    if len(good) < 3:
        return 1, 0.0, meas
    fs, sft = np.array(good).T
    sigma = 1 if np.sum(fs * sft) > 0 else -1
    phi_m = sigma * sft
    best = (np.inf, 0.0)
    for rho in np.arange(0.0, 0.81, 0.01):
        tf, tp, _ = phi_table(rho)
        err = np.sum((np.interp(fs, tf, tp) - phi_m) ** 2)
        best = min(best, (err, float(rho)))
    return sigma, best[1], meas


def shift_rows(G, s_deg):
    """G'(a) = G(a - s): doi DEM theo goc (noi suy tuan hoan), hang co NaN giu NaN."""
    A = np.arange(G.shape[1]) * tn.ANG_STEP
    out = np.full_like(G, np.nan)
    for j, g in enumerate(G):
        if not np.isnan(g).any():
            out[j] = np.interp((A - s_deg) % 360.0, A, g, period=360.0)
    return out


def fused_dem(revs0, lines, fmax=0.6, cmin=0.6, kmax=K_WIDE):
    """DEM ghep theo tung vong: trung vi cua DEM tren truc va cac duong lech |f| <= fmax.

    Moi duong lech: bandpass 2..kmax, doi ve cung goc voi duong truc (goc lech da do), nhan he so
    khop binh phuong toi thieu (o xa truc depth thay doi it hon khi qua quay). Hang co < 3 duong
    hop le -> NaN. Tra ve (list DEM theo vong, so duong lech da dung).
    """
    use = [l for l in lines if l["shift"] is not None and abs(l["f"]) <= fmax + 1e-9 and l["corr"] >= cmin]
    out = []
    for r, G0 in enumerate(revs0):
        B0 = tn.bandpass(G0, 2, kmax)
        stack = [B0]
        for l in use:
            if r >= len(l["revs"]):
                continue
            B = shift_rows(tn.bandpass(l["revs"][r], 2, kmax), l["shift"])
            ok = ~np.isnan(B0).any(1) & ~np.isnan(B).any(1)
            if ok.sum() < 10:
                continue
            g = float(np.sum(B0[ok] * B[ok]) / (np.sum(B[ok] ** 2) + 1e-9))
            stack.append(B * g)
        S = np.stack(stack)
        n_ok = (~np.isnan(S).any(2)).sum(0)
        with np.errstate(all="ignore"):
            F = np.nanmedian(S, 0)
        F[n_ok < 3] = np.nan
        out.append(F.astype(np.float32))
    return out, len(use)
