"""Phan dung chung cua plan_2 (hoc dac trung hoc tu nhan to vung).

- Duong dan: plan_2/outputs/...; code plan_1 chi duoc IMPORT (doc), khong sua, khong ghi vao plan_1/outputs.
- Danh sach lan quet co GT (lay tu ket qua da chay o plan_1, khong can cam o du lieu).
- LanQuet: 1 camera cua 1 lan quet = hinh hoc (cache ranh_video) + doc frame video.
- Chieu anh <-> vo qua: phep nguoc giai tich cua mo hinh goc nhin plan_1 (dem_ghep.f_of_phi), vector hoa
  cho ca anh (thay vong lap tung diem cua ranh_video.pixel_ve_vo; ket qua trung khop).
"""
import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN1 = os.path.join(os.path.dirname(HERE), "plan_1")
if PLAN1 not in sys.path:
    sys.path.insert(0, PLAN1)

import ranh_video as rv  # noqa: E402
import thu_nghiem_pushbroom as tn  # noqa: E402
from dem_ghep import AxisGeo, wrap180  # noqa: E402

OUT = os.path.join(HERE, "outputs")
CACHE = os.path.join(OUT, "cache")                 # cache hinh hoc (cung dinh dang plan_1/outputs/ranh_video/cache)
CACHE_P1 = rv.CACHE                                # cache plan_1 (chi doc)
NHAN_VUNG = os.path.join(OUT, "nhan_vung")          # nhan to vung
KHUNG = os.path.join(NHAN_VUNG, "khung")            # anh + nhan tung khung da to
CHIA_TAP = os.path.join(OUT, "chia_tap.csv")
BO_QUA = os.path.join(rv.NHAN, "bo_qua.csv")        # lan quet bi loai o plan_1 (treo ngang, nut, moc nang)
BO_QUA_P2 = os.path.join(OUT, "bo_qua.csv")         # lan quet loai them trong plan_2
WW, WH = rv.WW, rv.WH                               # do phan giai lam viec 960x720
CAMS = ("CAM_TREN", "CAM_DUOI")


# ---------------------------------------------------------------- danh sach lan quet
def _doc_csv(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def ghi_csv(p, rows, fields=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fields = fields or list(rows[0].keys())
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, p)


def doc_bo_qua():
    """{(qua, ngay, phien): ly do} tu bo_qua.csv cua plan_1 va plan_2."""
    out = {}
    for p in (BO_QUA, BO_QUA_P2):
        for r in _doc_csv(p):
            out[(r["qua"], r["ngay"], r["phien"])] = r["ly_do"]
    return out


def ghi_bo_qua(qua, ngay, phien, ly_do):
    rows = _doc_csv(BO_QUA_P2)
    rows = [r for r in rows if (r["qua"], r["ngay"], r["phien"]) != (qua, ngay, phien)]
    rows.append(dict(qua=qua, ngay=ngay, phien=phien, ly_do=ly_do))
    ghi_csv(BO_QUA_P2, rows, ["qua", "ngay", "phien", "ly_do"])


def danh_sach_lan_quet():
    """Moi lan quet co GT: dict(sid, ngay, phien, dkey, key, gt, gt_nho, nhom, fft_tren, fft_duoi).

    Lay tu plan_1/outputs/thu_nghiem/ket_qua.csv (17 lan quet dev) va plan_1/outputs/kiem_tra/ket_qua.csv
    (cac lan quet con lai) -> khong can cam o du lieu. dkey = ngay, hoac ngay-i neu ngay do qua co nhieu
    phien (phien thu i theo thu tu ten, giong gan_nhan.phan_giai) -> ten cache / nhan."""
    gtd = tn.read_gt_detail()
    scans = {}
    for nhom, p in (("dev", os.path.join(PLAN1, "outputs", "thu_nghiem", "ket_qua.csv")),
                    (None, os.path.join(PLAN1, "outputs", "kiem_tra", "ket_qua.csv"))):
        for r in _doc_csv(p):
            k = (r["sample_id"], r["day"], r["session"])
            s = scans.setdefault(k, dict(sid=k[0], ngay=k[1], phien=k[2], key=tn.gt_key(k[0]),
                                         nhom=nhom or r["nhom"]))
            s["fft_" + ("tren" if r["cam"] == "CAM_TREN" else "duoi")] = int(r["n_fft"])
    out = []
    for s in scans.values():
        loc = gtd.get(s["key"])
        if not loc:
            continue
        s["gt"], s["gt_nho"] = len(loc), tn.small_count(loc)
        out.append(s)
    by_day = {}
    for s in out:
        by_day.setdefault((s["sid"], s["ngay"]), []).append(s["phien"])
    for s in out:
        ps = sorted(by_day[(s["sid"], s["ngay"])])
        i = ps.index(s["phien"])
        s["dkey"] = s["ngay"] if i == 0 else f"{s['ngay']}-{i}"
    out.sort(key=lambda s: (s["key"], s["ngay"], s["phien"]))
    return out


def ten(s, cam):
    return f"{s['sid']}_{s['dkey']}_{cam}"


def thu_muc(s, cam=None):
    d = os.path.join(tn.ROOT, s["ngay"], s["sid"], s["phien"])
    return os.path.join(d, cam) if cam else d


def tim_lan_quet(sid, ngay=None, phien=None):
    """Tim lan quet theo ma qua (+ ngay, + dau ten phien hoac thu tu 0, 1...)."""
    ds = [s for s in danh_sach_lan_quet() if s["sid"] == sid and (ngay is None or s["ngay"] == ngay)]
    if phien is not None and ds:
        p = str(phien)
        if p.isdigit() and len(p) <= 2:
            ds = sorted(ds, key=lambda s: s["phien"])[int(p):int(p) + 1]
        else:
            ds = [s for s in ds if s["phien"].startswith(p)]
    if not ds:
        raise SystemExit(f"khong tim thay lan quet {sid} {ngay or ''} {phien or ''}")
    if len(ds) > 1:
        print(f"  {sid} co {len(ds)} lan quet: " + ", ".join(f"{s['ngay']}/{s['phien']}" for s in ds)
              + f" -> dung {ds[0]['ngay']}/{ds[0]['phien']} (chon bang --ngay / --phien)")
    return ds[0]


# ---------------------------------------------------------------- chieu anh <-> vo
def phi_tu_f(f, lim):
    """Nghich dao giai tich cua dem_ghep.f_of_phi(phi, rho = cos(lim)): f = d / R -> phi (do), |f| <= 1."""
    r = np.cos(np.radians(lim))
    s = np.sin(np.radians(lim))
    with np.errstate(all="ignore"):
        return np.degrees(np.arcsin(np.clip(f / np.sqrt(s * s + (f * r) ** 2), -1.0, 1.0)) - np.arctan2(f * r, s))


def bang_mau(n):
    """Mau BGR de phan biet so hoc 1..n."""
    # khong dung do thuan (de danh cho "xung dot" trong cong cu to vung)
    base = [(230, 120, 30), (40, 210, 255), (220, 70, 220), (60, 200, 60), (230, 230, 70), (20, 130, 255),
            (150, 40, 120), (40, 80, 150), (235, 235, 235)]
    return [base[i % len(base)] for i in range(n)]


class HinhHoc:
    """Hinh hoc 1 camera tu cache ranh_video (truc, chu ky, hieu chinh goc nhin, goc mep tung hang)."""

    def __init__(self, name):
        p = os.path.join(CACHE, name + ".npz")
        if not os.path.exists(p):
            p = os.path.join(CACHE_P1, name + ".npz")
        if not os.path.exists(p):
            raise FileNotFoundError(f"chua co cache hinh hoc {name} (chay: python hinh_hoc.py)")
        z = rv.load(p)
        m = z["meta"]
        self.name = name
        self.sigma, self.phi_s, self.t0, self.t1, self.P, self.D0 = (m[k] for k in ("sigma", "phi_s", "t0", "t1", "P", "D0"))
        self.cols = z["cols"]
        self.n_rows = len(self.cols)
        self.n_rev = len(z["vien_tren"])
        self.phi_up, self.phi_dn = rv.limb_angles(z)
        s = WW / 256.0
        self.geo = AxisGeo(m["a"], m["b"] * s, self.cols.astype(np.float64) * s, (WH, WW))
        self.mx, self.my, u = rv.rect_maps(self.geo, self.D0)
        self.ucol = np.clip(np.round(self.geo.u_cols - self.geo.u_cols[0]).astype(int), 0, len(u) - 1)
        self._z = z

    def mep(self, img960):
        """Ban kinh mep tren / duoi (px 960x720) tung hang cua frame; (None, None) neu khong thay qua."""
        return rv.do_mep(img960, self.mx, self.my, self.ucol, self.D0)

    def ve_vo(self, x, y, theta, ru, rd, mep=5.0):
        """Diem anh 960x720 (mang bat ky) -> (hang jf, goc vo psi (do), phi (do, goc nhin), gan_mep).
        Trung voi rv.pixel_ve_vo nhung vector hoa."""
        g = self.geo
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        u = ((x - g.cx) + g.a * (y - g.cy)) * g.c
        d = ((y - g.cy) - g.a * (x - g.cx)) * g.c
        return self._ud_ve_vo(u, d, theta, ru, rd, mep)

    def _ud_ve_vo(self, u, d, theta, ru, rd, mep):
        g = self.geo
        n = self.n_rows
        jf = np.interp(u, g.u_cols, np.arange(n, dtype=np.float64))
        j = np.clip(np.round(jf), 0, n - 1).astype(np.int64)
        duoi = d > 0
        lim = np.where(duoi, self.phi_dn[j], self.phi_up[j])
        R = np.where(duoi, rd[j], ru[j])
        with np.errstate(all="ignore"):
            f = d / R
        ok = np.isfinite(f) & (np.abs(f) <= 1.0)
        ph = np.where(ok, phi_tu_f(np.where(ok, f, 0.0), lim), np.nan)
        psi = (theta + self.sigma * ph) % 360.0
        with np.errstate(invalid="ignore"):
            gan = ~ok | (np.abs(ph) > lim - mep) | (u < g.u_cols[0]) | (u > g.u_cols[-1])
        return jf, psi, ph, gan

    def ban_do_vo(self, theta, ru, rd, buoc=1, mep=5.0):
        """Toa do vo cua moi pixel anh 960x720 (lay mau moi `buoc` px): jf, psi, phi, gan_mep (HxW)."""
        g = self.geo
        u, d = g.u[::buoc, ::buoc].astype(np.float64), g.d[::buoc, ::buoc].astype(np.float64)
        return self._ud_ve_vo(u, d, theta, ru, rd, mep)

    def chieu(self, g, theta, ru, rd):
        """Ranh {'rows', 'ang'} (toa do vo) -> (diem Nx2 tren anh 960x720, nhin thay N)."""
        return rv.chieu_ranh(g, theta, ru, rd, self.geo, self.sigma, self.phi_up, self.phi_dn)

    def net_ve_vo(self, pts960, theta, ru, rd):
        """Duong gap khuc (px 960x720) -> {'rows', 'ang', 'goc', 'gan_mep'} (giong gan_nhan.doi_net)."""
        p = np.asarray(pts960, np.float64)
        out = dict(rows=[], ang=[], goc=None, gan_mep=1.0)
        if len(p) < 2:
            return out
        seg = [np.linspace(p[i], p[i + 1], max(2, int(np.ceil(np.hypot(*(p[i + 1] - p[i])))) + 1))[:-1]
               for i in range(len(p) - 1)]
        q = np.vstack(seg + [p[-1:]])
        jf, psi, _, gan = self.ve_vo(q[:, 0], q[:, 1], theta, ru, rd)
        out["gan_mep"] = round(float(gan.mean()), 3)
        ok = ~gan
        if ok.sum() < 2:
            return out
        j, a = jf[ok], np.degrees(np.unwrap(np.radians(psi[ok])))
        o = np.argsort(j, kind="stable")
        j, a = j[o], a[o]
        rows = np.arange(int(np.ceil(j[0])), int(np.floor(j[-1])) + 1)
        if len(rows) < 2:
            return out
        ang = np.interp(rows, j, a) % 360.0
        mid = (rows >= 0.25 * self.n_rows) & (rows <= 0.75 * self.n_rows)
        out.update(rows=[int(r) for r in rows], ang=[round(float(x), 2) for x in ang],
                   goc=round(rv.goc_tb(ang[mid] if mid.sum() >= 3 else ang), 2))
        return out

    def ranh_plan1(self, sid, dkey, cam):
        """Ranh da biet o plan_1 de dien san: nhan nguoi gan (rv.doc_nhan) + ranh thuat toan khong bi danh sai."""
        nhan, sai = rv.doc_nhan(sid, dkey, cam)
        gr = rv.lan_ranh(rv.ban_do_vien(rv.signals(self._z)))
        giu = [g for g in gr if all(abs(float(wrap180(g["goc"] - a))) >= 8.0 for a in sai)]
        if not nhan:                       # chua gan nhan o plan_1 -> ranh thuat toan chua ai kiem: khong dung
            giu = []
        return [dict(rows=np.asarray(g["rows"]), ang=np.asarray(g["ang"]), goc=float(g["goc"])) for g in list(nhan) + giu]


class LanQuet(HinhHoc):
    """1 camera cua 1 lan quet: hinh hoc + frame video (960x720, moi o `buoc` do moi vong giu 1 frame)."""

    def __init__(self, s, cam, buoc=2.0, nap=True):
        self.s, self.cam = s, cam
        super().__init__(ten(s, cam))
        self.camdir = thu_muc(s, cam)
        self.buoc = buoc
        self.frames = {}
        if nap:
            self.nap_frame()

    def nap_frame(self):
        """Doc rgb.mp4 1 luot; moi o (vong, buoc do) giu frame gan tam nhat: anh 960x720 (JPEG trong RAM), chi so
        frame video, thoi gian, goc, ban kinh mep (giong gan_nhan.Phien.nap_frame)."""
        t_run = time.time()
        t = rv.frame_times(self.camdir)
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        nb = int(round(360 / self.buoc))
        vi = 0
        while cap.grab():
            fi = vi
            di = min(len(t) - 1, int(round(vi * (len(t) - 1) / max(1, n_vid - 1))))
            vi += 1
            tt = float(t[di])
            if tt < self.t0 or tt >= self.t1:
                continue
            rev = int((tt - self.t0) // self.P)
            if rev >= self.n_rev:
                continue
            theta = 360.0 * (tt - self.t0) / self.P % 360.0
            b = int(round(theta / self.buoc)) % nb
            dist = abs(float(wrap180(theta - b * self.buoc)))
            old = self.frames.get((rev, b))
            if old is not None and old["dist"] <= dist:
                continue
            img = cv2.resize(cap.retrieve()[1], (WW, WH), interpolation=cv2.INTER_AREA)
            ru, rd = self.mep(img)
            if ru is None:
                continue
            self.frames[(rev, b)] = dict(dist=dist, fi=fi, tt=tt, theta=theta, vong=rev + 1, ru=ru, rd=rd,
                                         jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
        cap.release()
        self.n_vid = n_vid
        print(f"  {self.name}: da nap {len(self.frames)} frame ({time.time() - t_run:.0f}s)", flush=True)

    def tim(self, vong, goc):
        keys = [k for k in self.frames if k[0] == vong - 1] or list(self.frames)
        return min(keys, key=lambda k: abs(float(wrap180(k[1] * self.buoc - goc))))

    def anh(self, key):
        return cv2.imdecode(self.frames[key]["jpg"], cv2.IMREAD_COLOR)

    def doc_goc(self, f):
        """Frame do phan giai day du. Thu tua (POS_FRAMES), kiem bang anh 960x720 da nap; lech thi doc tuan tu."""
        ref = cv2.imdecode(f["jpg"], cv2.IMREAD_COLOR).astype(np.float32)
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f["fi"])
        ok, fr = cap.read()
        cap.release()
        if ok and np.abs(cv2.resize(fr, (WW, WH), interpolation=cv2.INTER_AREA).astype(np.float32) - ref).mean() < 4:
            return fr
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        for _ in range(f["fi"]):
            cap.grab()
        ok, fr = cap.read()
        cap.release()
        return fr if ok else None


# ---------------------------------------------------------------- mat na qua (khong can hinh hoc)
def mat_na_qua(img, sat_thr=rv.SAT_THR):
    """Mask qua tren anh bat ky: do bao hoa HSV > nguong, thanh phan lon nhat, lap lo (muc, bong toi)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] > sat_thr).astype(np.uint8)
    k = max(3, int(round(img.shape[1] / 400)) | 1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(img.shape[:2], bool)
    m = (lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cs, -1, 1, -1)
    return out.astype(bool)


def doc_json(p, default=None):
    if not os.path.exists(p):
        return default
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def ghi_json(p, d):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


def ds_cache():
    """Ten cac camera da co cache hinh hoc (plan_2 hoac plan_1)."""
    return {os.path.basename(p)[:-4] for d in (CACHE, CACHE_P1) for p in glob.glob(os.path.join(d, "*.npz"))
            if not p.endswith(".tmp.npz")}
