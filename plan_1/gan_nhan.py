"""Gan nhan ranh bi sot tren khung hinh goc (cua so OpenCV), de thuat toan biet ranh nam O DAU.

Cach dung:
  python gan_nhan.py N1V11C2 [--cam CAM_TREN] [--goc 200] [--vong 1]
    Che do duyet: GOC (= goc ghi tren dau video ranh_video: goc vo dang nam tren truc giua anh) chon bang
    click / keo tren dai ban do phia duoi, lan chuot, a / d (-/+2 do), A / D (-/+10 do); v = doi vong.
    (Khong dung thanh truot: chiem cho tren man hinh nho va giu ban phim.) Hien san ranh thuat toan
    (mau, so) va nhan da luu (trang net dut, N1, N2...). Enter = gan nhan frame nay, q / Esc = thoat
    Che do gan nhan (frame goc do phan giai day du, cat quanh qua):
      click trai = them diem doc ranh, click phai = xoa diem cuoi, n = xong ranh nay / ve ranh khac,
      lan chuot (hoac + / -) = phong to quanh con tro (toi x4), 1-9 = danh dau ranh thuat toan so do la
      SAI cho ca qua (thanh xam, khong tinh; bam lai de bo, o frame nao cung duoc) roi tu ve ranh dung,
      c = tang tuong phan, h = an / hien ranh thuat toan, Backspace = xoa ca net gan con tro,
      s = luu, Esc = bo (khong luu)
    Xoa nhan da luu: o cua so duyet, click phai vao net trang N.. (o frame nao cung duoc; net chuyen do),
    click phai lan nua de xoa han (click trai = huy) -> roi ve lai. Hoac bang lenh:
      python gan_nhan.py N1V10C3 --ngay 28082026 --liet-ke        # xem N1, N2...
      python gan_nhan.py N1V10C3 --ngay 28082026 --xoa N1         # cua so dang mo tu doc lai
    Nhat ky su kien (de do loi): outputs/ranh_video/nhan/nhat_ky.txt
      Mo lai frame da gan: cac net cu hien lai de sua (click phai khi khong co net dang ve = mo lai net cuoi).
  python gan_nhan.py --danh-sach [--tu 5]
    Gan lan luot cac qua chua xong trong outputs/ranh_video/nhan/can_gan_nhan.csv (cac lan quet FFT dem sai).
    Trong cua so duyet: x = XONG qua nay (ghi vao cot da_gan) -> qua tiep, b = de sau (khong ghi), q = thoat
    (chay lai lenh thi tiep tuc tu qua chua xong). Qua tiep theo duoc nap san trong luc dang gan.
    t = LOAI qua nay (treo ngang / nghieng: ranh khong chay doc truc quay; qua nut: khong xac dinh duoc hoc...)
    -> ghi vao outputs/ranh_video/nhan/bo_qua.csv, cac lan sau khong hien lai, phan tich nhan cung bo qua.
  python gan_nhan.py N1V11C2 --tu-kiem   # chieu ranh thuat toan len frame roi doi nguoc: sai so

Nen ve khi ranh o gan giua qua: diem sat mep qua (|phi| gan goc mep) doi sang goc kem chinh xac nen bi
bo. Ve cung 1 ranh o ca 2 vong -> 2 lan phai ra cung goc vo (tu kiem tra).

Ket qua: outputs/ranh_video/nhan/<qua>_<ngay>_<camera>.json (diem click theo pixel video goc + doi sang
toa do vo: hang DEM, goc vo; ranh thuat toan bi danh sai), anh khung o outputs/ranh_video/nhan/khung/.
"""
import argparse
import csv
import glob
import json
import os
import threading
import time

import cv2
import numpy as np

import ranh_video as rv
import so_sanh_anh_goc as ss
import thu_nghiem_pushbroom as tn
from dem_ghep import AxisGeo, wrap180
from rgb_trai_vo import SAMPLES

KHUNG = os.path.join(rv.NHAN, "khung")
BIN = 2.0                       # do: moi o goc giu 1 frame cho che do duyet
DISP_W, DISP_H = 1400, 900      # kich thuoc toi da cua anh gan nhan
GRAY = (150, 150, 150)
GREEN = (0, 255, 0)
WIN_D, WIN_G = "duyet - gan_nhan", "gan nhan ranh"


if os.name == "nt":
    import ctypes
    _U32 = ctypes.windll.user32
    _U32.FindWindowW.restype = ctypes.c_void_p
    _U32.GetFocus.restype = ctypes.c_void_p
    _U32.SetFocus.argtypes = [ctypes.c_void_p]
else:
    _U32 = None


def man_hinh():
    """(rong, cao) man hinh theo diem ma chuong trinh thay (co tinh phong to cua Windows)."""
    if _U32 is None:
        return 1920, 1080
    return int(_U32.GetSystemMetrics(0)), int(_U32.GetSystemMetrics(1))


def giu_ban_phim(title):
    """Tra ban phim ve cua so OpenCV. Tren Windows, sau khi keo thanh truot thi thanh truot giu ban phim va
    phim bam khong toi cv2.waitKey; goi khi chuot di tren anh."""
    if _U32 is None:
        return
    h = _U32.FindWindowW(None, title)
    if h and _U32.GetFocus() != h:
        _U32.SetFocus(h)


TOL_CHON = 40.0                 # px (anh 960x720): click phai cach net nhan toi da bay nhieu thi chon duoc


def ghi_log(*a):
    """Nhat ky su kien (chuot, phim, xoa) de do loi: outputs/ranh_video/nhan/nhat_ky.txt."""
    try:
        os.makedirs(rv.NHAN, exist_ok=True)
        with open(os.path.join(rv.NHAN, "nhat_ky.txt"), "a", encoding="utf-8") as fh:
            fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a) + "\n")
    except OSError:
        pass


def stem_khung(name, theta, vong):
    return os.path.join(KHUNG, f"{name}_g{int(round(theta)) % 360:03d}_v{vong}")


def mtime_nhan(sid, day, cam):
    p = rv.nhan_path(sid, day, cam)
    return os.path.getmtime(p) if os.path.exists(p) else 0.0


def xoa_nhan_file(sid, day, cam, goc, tol=8.0):
    """Xoa moi net ve (o moi frame) cua nhan co goc vo `goc` (+-tol) trong file nhan. Frame khong con net nao
    bi bo; anh _nhan.jpg cua frame bi sua bi xoa (khong con dung). Tra ve so net da xoa."""
    p = rv.nhan_path(sid, day, cam)
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    name, n = f"{sid}_{day}_{cam}", 0
    for k in d["khung"]:
        keep = [r for r in k["ranh"] if r.get("goc") is None or abs(float(wrap180(r["goc"] - goc))) >= tol]
        if len(keep) < len(k["ranh"]):
            n += len(k["ranh"]) - len(keep)
            k["ranh"] = keep
            stem = stem_khung(name, k["theta"], k["vong"])
            for fn in ([stem + "_nhan.jpg"] + ([stem + ".jpg"] if not keep else [])):
                if os.path.exists(fn):
                    os.remove(fn)
    legacy = [s_ for k in d["khung"] for s_ in k.pop("sai", [])]      # ban cu: danh sai theo frame
    d["sai"] = d.get("sai", []) + [s_ for s_ in legacy if s_ not in d.get("sai", [])]
    d["khung"] = [k for k in d["khung"] if k["ranh"]]
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1)
    return n


def kc_net(p, pts):
    """Khoang cach tu diem p toi duong gap khuc pts (Nx2)."""
    p, a = np.asarray(p, np.float64), np.asarray(pts, np.float64)
    if len(a) == 0:
        return np.inf
    if len(a) == 1:
        return float(np.hypot(*(a[0] - p)))
    b, v = a[:-1], a[1:] - a[:-1]
    t = np.clip(((p - b) * v).sum(1) / np.maximum((v * v).sum(1), 1e-9), 0.0, 1.0)
    return float(np.min(np.hypot(*(b + t[:, None] * v - p).T)))


def wheel_delta(flags):
    """Do lan chuot: OpenCV dat o 16 bit cao cua flags (ban Python khong co cv2.getMouseWheelDelta)."""
    d = (int(flags) >> 16) & 0xFFFF
    return d - 0x10000 if d >= 0x8000 else d


def tim_phien(sid, day=None):
    """(ngay, [thu muc phien]) cua 1 qua."""
    days = [day] if day else ([d for d, s in SAMPLES if s == sid] or sorted(os.listdir(tn.ROOT)))
    for d in days:
        sds = [p for p in sorted(glob.glob(os.path.join(tn.ROOT, d, sid, "*") + os.sep))
               if not os.path.basename(p.rstrip("\\/")).startswith("._")]
        if sds:
            return d, sds
    return None, []


class Phien:
    """Mot camera cua mot qua: cache ranh_video + frame RGB da nap san cho che do duyet."""

    def __init__(self, sid, day, sd, cam):
        self.sid, self.day, self.sd, self.cam = sid, day, sd, cam
        self.camdir = os.path.join(sd, cam)
        self.name = f"{sid}_{day}_{cam}"
        z = rv.load(os.path.join(rv.CACHE, self.name + ".npz"))
        m = z["meta"]
        self.sigma, self.phi_s, self.t0, self.t1, self.P, self.D0 = (m[k] for k in ("sigma", "phi_s", "t0", "t1", "P", "D0"))
        self.n_rows = len(z["cols"])
        self.n_rev = len(z["vien_tren"])
        self.phi_up, self.phi_dn = rv.limb_angles(z)
        self.C = rv.ban_do_vien(rv.signals(z))
        self.gr = rv.lan_ranh(self.C)
        s = rv.WW / 256.0
        self.geo = AxisGeo(m["a"], m["b"] * s, z["cols"].astype(np.float64) * s, (rv.WH, rv.WW))
        self.mx, self.my, u = rv.rect_maps(self.geo, self.D0)
        self.ucol = np.clip(np.round(self.geo.u_cols - self.geo.u_cols[0]).astype(int), 0, len(u) - 1)
        gtd = tn.read_gt_detail()
        loc = gtd.get(tn.gt_key(sid))
        self.gt = f"GT={len(loc)} hoc (nho {tn.small_count(loc)})" if loc else "GT=?"
        self.doc_nhan()
        self.nap_frame()
        self.kiem_mat_na()

    def kiem_mat_na(self, nguong=0.4):
        """f['mat_na'] = ti le hang (15-85 % truc) co ban kinh mep NaN hoac < 0.7 trung vi moi frame: tach qua
        khoi nen theo do bao hoa hong (vd vo moc xam). Qua sach: <= 0.3; N1V9C2 (moc nang): 233/360 frame > 0.3."""
        F = list(self.frames.values())
        mid = slice(int(0.15 * self.n_rows), int(0.85 * self.n_rows))
        frac = 0
        for nm in ("ru", "rd"):
            R = np.array([f[nm] for f in F], np.float64)[:, mid]
            with np.errstate(all="ignore"):
                frac = np.maximum(frac, (np.isnan(R) | (R < 0.7 * np.nanmedian(R, 0))).mean(1))
        for f, x in zip(F, frac):
            f["mat_na"] = float(x)
        self.nguong_mat_na = nguong
        self.mat_na_hong = float(np.mean(frac > nguong)) if len(F) else 0.0
        if self.mat_na_hong > 0.05:
            print(f"  [canh bao] {self.sid}: tach qua khoi nen hong o {100 * self.mat_na_hong:.0f}% frame (moc / vo nhat"
                  f" mau?) -> duong vien, ranh thuat toan va nhan o cac goc do khong tin duoc", flush=True)

    def doc_nhan(self):
        self.nhan, self.sai_goc = rv.doc_nhan(self.sid, self.day, self.cam)
        self.strip = rv.map_strip(self.C, self.gr, rv.WW, self.nhan)

    def nap_frame(self):
        """Doc rgb.mp4 1 luot; giu frame gan tam nhat cua moi o (vong, BIN do): anh 960x720 (JPEG trong RAM),
        chi so frame video, thoi gian, ban kinh mep. Anh xa frame -> thoi gian giong render_video."""
        t_run = time.time()
        t = rv.frame_times(self.camdir)
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        nb = int(round(360 / BIN))
        self.frames = {}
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
            b = int(round(theta / BIN)) % nb
            dist = abs(float(wrap180(theta - b * BIN)))
            old = self.frames.get((rev, b))
            if old is not None and old["dist"] <= dist:
                continue
            img = cv2.resize(cap.retrieve()[1], (rv.WW, rv.WH), interpolation=cv2.INTER_AREA)
            ru, rd = rv.do_mep(img, self.mx, self.my, self.ucol, self.D0)
            if ru is None:
                continue
            self.frames[(rev, b)] = dict(dist=dist, fi=fi, tt=tt, theta=theta, vong=rev + 1, ru=ru, rd=rd,
                                         jpg=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
        cap.release()
        self.n_vid = n_vid
        print(f"  da nap {len(self.frames)} frame ({time.time() - t_run:.0f}s)", flush=True)

    def tim(self, vong, goc):
        """Frame da nap gan goc nhat trong vong `vong` (1..n_rev)."""
        keys = [k for k in self.frames if k[0] == vong - 1] or list(self.frames)
        return min(keys, key=lambda k: abs(float(wrap180(k[1] * BIN - goc))))

    def mau_thuat_toan(self):
        return [GRAY if any(abs(float(wrap180(g["goc"] - a))) < 8 for a in self.sai_goc) else rv.COLORS[i % len(rv.COLORS)]
                for i, g in enumerate(self.gr)]

    def ve(self, img, f, tf=None, thuat_toan=True, nhan=None):
        """Ve ranh thuat toan + nhan da luu (mac dinh self.nhan) len anh cua frame f."""
        args = (f["theta"], f["ru"], f["rd"], self.geo, self.sigma, self.phi_up, self.phi_dn)
        if thuat_toan:
            rv.ve_ranh(img, self.gr, *args, colors=self.mau_thuat_toan(), tf=tf)
        nhan = self.nhan if nhan is None else nhan
        if nhan:
            rv.ve_ranh(img, nhan, *args, names=[f"N{i + 1}" for i in range(len(nhan))],
                       colors=[ss.WHITE] * len(nhan), text_color=ss.BLACK, dashed=True, tf=tf)

    def anh_duyet(self, key, hl=None, msg=None):
        """Anh cua so duyet; hl = so thu tu nhan dang cho xoa (to do); msg = thong bao tam thoi."""
        f = self.frames[key]
        img = cv2.imdecode(f["jpg"], cv2.IMREAD_COLOR)
        x, y = self.geo.to_xy(self.geo.u_cols[[0, -1]], np.zeros(2))
        cv2.line(img, (int(x[0]), int(y[0])), (int(x[1]), int(y[1])), ss.YELLOW, 1, cv2.LINE_AA)
        self.ve(img, f)
        if hl is not None:
            rv.ve_ranh(img, [self.nhan[hl]], f["theta"], f["ru"], f["rd"], self.geo, self.sigma, self.phi_up,
                       self.phi_dn, names=[f"N{hl + 1}"], colors=[(0, 0, 255)])
        head = np.full((70, rv.WW, 3), 255, np.uint8)
        ss.text(head, f"{self.sid} {self.cam}  {self.gt}  thuat toan {len(self.gr)} ranh, nhan {len(self.nhan)}"
                f"     GOC {f['theta']:.0f}  VONG {f['vong']}", (8, 20), 0.55, ss.BLACK, 1)
        keys = "a/d, lan chuot, click dai duoi: xoay | v: vong | Enter: gan nhan"
        if getattr(self, "ds", None):
            ss.text(head, f"[{self.ds}] {keys} | x: XONG | b: de sau | t: loai qua | q: thoat", (8, 42), 0.45,
                    (0, 0, 160))
        else:
            ss.text(head, f"{keys} frame nay | q: thoat", (8, 42), 0.45, (60, 60, 60))
        if hl is not None:
            g = self.nhan[hl]
            ss.text(head, f"Click phai lan nua vao net DO: XOA N{hl + 1} ({g['goc']:.0f} do) | click trai: huy",
                    (8, 63), 0.5, (0, 0, 220), 1)
        elif msg:
            ss.text(head, msg, (8, 63), 0.45, (0, 0, 220), 1)
        elif f.get("mat_na", 0) > getattr(self, "nguong_mat_na", 0.4):
            ss.text(head, f"Frame nay tach qua khoi nen HONG ({100 * f['mat_na']:.0f}% hang; moc / vo nhat mau?) -> "
                    f"net ve o day sai / khong dung duoc", (8, 63), 0.45, (0, 0, 220), 1)
        else:
            ss.text(head, "Xoa nhan ve sai: click phai vao net trang N.. (thanh do), click phai lan nua de xoa",
                    (8, 63), 0.45, (60, 60, 60))
        self.head_h = head.shape[0]
        return np.vstack([head, img, rv.strip_cursor(self.strip, f["theta"], self.phi_s)])

    def kc_nhan(self, f, x, y):
        """Khoang cach (px anh 960x720) tu (x, y) toi tung nhan dang thay o frame f (inf neu khong thay)."""
        out = []
        for g in self.nhan:
            pts, vis = rv.chieu_ranh(g, f["theta"], f["ru"], f["rd"], self.geo, self.sigma, self.phi_up, self.phi_dn)
            ok = vis & np.isfinite(pts).all(1)
            out.append(kc_net((x, y), pts[ok]) if ok.sum() >= 2 else np.inf)
        return out

    def nhan_gan_chuot(self, f, x, y, tol=TOL_CHON):
        """So thu tu nhan (self.nhan) gan diem (x, y) tren anh 960x720 cua frame f nhat (trong tol px), hoac None."""
        d = self.kc_nhan(f, x, y)
        return int(np.argmin(d)) if d and min(d) < tol else None

    def _stem(self, theta, vong):
        return stem_khung(self.name, theta, vong)

    def xoa_nhan(self, gi):
        """Xoa nhan self.nhan[gi] (moi lan ve cua no) roi doc lai nhan."""
        g = self.nhan[gi]
        n = xoa_nhan_file(self.sid, self.day, self.cam, g["goc"])
        print(f"  da xoa nhan N{gi + 1} ({g['goc']:.0f} do): {n} net ve", flush=True)
        ghi_log("xoa", self.name, f"N{gi + 1}", f"{g['goc']:.1f}", n)
        self.doc_nhan()
        self.mtime = mtime_nhan(self.sid, self.day, self.cam)

    # ------------------------------------------------------------ frame goc
    def doc_goc(self, f):
        """Frame goc do phan giai day du. Thu tua (POS_FRAMES), kiem bang anh 960x720 da nap; lech thi doc tuan tu."""
        ref = cv2.imdecode(f["jpg"], cv2.IMREAD_COLOR).astype(np.float32)
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f["fi"])
        ok, fr = cap.read()
        if ok and np.abs(cv2.resize(fr, (rv.WW, rv.WH), interpolation=cv2.INTER_AREA).astype(np.float32) - ref).mean() < 4:
            cap.release()
            return fr
        cap.release()
        cap = cv2.VideoCapture(os.path.join(self.camdir, "rgb.mp4"))
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
        for _ in range(f["fi"]):
            cap.grab()
        ok, fr = cap.read()
        cap.release()
        return fr

    def khung_cu(self, fi):
        p = rv.nhan_path(self.sid, self.day, self.cam)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        return next((k for k in d["khung"] if k["vi"] == fi), None)

    def chuan_bi_gan(self, key, full=None):
        """Frame goc cat quanh qua, thu nho / phong vua cua so: ctx cho anh_gan."""
        f = self.frames[key]
        if full is None:
            print(f"  doc frame goc {f['fi']} (goc {f['theta']:.0f}, vong {f['vong']})...", flush=True)
            full = self.doc_goc(f)
            if full is None:
                return None
        H, W = full.shape[:2]
        sx, sy = W / rv.WW, H / rv.WH
        R = 1.1 * max(np.nanmax(f["ru"]), np.nanmax(f["rd"]))
        ua, ub = self.geo.u_cols[0], self.geo.u_cols[-1]       # doan truc cua DEM (chua ca 2 dau qua) -> noi them
        ua, ub = ua - 0.2 * (ub - ua), ub + 0.2 * (ub - ua)
        xs, ys = self.geo.to_xy(np.array([ua, ua, ub, ub]), np.array([-R, R, -R, R]))
        mx_, my_ = 0.03 * (xs.max() - xs.min()), 0.03 * (ys.max() - ys.min())
        x0, x1 = int(max(0, (xs.min() - mx_) * sx)), int(min(W, (xs.max() + mx_) * sx))
        y0, y1 = int(max(0, (ys.min() - my_) * sy)), int(min(H, (ys.max() + my_) * sy))
        crop = full[y0:y1, x0:x1].copy()
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        h, w = crop.shape[:2]
        mw, mh = man_hinh()
        k = min(1.0, DISP_W / w, DISP_H / h, (mw - 40) / w, (mh - 110) / h)   # ti le hien thi khi chua phong to
        return dict(f=f, crop=crop, crop_c=cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), k=k, x0=x0, y0=y0, sxy=(sx, sy),
                    disp=(int(round(w * k)), int(round(h * k))),
                    tf=lambda p: np.stack([p[:, 0] * sx - x0, p[:, 1] * sy - y0], 1))

    def anh_gan(self, ctx, strokes, cur, sai, tuong_phan=False, thuat_toan=True):
        """Anh cat quanh qua (do phan giai goc) + ranh thuat toan (xam = danh sai) + nhan da luu + net dang ve."""
        f, x0, y0 = ctx["f"], ctx["x0"], ctx["y0"]
        img = (ctx["crop_c"] if tuong_phan else ctx["crop"]).copy()
        if thuat_toan:
            cols = [GRAY if (i + 1) in sai else c for i, c in enumerate(self.mau_thuat_toan())]
            rv.ve_ranh(img, self.gr, f["theta"], f["ru"], f["rd"], self.geo, self.sigma, self.phi_up, self.phi_dn,
                       colors=cols, tf=ctx["tf"])
        self.ve(img, f, tf=ctx["tf"], thuat_toan=False, nhan=ctx.get("nhan_khac"))   # nhan cua cac frame khac
        for pts, col in [(s_, ss.WHITE) for s_ in strokes] + [(cur, GREEN)]:
            if not pts:
                continue
            p = np.array([(x - x0, y - y0) for x, y in pts], np.int32)
            if len(p) >= 2:
                cv2.polylines(img, [p.reshape(-1, 1, 2)], False, ss.BLACK, 4, cv2.LINE_AA)
                cv2.polylines(img, [p.reshape(-1, 1, 2)], False, col, 2, cv2.LINE_AA)
            for q in p:
                cv2.circle(img, tuple(int(v) for v in q), 4, col, -1, cv2.LINE_AA)
        return img

    @staticmethod
    def o_nhin(ctx, z, cx, cy):
        """Goc tren-trai (anh cat) cua o nhin khi phong to z quanh (cx, cy), da kep trong anh."""
        h, w = ctx["crop"].shape[:2]
        vw, vh = w / z, h / z
        return float(np.clip(cx - vw / 2, 0, w - vw)), float(np.clip(cy - vh / 2, 0, h - vh)), vw, vh

    def man_hinh(self, ctx, ann, st, n_ranh, sai):
        """Phan anh dang xem (theo muc phong to) thu ve kich thuoc cua so + dong huong dan."""
        ox, oy, vw, vh = self.o_nhin(ctx, st["z"], st["cx"], st["cy"])
        roi = ann[int(oy):int(oy + vh), int(ox):int(ox + vw)]
        img = cv2.resize(roi, ctx["disp"], interpolation=cv2.INTER_AREA if st["z"] * ctx["k"] < 1 else cv2.INTER_LINEAR)
        f = ctx["f"]
        ss.text(img, f"goc {f['theta']:.0f} vong {f['vong']} | trai: them diem  phai: xoa diem  n: ranh moi  "
                f"1-9: danh sai ranh thuat toan  c: tuong phan  h: an/hien  s: luu  Esc: bo", (6, 18), 0.45,
                ss.WHITE, 1, bg=ss.BLACK)
        ss.text(img, f"lan chuot / + - : phong to (x{st['z']:g})   Backspace: xoa net gan chuot   da ve {n_ranh} ranh"
                + (f" | sai: {', '.join(map(str, sorted(sai)))}" if sai else ""), (6, 40), 0.45, ss.WHITE, 1, bg=ss.BLACK)
        return img

    def gan_nhan(self, key):
        """Cua so gan nhan cho 1 frame. Tra ve True neu da luu."""
        ctx = self.chuan_bi_gan(key)
        if ctx is None:
            print("  [loi] khong doc duoc frame goc")
            return False
        f, k, x0, y0 = ctx["f"], ctx["k"], ctx["x0"], ctx["y0"]
        h, w = ctx["crop"].shape[:2]
        old = self.khung_cu(f["fi"])
        strokes = [[tuple(q) for q in r["px"]] for r in old["ranh"]] if old else []   # net cu cua frame nay: sua duoc
        ctx["nhan_khac"] = rv.doc_nhan(self.sid, self.day, self.cam, bo_vi=f["fi"])[0]
        # ranh thuat toan bi danh sai: tinh cho ca qua (danh / bo danh o frame nao cung duoc)
        sai = {i + 1 for i, g in enumerate(self.gr) if any(abs(float(wrap180(g["goc"] - a))) < 8 for a in self.sai_goc)}
        st = dict(cur=[], tuong_phan=False, thuat_toan=True, z=1.0, cx=w / 2, cy=h / 2, mouse=(0, 0))
        ZOOMS = (1.0, 1.5, 2.0, 3.0, 4.0)

        def ve_crop(x, y):                       # toa do cua so -> toa do anh cat
            ox, oy, _, _ = self.o_nhin(ctx, st["z"], st["cx"], st["cy"])
            return ox + x / (k * st["z"]), oy + y / (k * st["z"])

        def phong(step, x, y):
            i = int(np.clip(ZOOMS.index(st["z"]) + step, 0, len(ZOOMS) - 1))
            px, py = ve_crop(x, y)               # giu diem duoi con tro dung yen
            z = ZOOMS[i]
            st["z"] = z
            st["cx"] = px - x / (k * z) + w / (2 * z)
            st["cy"] = py - y / (k * z) + h / (2 * z)
            ox, oy, vw, vh = self.o_nhin(ctx, z, st["cx"], st["cy"])
            st["cx"], st["cy"] = ox + vw / 2, oy + vh / 2

        def on_mouse(ev, x, y, flags, _):
            if ev == cv2.EVENT_MOUSEMOVE:
                st["mouse"] = (x, y)
                giu_ban_phim(WIN_G)
            elif ev == cv2.EVENT_LBUTTONDOWN:
                cx_, cy_ = ve_crop(x, y)
                st["cur"].append((cx_ + x0, cy_ + y0))
            elif ev == cv2.EVENT_RBUTTONDOWN:
                if st["cur"]:
                    st["cur"].pop()
                elif strokes:
                    st["cur"] = list(strokes.pop())
            elif ev == cv2.EVENT_MOUSEWHEEL:
                d = wheel_delta(flags)
                if d:
                    phong(1 if d > 0 else -1, *st["mouse"])

        cv2.namedWindow(WIN_G, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN_G, *ctx["disp"])
        cv2.moveWindow(WIN_G, 10, 10)
        cv2.setMouseCallback(WIN_G, on_mouse)
        luu, ann_key, ann, shown = False, None, None, None
        while True:
            ak = (len(strokes), tuple(st["cur"]), tuple(sorted(sai)), st["tuong_phan"], st["thuat_toan"])
            if ak != ann_key:
                ann, ann_key = self.anh_gan(ctx, strokes, st["cur"], sai, st["tuong_phan"], st["thuat_toan"]), ak
                shown = None
            sk = (ak, st["z"], st["cx"], st["cy"])
            if sk != shown:
                img = self.man_hinh(ctx, ann, st, len(strokes) + (len(st["cur"]) >= 2), sai)
                cv2.imshow(WIN_G, img)
                shown = sk
            key = cv2.waitKey(30) & 0xFF
            if key != 255:
                ghi_log("phim (gan nhan)", self.name, key, repr(chr(key)) if 32 <= key < 127 else "",
                        "so net", len(strokes), "net dang ve", len(st["cur"]))
            if cv2.getWindowProperty(WIN_G, cv2.WND_PROP_VISIBLE) < 1 or key == 27:
                break
            if key == ord("n") and len(st["cur"]) >= 2:
                strokes.append(st["cur"])
                st["cur"] = []
            elif key == ord("c"):
                st["tuong_phan"] = not st["tuong_phan"]
            elif key == ord("h"):
                st["thuat_toan"] = not st["thuat_toan"]
            elif ord("1") <= key <= ord("9") and key - ord("0") <= len(self.gr):
                sai ^= {key - ord("0")}
            elif key == 8:                               # Backspace: xoa ca net gan con tro nhat (trong 30 px man hinh)
                mx_, my_ = ve_crop(*st["mouse"])
                cands = list(enumerate(strokes)) + ([(-1, st["cur"])] if st["cur"] else [])
                best, bi = 30.0 / (k * st["z"]), None
                for i, s_ in cands:
                    dd = kc_net((mx_ + x0, my_ + y0), s_)
                    if dd < best:
                        best, bi = dd, i
                if bi == -1:
                    st["cur"] = []
                elif bi is not None:
                    strokes.pop(bi)
            elif key in (ord("+"), ord("=")):
                phong(1, *st["mouse"])
            elif key in (ord("-"), ord("_")):
                phong(-1, *st["mouse"])
            elif key == ord("s"):
                if len(st["cur"]) >= 2:
                    strokes.append(st["cur"])
                st["cur"] = []
                self.luu(f, strokes, sai, ctx["crop"], self.anh_gan(ctx, strokes, [], sai), ctx["sxy"])
                luu = True
                break
        cv2.destroyWindow(WIN_G)
        return luu

    def doi_net(self, f, pts_goc, sxy):
        """Mot net ve (pixel video goc) -> {'px', 'rows', 'ang', 'goc', 'gan_mep'} theo toa do vo."""
        p = np.asarray(pts_goc, np.float64) / np.asarray(sxy)
        seg = [np.linspace(p[i], p[i + 1], max(2, int(np.ceil(np.hypot(*(p[i + 1] - p[i])))) + 1))[:-1]
               for i in range(len(p) - 1)]
        q = np.vstack(seg + [p[-1:]])
        jf, psi, gan = rv.pixel_ve_vo(q[:, 0], q[:, 1], self.geo, f["ru"], f["rd"], self.sigma, f["theta"],
                                      self.phi_up, self.phi_dn)
        out = dict(px=[[round(float(x), 1), round(float(y), 1)] for x, y in pts_goc], rows=[], ang=[], goc=None,
                   gan_mep=round(float(gan.mean()), 3))
        ok = ~gan
        if ok.sum() < 2:
            return out
        j, a = jf[ok], np.degrees(np.unwrap(np.radians(psi[ok])))   # mo goc theo thu tu net ve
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

    def luu(self, f, strokes, sai, crop, img_ve, sxy):
        os.makedirs(KHUNG, exist_ok=True)
        p = rv.nhan_path(self.sid, self.day, self.cam)
        d = dict(sid=self.sid, day=self.day, cam=self.cam, phien=os.path.basename(self.sd.rstrip("\\/")), khung=[])
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
        ranh = [self.doi_net(f, s_, sxy) for s_ in strokes if len(s_) >= 2]
        entry = dict(vi=int(f["fi"]), tt=round(f["tt"], 4), theta=round(f["theta"], 2), vong=f["vong"], ranh=ranh,
                     luc=time.strftime("%Y-%m-%d %H:%M:%S"))
        d["khung"] = [k for k in d["khung"] if k["vi"] != entry["vi"]] + ([entry] if ranh else [])   # het net -> bo frame
        d["khung"].sort(key=lambda k: (k["vong"], k["theta"]))
        for k in d["khung"]:
            k.pop("sai", None)                      # ban cu luu danh sai theo tung frame -> nay theo ca qua
        d["sai"] = [dict(so=int(k), goc=round(self.gr[k - 1]["goc"], 1)) for k in sorted(sai)]
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
        stem = self._stem(f["theta"], f["vong"])
        if ranh:
            cv2.imwrite(stem + ".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(stem + "_nhan.jpg", img_ve, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            for fn in (stem + ".jpg", stem + "_nhan.jpg"):
                if os.path.exists(fn):
                    os.remove(fn)
        print(f"  da luu frame {entry['vi']} (goc {entry['theta']:.0f}, vong {entry['vong']}) -> {p}")
        hong = sum(r["goc"] is None for r in ranh)
        if hong:                                    # bao ngay tren cua so duyet (nguoi gan it nhin console)
            self.tb_luu = (f"CANH BAO: {hong}/{len(ranh)} net KHONG doi duoc sang toa do vo (ngoai qua / sat mep /"
                           f" tach qua khoi nen hong) -> khong dung duoc")
        elif ranh and f.get("mat_na", 0) > getattr(self, "nguong_mat_na", 0.4):
            self.tb_luu = "CANH BAO: da luu nhung frame nay tach qua khoi nen hong -> goc vo cua net co the sai"
        else:
            self.tb_luu = f"da luu {len(ranh)} net" + (": goc vo " + ", ".join(f"{r['goc']:.0f}" for r in ranh) if ranh else "")
        for i, r in enumerate(ranh):
            if r["goc"] is None:
                print(f"    net {i + 1}: khong doi duoc (ngoai qua / sat mep), {100 * r['gan_mep']:.0f}% diem sat mep")
            else:
                print(f"    net {i + 1}: goc vo {r['goc']:.0f} do, hang {r['rows'][0]}-{r['rows'][-1]} / {self.n_rows},"
                      f" {100 * r['gan_mep']:.0f}% diem sat mep bo qua")
        if d["sai"]:
            print("    ranh thuat toan danh dau sai (ca qua): " + ", ".join(f"{s_['so']} ({s_['goc']:.0f} do)" for s_ in d["sai"]))
        elif self.sai_goc:
            print("    da bo danh dau sai: khong con ranh thuat toan nao bi loai")
        self.doc_nhan()
        for i, g in enumerate(self.nhan):
            if g["so_lan"] > 1:
                print(f"    N{i + 1}: ve {g['so_lan']} lan, lech toi da {g['lech']:.1f} do")

    # ------------------------------------------------------------ vong lap chinh
    def chay(self, goc=0.0, vong=1, ds=None):
        """Cua so duyet. ds = nhan '[stt/tong] ...' khi chay theo danh sach (them phim x / b).
        Tra ve 'xong' / 'bo' / 'thoat'."""
        self.ds = ds
        # khong dung thanh truot (chiem ~190 px chieu cao va giu ban phim): chon goc bang dai ban do / lan chuot / a d
        st = dict(goc=int(round(goc)) % 360, vong=int(np.clip(vong, 1, max(1, self.n_rev))), mouse=None, hl=None,
                  req=None, msg=None, t_kiem=time.time())
        img = self.anh_duyet(self.tim(st["vong"], st["goc"]))
        cv2.namedWindow(WIN_D, cv2.WINDOW_NORMAL)
        cv2.imshow(WIN_D, img)
        mw, mh = man_hinh()
        sc = min(1.0, (mh - 110) / img.shape[0], (mw - 40) / img.shape[1])
        cv2.resizeWindow(WIN_D, int(img.shape[1] * sc), int(img.shape[0] * sc))
        cv2.moveWindow(WIN_D, 10, 10)
        cv2.waitKey(1)
        ghi_log("mo", self.name, "anh", img.shape[1], img.shape[0], "cua so anh", cv2.getWindowImageRect(WIN_D),
                "man hinh", mw, mh)
        self.mtime = mtime_nhan(self.sid, self.day, self.cam)

        def tren_dai(y):
            return y >= self.head_h + rv.WH

        def on_mouse(ev, x, y, flags, _):
            if ev in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                giu_ban_phim(WIN_D)
            if ev == cv2.EVENT_MOUSEMOVE:
                st["mouse"] = (x, y)
                if flags & cv2.EVENT_FLAG_LBUTTON and tren_dai(y):     # keo tren dai ban do
                    st["goc"] = int(round(x / rv.WW * 360)) % 360
            elif ev == cv2.EVENT_LBUTTONDOWN:
                st["hl"] = None                            # click trai: huy xoa dang cho
                if tren_dai(y):
                    st["goc"] = int(round(x / rv.WW * 360)) % 360
            elif ev == cv2.EVENT_RBUTTONDOWN:
                st["req"] = (x, y)
            elif ev == cv2.EVENT_MOUSEWHEEL:
                d = wheel_delta(flags)
                if d:
                    st["goc"] = (st["goc"] + (2 if d > 0 else -2)) % 360

        def chon_xoa(m, key_f, phim):
            """Click phai / Backspace: lan 1 chon nhan duoi chuot (to do), lan 2 (cung nhan) thi xoa."""
            f = self.frames[key_f]
            d = []
            if m is not None and self.head_h <= m[1] < self.head_h + rv.WH:
                d = self.kc_nhan(f, m[0], m[1] - self.head_h)
            gi = int(np.argmin(d)) if d and min(d) < TOL_CHON else None
            ghi_log("chon", self.name, "phim" if phim else "click phai", "chuot", m, "goc", round(f["theta"]),
                    "kc", [round(x, 1) for x in d], "-> N", None if gi is None else gi + 1, "dang chon",
                    None if st["hl"] is None else st["hl"] + 1)
            if st["hl"] is not None and (gi == st["hl"] or (phim and gi is None)):
                self.xoa_nhan(st["hl"])
                st["hl"], st["msg"] = None, ("da xoa nhan; ve lai bang Enter o frame co ranh ro", time.time())
            elif gi is not None:
                st["hl"] = gi
            else:
                st["hl"] = None
                if not self.nhan:
                    t = "qua nay chua co nhan nao cua ban de xoa (ranh mau cua thuat toan: loai bang phim so khi gan nhan)"
                elif not d or not np.isfinite(min(d)):
                    t = "o goc nay khong thay nhan nao cua ban - keo toi goc thay net trang N.. roi click phai vao net"
                else:
                    t = f"click truot: net gan nhat N{int(np.argmin(d)) + 1} cach {min(d):.0f} px - click phai dung vao net trang"
                st["msg"] = (t, time.time())

        cv2.setMouseCallback(WIN_D, on_mouse)
        last, kq = None, "thoat"
        while True:
            key_f = self.tim(st["vong"], st["goc"])
            if time.time() - st["t_kiem"] > 1.0:           # file nhan bi sua tu ben ngoai (vd lenh --xoa) -> doc lai
                st["t_kiem"] = time.time()
                mt = mtime_nhan(self.sid, self.day, self.cam)
                if mt != self.mtime:
                    self.mtime = mt
                    self.doc_nhan()
                    st["hl"] = None
                    st["msg"] = ("file nhan vua thay doi -> da doc lai", time.time())
            if st["req"] is not None:
                chon_xoa(st["req"], key_f, False)
                st["req"] = None
            msg = st["msg"][0] if st["msg"] and time.time() - st["msg"][1] < 4 else None
            state = (key_f, len(self.nhan), len(self.sai_goc), st["hl"], msg)
            if state != last:
                cv2.imshow(WIN_D, self.anh_duyet(key_f, st["hl"], msg))
                last = state
            key = cv2.waitKey(30) & 0xFF
            if cv2.getWindowProperty(WIN_D, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key != 255:
                ghi_log("phim", self.name, key, repr(chr(key)) if 32 <= key < 127 else "")
            if key == 8:                                   # Backspace: nhu click phai tai vi tri chuot
                chon_xoa(st["mouse"], key_f, True)
                continue
            if key != 255 and st["hl"] is not None:        # phim khac: huy xoa
                st["hl"] = None
                continue
            if key in (ord("q"), 27):
                break
            if ds and key in (ord("x"), ord("b"), ord("t")):
                kq = {ord("x"): "xong", ord("b"): "bo", ord("t"): "treo"}[key]
                break
            if key in (ord("a"), ord("d"), ord("A"), ord("D")):
                st["goc"] = (st["goc"] + {ord("a"): -2, ord("d"): 2, ord("A"): -10, ord("D"): 10}[key]) % 360
            elif key == ord("v"):
                st["vong"] = st["vong"] % max(1, self.n_rev) + 1
            elif key == 13:
                if self.gan_nhan(key_f):
                    last = None
                    st["msg"] = (getattr(self, "tb_luu", "da luu"), time.time() + 6)   # hien ~10 s
                self.mtime = mtime_nhan(self.sid, self.day, self.cam)
        cv2.destroyAllWindows()
        return kq

    # ------------------------------------------------------------ tu kiem
    def tu_kiem(self):
        """Chieu ranh thuat toan len cac frame (chieu_ranh) roi doi nguoc (pixel_ve_vo): sai so goc / hang.
        Kiem phep doi toa do (khong kiem mo hinh goc nhin)."""
        ea, ej, ea_px, n_gan, n_all = [], [], [], 0, 0
        rng = np.random.default_rng(0)
        for key in sorted(self.frames)[::10]:
            f = self.frames[key]
            for g in self.gr:
                pts, vis = rv.chieu_ranh(g, f["theta"], f["ru"], f["rd"], self.geo, self.sigma, self.phi_up, self.phi_dn)
                ph = self.sigma * wrap180(np.asarray(g["ang"]) - f["theta"])
                use = vis & np.isfinite(pts).all(1) & (np.abs(ph) < 50)
                if use.sum() == 0:
                    continue
                for noisy in (False, True):
                    p = pts[use] + (rng.uniform(-0.25, 0.25, pts[use].shape) if noisy else 0)   # +-0.5 px video goc
                    jf, psi, gan = rv.pixel_ve_vo(p[:, 0], p[:, 1], self.geo, f["ru"], f["rd"], self.sigma, f["theta"],
                                                  self.phi_up, self.phi_dn)
                    e = np.abs(wrap180(psi - np.asarray(g["ang"])[use]))[~gan]
                    if noisy:
                        ea_px.append(e)
                    else:
                        ea.append(e)
                        ej.append(np.abs(jf - np.asarray(g["rows"])[use])[~gan])
                        n_gan += int(gan.sum())
                        n_all += len(gan)
        ea, ej, ea_px = (np.concatenate(x) for x in (ea, ej, ea_px))
        print(f"  {len(ea)} diem (|phi| < 50 do), bi coi la sat mep: {n_gan}/{n_all}")
        print(f"  sai so goc: trung vi {np.median(ea):.3f}, p95 {np.percentile(ea, 95):.3f}, max {ea.max():.3f} do;"
              f" hang: max {ej.max():.3f}")
        print(f"  them nhieu +-0.5 px (video goc): sai so goc trung vi {np.median(ea_px):.2f}, p95 {np.percentile(ea_px, 95):.2f} do")
        return float(np.percentile(ea, 95))


def phan_giai(sid, ngay=None, phien="0"):
    """(ngay, ma ngay dung trong ten cache / nhan, thu muc phien). phien = thu tu hoac ten phien."""
    day, sds = tim_phien(sid, ngay)
    if not sds:
        raise RuntimeError(f"khong tim thay {sid} trong {tn.ROOT}")
    names = [os.path.basename(p.rstrip("\\/")) for p in sds]
    phien = str(phien)
    if len(phien) <= 2 and phien.isdigit():
        i = int(phien)
    else:
        i = next((k for k, nm in enumerate(names) if nm.startswith(phien)), None)
        if i is None:
            raise RuntimeError(f"khong co phien {phien}; co: {', '.join(names)}")
    if len(sds) > 1:
        print(f"  {sid} ngay {day} co {len(sds)} phien ({', '.join(names)}), dung phien {i}: {names[i]}")
    return day, (day if i == 0 else f"{day}-{i}"), sds[i]      # phien thu 2 tro di: ten cache / nhan rieng


def liet_ke(sid, dkey, cam):
    nh, sai = rv.doc_nhan(sid, dkey, cam)
    print(f"{sid} {dkey} {cam}: {len(nh)} nhan" + ("" if nh else f" (file {rv.nhan_path(sid, dkey, cam)})"))
    for i, g in enumerate(nh):
        print(f"  N{i + 1}: goc vo {g['goc']:.0f} do, hang {g['rows'][0]}-{g['rows'][-1]}, ve {g['so_lan']} lan"
              + (f" (lech {g['lech']:.1f} do)" if g["so_lan"] > 1 else ""))
    if sai:
        print("  ranh thuat toan bi danh sai o goc: " + ", ".join(f"{a:.0f}" for a in sai))
    return nh


def mo_qua(sid, ngay=None, phien="0", cam="CAM_TREN"):
    """Mo 1 lan quet -> Phien (chay ranh_video truoc neu chua co cache). phien = thu tu hoac ten phien."""
    day, dkey, sd = phan_giai(sid, ngay, phien)
    ly_do = doc_bo_qua().get((sid, day, os.path.basename(sd.rstrip("\\/"))))
    if ly_do:
        print(f"  [chu y] {sid} {day} nam trong bo_qua.csv: {ly_do} -> nhan cua qua nay khong duoc dung", flush=True)
    if not os.path.exists(os.path.join(rv.CACHE, f"{sid}_{dkey}_{cam}.npz")):
        print(f"  {sid}: chua co cache ranh_video -> chay truoc (~1 phut, doc ca depth)...", flush=True)
        rv.run_cam(dkey, sid, sd, cam)
    print(f"{sid} {dkey} {cam}: nap frame...", flush=True)
    ph = Phien(sid, dkey, sd, cam)
    print(f"  {sid}: {ph.gt}, thuat toan: {len(ph.gr)} ranh (" + ", ".join(f"{i + 1}:{g['goc']:.0f}" for i, g in enumerate(ph.gr))
          + f" do), nhan da co: {len(ph.nhan)}", flush=True)
    return ph


DS = os.path.join(rv.NHAN, "can_gan_nhan.csv")
BO_QUA = os.path.join(rv.NHAN, "bo_qua.csv")      # lan quet sai gia thiet (vd treo ngang): khong gan / khong dung


def doc_bo_qua():
    """{(qua, ngay, phien): ly do} tu bo_qua.csv."""
    if not os.path.exists(BO_QUA):
        return {}
    with open(BO_QUA, encoding="utf-8-sig", newline="") as fh:
        return {(r["qua"], r["ngay"], r["phien"]): r["ly_do"] for r in csv.DictReader(fh)}


def ghi_bo_qua(qua, ngay, phien, ly_do):
    moi = not os.path.exists(BO_QUA)
    with open(BO_QUA, "a", newline="", encoding="utf-8-sig" if moi else "utf-8") as fh:
        w = csv.writer(fh)
        if moi:
            w.writerow(["qua", "ngay", "phien", "ly_do"])
        w.writerow([qua, ngay, phien, ly_do])


def ghi_ds(rows):
    try:
        with open(DS, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    except PermissionError:
        print(f"  [canh bao] khong ghi duoc {DS} (dang mo trong Excel?) - dong file do; lan danh dau sau se ghi lai")


def chay_danh_sach(cam, tu=1):
    """Gan nhan lan luot cac qua chua xong trong can_gan_nhan.csv. Trong luc gan 1 qua, qua tiep theo
    duoc nap san o luong nen (ke ca tao cache ranh_video neu chua co)."""
    with open(DS, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    bq = doc_bo_qua()
    bo = [r for r in rows if (r["qua"], r["ngay"], r["phien"]) in bq]
    todo = [r for r in rows if not r["da_gan"].strip() and int(r["stt"]) >= tu and r not in bo]
    print(f"danh sach: {len(rows)} lan quet, con {len(todo)} chua gan (tu stt {tu})", flush=True)
    for r in bo:
        print(f"  bo qua stt {r['stt']} {r['qua']} {r['ngay']}: {bq[(r['qua'], r['ngay'], r['phien'])]}", flush=True)

    def nap(r, box):
        try:
            box["ph"] = mo_qua(r["qua"], r["ngay"], r["phien"], cam)
        except Exception as e:                                  # loi doc o dia / thieu du lieu: bo qua qua nay
            box["loi"] = e

    def bat_dau(r):
        box = {}
        th = threading.Thread(target=nap, args=(r, box), daemon=True)
        th.start()
        return th, box

    nxt = bat_dau(todo[0]) if todo else None
    for k, r in enumerate(todo):
        th, box = nxt
        if th.is_alive():
            print(f"  dang nap {r['qua']}...", flush=True)
        th.join()
        nxt = bat_dau(todo[k + 1]) if k + 1 < len(todo) else None
        if "loi" in box:
            print(f"  [loi] {r['qua']} {r['ngay']}: {box['loi']} -> bo qua", flush=True)
            continue
        ph = box["ph"]
        print(f"\n[{r['stt']}/{len(rows)}] {r['qua']} {r['ngay']}: {r['loai_sai']}, GT {r['GT']} (nho {r['hoc_nho']}),"
              f" FFT {r['FFT_tren']}", flush=True)
        kq = ph.chay(ds=f"{r['stt']}/{len(rows)}")
        if kq == "xong":
            r["da_gan"] = f"xong {time.strftime('%d/%m %H:%M')}: {len(ph.nhan)} nhan, {len(ph.sai_goc)} danh sai"
            ghi_ds(rows)
            print(f"  -> {r['da_gan']}", flush=True)
        if kq == "treo":
            ghi_bo_qua(r["qua"], r["ngay"], r["phien"],
                       f"loai khi gan nhan {time.strftime('%d/%m %H:%M')} (treo ngang / nut / ...)")
            ghi_log("loai", ph.name)
            print(f"  -> {r['qua']}: loai, ghi vao {BO_QUA} (sua cot ly_do neu can)", flush=True)
        if kq == "thoat":
            print(f"  dung o stt {r['stt']}; chay lai lenh de tiep tuc tu qua chua xong", flush=True)
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample", nargs="?")
    ap.add_argument("--cam", choices=("CAM_TREN", "CAM_DUOI"), default="CAM_TREN")
    ap.add_argument("--goc", type=float, default=0.0, help="goc bat dau (do, nhu tren dau video)")
    ap.add_argument("--vong", type=int, default=1)
    ap.add_argument("--ngay", help="ngay quet (27082026 / 28082026) neu qua duoc quet o ca 2 ngay")
    ap.add_argument("--phien", default="0", help="thu tu (0, 1..) hoac ten phien quet neu 1 ngay co nhieu phien")
    ap.add_argument("--danh-sach", action="store_true", help="gan lan luot cac qua chua xong trong can_gan_nhan.csv")
    ap.add_argument("--tu", type=int, default=1, help="(--danh-sach) bat dau tu stt nay")
    ap.add_argument("--tu-kiem", action="store_true", help="kiem phep doi pixel -> toa do vo, khong mo cua so")
    ap.add_argument("--liet-ke", action="store_true", help="liet ke nhan da luu cua qua (N1, N2... nhu tren cua so)")
    ap.add_argument("--xoa", help="xoa nhan da luu, vd N1 hoac N1,N3 (so nhu --liet-ke / tren cua so)")
    args = ap.parse_args()
    if args.danh_sach:
        chay_danh_sach(args.cam, args.tu)
        return
    if not args.sample:
        ap.error("can ma qua, hoac --danh-sach")
    if args.liet_ke or args.xoa:
        try:
            _, dkey, _ = phan_giai(args.sample, args.ngay, args.phien)
        except RuntimeError as e:
            raise SystemExit(str(e))
        nh = liet_ke(args.sample, dkey, args.cam)
        if args.xoa:
            idx = sorted({int(s.strip().upper().lstrip("N")) for s in args.xoa.split(",") if s.strip()})
            bad = [i for i in idx if not 1 <= i <= len(nh)]
            if bad:
                raise SystemExit(f"khong co nhan N{bad[0]} (chi co N1..N{len(nh)})")
            for i in idx:                                   # xoa theo goc -> thu tu khong anh huong nhau
                n = xoa_nhan_file(args.sample, dkey, args.cam, nh[i - 1]["goc"])
                print(f"  da xoa N{i} ({nh[i - 1]['goc']:.0f} do): {n} net ve")
                ghi_log("xoa (lenh)", f"{args.sample}_{dkey}_{args.cam}", f"N{i}", f"{nh[i - 1]['goc']:.1f}", n)
            print("con lai:")
            liet_ke(args.sample, dkey, args.cam)
        return
    try:
        ph = mo_qua(args.sample, args.ngay, args.phien, args.cam)
    except RuntimeError as e:
        raise SystemExit(str(e))
    if args.tu_kiem:
        ph.tu_kiem()
        return
    ph.chay(args.goc, args.vong)


if __name__ == "__main__":
    main()
