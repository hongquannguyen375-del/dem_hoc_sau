"""TO VUNG tung hoc tren khung hinh goc (cua so OpenCV) -> nhan cho mo hinh hoc dac trung hoc.

Cach to (khong phai ve vien ngoai: qua tu tach khoi nen theo do bao hoa):
  1. Ve DUONG CHIA giua 2 hoc (= ranh): click trai tung diem doc ranh, n (hoac Space) = xong duong nay.
     Hai dau duong tu keo dai thang toi mep qua (hoac toi duong chia khac) -> qua tu chia thanh cac vung.
  2. Bam so 1..9 roi click vao 1 vung = vung do la hoc so do (dung so muc viet tren vo neu doc duoc; quan
     trong nhat la CUNG 1 hoc thi CUNG 1 so o moi khung cua lan quet). 0 roi click = vung KHONG CHAC (bo qua
     khi train). x roi click = xoa so cua vung.
  3. m = che do CO MUC: to len cac chu so / vet muc (click trai keo = to, click phai keo = xoa, [ ] = co to /
     nho). Anh train se xoa muc o day -> mo hinh khong hoc "an gian" theo chu so.
  s = luu, Esc = bo (bam 2 lan neu da sua), u = hoan tac, Backspace = xoa duong chia gan con tro,
  click phai = xoa diem cuoi cua duong dang ve, lan chuot / + - = phong to, c = tang tuong phan,
  h = an / hien mau vung, r = tu dien so hoc cho vung chua gan (theo cac khung da to cua lan quet nay).
  Duong mau XANH LO = goi y (chieu tu khung khac / nhan ranh plan_1): giu neu dung, Backspace neu sai.

Cua so duyet: a / d (-/+2 do), A / D (-/+10), lan chuot, click dai duoi = chon goc; v = doi vong;
  g = toi goc nen to tiep; Enter = to khung nay; e (2 lan) = xoa nhan cua khung dang xem; q = thoat.
  Che do danh sach them: x = XONG lan quet (2 lan neu chua du), b = de sau, t = LOAI lan quet (2 lan).

  python to_vung.py N1V11C2 [--ngay 27082026] [--phien 0] [--cam CAM_TREN] [--goc 0]
  python to_vung.py --danh-sach [--tu 5] [--dot 1]      # theo outputs/danh_sach_gan.csv

Ket qua: outputs/nhan_vung/<qua>_<ngay>_<cam>.json + outputs/nhan_vung/khung/<..>_g<goc>_v<vong>_{anh.jpg,
nhan.png (0 nen, 1..9 so hoc, 255 bo qua), muc.png, xem.jpg} (anh / nhan 960x720).
"""
import argparse
import os
import threading
import time
from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

import chung as c
from chung import rv, wrap180
from gan_nhan import giu_ban_phim, kc_net, man_hinh, wheel_delta
import so_sanh_anh_goc as ss

WIN_D, WIN_G = "duyet - to_vung", "to vung hoc"
DISP_W, DISP_H = 1500, 950
PHU = 45.0                       # do: khung o goc theta "phu" vo trong +-PHU (gan giua anh, goc chinh xac)
GOC_GOI_Y = (0.0, 90.0, 180.0, 270.0)
DAY = 3                          # px (anh goc): be day duong chia khi tach vung
NA = 180                         # o goc 2 do cho ban do so hoc tren vo
CHUA_GAN, XUNG_DOT, BO = 253, 254, 255
MAU = c.bang_mau(9)
LUT = np.zeros((256, 3), np.uint8)
for _i, _m in enumerate(MAU):
    LUT[_i + 1] = _m
LUT[CHUA_GAN] = (170, 170, 170)
LUT[XUNG_DOT] = (0, 0, 255)
LUT[BO] = (60, 60, 60)
MAGENTA = (255, 0, 255)
CYAN = (255, 255, 0)


# ---------------------------------------------------------------- tach vung (ham thuan, kiem duoc khong can cua so)
def keo_dai(p, F, chan, buoc=2.0, max_len=None, lui=None):
    """Keo dai thang 2 dau duong gap khuc p (Nx2, px) toi khi ra khoi mask qua F hoac cham `chan` (duong khac).
    Huong = tu diem cach dau `lui` px (doc duong) toi dau (duong goi y rang cua -> lay doan dai cho on dinh).
    Dau nao nam ngoai qua thi giu nguyen. Khong toi duoc trong max_len thi khong keo (nguoi ve tiep)."""
    p = np.asarray(p, np.float64)
    if len(p) < 2:
        return p
    h, w = F.shape
    max_len = max_len or 0.15 * np.hypot(h, w)
    lui = lui or 0.03 * np.hypot(h, w)
    out = p
    for dau in (0, 1):
        q = out[::-1] if dau == 0 else out
        e = q[-1]
        xi, yi = int(round(e[0])), int(round(e[1]))
        if not (0 <= xi < w and 0 <= yi < h and F[yi, xi]):
            continue
        dd = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q[::-1], axis=0).T))]
        k = int(np.searchsorted(dd, lui))
        b = q[::-1][min(k, len(q) - 1)]
        v = e - b
        nv = np.hypot(*v)
        if nv < 1e-6:
            continue
        v = v / nv
        moi = None
        for s in np.arange(buoc, max_len, buoc):
            x, y = e + v * s
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < w and 0 <= yi < h) or not F[yi, xi] or chan[yi, xi]:
                moi = np.array([x, y])
                break
        if moi is None:
            continue
        q = np.vstack([q, moi])
        out = q[::-1] if dau == 0 else q
    return out


def chia_vung(F, duong, hat, min_frac=0.002):
    """Chia mask qua F (HxW bool) bang cac duong chia (list Nx2, px) roi gan so hoc theo hat [(x, y, so)].

    Tra ve (nhan HxW uint8: 0 ngoai qua, 1..9 so hoc, 255 khong chac, 253 chua gan, 254 xung dot (1 vung
    co 2 so khac nhau -> thieu duong chia)), duong da keo dai, thanh phan (HxW int32), thong tin."""
    h, w = F.shape
    rieng = []
    for p in duong:
        m = np.zeros((h, w), np.uint8)
        cv2.polylines(m, [np.round(p).astype(np.int32).reshape(-1, 1, 2)], False, 1, DAY)
        rieng.append(m)
    tong = np.sum(rieng, axis=0) if rieng else np.zeros((h, w), np.int32)
    ext = [keo_dai(p, F, (tong - m) > 0) for p, m in zip(duong, rieng)]
    tuong = np.zeros((h, w), np.uint8)
    for q in ext:
        cv2.polylines(tuong, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], False, 1, DAY)
    free = (F & (tuong == 0)).astype(np.uint8)
    n, comp, st, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    lon = st[:, cv2.CC_STAT_AREA] >= min_frac * max(1, F.sum())
    lon[0] = False
    so_cua = defaultdict(set)
    for x, y, so in hat:
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            continue
        k = comp[yi, xi]
        if not lon[k]:                                   # hat nam tren duong chia: lay vung lon gan nhat
            win = comp[max(0, yi - 10):yi + 11, max(0, xi - 10):xi + 11]
            cand = [v for v in np.unique(win) if lon[v]]
            if not cand:
                continue
            k = cand[0]
        so_cua[k].add(int(so))
    val = np.where(lon, CHUA_GAN, 0).astype(np.uint8)
    for k, s in so_cua.items():
        val[k] = (BO if s == {0} else next(iter(s))) if len(s) == 1 else XUNG_DOT
    nhan = val[comp]
    gan = F & lon[comp]
    lo = F & ~gan                                         # duong chia + manh vun: lay theo vung lon gan nhat
    if lo.any() and gan.any():
        iy, ix = distance_transform_edt(~gan, return_distances=False, return_indices=True)
        nhan[lo] = nhan[iy[lo], ix[lo]]
    nhan[~F] = 0
    vals = val[1:][lon[1:]]
    info = dict(n_vung=int(lon.sum()), da_gan=int(((vals >= 1) & (vals <= 9)).sum()),
                chua_gan=int((vals == CHUA_GAN).sum()), xung_dot=int((vals == XUNG_DOT).sum()),
                khong_chac=int((vals == BO).sum()), hoc=sorted({int(v) for v in vals if 1 <= v <= 9}))
    return nhan, ext, comp, info


def to_muc(muc, net, xoa=False):
    """Ve 1 net co (list (x, y), ban kinh r) len mask muc (uint8)."""
    pts, r = net
    v = 0 if xoa else 1
    p = np.round(np.asarray(pts)).astype(np.int32)
    for i in range(len(p)):
        cv2.circle(muc, tuple(int(t) for t in p[i]), int(r), v, -1)
        if i:
            cv2.line(muc, tuple(int(t) for t in p[i - 1]), tuple(int(t) for t in p[i]), v, int(2 * r))


def stem(name, theta, vong):
    return os.path.join(c.KHUNG, f"{name}_g{int(round(theta)) % 360:03d}_v{vong}")


def mang(x):
    return np.array([np.nan if v is None else v for v in x], np.float64)


# ---------------------------------------------------------------- 1 lan quet
class ToVung:
    def __init__(self, lq, s):
        self.lq, self.s = lq, s
        self.name = lq.name
        self.p = os.path.join(c.NHAN_VUNG, self.name + ".json")
        self.d = c.doc_json(self.p) or dict(sid=s["sid"], ngay=s["ngay"], phien=s["phien"], dkey=s["dkey"],
                                            cam=lq.cam, khung=[])
        self.gt = s.get("gt")
        self.gt_txt = f"GT={s['gt']} hoc (nho {s['gt_nho']})" if s.get("gt") else "GT=?"
        try:
            self.p1 = lq.ranh_plan1(s["sid"], s["dkey"], lq.cam)
        except Exception as e:                       # nhan plan_1 hong / thieu: khong dien san
            print(f"  [chu y] khong doc duoc nhan ranh plan_1: {e}")
            self.p1 = []
        self.tinh_ban_do()

    # ---------------------------------------------- nhan da luu
    def luu_json(self):
        self.d["khung"].sort(key=lambda k: (k["vong"], k["theta"]))
        c.ghi_json(self.p, self.d)

    def khung_da_to(self, fi):
        return next((k for k in self.d["khung"] if k["vi"] == fi), None)

    def tinh_ban_do(self):
        """Phieu bau so hoc tren vo (hang x o 2 do x so) tu cac khung da to (chi phan |phi| < 50)."""
        lq = self.lq
        V = np.zeros((lq.n_rows * NA, 10), np.float32)
        for k in self.d["khung"]:
            lab = cv2.imread(stem(self.name, k["theta"], k["vong"]) + "_nhan.png", cv2.IMREAD_UNCHANGED)
            if lab is None:
                continue
            J, PSI, PH, GAN = lq.ban_do_vo(k["theta"], mang(k["ru"]), mang(k["rd"]), buoc=2)
            L = lab[::2, ::2]
            ok = ~GAN & (np.abs(PH) < 50) & (L >= 1) & (L <= 9)
            idx = np.round(J[ok]).astype(np.int64) * NA + (PSI[ok] / 2.0).astype(np.int64) % NA
            np.add.at(V, (idx, L[ok].astype(np.int64)), 1.0)
        self.V = V.reshape(lq.n_rows, NA, 10)

    def so_tai(self, J, PSI, ok):
        """So hoc theo ban do vo tai cac diem (J, PSI) (0 = chua biet) va do tin."""
        j = np.clip(np.round(J[ok]), 0, self.lq.n_rows - 1).astype(np.int64)
        a = (PSI[ok] / 2.0).astype(np.int64) % NA
        v = self.V[j, a]
        return v

    def gop_duong(self, bo_vi=None, tol=8.0):
        """Duong chia da biet (toa do vo) de goi y: tu cac khung da to (tru khung bo_vi), them nhan ranh plan_1.
        Cac duong cung 1 ranh (goc lech < tol) gop lai; co duong to_vung thi bo duong plan_1 cua ranh do."""
        lines = [dict(rows=np.asarray(dd["rows"]), ang=np.asarray(dd["ang"]), goc=dd["goc"], nguon="tv")
                 for k in self.d["khung"] if k["vi"] != bo_vi for dd in k["duong"]
                 if dd.get("goc") is not None and len(dd["rows"]) >= 2]
        lines += [dict(g, nguon="p1") for g in self.p1 if len(g["rows"]) >= 2]
        groups = []
        for r in sorted(lines, key=lambda r: r["goc"]):
            for g in groups:
                if abs(float(wrap180(r["goc"] - rv.goc_tb([q["goc"] for q in g])))) < tol:
                    g.append(r)
                    break
            else:
                groups.append([r])
        out = []
        for g in groups:
            tv = [r for r in g if r["nguon"] == "tv"]
            g = tv or g
            maps = [dict(zip(np.asarray(r["rows"]).tolist(), np.asarray(r["ang"]).tolist())) for r in g]
            rows = sorted({j for m_ in maps for j in m_})
            ang = [rv.goc_tb([m_[j] for m_ in maps if j in m_]) for j in rows]
            out.append(dict(rows=np.array(rows), ang=np.array(ang), goc=rv.goc_tb([r["goc"] for r in g]),
                            nguon="tv" if tv else "p1"))
        return out

    def phu(self):
        """Mang 180 o (2 do): o goc vo nao da duoc mot khung da to nhin gan giua anh (|psi - theta| <= PHU)."""
        a = np.arange(NA) * 2.0
        cov = np.zeros(NA, bool)
        for k in self.d["khung"]:
            cov |= np.abs(wrap180(a - k["theta"])) <= PHU
        return cov

    def hoc_da_thay(self):
        return sorted({h for k in self.d["khung"] for h in k.get("hoc", [])})

    def goc_tiep(self, vong=1):
        """Goc nen to tiep: goc goi y chua to, roi giua khoang chua phu lon nhat; None neu da phu het."""
        da = [k["theta"] for k in self.d["khung"]]
        for g in GOC_GOI_Y:
            if all(abs(float(wrap180(g - t))) > 20 for t in da):
                return g
        cov = self.phu()
        if cov.all():
            return None
        # khoang chua phu lon nhat (vong tron)
        x = np.r_[cov, cov]
        best, cur, start = (0, 0), 0, 0
        for i, v in enumerate(x):
            if not v:
                if cur == 0:
                    start = i
                cur += 1
                if cur > best[0]:
                    best = (cur, start)
            else:
                cur = 0
        n, st = best
        return float(((st + n / 2.0) * 2.0) % 360.0)

    # ---------------------------------------------- cua so duyet
    def anh_duyet(self, key, msg=None):
        lq = self.lq
        f = lq.frames[key]
        img = lq.anh(key)
        if self.V.sum() > 0:                              # to mau so hoc da biet (chieu tu cac khung da to)
            J, PSI, PH, GAN = lq.ban_do_vo(f["theta"], f["ru"], f["rd"], buoc=2)
            ok = ~GAN & (np.abs(PH) < 80)
            v = self.so_tai(J, PSI, ok)
            so = np.zeros(J.shape, np.uint8)
            tot = v.sum(1)
            so[ok] = np.where(tot >= 2, v.argmax(1), 0).astype(np.uint8)
            so = cv2.resize(so, (c.WW, c.WH), interpolation=cv2.INTER_NEAREST)
            m = so > 0
            img[m] = (0.65 * img[m] + 0.35 * LUT[so[m]]).astype(np.uint8)
        lines = self.gop_duong()
        if lines:
            rv.ve_ranh(img, lines, f["theta"], f["ru"], f["rd"], lq.geo, lq.sigma, lq.phi_up, lq.phi_dn,
                       names=[("" if g["nguon"] == "tv" else "p1") for g in lines],
                       colors=[ss.WHITE if g["nguon"] == "tv" else CYAN for g in lines], text_color=ss.BLACK,
                       dashed=True)
        x, y = lq.geo.to_xy(lq.geo.u_cols[[0, -1]], np.zeros(2))
        cv2.line(img, (int(x[0]), int(y[0])), (int(x[1]), int(y[1])), ss.YELLOW, 1, cv2.LINE_AA)
        head = np.full((72, c.WW, 3), 255, np.uint8)
        da = self.khung_da_to(f["fi"])
        hoc = self.hoc_da_thay()
        ss.text(head, f"{self.name}  {self.gt_txt}  | da to {len(self.d['khung'])} khung, phu {100 * self.phu().mean():.0f}%"
                f", hoc da thay: {','.join(map(str, hoc)) or '-'}", (8, 20), 0.5, ss.BLACK, 1)
        ss.text(head, f"GOC {f['theta']:.0f}  VONG {f['vong']}" + ("  [KHUNG NAY DA TO]" if da else ""),
                (8, 42), 0.55, (0, 120, 0) if da else ss.BLACK, 2 if da else 1)
        keys = "a/d A/D lan chuot: xoay | v: vong | g: goc nen to | Enter: TO khung nay | e: xoa nhan khung"
        if getattr(self, "ds", None):
            keys += f" | [{self.ds}] x: XONG  b: de sau  t: loai"
        keys += " | q: thoat"
        ss.text(head, msg or keys, (8, 64), 0.42, (0, 0, 200) if msg else (60, 60, 60), 1)
        self.head_h = head.shape[0]
        return np.vstack([head, img, self.dai(f["theta"])])

    def dai(self, theta, h=34):
        """Dai 0..360 do: xanh = da phu, vach den = khung da to, vach do = goc dang xem, cam = goc nen to."""
        bar = np.full((h, c.WW, 3), 235, np.uint8)
        cov = self.phu()
        xs = (np.arange(NA + 1) * 2.0 / 360.0 * c.WW).astype(int)
        for i in range(NA):
            if cov[i]:
                bar[6:h - 6, xs[i]:xs[i + 1]] = (150, 220, 150)
        for k in self.d["khung"]:
            x = int(k["theta"] / 360.0 * c.WW)
            cv2.line(bar, (x, 0), (x, h - 1), ss.BLACK, 2)
        g = self.goc_tiep()
        if g is not None:
            x = int(g / 360.0 * c.WW)
            cv2.line(bar, (x, 0), (x, h - 1), (0, 140, 255), 2)
        x = int(theta / 360.0 * c.WW)
        cv2.line(bar, (x, 0), (x, h - 1), (0, 0, 255), 2)
        return bar

    def chay(self, goc=None, vong=1, ds=None):
        """Cua so duyet. Tra ve 'xong' / 'bo' / 'loai' / 'thoat'."""
        self.ds = ds
        lq = self.lq
        if goc is None:
            goc = self.goc_tiep() or 0.0
        st = dict(goc=float(goc) % 360, vong=int(np.clip(vong, 1, max(1, lq.n_rev))), req=None, msg=None,
                  xac_nhan=None, mouse=None)
        cv2.namedWindow(WIN_D, cv2.WINDOW_NORMAL)
        img = self.anh_duyet(lq.tim(st["vong"], st["goc"]))
        mw, mh = man_hinh()
        sc = min(1.0, (mh - 110) / img.shape[0], (mw - 40) / img.shape[1])
        cv2.resizeWindow(WIN_D, int(img.shape[1] * sc), int(img.shape[0] * sc))
        cv2.moveWindow(WIN_D, 10, 10)

        def chuot(ev, x, y, flags, _):
            st["mouse"] = (x, y)
            giu_ban_phim(WIN_D)
            if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE) and (ev == cv2.EVENT_LBUTTONDOWN or
                                                                       flags & cv2.EVENT_FLAG_LBUTTON):
                if y >= self.head_h + c.WH:
                    st["goc"] = float(np.clip(x, 0, c.WW - 1)) / c.WW * 360.0
                    st["req"] = True
            elif ev == cv2.EVENT_MOUSEWHEEL:
                st["goc"] = (st["goc"] + (2.0 if wheel_delta(flags) < 0 else -2.0)) % 360
                st["req"] = True

        cv2.setMouseCallback(WIN_D, chuot)
        cv2.imshow(WIN_D, img)
        while True:
            if st["req"]:
                st["req"] = None
                img = self.anh_duyet(lq.tim(st["vong"], st["goc"]), st["msg"])
                st["msg"] = None
                cv2.imshow(WIN_D, img)
            k = cv2.waitKeyEx(30)
            if k == -1:
                if cv2.getWindowProperty(WIN_D, cv2.WND_PROP_VISIBLE) < 1:
                    return "thoat"
                continue
            ch = chr(k & 0xFF) if (k & 0xFF) < 128 else ""
            key = lq.tim(st["vong"], st["goc"])
            f = lq.frames[key]
            if ch not in ("x", "t", "e"):
                st["xac_nhan"] = None
            st["req"] = True
            step = {"a": -2, "d": 2, "A": -10, "D": 10}.get(ch)
            if step:
                st["goc"] = (st["goc"] + step) % 360
            elif ch == "v":
                st["vong"] = st["vong"] % max(1, lq.n_rev) + 1
            elif ch == "g":
                g = self.goc_tiep()
                if g is None:
                    st["msg"] = "da phu het 360 do"
                else:
                    st["goc"] = g
            elif k in (13, 10):
                self.to(f)
                cv2.setMouseCallback(WIN_D, chuot)
            elif ch == "e":
                if not self.khung_da_to(f["fi"]):
                    st["msg"] = "khung nay chua to"
                elif st["xac_nhan"] == "e":
                    self.xoa_khung(f["fi"])
                    st["msg"] = "da xoa nhan khung nay"
                    st["xac_nhan"] = None
                else:
                    st["msg"] = "Bam e LAN NUA de xoa nhan cua khung nay"
                    st["xac_nhan"] = "e"
            elif ch == "x" and ds:
                thieu = []
                if not self.phu().all():
                    thieu.append(f"moi phu {100 * self.phu().mean():.0f}% vo")
                if self.gt and len(self.hoc_da_thay()) != self.gt:
                    thieu.append(f"thay {len(self.hoc_da_thay())} hoc != {self.gt_txt}")
                if not self.d["khung"]:
                    thieu.append("chua to khung nao")
                if thieu and st["xac_nhan"] != "x":
                    st["msg"] = "CHUA DU: " + "; ".join(thieu) + " -> bam x LAN NUA neu van muon xong"
                    st["xac_nhan"] = "x"
                else:
                    return "xong"
            elif ch == "b" and ds:
                return "bo"
            elif ch == "t" and ds:
                if st["xac_nhan"] == "t":
                    return "loai"
                st["msg"] = "Bam t LAN NUA de LOAI lan quet nay (treo ngang / nut / moc...)"
                st["xac_nhan"] = "t"
            elif ch in ("q",) or k == 27:
                return "thoat"
            else:
                st["req"] = None

    def xoa_khung(self, fi):
        k = self.khung_da_to(fi)
        if not k:
            return
        sp = stem(self.name, k["theta"], k["vong"])
        for suf in ("_anh.jpg", "_nhan.png", "_muc.png", "_xem.jpg"):
            if os.path.exists(sp + suf):
                os.remove(sp + suf)
        self.d["khung"] = [q for q in self.d["khung"] if q["vi"] != fi]
        self.luu_json()
        self.tinh_ban_do()

    # ---------------------------------------------- cua so to
    def to(self, f):
        """To 1 khung (do phan giai goc, cat quanh qua)."""
        lq = self.lq
        print(f"  doc frame goc {f['fi']} (goc {f['theta']:.0f}, vong {f['vong']})...", flush=True)
        full = lq.doc_goc(f)
        if full is None:
            print("  khong doc duoc frame goc")
            return
        H, W = full.shape[:2]
        sx, sy = W / c.WW, H / c.WH
        Ff = c.mat_na_qua(full)
        if Ff.sum() < 0.03 * Ff.size:
            print("  [canh bao] tach qua khoi nen hong o frame nay (qua qua nho) -> chon goc khac")
            return
        ys, xs = np.nonzero(Ff)
        mg = int(0.03 * max(W, H))
        x0, x1 = max(0, xs.min() - mg), min(W, xs.max() + mg + 1)
        y0, y1 = max(0, ys.min() - mg), min(H, ys.max() + mg + 1)
        crop = full[y0:y1, x0:x1].copy()
        F = Ff[y0:y1, x0:x1]
        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(lab[..., 0])
        crop_c = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        h, w = crop.shape[:2]
        mw, mh = man_hinh()
        kd = min(1.0, DISP_W / w, DISP_H / h, (mw - 40) / w, (mh - 120) / h)
        disp = (int(round(w * kd)), int(round(h * kd)))
        to_c = lambda p: np.asarray(p, np.float64) - [x0, y0]          # px goc -> px anh cat
        soc = (np.add.outer(np.arange(h), np.arange(w)) // max(6, int(10 / kd))) % 2 == 0

        # trang thai: duong / hat theo px frame goc
        cu = self.khung_da_to(f["fi"])
        muc = np.zeros((h, w), np.uint8)
        if cu:
            duong = [dict(pts=[tuple(p) for p in dd["px"]], nguon="ve") for dd in cu["duong"]]
            hat = [(x, y, so) for (x, y), so in ((q["px"], q["so"]) for q in cu["hat"])]
            net_muc = [(n["pts"], n["r"], bool(n.get("xoa"))) for n in cu.get("muc", [])]
        else:
            duong, hat, net_muc = [], [], []
            for g in self.gop_duong(bo_vi=f["fi"]):
                pts, vis = lq.chieu(g, f["theta"], f["ru"], f["rd"])
                ok = vis & np.isfinite(pts).all(1)
                runs = np.split(np.arange(len(pts)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1)
                runs = [r for r in runs if ok[r[0]] and len(r) >= 10]
                if runs:
                    r = max(runs, key=len)
                    p = pts[r][::3] * [sx, sy]
                    duong.append(dict(pts=[tuple(map(float, q)) for q in p], nguon="goi_y"))
        for pts, r, xoa in net_muc:
            to_muc(muc, (to_c(pts), r), xoa)
        st = dict(duong=duong, hat=hat, net_muc=net_muc, muc=muc, cur=[], so_cho=None, co=False, r=14, z=1.0,
                  cx=w / 2, cy=h / 2, mouse=None, net=None, tp=False, an=False, msg=None, ban=True, undo=[],
                  esc=False, sua=False)

        def tinh():
            lines = [to_c(dd["pts"]) for dd in st["duong"]]
            hh = [(x - x0, y - y0, so) for x, y, so in st["hat"]]
            st["nhan"], st["ext"], st["comp"], st["info"] = chia_vung(F, lines, hh)
            st["ban"] = True

        def tu_dien(chi_chua_gan=True):
            """Gan so cho vung chua gan theo ban do so hoc tren vo (tu cac khung da to)."""
            if self.V.sum() == 0:
                return 0
            J, PSI, PH, GAN = lq.ban_do_vo(f["theta"], f["ru"], f["rd"], buoc=2)
            yy, xx = np.mgrid[0:c.WH:2, 0:c.WW:2]
            cx_ = np.round(xx * sx - x0).astype(int)
            cy_ = np.round(yy * sy - y0).astype(int)
            inn = (cx_ >= 0) & (cx_ < w) & (cy_ >= 0) & (cy_ < h)
            comp = np.zeros(J.shape, np.int32)
            comp[inn] = st["comp"][cy_[inn], cx_[inn]]
            ok = ~GAN & (np.abs(PH) < 60) & (comp > 0)
            v = self.so_tai(J, PSI, ok)
            cid = comp[ok]
            n = 0
            for k in np.unique(cid):
                vk = v[cid == k].sum(0)
                if vk.sum() < 30 or vk.max() < 0.6 * vk.sum():
                    continue
                m = (st["comp"] == k).astype(np.uint8)
                if m.sum() < 0.002 * F.sum():
                    continue
                if chi_chua_gan and st["nhan"][m > 0].max() != CHUA_GAN:
                    continue
                dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
                yi, xi = np.unravel_index(int(np.argmax(dt)), dt.shape)
                st["hat"].append((float(xi + x0), float(yi + y0), int(vk.argmax())))
                n += 1
            return n

        tinh()
        if not cu and tu_dien():
            tinh()

        def day_undo():
            st["undo"].append(([dict(dd) for dd in st["duong"]], list(st["hat"]), list(st["net_muc"]),
                               st["muc"].copy()))
            st["undo"] = st["undo"][-20:]
            st["sua"] = True

        def ve_nen():
            img = (crop_c if st["tp"] else crop).copy()
            nh = st["nhan"]
            if not st["an"]:
                m = nh > 0
                img[m] = (0.62 * img[m] + 0.38 * LUT[nh[m]]).astype(np.uint8)
                img[(nh == XUNG_DOT) & soc] = (0, 0, 255)          # soc do = 1 vung co 2 so: thieu duong chia
                mm = st["muc"] > 0
                img[mm] = (0.45 * img[mm] + 0.55 * np.array(MAGENTA)).astype(np.uint8)
            t = max(2, int(round(1.5 / kd)))
            for dd, q in zip(st["duong"], st["ext"]):
                p = np.round(to_c(dd["pts"])).astype(np.int32).reshape(-1, 1, 2)
                qq = np.round(q).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(img, [qq], False, ss.YELLOW, max(1, t // 2), cv2.LINE_AA)
                cv2.polylines(img, [p], False, ss.BLACK, t + 2, cv2.LINE_AA)
                cv2.polylines(img, [p], False, CYAN if dd["nguon"] == "goi_y" else ss.WHITE, t, cv2.LINE_AA)
            for x, y, so in st["hat"]:
                q = (int(round(x - x0)), int(round(y - y0)))
                cv2.circle(img, q, 3 * t, ss.BLACK, -1, cv2.LINE_AA)
                cv2.circle(img, q, 3 * t - 2, MAU[so - 1] if so >= 1 else (90, 90, 90), -1, cv2.LINE_AA)
                ss.text(img, str(so) if so else "?", (q[0] + 4 * t, q[1] + 2 * t), 0.5 * t, ss.WHITE, t, bg=ss.BLACK)
            st["nen"] = img
            st["ban"] = False

        def o_nhin():
            vw, vh = w / st["z"], h / st["z"]
            return float(np.clip(st["cx"] - vw / 2, 0, w - vw)), float(np.clip(st["cy"] - vh / 2, 0, h - vh)), vw, vh

        def ve_c(x, y):                                 # toa do cua so -> anh cat
            ox, oy, vw, vh = o_nhin()
            return ox + x / disp[0] * vw, oy + y / disp[1] * vh

        def hien():
            if st["ban"]:
                ve_nen()
            img = st["nen"].copy()
            t = max(2, int(round(1.5 / kd)))
            if st["cur"]:
                p = np.round(to_c(st["cur"])).astype(np.int32).reshape(-1, 1, 2)
                if len(p) >= 2:
                    cv2.polylines(img, [p], False, ss.BLACK, t + 2, cv2.LINE_AA)
                    cv2.polylines(img, [p], False, (0, 255, 0), t, cv2.LINE_AA)
                for q in p.reshape(-1, 2):
                    cv2.circle(img, tuple(int(v) for v in q), 2 * t, (0, 255, 0), -1, cv2.LINE_AA)
            if st["co"] and st["mouse"]:
                mx_, my_ = ve_c(*st["mouse"])
                cv2.circle(img, (int(mx_), int(my_)), int(st["r"]), MAGENTA, 1, cv2.LINE_AA)
            ox, oy, vw, vh = o_nhin()
            roi = img[int(oy):int(oy + vh), int(ox):int(ox + vw)]
            out = cv2.resize(roi, disp, interpolation=cv2.INTER_AREA if st["z"] * kd < 1 else cv2.INTER_LINEAR)
            inf = st["info"]
            mode = "CO MUC (trai: to, phai: xoa, [ ]: co)" if st["co"] else (
                f"cho click: gan HOC {st['so_cho']}" if st["so_cho"] and st["so_cho"] > 0 else
                "cho click: vung KHONG CHAC" if st["so_cho"] == 0 else
                "cho click: XOA so cua vung" if st["so_cho"] == -1 else "VE duong chia")
            dong = [f"goc {f['theta']:.0f} v{f['vong']} | {mode}",
                    f"vung {inf['n_vung']}: gan {inf['da_gan']}, chua gan {inf['chua_gan']}, XUNG DOT {inf['xung_dot']}, "
                    f"khong chac {inf['khong_chac']} | hoc {','.join(map(str, inf['hoc'])) or '-'} ({self.gt_txt})"]
            dong += [st["msg"]] if st["msg"] else [
                "trai: diem  phai: xoa diem  n/Space: xong duong  Backspace: xoa duong  u: hoan tac",
                "1-9/0/x + click: gan so/khong chac/xoa so  m: co muc  r: tu dien  c h +-  s: luu  Esc: bo"]
            for i, t_ in enumerate(dong):
                ss.text(out, t_, (6, 17 + 20 * i), 0.43, (0, 0, 255) if (st["msg"] and i == 2) else ss.WHITE, 1,
                        bg=ss.BLACK)
            cv2.imshow(WIN_G, out)

        def gan_so(x, y, so):
            k = st["comp"][int(np.clip(y, 0, h - 1)), int(np.clip(x, 0, w - 1))]
            day_undo()
            st["hat"] = [(hx, hy, hs) for hx, hy, hs in st["hat"]
                         if k == 0 or st["comp"][int(np.clip(hy - y0, 0, h - 1)), int(np.clip(hx - x0, 0, w - 1))] != k]
            if so >= 0:
                st["hat"].append((x + x0, y + y0, so))
            tinh()

        def chuot(ev, x, y, flags, _):
            st["mouse"] = (x, y)
            giu_ban_phim(WIN_G)
            cx_, cy_ = ve_c(x, y)
            if ev == cv2.EVENT_MOUSEWHEEL:
                z0 = st["z"]
                st["z"] = float(np.clip(z0 * (1.25 if wheel_delta(flags) > 0 else 0.8), 1.0, 6.0))
                ox, oy, vw, vh = o_nhin()
                st["cx"] = cx_ + (st["cx"] - cx_) * z0 / st["z"]
                st["cy"] = cy_ + (st["cy"] - cy_) * z0 / st["z"]
            elif st["co"]:
                if ev in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
                    day_undo()
                    st["net"] = ([(cx_ + x0, cy_ + y0)], st["r"], ev == cv2.EVENT_RBUTTONDOWN)
                    to_muc(st["muc"], (to_c(st["net"][0][-1:]), st["r"]), st["net"][2])
                    st["ban"] = True
                elif ev == cv2.EVENT_MOUSEMOVE and st["net"] is not None:
                    pts = st["net"][0]
                    if np.hypot(cx_ + x0 - pts[-1][0], cy_ + y0 - pts[-1][1]) >= max(2.0, st["r"] / 3):
                        pts.append((cx_ + x0, cy_ + y0))
                        to_muc(st["muc"], (to_c(pts[-2:]), st["r"]), st["net"][2])
                        st["ban"] = True
                elif ev in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP) and st["net"] is not None:
                    st["net_muc"].append(st["net"])
                    st["net"] = None
            elif ev == cv2.EVENT_LBUTTONDOWN:
                if st["so_cho"] is not None:
                    gan_so(cx_, cy_, st["so_cho"])
                    st["so_cho"] = None
                else:
                    st["cur"].append((cx_ + x0, cy_ + y0))
            elif ev == cv2.EVENT_RBUTTONDOWN:
                if st["cur"]:
                    st["cur"].pop()
            hien()

        cv2.namedWindow(WIN_G, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN_G, chuot)
        cv2.moveWindow(WIN_G, 10, 10)
        hien()
        luu = False
        while True:
            k = cv2.waitKeyEx(30)
            if k == -1:
                if cv2.getWindowProperty(WIN_G, cv2.WND_PROP_VISIBLE) < 1:
                    break
                continue
            ch = chr(k & 0xFF) if (k & 0xFF) < 128 else ""
            st["msg"] = None
            if k != 27:
                st["esc"] = False
            if ch in ("n", " "):
                if len(st["cur"]) >= 2:
                    day_undo()
                    st["duong"].append(dict(pts=list(st["cur"]), nguon="ve"))
                    st["cur"] = []
                    tinh()
                else:
                    st["msg"] = "duong chia can it nhat 2 diem"
            elif ch.isdigit():
                st["so_cho"] = int(ch)
                st["co"] = False
            elif ch == "x":
                st["so_cho"] = -1
                st["co"] = False
            elif ch == "m":
                st["co"] = not st["co"]
                st["so_cho"] = None
            elif ch in ("[", "]"):
                st["r"] = float(np.clip(st["r"] * (0.8 if ch == "[" else 1.25), 3, 60))
            elif k == 8:                                   # Backspace: xoa duong chia gan con tro
                if st["mouse"] and st["duong"]:
                    p = np.array(ve_c(*st["mouse"])) + [x0, y0]
                    dd = [kc_net(p, np.asarray(q["pts"])) for q in st["duong"]]
                    i = int(np.argmin(dd))
                    if dd[i] <= 40.0 / (kd * st["z"]):
                        day_undo()
                        st["duong"].pop(i)
                        tinh()
                    else:
                        st["msg"] = "khong co duong chia nao gan con tro"
            elif ch == "u":
                if st["undo"]:
                    dd, hh, nm, mu = st["undo"].pop()
                    st["duong"], st["hat"], st["net_muc"], st["muc"] = dd, hh, nm, mu
                    tinh()
            elif ch == "r":
                day_undo()
                n = tu_dien()
                tinh()
                st["msg"] = f"tu dien so cho {n} vung" if n else "khong dien duoc vung nao (chua du khung da to?)"
            elif ch == "c":
                st["tp"] = not st["tp"]
                st["ban"] = True
            elif ch == "h":
                st["an"] = not st["an"]
                st["ban"] = True
            elif ch in ("+", "="):
                st["z"] = min(6.0, st["z"] * 1.25)
            elif ch == "-":
                st["z"] = max(1.0, st["z"] * 0.8)
            elif ch == "s":
                if st["cur"]:
                    st["msg"] = "dang ve do 1 duong: n de xong hoac click phai de xoa diem truoc khi luu"
                else:
                    if st["ban"]:
                        ve_nen()
                    self.luu(f, full.shape, (x0, y0, x1, y1), st, crop)
                    luu = True
                    break
            elif k == 27:
                if st["sua"] and not st["esc"]:
                    st["esc"] = True
                    st["msg"] = "Co thay doi chua luu: bam Esc LAN NUA de bo"
                else:
                    break
            hien()
        cv2.destroyWindow(WIN_G)
        return luu

    def luu(self, f, shape, box, st, crop):
        lq = self.lq
        H, W = shape[:2]
        x0, y0, x1, y1 = box
        sx, sy = W / c.WW, H / c.WH
        nhan = st["nhan"].copy()
        nhan[(nhan == CHUA_GAN) | (nhan == XUNG_DOT)] = BO
        full = np.zeros((H, W), np.uint8)
        full[y0:y1, x0:x1] = nhan
        n960 = cv2.resize(full, (c.WW, c.WH), interpolation=cv2.INTER_NEAREST)
        mf = np.zeros((H, W), np.uint8)
        mf[y0:y1, x0:x1] = st["muc"] * 255
        m960 = (cv2.resize(mf, (c.WW, c.WH), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
        sp = stem(self.name, f["theta"], f["vong"])
        os.makedirs(c.KHUNG, exist_ok=True)
        cv2.imwrite(sp + "_anh.jpg", cv2.imdecode(f["jpg"], cv2.IMREAD_COLOR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(sp + "_nhan.png", n960)
        if m960.any():
            cv2.imwrite(sp + "_muc.png", m960)
        elif os.path.exists(sp + "_muc.png"):
            os.remove(sp + "_muc.png")
        xem = st["nen"]
        sc = min(1.0, 1100 / max(xem.shape[:2]))
        cv2.imwrite(sp + "_xem.jpg", cv2.resize(xem, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        duong = []
        for dd, q in zip(st["duong"], st["ext"]):
            v = lq.net_ve_vo(np.asarray(q) / [sx, sy] + [x0 / sx, y0 / sy], f["theta"], f["ru"], f["rd"])
            v.update(px=[[round(float(x), 1), round(float(y), 1)] for x, y in dd["pts"]],
                     ext=[[round(float(x + x0), 1), round(float(y + y0), 1)] for x, y in q], nguon=dd["nguon"])
            duong.append(v)
        hat = []
        for x, y, so in st["hat"]:
            jf, psi, ph, gan = lq.ve_vo(np.array([x / sx]), np.array([y / sy]), f["theta"], f["ru"], f["rd"])
            hat.append(dict(px=[round(float(x), 1), round(float(y), 1)], so=int(so),
                            j=None if gan[0] else round(float(jf[0]), 2), psi=None if gan[0] else round(float(psi[0]), 2)))
        r2 = lambda a: [None if not np.isfinite(v) else round(float(v), 2) for v in a]
        entry = dict(vi=int(f["fi"]), tt=round(f["tt"], 4), theta=round(f["theta"], 2), vong=f["vong"],
                     luc=time.strftime("%Y-%m-%d %H:%M:%S"), ru=r2(f["ru"]), rd=r2(f["rd"]), khung_goc=[W, H],
                     duong=duong, hat=hat, muc=[dict(pts=[[round(float(x), 1), round(float(y), 1)] for x, y in n[0]],
                                                     r=round(float(n[1]), 1), xoa=bool(n[2])) for n in st["net_muc"]],
                     hoc=st["info"]["hoc"], vung=st["info"])
        self.d["khung"] = [k for k in self.d["khung"] if k["vi"] != entry["vi"]] + [entry]
        self.luu_json()
        self.tinh_ban_do()
        inf = st["info"]
        print(f"  da luu khung goc {entry['theta']:.0f} vong {entry['vong']}: {inf['n_vung']} vung, hoc "
              f"{','.join(map(str, inf['hoc'])) or '-'}" + (f", {inf['chua_gan']} chua gan" if inf["chua_gan"] else "")
              + (f", {inf['xung_dot']} XUNG DOT (luu thanh bo qua)" if inf["xung_dot"] else "")
              + f" -> {sp}_*.png", flush=True)
        lech = [d_ for d_ in duong if d_["goc"] is None]
        if lech:
            print(f"    {len(lech)} duong chia khong doi duoc sang toa do vo (sat mep / ngoai doan truc): van dung"
                  f" cho anh khung nay, nhung khong goi y sang khung khac")


# ---------------------------------------------------------------- chay
def mo(s, cam):
    r = next((r for r in c._doc_csv(c.CHIA_TAP) if (r["qua"], r["dkey"]) == (s["sid"], s["dkey"])), None)
    if r and r["tap"] == "kiem_tra":
        raise SystemExit(f"{s['sid']} {s['dkey']} thuoc TAP KIEM TRA CUOI (chia_tap.csv) -> khong to nhan qua nay")
    if not os.path.isdir(c.thu_muc(s, cam)):
        raise FileNotFoundError(f"khong thay {c.thu_muc(s, cam)}: cam o DurianScan (hoac dat DURIAN_ROOT)")
    if c.ten(s, cam) not in c.ds_cache():
        print(f"  {c.ten(s, cam)}: chua co cache hinh hoc -> tinh truoc (~1 phut)...", flush=True)
        import hinh_hoc
        hinh_hoc.tinh(s, cam)
    lq = c.LanQuet(s, cam)
    return ToVung(lq, s)


def s_tu_dong(r):
    return dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"], key=c.tn.gt_key(r["qua"]),
                gt=int(r["GT"]), gt_nho=int(r["hoc_nho"]))


def chay_danh_sach(tu=1, dot=None):
    import chia_tap
    rows = c._doc_csv(chia_tap.DS_GAN)
    if not rows:
        raise SystemExit("chua co danh sach: chay python chia_tap.py truoc")
    if not os.path.isdir(c.tn.ROOT):
        raise SystemExit(f"khong thay {c.tn.ROOT}: cam o DurianScan (hoac dat bien moi truong DURIAN_ROOT)")
    todo = [r for r in rows if not r["da_gan"] and int(r["stt"]) >= tu and (dot is None or r["dot"] == str(dot))]
    print(f"con {len(todo)} lan quet can to (tong {len(rows)})")
    nxt = {}

    def nap(r):
        try:
            nxt[r["stt"]] = mo(s_tu_dong(r), r["cam"])
        except Exception as e:
            nxt[r["stt"]] = e

    th = None
    for i, r in enumerate(todo):
        if th is not None:
            th.join()
        else:
            nap(r)
        tv = nxt.pop(r["stt"])
        if isinstance(tv, Exception):
            print(f"  [{r['stt']}] {r['qua']}: LOI {type(tv).__name__}: {tv} -> bo qua", flush=True)
            th = None
            continue
        th = None
        if i + 1 < len(todo):                            # nap san lan quet sau trong luc dang to
            th = threading.Thread(target=nap, args=(todo[i + 1],), daemon=True)
            th.start()
        kq = tv.chay(ds=f"{r['stt']}/{len(rows)}")
        if kq in ("xong", "loai"):
            rows = c._doc_csv(chia_tap.DS_GAN)
            for q in rows:
                if q["stt"] == r["stt"]:
                    q["da_gan"] = (f"xong {time.strftime('%d/%m %H:%M')}: {len(tv.d['khung'])} khung, hoc "
                                   f"{','.join(map(str, tv.hoc_da_thay()))}" if kq == "xong" else "loai")
            c.ghi_csv(chia_tap.DS_GAN, rows)
            if kq == "loai":
                c.ghi_bo_qua(r["qua"], r["ngay"], r["phien"], "loai khi to vung (nguoi gan)")
        if kq == "thoat":
            break
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qua", nargs="?")
    ap.add_argument("--ngay")
    ap.add_argument("--phien")
    ap.add_argument("--cam", choices=c.CAMS, default="CAM_TREN")
    ap.add_argument("--goc", type=float)
    ap.add_argument("--vong", type=int, default=1)
    ap.add_argument("--danh-sach", action="store_true")
    ap.add_argument("--tu", type=int, default=1)
    ap.add_argument("--dot", type=int)
    a = ap.parse_args()
    if a.danh_sach:
        chay_danh_sach(a.tu, a.dot)
        return
    if not a.qua:
        ap.error("can ma qua hoac --danh-sach")
    s = c.tim_lan_quet(a.qua, a.ngay, a.phien)
    try:
        tv = mo(s, a.cam)
    except FileNotFoundError as e:
        raise SystemExit(str(e))
    tv.chay(goc=a.goc, vong=a.vong)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
