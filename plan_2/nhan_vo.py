"""NHAN HOC CUA 1 LAN QUET: da giac khoanh tung hoc tren cac khung video + ban do vo qua de xem / giu so hoc.

Nguoi khoanh da giac quanh 1 hoc o 1 khung roi tich so hoc. Moi khung co LOP NHAN PIXEL RIENG = chi cac thao tac
ve tren chinh khung do -> chinh xac tung pixel; "khung train" la khung nguoi da khoanh DU cac hoc nhin thay
(6 khung / qua, moi 60 do) va chi cac khung nay duoc xuat de train.

Ban do vo (hang doc truc x goc 0.5 do) ghep cac khung theo luat "khung nhin thang nhat thang" chi de XEM: to mau
goi y khi tua video, % phu, giu so hoc thong nhat giua cac khung. Phep chieu vo <-> anh lech ~13 px o 10 do,
~31 px o 30 do (do_moc.py, 2026-11-18) -> KHONG dung nhan chieu de train.

Luu: outputs/nhan_vo/<qua>_<ngay>_<cam>.json = danh sach THAO TAC (chay lai theo thu tu):
  khoanh {so 1..9 | 0 = khong chac, de, pts (da giac, px 960x720)}: mac dinh chi lay pixel CHUA co hoc cua khung
          do (khoanh chong len hoc khac -> tu cat theo mep hoc do); de = true -> de len
  tay    {pts, r}: net co xoa nhan cua khung do      muc / xoa_muc {pts, r}: net co muc (xoa muc khi xuat)
  doi_so {tu, sang}: doi so hoc o MOI khung (sang 0 = xoa hoc)      bo {muc_tieu}: bo 1 thao tac cu
  lep    {so, lep}: danh dau / bo danh dau hoc so la HOC LEP (khong co mui). Vo van khoanh het cac hoc nhin thay;
         GT (sheet) chi dem hoc co mui -> so hoc co mui = so hoc thay - so hoc lep. doi_so mang dau lep theo.
Moi thao tac ghi khung ve ("vi" -> theta, vong, ru, rd trong d["khung"]) de chieu lai duoc khong can video.
d["khung_train"]: khung train + anh 960x720 luu o outputs/nhan_vo/khung/ (xuat du lieu khong can o du lieu).
"""
import os
import shutil
import time

import cv2
import numpy as np

import chung as c
from chung import wrap180
from dem_ghep import f_of_phi

NHAN_VO = c.NHAN_VO
DA = 0.5                     # do / o vo (nhan)
NA = int(round(360 / DA))
KM, DAM = 4, 0.25            # luoi muc: 4 o / hang, 0.25 do
NAM = int(round(360 / DAM))
PHI_VE = 60.0                # phan da giac duoc dua len ban do vo (|phi| < PHI_VE; sat mep goc kem chinh xac)
PHI_HIEN = 75.0              # phan anh duoc to mau goi y (chieu tu vo) khi xem
PHU_KHUNG = 0.95             # khung train can khoanh >= 95% phan qua (mat na mau) cua khung (khe hep giua hoc = da phu)
GOC_TRAIN = (0, 60, 120, 180, 240, 300)
CUA_SO_TRAIN = 30.0          # moi khung train "phu" +-30 do quanh goc cua no (6 khung -> du 360 do)
BO = 255                     # khong chac
DAI = (0.1, 0.9)             # dai hang tinh % phu vo (2 dau qua kho nhin)
LOAI = ("khoanh", "tay", "muc", "xoa_muc", "doi_so", "bo", "lep")
LOAI_VE = ("khoanh", "tay", "muc", "xoa_muc")


# ---------------------------------------------------------------- hinh hoc vo <-> anh (hang so thuc)
def vo_ve_anh(hh, jf, psi, theta, ru, rd, mep=2.0):
    """Diem vo (hang jf so thuc, goc psi do) -> (x, y) tren anh 960x720 o frame goc theta, nhin_thay, phi.
    Giong rv.chieu_ranh nhung nhan hang le va mang bat ky (phep nguoc cua HinhHoc.ve_vo)."""
    jf = np.asarray(jf, np.float64)
    n = hh.n_rows
    j = np.clip(np.round(jf), 0, n - 1).astype(np.int64)
    u = np.interp(jf, np.arange(n, dtype=np.float64), hh.geo.u_cols)
    ph = hh.sigma * wrap180(np.asarray(psi, np.float64) - theta)
    lim = np.where(ph > 0, hh.phi_dn[j], hh.phi_up[j])                  # goc mep cua MAT VO (chung.K_VO)
    R = np.where(ph > 0, rd[j] * hh.s_dn[j], ru[j] * hh.s_up[j])         # ru / rd = ban kinh bong -> mat vo
    with np.errstate(invalid="ignore"):
        vis = (np.abs(ph) < lim - mep) & np.isfinite(R)
        d = R * f_of_phi(np.clip(ph, -lim, lim), np.cos(np.radians(lim)))
    x, y = hh.geo.to_xy(u, d)
    return x, y, vis, ph


def mang(x):
    return np.array([np.nan if v is None else v for v in x], np.float64)


def r2(a):
    return [None if not np.isfinite(v) else round(float(v), 2) for v in a]


def to_net(m, pts, r, v=1):
    """Net co (pts px, ban kinh r) len mask uint8 (giong to_vung.to_muc)."""
    p = np.round(np.asarray(pts, np.float64)).astype(np.int32).reshape(-1, 2)
    for i in range(len(p)):
        cv2.circle(m, (int(p[i, 0]), int(p[i, 1])), max(1, int(round(r))), v, -1)
        if i:
            cv2.line(m, (int(p[i - 1, 0]), int(p[i - 1, 1])), (int(p[i, 0]), int(p[i, 1])), v, max(1, int(round(2 * r))))


def ve_thao_tac(op, buoc=1):
    """Mask pixel (720/buoc x 960/buoc, bool) cua 1 thao tac ve tren khung cua no."""
    m = np.zeros((c.WH // buoc, c.WW // buoc), np.uint8)
    pts = np.asarray(op["pts"], np.float64) / buoc
    if op["loai"] == "khoanh":
        cv2.fillPoly(m, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], 1)
    else:
        to_net(m, pts, op["r"] / buoc)
    return m > 0


def goc_lech(a, b):
    return np.abs(wrap180(np.asarray(a, np.float64) - b))


KHE_HEP = 40.0   # px (960x720): khe chua gan giua 2 hoc khac so rong toi day duoc tinh la "da phu" khi do % khoanh


def lap_khe(lab, F, buoc=1, hep=KHE_HEP, rong=2 * KHE_HEP):
    """Khe chua gan giua 2 hoc KHAC so (dai rang toi nguoi gan de trong - KHONG can khoanh). Voi moi pixel qua chua
    gan: d1 = khoang cach toi hoc gan nhat, d2 = toi hoc khac so gan nhat. d1 + d2 <= hep -> "khe hep" (gan theo hoc
    gan nhat); hep < d1 + d2 <= rong -> "khe rong". Chi dung de tinh % khoanh (khe hep coi nhu da phu); nhan xuat
    giu dung da giac da ve. -> (lab da lap, mask khe hep, mask khe rong)."""
    from scipy.ndimage import distance_transform_edt
    hoc = [int(v) for v in np.unique(lab) if 1 <= v <= 9]
    trong = F & (lab == 0)
    rong0 = np.zeros(lab.shape, bool)
    if len(hoc) < 2 or not trong.any():
        return lab, rong0, rong0
    D = np.stack([distance_transform_edt(lab != k) for k in hoc]) * buoc
    o = np.argsort(D, axis=0)[:2]
    d1 = np.take_along_axis(D, o[:1], 0)[0]
    d2 = np.take_along_axis(D, o[1:2], 0)[0]
    w = d1 + d2
    lap = trong & (w <= hep)
    khe = trong & (w > hep) & (w <= rong)
    out = lab.copy()
    out[lap] = np.asarray(hoc, np.uint8)[o[0]][lap]
    return out, lap, khe


# ---------------------------------------------------------------- 2 camera (dong_bo.py)
# Nhan that danh so dung o ca 2 camera chi khop 74-82 % (N1V10C3, N1V11C1, N1V11C2 27/08: sai so phep chieu o mep hoc);
# lech 1 hoc hoac doi cho 2 so thi < 50 %.
KHOP_CHEO_MIN = 0.65


def doc_dong_bo():
    """{(qua, dkey): dong dong_bo.csv}: delta (psi_DUOI = psi_TREN + delta), nguon, hang hop le 2 camera."""
    return {(r["qua"], r["dkey"]): r for r in c._doc_csv(os.path.join(c.OUT, "dong_bo.csv")) if r.get("delta")}


def cam_kia(cam):
    return "CAM_DUOI" if cam == "CAM_TREN" else "CAM_TREN"


def ban_do_cheo(L_kia, n_nay, cam_nay, db):
    """Ban do vo cua camera kia -> luoi vo (n_nay x NA) cua camera nay theo dong bo db (1 dong dong_bo.csv).
    Goc: psi_DUOI = psi_TREN + delta. Hang: vi tri chuan hoa trong doan hang DEM hop le, chieu doc truc lat
    nguoc giua 2 camera (plan_1 FLIP_AX). Hang ngoai doan hop le -> 0 (khong biet)."""
    delta = float(db["delta"])
    if cam_nay == "CAM_TREN":
        h0, h1, k0, k1, dich = int(db["hang_T0"]), int(db["hang_T1"]), int(db["hang_D0"]), int(db["hang_D1"]), delta
    else:
        h0, h1, k0, k1, dich = int(db["hang_D0"]), int(db["hang_D1"]), int(db["hang_T0"]), int(db["hang_T1"]), -delta
    j = np.arange(n_nay, dtype=np.float64)
    u = (j - h0) / max(1, h1 - h0)
    jk = np.round(k0 + (1.0 - u) * (k1 - k0)).astype(np.int64)
    trong = (u >= 0) & (u <= 1) & (jk >= 0) & (jk < L_kia.shape[0])
    a = (np.arange(NA) + 0.5) * DA + dich                       # goc cua o (camera nay) trong he goc camera kia
    ak = (np.floor(a / DA).astype(np.int64)) % NA
    out = np.zeros((n_nay, NA), np.uint8)
    out[trong] = L_kia[jk[trong]][:, ak]
    return out


def so_sanh_cheo(L, L_cheo, n, o_min=200):
    """Khop giua ban do vo camera nay (L) va ban do camera kia da doi sang (L_cheo), dai hang giua, chi tren
    phan vo CA HAI camera deu da gan so hoc.
    -> (ti le o cung so, so o so sanh, [(so nay, so kia chiem da so o cho do, ti le)] cho cac hoc khac so)."""
    j0, j1 = int(DAI[0] * n), max(int(DAI[0] * n) + 1, int(DAI[1] * n))
    A, B = L[j0:j1], L_cheo[j0:j1]
    hoc = lambda X: (X >= 1) & (X <= 9)
    m = hoc(A) & hoc(B)
    khop = float((A[m] == B[m]).mean()) if m.any() else None
    sai = []
    for so in range(1, 10):
        b = B[m & (A == so)]
        if len(b) < o_min:
            continue
        sk = int(np.bincount(b, minlength=10).argmax())
        tl = float((b == sk).mean())
        if sk != so and tl >= 0.5:
            sai.append((so, sk, round(tl, 2)))
    return khop, int(m.sum()), sai


# ---------------------------------------------------------------- 1 lan quet
class NhanVo:
    def __init__(self, hh, s, cam, thu_muc=None):
        """hh: HinhHoc / LanQuet cua lan quet; s: dict(sid, ngay, phien, dkey, [gt, gt_nho])."""
        self.hh, self.s, self.cam = hh, s, cam
        self.name = c.ten(s, cam)
        self.dir = thu_muc or NHAN_VO
        self.kdir = os.path.join(self.dir, "khung")
        self.p = os.path.join(self.dir, self.name + ".json")
        self.d = c.doc_json(self.p) or dict(sid=s["sid"], ngay=s["ngay"], phien=s["phien"], dkey=s["dkey"], cam=cam,
                                            phien_ban=2, khung={}, thao_tac=[], lam_lai=[], trang_thai="", khung_train=[])
        self.d.setdefault("khung_train", [])
        self.d.pop("khung_xuat", None)
        self.cap_nhat_goc()
        n = hh.n_rows
        self.n = n
        jj, aa = np.meshgrid(np.arange(n, dtype=np.float64), (np.arange(NA) + 0.5) * DA, indexing="ij")
        self._o = (jj.ravel(), aa.ravel())
        ji, ai = np.meshgrid(np.arange(KM * n, dtype=np.float64) / KM, (np.arange(NAM) + 0.5) * DAM, indexing="ij")
        self._om = (ji.ravel(), ai.ravel())
        self._mask = {}
        self._can = {}               # vi -> vung can khoanh (bool 720x960) cua khung train
        self.v = 0
        self.ghep()

    # ---------------------------------------------- khung ve
    def cap_nhat_goc(self):
        """Goc moi khung da to = goc quay that theo chi so khung video (goc_quay.py). Da giac la pixel nen khong doi;
        chi doi so goc / vong. File nhan goc (goc cu) duoc sao luu 1 lan o sao_luu_goc_cu/."""
        if self.hh.goc is None or not self.d["khung"]:
            return
        if any("theta_cu" not in k for k in self.d["khung"].values()) and os.path.exists(self.p):
            p = os.path.join(self.dir, "sao_luu_goc_cu", self.name + ".json")
            if not os.path.exists(p):
                os.makedirs(os.path.dirname(p), exist_ok=True)
                shutil.copy2(self.p, p)
        th = self.hh.goc[1]

        def goc(vi):
            x = float(th[min(int(vi), len(th) - 1)])
            return round(x % 360.0, 3) % 360.0, min(2, 1 + int(x // 360.0))
        for vi, k in self.d["khung"].items():
            k.setdefault("theta_cu", k["theta"])
            k["theta"], k["vong"] = goc(vi)
        for e in self.d["khung_train"]:
            e["theta"], e["vong"] = goc(e["vi"])
        self.d["khung_train"].sort(key=lambda e: (e["vong"], e["theta"]))
        for op in self.d["thao_tac"] + self.d["lam_lai"]:
            if "vi" in op:
                op["goc"] = round(goc(op["vi"])[0], 1)

    def them_khung(self, f):
        """Ghi khung (frame cua LanQuet) vao d["khung"] -> khoa "vi"."""
        k = str(int(f["fi"]))
        if k not in self.d["khung"]:
            self.d["khung"][k] = dict(theta=round(float(f["theta"]), 3), vong=int(f["vong"]), ru=r2(f["ru"]), rd=r2(f["rd"]))
            if self.hh.goc is not None:
                self.d["khung"][k]["theta_cu"] = None             # khung moi: ve theo goc that
        return k

    def _khung(self, vi):
        k = self.d["khung"][str(vi)]
        return k["theta"], mang(k["ru"]), mang(k["rd"])

    def song(self):
        """Cac thao tac con hieu luc (khong bi 'bo'), theo thu tu."""
        bo = {op["muc_tieu"] for op in self.d["thao_tac"] if op["loai"] == "bo"}
        return [op for op in self.d["thao_tac"] if op["loai"] != "bo" and op["id"] not in bo]

    # ---------------------------------------------- lop pixel rieng cua 1 khung (chinh xac, dung de train)
    def lop_khung(self, vi, buoc=1, ops=None):
        """Nhan pixel cua khung vi chi tu cac thao tac ve TREN khung do: lab (0 chua gan, 1..9, 255 khong chac),
        muc (bool). doi_so ap dung cho moi khung theo dung thu tu."""
        vi = int(vi)
        lab = np.zeros((c.WH // buoc, c.WW // buoc), np.uint8)
        muc = np.zeros(lab.shape, bool)
        for op in (self.song() if ops is None else ops):
            if op["loai"] == "doi_so":
                lab[lab == op["tu"]] = op["sang"]
                continue
            if op.get("vi") != vi:
                continue
            m = ve_thao_tac(op, buoc)
            if op["loai"] == "khoanh":
                val = op["so"] if op["so"] > 0 else BO
                lab[m if op.get("de") else (m & (lab == 0))] = val
            elif op["loai"] == "tay":
                lab[m] = 0
            elif op["loai"] == "muc":
                muc |= m
            elif op["loai"] == "xoa_muc":
                muc &= ~m
        return lab, muc

    def hoc_lep(self, ops=None):
        """So cac hoc danh dau LEP (khong co mui), chay lai theo thu tu; doi_so mang dau lep sang so moi."""
        lep = set()
        for op in (self.song() if ops is None else ops):
            if op["loai"] == "lep":
                (lep.add if op["lep"] else lep.discard)(op["so"])
            elif op["loai"] == "doi_so" and op["tu"] in lep:
                lep.discard(op["tu"])
                if 1 <= op["sang"] <= 9:
                    lep.add(op["sang"])
        return sorted(lep)

    def co_lop(self, vi):
        return any(op.get("vi") == int(vi) for op in self.song() if op["loai"] in LOAI_VE)

    # ---------------------------------------------- thao tac -> o vo (de xem)
    def _o_cua(self, op):
        """Chi so phang cac o (luoi nhan hoac luoi muc) ma thao tac phu."""
        if op["id"] in self._mask:
            return self._mask[op["id"]]
        theta, ru, rd = self._khung(op["vi"])
        m = ve_thao_tac(op, 1)
        jf, psi = self._om if op["loai"] in ("muc", "xoa_muc") else self._o
        ph = self.hh.sigma * wrap180(psi - theta)
        gan = np.flatnonzero(np.abs(ph) < (85.0 if op["loai"] in ("muc", "xoa_muc") else PHI_VE))
        x, y, vis, _ = vo_ve_anh(self.hh, jf[gan], psi[gan], theta, ru, rd)
        xi, yi = np.round(x).astype(np.int64), np.round(y).astype(np.int64)
        ok = vis & (xi >= 0) & (xi < c.WW) & (yi >= 0) & (yi < c.WH)
        ok[ok] = m[yi[ok], xi[ok]]
        idx = gan[ok].astype(np.int32)
        self._mask[op["id"]] = idx
        return idx

    def ghep(self):
        """Ban do vo de XEM: moi khung co 1 lop tren vo (thao tac cua khung do theo thu tu); moi o lay nhan cua
        khung nhin o do THANG NHAT (|psi - theta| nho nhat). Muc: hop cac net theo thu tu."""
        ops = self.song()
        psi_o = self._o[1]
        L = np.zeros(self.n * NA, np.uint8)
        best = np.full(self.n * NA, np.inf)
        I = np.zeros(self.n * KM * NAM, bool)
        vis = []
        for op in ops:
            if op["loai"] in ("khoanh", "tay") and op["vi"] not in vis:
                vis.append(op["vi"])
        for vi in vis:
            Lf = np.zeros(self.n * NA, np.uint8)
            for op in ops:
                if op["loai"] == "doi_so":
                    Lf[Lf == op["tu"]] = op["sang"]
                    continue
                if op.get("vi") != vi or op["loai"] not in ("khoanh", "tay"):
                    continue
                idx = self._o_cua(op)
                if op["loai"] == "tay":
                    Lf[idx] = 0
                    continue
                val = op["so"] if op["so"] > 0 else BO
                Lf[idx if op.get("de") else idx[Lf[idx] == 0]] = val
            dist = goc_lech(psi_o, self._khung(vi)[0])
            tot = (Lf != 0) & (dist < best)
            L[tot] = Lf[tot]
            best[tot] = dist[tot]
        for op in ops:
            if op["loai"] in ("muc", "xoa_muc"):
                I[self._o_cua(op)] = op["loai"] == "muc"
        self.L = L.reshape(self.n, NA)
        self.I = I.reshape(self.n * KM, NAM)
        self.v += 1

    # ---------------------------------------------- sua
    def them(self, loai, f=None, **kw):
        assert loai in LOAI, loai
        op = dict(id=1 + max([o["id"] for o in self.d["thao_tac"] + self.d["lam_lai"]] or [0]), loai=loai,
                  luc=time.strftime("%Y-%m-%d %H:%M:%S"))
        if f is not None:
            op["vi"] = int(self.them_khung(f))
            op["goc"] = round(float(f["theta"]), 1)
        if "pts" in kw:
            kw["pts"] = [[round(float(x), 1), round(float(y), 1)] for x, y in kw["pts"]]
        op.update(kw)
        self.d["thao_tac"].append(op)
        self.d["lam_lai"] = []
        self._sau_sua(op)
        return op

    def hoan_tac(self):
        if not self.d["thao_tac"]:
            return False
        self.d["lam_lai"].append(self.d["thao_tac"].pop())
        self._sau_sua(self.d["lam_lai"][-1])
        return True

    def lam_lai(self):
        if not self.d["lam_lai"]:
            return False
        self.d["thao_tac"].append(self.d["lam_lai"].pop())
        self._sau_sua(self.d["thao_tac"][-1])
        return True

    def _sau_sua(self, op=None):
        if op is None or op["loai"] != "lep":        # danh dau lep khong doi pixel -> khong can ghep / tinh lai khung train (~3 s)
            self.ghep()
            self.cap_nhat_train()
        self.luu()

    def luu(self):
        tk = self.thong_ke()
        self.d["tom_tat"] = dict(phu=tk["phu"], so_hoc=tk["so_hoc"], hoc=[h["so"] for h in tk["hoc"]],
                                 so_khung_train=len(self.d["khung_train"]), hoc_train=tk["hoc_train"], hoc_lep=tk["hoc_lep"],
                                 luc=time.strftime("%Y-%m-%d %H:%M:%S"))
        os.makedirs(self.dir, exist_ok=True)
        c.ghi_json(self.p, self.d)

    # ---------------------------------------------- khung train
    def vung_can(self, theta, ru, rd, img960, buoc=1):
        """Vung can khoanh cua 1 khung = ca qua (mat na mau, 720/buoc x 960/buoc). Nhan train la pixel cua chinh
        khung nen khong bi gioi han boi doan truc / goc nhin cua hinh hoc vo."""
        return c.mat_na_qua(img960 if buoc == 1 else cv2.resize(img960, (c.WW // buoc, c.WH // buoc),
                                                                    interpolation=cv2.INTER_AREA))

    def danh_gia_khung(self, vi, can):
        """(% qua da khoanh - khe hep giua 2 hoc coi nhu da phu; cac hoc)."""
        lab, _ = self.lop_khung(vi, buoc=1)
        lab, _, _ = lap_khe(lab, can)
        phu = float(((lab != 0) & can).sum() / max(1, can.sum()))
        hoc = sorted({int(v) for v in np.unique(lab[can]) if 1 <= v <= 9})
        return round(phu, 4), hoc

    def anh_train(self, vi):
        e = next((k for k in self.d["khung_train"] if k["vi"] == int(vi)), None)
        return os.path.join(self.kdir, e["ten"] + ".jpg") if e else None

    def _can_train(self, e):
        if e["vi"] not in self._can:
            img = cv2.imread(os.path.join(self.kdir, e["ten"] + ".jpg"))
            if img is None:
                return None
            self._can[e["vi"]] = self.vung_can(e["theta"], mang(e["ru"]), mang(e["rd"]), img)
        return self._can[e["vi"]]

    def danh_dau_train(self, f, xac_nhan=False):
        """Danh dau khung f (frame LanQuet) la khung train. Chua khoanh du -> can xac_nhan. Luu anh 960x720."""
        img = cv2.imdecode(f["jpg"], cv2.IMREAD_COLOR)
        vi = int(self.them_khung(f))
        can = self.vung_can(f["theta"], f["ru"], f["rd"], img)
        phu, hoc = self.danh_gia_khung(vi, can)
        if phu < PHU_KHUNG and not xac_nhan:
            return dict(can_xac_nhan=True, phu=phu, hoc=hoc,
                        ly_do=[f"khung này mới khoanh {100 * phu:.0f}% phần quả (cần ≥ {100 * PHU_KHUNG:.0f}%)"])
        cu = next((k for k in self.d["khung_train"] if k["vi"] == vi), None)
        ten = cu["ten"] if cu else f"{self.name}_f{vi:05d}"       # ten theo khung video (goc co the duoc do lai)
        os.makedirs(self.kdir, exist_ok=True)
        with open(os.path.join(self.kdir, ten + ".jpg"), "wb") as fh:
            fh.write(f["jpg"].tobytes())
        e = dict(vi=vi, ten=ten, theta=round(float(f["theta"]), 3), vong=int(f["vong"]), ru=r2(f["ru"]), rd=r2(f["rd"]),
                 phu=phu, hoc=hoc, luc=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.d["khung_train"] = sorted([k for k in self.d["khung_train"] if k["vi"] != vi] + [e],
                                       key=lambda k: (k["vong"], k["theta"]))
        self._can[vi] = can
        self.luu()
        return dict(ok=True, khung=e)

    def bo_train(self, vi):
        e = next((k for k in self.d["khung_train"] if k["vi"] == int(vi)), None)
        if e is None:
            return False
        self.d["khung_train"] = [k for k in self.d["khung_train"] if k["vi"] != int(vi)]
        if not any(k["ten"] == e["ten"] for k in self.d["khung_train"]):
            p = os.path.join(self.kdir, e["ten"] + ".jpg")
            if os.path.exists(p):
                os.remove(p)
        self._can.pop(int(vi), None)
        self.luu()
        return True

    def cap_nhat_train(self):
        """Tinh lai % khoanh / hoc cua cac khung train sau khi nhan doi."""
        for e in self.d["khung_train"]:
            can = self._can_train(e)
            if can is not None:
                e["phu"], e["hoc"] = self.danh_gia_khung(e["vi"], can)

    def phu_train(self):
        """Mang 180 o (2 do): goc vo nao nam trong +-CUA_SO_TRAIN cua 1 khung train."""
        a = np.arange(180) * 2.0 + 1.0
        cov = np.zeros(180, bool)
        for e in self.d["khung_train"]:
            cov |= goc_lech(a, e["theta"]) <= CUA_SO_TRAIN
        return cov

    def goc_goi_y(self):
        """Goc nen to them: chua co khung nao -> 0, 60..300; roi -> chia deu cac khoang vo chua duoc khung train phu."""
        if not self.d["khung_train"]:
            return list(GOC_TRAIN)
        ho = ~self.phu_train()
        if ho.mean() < 0.05:                                  # phu >= 95 %: du
            return []
        k0 = int(np.argmin(ho))                               # o da phu -> bat dau dem tu do
        out, i = [], 0
        x = np.r_[np.roll(ho, -k0), False]
        while i < 180:
            if x[i]:
                j = i
                while x[j]:
                    j += 1
                dai = 2.0 * (j - i)
                if dai >= 6:
                    k = int(np.ceil(dai / (2 * CUA_SO_TRAIN)))
                    out += [int(round(2.0 * (i + k0) + dai * (m + 0.5) / k)) % 360 for m in range(k)]
                i = j
            i += 1
        return sorted(out)

    # ---------------------------------------------- vo -> anh (goi y)
    def anh_nhan(self, theta, ru, rd, buoc=2, phi_max=PHI_HIEN, L=None, I=None):
        """Nhan CHIEU tu ban do vo len anh (H/buoc x W/buoc) - chi de xem: lab (0 / 1..9 / 255), muc (bool), trong
        (bool: |phi| < phi_max, khong sat mep), J, PSI. L/I: ban chup (ve o thread khac)."""
        L = self.L if L is None else L
        I = self.I if I is None else I
        J, PSI, PH, GAN = self.hh.ban_do_vo(theta, ru, rd, buoc=buoc)
        with np.errstate(invalid="ignore"):
            trong = ~GAN & (np.abs(PH) < phi_max)
        j = np.clip(np.round(np.nan_to_num(J)), 0, self.n - 1).astype(np.int64)
        a = (np.nan_to_num(PSI) / DA).astype(np.int64) % NA
        lab = np.where(trong, L[j, a], 0).astype(np.uint8)
        jm = np.clip(np.round(np.nan_to_num(J) * KM), 0, self.n * KM - 1).astype(np.int64)
        am = (np.nan_to_num(PSI) / DAM).astype(np.int64) % NAM
        with np.errstate(invalid="ignore"):
            muc = ~GAN & (np.abs(PH) < 88) & I[jm, am]
        return lab, muc, trong, J, PSI

    def tai(self, vi, theta, ru, rd, x, y):
        """So hoc tai pixel (x, y) 960x720 cua khung vi: lop rieng cua khung truoc, khong co thi ban do vo."""
        lab, _ = self.lop_khung(vi, buoc=1)
        xi, yi = int(np.clip(round(x), 0, c.WW - 1)), int(np.clip(round(y), 0, c.WH - 1))
        if lab[yi, xi]:
            return dict(so=int(lab[yi, xi]), nguon="khung")
        jf, psi, ph, gan = self.hh.ve_vo(np.array([x]), np.array([y]), theta, ru, rd)
        if gan[0]:
            return dict(so=None, nguon=None)
        j = int(np.clip(np.round(jf[0]), 0, self.n - 1))
        return dict(so=int(self.L[j, int(psi[0] / DA) % NA]), nguon="vo")

    # ---------------------------------------------- thong ke
    def thong_ke(self):
        j0, j1 = int(DAI[0] * self.n), max(int(DAI[0] * self.n) + 1, int(DAI[1] * self.n))
        B = self.L[j0:j1]
        phu_goc = (B != 0).mean(0)                                    # NA o
        ops = self.song()
        lep = self.hoc_lep(ops)
        hoc = []
        for so in range(1, 10):
            n = int((B == so).sum())
            if n:
                hoc.append(dict(so=so, do=round(n / B.shape[0] * DA, 1), lep=so in lep,
                                lan=sum(1 for op in ops if op["loai"] == "khoanh" and op["so"] == so)))
        kt = self.d["khung_train"]
        hoc_train = sorted({h for e in kt for h in e["hoc"]})
        return dict(phu=round(float((B != 0).mean()), 4), khong_chac=round(float((B == BO).mean()), 4),
                    phu_goc=np.round(phu_goc.reshape(-1, 4).mean(1), 3).tolist(),   # 180 o 2 do
                    hoc=hoc, so_hoc=len(hoc), co_muc=bool(self.I.any()),
                    so_thao_tac=len(ops), lam_lai=len(self.d["lam_lai"]),
                    khung_train=[dict(vi=e["vi"], theta=e["theta"], vong=e["vong"], phu=e["phu"], hoc=e["hoc"]) for e in kt],
                    hoc_train=hoc_train, hoc_lep=lep, co_mui_train=len([h for h in hoc_train if h not in lep]),
                    phu_train=round(float(self.phu_train().mean()), 3), goc_goi_y=self.goc_goi_y())

    def kiem_xong(self):
        """Danh sach ly do "chua du" (rong = du)."""
        tk = self.thong_ke()
        thieu = []
        if not tk["khung_train"]:
            thieu.append("chưa có khung train nào")
        elif tk["phu_train"] < 0.95:
            thieu.append("còn thiếu khung train quanh góc " + ", ".join(f"{g}°" for g in tk["goc_goi_y"]) +
                         f" (các khung train mới phủ {100 * tk['phu_train']:.0f}% vòng quả)")
        it = [e for e in tk["khung_train"] if e["phu"] < PHU_KHUNG]
        if it:
            thieu.append("khung train khoanh chưa đủ: " + ", ".join(f"{e['theta']:.0f}° ({100 * e['phu']:.0f}%)" for e in it))
        gt = self.s.get("gt")
        if gt and tk["co_mui_train"] != gt:
            n, nl = len(tk["hoc_train"]), len(tk["hoc_train"]) - tk["co_mui_train"]
            thieu.append(f"các khung train thấy {n} hộc" + (f" ({nl} lép → {tk['co_mui_train']} có múi)" if nl else "") +
                         f", GT = {gt} hộc có múi" + (" — nếu có hộc lép, chọn hộc đó rồi bấm «Hộc lép»" if tk["co_mui_train"] > gt else ""))
        return thieu

    def ban_do_vo_mau(self, mau):
        """Anh BGR ban do vo (hang x NA) de xem: mau[so] cho 1..9, xam cho khong chac, trang cho chua gan."""
        img = np.full((self.n, NA, 3), 245, np.uint8)
        for so in range(1, 10):
            img[self.L == so] = mau[so - 1]
        img[self.L == BO] = (120, 120, 120)
        img[self.I.reshape(self.n, KM, NA, NAM // NA).any(axis=(1, 3))] = (255, 0, 255)
        return img
