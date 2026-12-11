"""WEB GAN NHAN HOC tren video (chay tren laptop, mo bang trinh duyet): khoanh da giac tung hoc, nhan gan len vo qua.

  python web_to_vung.py [--cong 5000] [--khong-mo]      -> http://127.0.0.1:5000

Server doc video tu o DurianScan (nhu to_vung.py), giu toi da 2 lan quet trong RAM (dang to + nap san lan sau).
Nhan luu sau moi thao tac o outputs/nhan_vo/<ten>.json (nhan_vo.py). Danh dau "khung train" (khoanh du cac hoc nhin
thay, ~6 khung / qua moi 60 do) -> luu anh khung vao outputs/nhan_vo/khung/ de xuat du lieu train ma khong can o du
lieu (xuat_du_lieu.py, nut "Xuat du lieu"). Chi khung train duoc xuat, voi nhan pixel cua chinh khung do.
"""
import argparse
import base64
import io
import os
import threading
import time
import traceback
import webbrowser

import cv2
import numpy as np
from flask import Flask, abort, jsonify, request, send_file

import chung as c
import nhan_vo as nv
from chung import rv

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
DS_GAN = os.path.join(c.OUT, "danh_sach_gan.csv")
MAU = c.bang_mau(9)                                  # BGR
MAU_RGB = [[int(v) for v in m[::-1]] for m in MAU]

TEN_CAM = {"CAM_TREN": "camera trên", "CAM_DUOI": "camera dưới"}
app = Flask(__name__, static_folder=WEB, static_url_path="/web")
LOCK = threading.RLock()
S = dict(cur=None, san={}, nap={}, loi={}, goc={}, xuat=dict(chay=False, log=[], kq=None, loi=None),
         ev_ve=threading.Event(), xem=None)


# ---------------------------------------------------------------- lan quet
class Phien:
    """1 lan quet dang mo: LanQuet (frame + hinh hoc) + NhanVo + ranh goi y plan_1."""

    def __init__(self, r):
        import to_vung
        self.r = r
        self.s = to_vung.s_tu_dong(r)
        self.cam = r["cam"]
        tv = to_vung.mo(self.s, self.cam)            # tu choi tap kiem tra, tinh cache neu thieu, nap video
        self.lq = tv.lq
        self.p1 = tv.p1
        self.nv = nv.NhanVo(self.lq, self.s, self.cam)
        self.name = self.lq.name
        self.lop = {}                                # (vong, o) -> lop mau da ma hoa (theo phien ban nhan)
        self.kia, self.L_cheo = dict(cam=nv.cam_kia(self.cam), co_nhan=False, ly_do=""), None

    def nap_kia(self):
        """Nhan cua camera kia cung lan quet (chi doc) -> ban do vo doi sang luoi camera nay (dong_bo.csv)."""
        ck = nv.cam_kia(self.cam)
        self.kia, self.L_cheo = dict(cam=ck, ten=TEN_CAM[ck], co_nhan=False, ly_do=""), None
        db = nv.doc_dong_bo().get((self.s["sid"], self.s["dkey"]))
        if db is None:
            self.kia["ly_do"] = "chưa đồng bộ 2 camera (chạy dong_bo.py)"
            return
        ten_kia = c.ten(self.s, ck)
        if not os.path.exists(os.path.join(nv.NHAN_VO, ten_kia + ".json")):
            self.kia["ly_do"] = f"{TEN_CAM[ck]} chưa có nhãn"
            return
        try:
            nk = nv.NhanVo(c.HinhHoc(ten_kia), self.s, ck)
        except Exception as e:
            self.kia["ly_do"] = f"không đọc được nhãn {TEN_CAM[ck]}: {e}"
            return
        if not (nk.L > 0).any():
            self.kia["ly_do"] = f"{TEN_CAM[ck]} chưa khoanh hộc nào"
            return
        self.L_cheo = nv.ban_do_cheo(nk.L, self.lq.n_rows, self.cam, db)
        self.kia.update(co_nhan=True, nguon=db.get("nguon", ""), dem_lech=str(db.get("dem_lech")) == "True",
                        hoc=sorted({int(v) for v in np.unique(nk.L) if 1 <= v <= 9}), hoc_lep=nk.hoc_lep())

    def tom_kia(self):
        k = dict(self.kia)
        if self.L_cheo is not None:
            khop, n, lech = nv.so_sanh_cheo(self.nv.L, self.L_cheo, self.lq.n_rows)
            k.update(khop=None if khop is None else round(khop, 3), n_o=n, lech=lech)
        return k

    def f(self, vong, o):
        f = self.lq.frames.get((int(vong) - 1, int(o)))
        if f is None:
            abort(404, "khong co khung nay")
        return f


def doc_ds():
    return c._doc_csv(DS_GAN)


def hang(stt):
    return next((r for r in doc_ds() if r["stt"] == str(stt)), None)


def nap(stt):
    """Nap lan quet (thread): S['san'][stt] = Phien, hoac S['loi'][stt] = thong bao."""
    r = hang(stt)
    S["nap"][stt] = time.time()
    try:
        p = Phien(r)
        with LOCK:
            S["san"][stt] = p
    except BaseException as e:                       # to_vung.mo dung SystemExit cho tap kiem tra
        S["loi"][stt] = f"{type(e).__name__}: {e}"
        if not isinstance(e, SystemExit):
            traceback.print_exc()
    finally:
        S["nap"].pop(stt, None)


def bat_nap(stt):
    stt = str(stt)
    if stt in S["san"] or stt in S["nap"] or (S["cur"] and S["cur"].r["stt"] == stt):
        return
    S["loi"].pop(stt, None)
    threading.Thread(target=nap, args=(stt,), daemon=True).start()


def ke_tiep(stt, dot=None):
    rows = [r for r in doc_ds() if not r["da_gan"] and (dot is None or r["dot"] == str(dot))]
    sau = [r for r in rows if int(r["stt"]) > int(stt)] or rows
    sau = [r for r in sau if r["stt"] != str(stt)]
    return sau[0]["stt"] if sau else None


def cur():
    p = S["cur"]
    if p is None:
        abort(409, "chua mo lan quet nao")
    return p


def thong_tin(p):
    lq = p.lq
    fr = sorted(lq.frames)
    return dict(stt=p.r["stt"], dot=p.r["dot"], ten=p.name, qua=p.s["sid"], ngay=p.s["ngay"], dkey=p.s["dkey"], cam=p.cam,
                gt=p.s.get("gt"), gt_nho=p.s.get("gt_nho"), fold=p.r.get("fold"), n_vong=lq.n_rev, n_hang=lq.n_rows,
                buoc=lq.buoc, goc_nguon=c.nguon_goc(p.name), khung=[[k[0] + 1, k[1], round(float(lq.frames[k]["theta"]), 1), int(lq.frames[k]["fi"])]
                                    for k in fr],
                co_goi_y=bool(p.p1), v=p.nv.v, thong_ke=p.nv.thong_ke(), mau=MAU_RGB, trang_thai=p.nv.d.get("trang_thai", ""),
                phi_ve=nv.PHI_VE, phi_hien=nv.PHI_HIEN, goc_train=list(nv.GOC_TRAIN), cua_so_train=nv.CUA_SO_TRAIN,
                phu_khung=nv.PHU_KHUNG, kia=p.tom_kia())


# ---------------------------------------------------------------- trang
@app.get("/")
def trang_chu():
    return send_file(os.path.join(WEB, "index.html"))


@app.get("/api/danh_sach")
def api_danh_sach():
    dot = request.args.get("dot")
    out = []
    for r in doc_ds():
        if dot and r["dot"] != dot:
            continue
        name = f"{r['qua']}_{r['dkey']}_{r['cam']}"
        d = c.doc_json(os.path.join(nv.NHAN_VO, name + ".json")) or {}
        tt = d.get("tom_tat", {})
        out.append(dict(stt=r["stt"], dot=r["dot"], qua=r["qua"], ngay=r["ngay"], dkey=r["dkey"], cam=r["cam"], gt=r["GT"],
                        hoc_nho=r["hoc_nho"], da_gan=r["da_gan"], trang_thai=d.get("trang_thai", ""),
                        phu=tt.get("phu"), so_hoc=tt.get("so_hoc"), so_khung_train=tt.get("so_khung_train", 0),
                        dien_san=r.get("dien_san_plan1", "")))
    return jsonify(out)


@app.post("/api/mo")
def api_mo():
    stt = str(request.json["stt"])
    if hang(stt) is None:
        abort(404, "khong co stt nay")
    with LOCK:
        if S["cur"] and S["cur"].r["stt"] == stt:
            S["cur"].nap_kia()
            return jsonify(dang_nap=False, thong_tin=thong_tin(S["cur"]))
        if stt in S["san"]:
            S["cur"] = S["san"].pop(stt)
            S["cur"].nap_kia()
            S["xem"] = None
            bao_ve_san()
            for k in list(S["san"]):                 # chi giu lan dang to + 1 lan nap san
                S["san"].pop(k)
            nxt = ke_tiep(stt, request.json.get("dot"))
            if nxt:
                bat_nap(nxt)
            return jsonify(dang_nap=False, thong_tin=thong_tin(S["cur"]))
    S["mo"] = stt
    bat_nap(stt)
    return jsonify(dang_nap=True)


@app.get("/api/trang_thai")
def api_trang_thai():
    stt = S.get("mo")
    if stt and stt in S["loi"]:
        return jsonify(dang_nap=False, loi=S["loi"][stt])
    if stt and stt in S["san"]:
        return jsonify(dang_nap=False, san_sang=stt)
    t = S["nap"].get(stt) if stt else None
    return jsonify(dang_nap=t is not None, giay=round(time.time() - t, 0) if t else 0,
                   nap_san=[k for k in S["nap"] if k != stt], da_san=list(S["san"]))


@app.get("/api/lan_quet")
def api_lan_quet():
    return jsonify(thong_tin(cur()))


@app.get("/api/anh/<ten>/<int:vong>/<int:o>.jpg")
def api_anh(ten, vong, o):
    p = cur()
    if ten != p.name:
        abort(404)
    f = p.f(vong, o)
    r = send_file(io.BytesIO(f["jpg"].tobytes()), mimetype="image/jpeg")
    r.headers["Cache-Control"] = "max-age=86400"
    return r


@app.get("/api/goc/<ten>/<int:vong>/<int:o>.jpg")
def api_goc(ten, vong, o):
    """Frame do phan giai goc (khi dung de khoanh)."""
    p = cur()
    if ten != p.name:
        abort(404)
    key = (ten, vong, o)
    if key not in S["goc"]:
        full = p.lq.doc_goc(p.f(vong, o))
        if full is None:
            abort(404, "khong doc duoc frame goc")
        S["goc"][key] = cv2.imencode(".jpg", full, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        while len(S["goc"]) > 6:
            S["goc"].pop(next(iter(S["goc"])))
    r = send_file(io.BytesIO(S["goc"][key]), mimetype="image/jpeg")
    r.headers["Cache-Control"] = "max-age=86400"
    return r


def lop_mau(p, f, buoc=2, chon=None, L=None, I=None, ops=None, Lc=None):
    """Lop mau BGRA (720/buoc x 960/buoc), vi tri so hoc (px 960x720) va thong tin khung.
    Nhan RIENG cua khung (da giac ve tren chinh khung nay, chinh xac) to dam; phan con lai to nhat mau CHIEU tu ban
    do vo (goi y gan dung, lech ~13 px o 10 do). L/I/ops: ban chup (thread ve san)."""
    vi = int(f["fi"])
    lab_v, muc_v, trong, J, PSI = p.nv.anh_nhan(f["theta"], f["ru"], f["rd"], buoc=buoc, L=L, I=I)
    lab_k, muc_k = p.nv.lop_khung(vi, buoc=buoc, ops=ops)
    h, w = lab_v.shape
    small = cv2.resize(cv2.imdecode(f["jpg"], cv2.IMREAD_COLOR), (w, h), interpolation=cv2.INTER_AREA)
    qua = c.mat_na_qua(small)
    lab_k = np.where(qua, lab_k, 0).astype(np.uint8)
    co_k = lab_k != 0
    _, lap, _ = nv.lap_khe(lab_k, qua, buoc=buoc)     # khe hep giua 2 hoc: khong ve, chi tinh la da phu
    out = np.zeros((h, w, 4), np.uint8)
    soc = (np.add.outer(np.arange(h), np.arange(w)) // 4) % 2 == 0
    for lab, m_ngoai, a_th, a_chon, a_mo in ((lab_v, ~co_k, 45, 75, 25), (lab_k, co_k, 115, 165, 60)):
        for so in range(1, 10):
            m = (lab == so) & m_ngoai
            if m.any():
                out[m] = (*MAU[so - 1], a_chon if chon == so else (a_mo if chon else a_th))
        bo = (lab == nv.BO) & m_ngoai
        out[bo & soc] = (90, 90, 90, 2 * a_th)
        out[bo & ~soc] = (200, 200, 200, a_th // 2)
    for lab, a in ((np.where(co_k, 0, lab_v), 90), (lab_k, 235)):   # vien giua 2 hoc khac nhau
        vien = np.zeros((h, w), bool)
        vien[:, 1:] |= (lab[:, 1:] != lab[:, :-1]) & (lab[:, 1:] > 0) & (lab[:, :-1] > 0)
        vien[1:, :] |= (lab[1:, :] != lab[:-1, :]) & (lab[1:, :] > 0) & (lab[:-1, :] > 0)
        out[vien] = (255, 255, 255, a)
    out[muc_v & ~muc_k] = (255, 0, 255, 60)
    out[muc_k] = (255, 0, 255, 160)
    gop = np.where(co_k, lab_k, lab_v)
    cheo = None
    if Lc is not None:                               # goi y theo camera kia: chi vien + so "~k" o cho chua co nhan
        lab_c = p.nv.anh_nhan(f["theta"], f["ru"], f["rd"], buoc=buoc, L=Lc, I=I)[0]
        cheo = np.where(qua & ~co_k & (lab_v == 0), lab_c, 0).astype(np.uint8)
        vien = np.zeros((h, w), bool)
        vien[:, 1:] |= (cheo[:, 1:] != cheo[:, :-1]) & ((cheo[:, 1:] > 0) | (cheo[:, :-1] > 0))
        vien[1:, :] |= (cheo[1:, :] != cheo[:-1, :]) & ((cheo[1:, :] > 0) | (cheo[:-1, :] > 0))
        vien &= qua & ~co_k
        net = (np.add.outer(np.arange(h), np.arange(w)) // 3) % 2 == 0
        out[vien & net] = (255, 230, 120, 210)
    nhan = []
    for so in [s for s in np.unique(gop) if 1 <= s <= 9 or s == nv.BO]:
        m = (gop == so).astype(np.uint8)
        if m.sum() < 30:
            continue
        dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
        nhan.append(dict(so=int(so) if so != nv.BO else 0, x=float(x * buoc), y=float(y * buoc), rieng=bool(co_k[y, x])))
    if cheo is not None:
        for so in [s_ for s_ in np.unique(cheo) if 1 <= s_ <= 9]:
            m = (cheo == so).astype(np.uint8)
            if m.sum() < 200:
                continue
            dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
            nhan.append(dict(so=int(so), x=float(x * buoc), y=float(y * buoc), rieng=False, cheo=True))
    rieng = dict(phu=round(float((co_k | lap).sum() / max(1, qua.sum())), 3),   # % qua da khoanh (nhu NhanVo.danh_gia_khung)
                 hoc=sorted({int(v) for v in np.unique(lab_k[qua]) if 1 <= v <= 9}),
                 train=any(e["vi"] == vi for e in p.nv.d["khung_train"]))
    return out, nhan, rieng


def ma_hoa(out, nhan, rieng, v):
    return dict(v=v, png=base64.b64encode(cv2.imencode(".png", out)[1].tobytes()).decode(), nhan=nhan, rieng=rieng)


@app.get("/api/phu/<ten>/<int:vong>/<int:o>")
def api_phu(ten, vong, o):
    p = cur()
    if ten != p.name:
        abort(404)
    chon = request.args.get("chon", type=int)
    S["xem"] = (vong, o)
    v, L, I, ops, Lc = p.nv.v, p.nv.L, p.nv.I, p.nv.song(), p.L_cheo  # ban chup (ghep() tao mang moi)
    if not chon:
        e = p.lop.get((vong, o))
        if e and e["v"] == v:
            return jsonify(e)
    out, nhan, rieng = lop_mau(p, p.f(vong, o), buoc=2, chon=chon, L=L, I=I, ops=ops, Lc=Lc)
    e = ma_hoa(out, nhan, rieng, v)
    if not chon:
        p.lop[(vong, o)] = e
    return jsonify(e)


def tho_ve_san():
    """Thread: ve san lop mau moi khung cua lan quet dang mo cho phien ban nhan hien tai (gan goc dang xem truoc)."""
    while True:
        S["ev_ve"].wait()
        S["ev_ve"].clear()
        p = S["cur"]
        if p is None:
            continue
        v, L, I, ops, Lc = p.nv.v, p.nv.L, p.nv.I, p.nv.song(), p.L_cheo
        vx, ox = S.get("xem") or (1, 0)
        nb = int(round(360 / p.lq.buoc))
        keys = sorted(p.lq.frames, key=lambda k: (k[0] != vx - 1, min(abs(k[1] - ox), nb - abs(k[1] - ox))))
        for k in keys:
            if S["ev_ve"].is_set() or S["cur"] is not p or p.nv.v != v:
                break                                   # nhan doi / doi lan quet -> lam lai tu dau
            key = (k[0] + 1, k[1])
            e = p.lop.get(key)
            if e and e["v"] == v:
                continue
            try:
                out, nhan, rieng = lop_mau(p, p.lq.frames[k], buoc=2, L=L, I=I, ops=ops, Lc=Lc)
                p.lop[key] = ma_hoa(out, nhan, rieng, v)
            except Exception:
                traceback.print_exc()
            time.sleep(0.005)                           # nhuong CPU cho yeu cau tuong tac


def bao_ve_san():
    S["ev_ve"].set()


@app.get("/api/ranh/<ten>/<int:vong>/<int:o>")
def api_ranh(ten, vong, o):
    """Ranh goi y plan_1 tai khung nay (px 960x720)."""
    p = cur()
    if ten != p.name:
        abort(404)
    f = p.f(vong, o)
    out = []
    for g in p.p1:
        pts, vis = p.lq.chieu(g, f["theta"], f["ru"], f["rd"])
        ok = vis & np.isfinite(pts).all(1)
        runs = np.split(np.arange(len(pts)), np.where(np.diff(ok.astype(int)) != 0)[0] + 1)
        for rr in runs:
            if ok[rr[0]] and len(rr) >= 4:
                out.append(np.round(pts[rr][::2], 1).tolist())
    return jsonify(out)


@app.get("/api/vo/<ten>.png")
def api_vo(ten):
    p = cur()
    if ten != p.name:
        abort(404)
    with LOCK:
        img = p.nv.ban_do_vo_mau(MAU)
        if p.L_cheo is not None:                     # bang duoi: ban do camera kia (da can), cao 1/2
            Lc = p.L_cheo
            ph = np.full((Lc.shape[0], nv.NA, 3), 245, np.uint8)
            for so in range(1, 10):
                ph[Lc == so] = MAU[so - 1]
            ph[Lc == nv.BO] = (120, 120, 120)
            ph = cv2.resize(ph, (nv.NA, max(4, Lc.shape[0] // 2)), interpolation=cv2.INTER_NEAREST)
            img = np.vstack([img, np.full((2, nv.NA, 3), 60, np.uint8), ph])
    return send_file(io.BytesIO(cv2.imencode(".png", img)[1].tobytes()), mimetype="image/png")


# ---------------------------------------------------------------- thao tac
def tra(p, **kw):
    bao_ve_san()
    return jsonify(v=p.nv.v, thong_ke=p.nv.thong_ke(), kia=p.tom_kia(), **kw)


@app.post("/api/thao_tac")
def api_thao_tac():
    p = cur()
    j = request.json
    loai = j["loai"]
    if loai not in ("khoanh", "tay", "muc", "xoa_muc"):
        abort(400, "loai thao tac khong hop le")
    pts = j.get("pts") or []
    if loai == "khoanh" and len(pts) < 3:
        abort(400, "da giac can it nhat 3 diem")
    if not pts:
        abort(400, "thieu diem")
    with LOCK:
        f = p.f(j["vong"], j["o"])
        kw = dict(pts=pts)
        if loai == "khoanh":
            so = int(j.get("so", -1))
            if not 0 <= so <= 9:
                abort(400, "so hoc phai 0..9")
            kw.update(so=so, de=bool(j.get("de")))
        else:
            kw.update(r=float(j.get("r", 8)))
        op = p.nv.them(loai, f, **kw)
        return tra(p, op=dict(id=op["id"], loai=loai))


@app.post("/api/hoan_tac")
def api_hoan_tac():
    p = cur()
    with LOCK:
        ok = p.nv.hoan_tac()
        return tra(p, ok=ok)


@app.post("/api/lam_lai")
def api_lam_lai():
    p = cur()
    with LOCK:
        ok = p.nv.lam_lai()
        return tra(p, ok=ok)


@app.post("/api/doi_so")
def api_doi_so():
    p = cur()
    j = request.json
    tu, sang = int(j["tu"]), int(j["sang"])
    if not (1 <= tu <= 9 and (0 <= sang <= 9 or sang == nv.BO)) or tu == sang:
        abort(400, "so khong hop le")
    with LOCK:
        p.nv.them("doi_so", tu=tu, sang=sang)
        return tra(p)


@app.post("/api/lep")
def api_lep():
    """Danh dau / bo danh dau hoc lep (khong co mui; GT chi dem hoc co mui)."""
    p = cur()
    j = request.json
    so, lep = int(j["so"]), bool(j["lep"])
    if not 1 <= so <= 9:
        abort(400, "so hoc phai 1..9")
    with LOCK:
        if (so in p.nv.hoc_lep()) != lep:
            p.nv.them("lep", so=so, lep=lep)
        return tra(p)


@app.post("/api/bo")
def api_bo():
    p = cur()
    ids = request.json["id"]
    ids = ids if isinstance(ids, list) else [ids]
    with LOCK:
        song = {op["id"] for op in p.nv.d["thao_tac"]}
        for i in ids:
            if int(i) in song:
                p.nv.them("bo", muc_tieu=int(i))
        return tra(p)


@app.get("/api/thao_tac")
def api_ds_thao_tac():
    p = cur()
    d = p.nv.d
    bo = {op["muc_tieu"] for op in d["thao_tac"] if op["loai"] == "bo"}
    out = []
    for op in d["thao_tac"]:
        if op["loai"] == "bo" or op["id"] in bo:
            continue
        k = d["khung"].get(str(op.get("vi"))) if "vi" in op else None
        out.append(dict(id=op["id"], loai=op["loai"], so=op.get("so"), de=op.get("de", False), lep=op.get("lep"), tu=op.get("tu"),
                        sang=op.get("sang"), goc=op.get("goc"), vong=k and k["vong"], luc=op["luc"]))
    return jsonify(out)


@app.get("/api/tai/<int:vong>/<int:o>")
def api_tai(vong, o):
    p = cur()
    f = p.f(vong, o)
    with LOCK:
        return jsonify(p.nv.tai(f["fi"], f["theta"], f["ru"], f["rd"], request.args.get("x", type=float),
                                request.args.get("y", type=float)))


@app.post("/api/goi_y_so")
def api_goi_y_so():
    """So hoc goi y cho da giac vua khoanh: so chiem da so trong phan da giac chua co nhan rieng, theo ban do vo
    cung camera (cac khung khac), khong du thi theo camera kia."""
    p = cur()
    j = request.json
    f = p.f(j["vong"], j["o"])
    m = nv.ve_thao_tac(dict(loai="khoanh", pts=j["pts"]), buoc=2)
    lab_k, _ = p.nv.lop_khung(int(f["fi"]), buoc=2)
    m &= lab_k == 0
    if m.sum() < 20:
        return jsonify(so=None)
    for nguon, L in (("cùng camera", p.nv.L), (p.kia.get("ten", "camera kia"), p.L_cheo)):
        if L is None:
            continue
        lab = p.nv.anh_nhan(f["theta"], f["ru"], f["rd"], buoc=2, L=L)[0][m]
        v = lab[(lab >= 1) & (lab <= 9)]
        if len(v) < 0.3 * m.sum():
            continue
        so = int(np.bincount(v).argmax())
        ti_le = float((v == so).mean())
        if ti_le >= 0.6:
            return jsonify(so=so, nguon=nguon, ti_le=round(ti_le, 2))
    return jsonify(so=None)


@app.post("/api/khung_train")
def api_khung_train():
    """bat = true: danh dau khung (vong, o) la khung train (chua khoanh du -> can xac_nhan); false: bo danh dau."""
    p = cur()
    j = request.json
    with LOCK:
        f = p.f(j["vong"], j["o"])
        if j.get("bat", True):
            kq = p.nv.danh_dau_train(f, xac_nhan=bool(j.get("xac_nhan")))
            if kq.get("can_xac_nhan"):
                return jsonify(kq)
        else:
            p.nv.bo_train(f["fi"])
        p.lop.pop((int(j["vong"]), int(j["o"])), None)
        p.nv.v += 1                                   # lop mau co danh dau "khung train" -> ve lai
        return tra(p, ok=True)


@app.post("/api/ket_thuc")
def api_ket_thuc():
    """kq = xong / de_sau / loai. Xong khi chua du -> can xac_nhan."""
    p = cur()
    j = request.json
    kq = j["kq"]
    with LOCK:
        nvo = p.nv
        if kq == "xong":
            thieu = nvo.kiem_xong()
            kia = p.tom_kia()
            if kia.get("co_nhan"):
                if kia.get("khop") is not None and kia["khop"] < nv.KHOP_CHEO_MIN:
                    thieu.append(f"số hộc chỉ khớp {100 * kia['khop']:.0f}% với {kia['ten']} (cần ≥ {100 * nv.KHOP_CHEO_MIN:.0f}%)")
                sai = [f"hộc {so} ở đây trùng chỗ hộc {sk} của {kia['ten']} ({100 * tl:.0f}%)" for so, sk, tl in kia.get("lech", [])]
                if sai:
                    thieu.append("đánh số khác camera kia: " + "; ".join(sai))
            if thieu and not j.get("xac_nhan"):
                return jsonify(can_xac_nhan=True, ly_do=thieu)
            nvo.d["trang_thai"] = "xong"
            tk = nvo.thong_ke()
            lep = [h for h in tk["hoc_train"] if h in tk["hoc_lep"]]
            ghi = (f"xong {time.strftime('%d/%m %H:%M')}: {len(tk['khung_train'])} khung train, hoc "
                   f"{','.join(map(str, tk['hoc_train']))}" + (f" (lep {','.join(map(str, lep))})" if lep else ""))
        elif kq == "loai":
            nvo.d["trang_thai"] = "loai"
            c.ghi_bo_qua(p.s["sid"], p.s["ngay"], p.s["phien"], "loai khi gan nhan tren web: " + (j.get("ly_do") or ""))
            ghi = "loai"
        elif kq == "de_sau":
            nvo.d["trang_thai"] = "de_sau"
            ghi = None
        else:
            abort(400, "kq khong hop le")
        nvo.luu()
        if ghi is not None:
            rows = doc_ds()
            for q in rows:
                if q["stt"] == p.r["stt"]:
                    q["da_gan"] = ghi
            c.ghi_csv(DS_GAN, rows)
        return jsonify(ok=True, ke_tiep=ke_tiep(p.r["stt"], j.get("dot")))


# ---------------------------------------------------------------- xuat du lieu
def chay_xuat():
    import xuat_du_lieu as xd
    x = S["xuat"]
    try:
        x["kq"] = xd.xuat(log=lambda s: x["log"].append(s))
    except BaseException as e:
        x["loi"] = f"{type(e).__name__}: {e}"
        x["log"].append(traceback.format_exc())
    finally:
        x["chay"] = False


@app.post("/api/xuat")
def api_xuat():
    x = S["xuat"]
    if x["chay"]:
        return jsonify(dang_chay=True)
    S["xuat"] = dict(chay=True, log=[], kq=None, loi=None, luc=time.strftime("%H:%M:%S"))
    threading.Thread(target=chay_xuat, daemon=True).start()
    return jsonify(dang_chay=True)


@app.get("/api/xuat/trang_thai")
def api_xuat_tt():
    x = S["xuat"]
    return jsonify(dang_chay=x["chay"], log=x["log"][-200:], kq=x["kq"], loi=x["loi"])


@app.get("/api/xuat/xem.jpg")
def api_xuat_xem():
    p = os.path.join(c.OUT, "du_lieu", "xem.jpg")
    if not os.path.exists(p):
        abort(404)
    r = send_file(p, mimetype="image/jpeg")
    r.headers["Cache-Control"] = "no-store"
    return r


@app.post("/api/xuat/mo_thu_muc")
def api_mo_thu_muc():
    d = os.path.join(c.OUT, "du_lieu")
    os.startfile(d if os.path.isdir(d) else c.OUT)
    return jsonify(ok=True)


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(409)
def loi_api(e):
    return jsonify(loi=getattr(e, "description", str(e))), e.code


def khoi_dong():
    """Thread ve san lop mau (goi 1 lan)."""
    if not S.get("tho"):
        S["tho"] = threading.Thread(target=tho_ve_san, daemon=True)
        S["tho"].start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cong", type=int, default=5000)
    ap.add_argument("--khong-mo", action="store_true", help="khong tu mo trinh duyet")
    a = ap.parse_args()
    goc = c.goc_du_lieu()
    print(f"O du lieu: {goc}" if goc else "[chu y] chua thay thu muc DurianScan tren o nao: cam o du lieu roi mo lan "
          "quet (khong can khoi dong lai server)")
    url = f"http://127.0.0.1:{a.cong}"
    if not a.khong_mo:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    khoi_dong()
    print(f"Web gan nhan: {url}  (Ctrl+C de tat)")
    app.run(host="127.0.0.1", port=a.cong, threaded=True, debug=False)


if __name__ == "__main__":
    main()
