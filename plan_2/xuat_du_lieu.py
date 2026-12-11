"""Xuat du lieu train tu nhan web (web_to_vung.py / nhan_vo.py) -> outputs/du_lieu/ + outputs/du_lieu.zip.

Moi lan quet da XONG thuoc tap train (chia_tap.csv): cac KHUNG TRAIN (nguoi khoanh du, ~6 khung / qua, anh luu o
outputs/nhan_vo/khung/). Nhan = cac da giac ve TREN CHINH khung do (chinh xac tung pixel, khong chieu tu vo):
  - anh/<ten>.jpg   960x720, da XOA MUC (net muc ve tren khung do, no 2 px, cv2.inpaint Telea)
  - nhan/<ten>.png  0 nen, 1 than hoc, 2 ranh gioi (dai +-BAN px quanh cho 2 so hoc khac nhau gap nhau + khe hep
                    chua khoanh <= nv.KHE_HEP px giua 2 hoc khac so = ranh nguoi gan de trong), 255 bo qua (vung khong
                    chac / phan qua chua khoanh khac). Moi hoc la 1 polygon trong nhan.json (instance).
  - vo/<lan quet>.png  ban do vo GAN DUNG (ghep cac khung qua phep chieu, lech ~13 px o 10 do): hang doc truc x 720
                    o 0.5 do; 0 chua gan, 1..9 so hoc, 255 khong chac. Chi de tham khao / dem tren vo.
  - meta.csv, nhan.json (khung COCO: polygon tung hoc, so_hoc, lep, vung bo qua, fold, GT...; lan_quet.hoc_lep, lep_ro)
Lan quet thuoc tap kiem tra cuoi -> KHONG xuat (bao loi).

  python xuat_du_lieu.py [--ban 5] [--xem 12]
"""
import argparse
import glob
import json
import os
import shutil
import time
import zipfile

import cv2
import numpy as np

import chung as c
import nhan_vo as nv

DU_LIEU = os.path.join(c.OUT, "du_lieu")
BAN = 5            # px (960x720): nua be rong dai ranh gioi


def nhan_3_lop(lab, ban=BAN, khe=None):
    """lab: 0 nen, 1..9 so hoc, 255 bo qua -> 0 nen, 1 than hoc, 2 ranh gioi, 255 bo qua.
    Ranh = dai +-ban px noi 2 hoc khac so cham nhau + khe (mask): KHE HEP chua khoanh giua 2 hoc khac so (rong
    <= nv.KHE_HEP px, nhan_vo.lap_khe) = dung cho ranh/ranh tren vo ma nguoi gan de trong khi khoanh tung hoc."""
    hoc = (lab >= 1) & (lab <= 9)
    out = np.where(hoc, 1, np.where(lab == 255, 255, 0)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ban + 1, 2 * ban + 1))
    ranh = np.zeros(lab.shape, bool)
    for so in np.unique(lab[hoc]):
        m = (lab == so).astype(np.uint8)
        ranh |= (cv2.dilate(m, k) > 0) & hoc & (lab != so)
    if khe is not None:
        ranh |= khe
    con_bo = (lab == 255) & ~ranh
    gan_bo = (cv2.dilate(con_bo.astype(np.uint8), k) > 0) & hoc
    out[ranh] = 2
    out[gan_bo & ~ranh] = 255
    return out


def xoa_muc(img, muc, no=2):
    if muc is None or not muc.any():
        return img
    m = cv2.dilate((muc > 0).astype(np.uint8), np.ones((2 * no + 1, 2 * no + 1), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)


def da_giac(mask, eps=1.0, min_area=20):
    """Mask -> danh sach polygon COCO [[x, y, ...]] (chi vien ngoai)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for q in cs:
        if cv2.contourArea(q) < min_area:
            continue
        q = cv2.approxPolyDP(q, eps, True).reshape(-1, 2)
        if len(q) >= 3:
            out.append([round(float(v), 1) for v in q.ravel()])
    return out


def ranh_tren_vo(L):
    """Vi tri ranh giua 2 hoc tren ban do vo: [{giua: [a, b], goc_theo_hang: [[hang, goc], ...]}]."""
    nxt = np.roll(L, -1, axis=1)
    m = (L != nxt) & (L >= 1) & (L <= 9) & (nxt >= 1) & (nxt <= 9)
    nhom = {}
    for j, a in zip(*np.nonzero(m)):
        k = tuple(sorted((int(L[j, a]), int(nxt[j, a]))))
        nhom.setdefault(k, []).append([int(j), round(((a + 1) * nv.DA) % 360.0, 2)])
    return [dict(giua=list(k), goc_theo_hang=v) for k, v in sorted(nhom.items())]


def xuat(ban=BAN, xem=12, log=print, nhan_dir=nv.NHAN_VO, out_dir=DU_LIEU):
    """Xuat toan bo -> dict tom tat (web goi ham nay)."""
    tap = {(r["qua"], r["dkey"]): r for r in c._doc_csv(c.CHIA_TAP)}
    ds = []
    loi = 0
    for p in sorted(glob.glob(os.path.join(nhan_dir, "*.json"))):
        d = c.doc_json(p)
        r = tap.get((d["sid"], d["dkey"]))
        if r is not None and r["tap"] == "kiem_tra":
            log(f"  [LOI] {os.path.basename(p)} thuoc TAP KIEM TRA CUOI")
            loi += 1
            continue
        if d.get("trang_thai") != "xong":
            continue
        if r is None or r["tap"] != "train":
            log(f"  [bo] {os.path.basename(p)}: tap '{r and r['tap']}' (chi xuat tap train)")
            continue
        if not d.get("khung_train"):
            log(f"  [bo] {os.path.basename(p)}: chua co khung train nao")
            continue
        ds.append((p, d, r))
    if loi:
        raise SystemExit(f"CO {loi} lan quet thuoc TAP KIEM TRA CUOI da bi gan nhan -> kiem tra lai truoc khi train")
    if not ds:
        raise SystemExit("chua co lan quet nao XONG thuoc tap train (outputs/nhan_vo/*.json)")
    log(f"{len(ds)} lan quet da xong -> xuat {sum(len(d['khung_train']) for _, d, _ in ds)} khung train ...")
    tmp = out_dir + ".tmp"
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    for sub in ("anh", "nhan", "vo"):
        os.makedirs(os.path.join(tmp, sub))
    kd = os.path.join(nhan_dir, "khung")
    rows, xem_anh = [], []
    J = dict(info=dict(tao_luc=time.strftime("%Y-%m-%d %H:%M:%S"), phien_ban=2,
                       nguon="plan_2 web_to_vung: da giac khoanh tren chinh tung khung train (chinh xac tung pixel)",
                       kich_thuoc=[c.WW, c.WH], ban_ranh_px=ban, khe_hep_px=nv.KHE_HEP, do_moi_o_vo=nv.DA,
                       ghi_chu_nhan="da giac nguoi gan khoanh tung hoc (khong can kin khe). Lop 2 ranh gioi = dai +-ban_ranh_px "
                                    "noi 2 hoc khac so cham nhau + khe hep chua khoanh (<= khe_hep_px) giua 2 hoc khac so "
                                    "(= ranh tren vo); phan qua chua khoanh khac = bo qua (255); annotations = polygon tung hoc "
                                    "(instance) de train mo hinh xac dinh hoc; lep = hoc lep (khong co mui): van khoanh vi "
                                    "nhin thay tren vo, nhung GT chi dem hoc co mui -> so hoc co mui = so hoc - so hoc lep",
                       ghi_chu_vo="ban_do_vo / ranh_vo_gan_dung: ghep cac khung qua phep chieu vo (lech ~13 px o 10 do, "
                                  "~31 px o 30 do theo do_moc.py) -> khong dung lam nhan pixel"),
             lop_mask={"0": "nen", "1": "than_hoc", "2": "ranh_gioi", "255": "bo_qua"},
             lop_vo={"0": "chua_gan", "1..9": "so_hoc", "255": "khong_chac"},
             categories=[dict(id=1, name="hoc")], lan_quet=[], images=[], annotations=[], bo_qua=[])
    t0 = time.time()
    for li, (p, d, r) in enumerate(ds):
        name = os.path.basename(p)[:-5]
        s = dict(sid=d["sid"], ngay=d["ngay"], phien=d["phien"], dkey=d["dkey"])
        hh = c.HinhHoc(name)
        nvo = nv.NhanVo(hh, s, d["cam"], thu_muc=nhan_dir)
        cv2.imwrite(os.path.join(tmp, "vo", name + ".png"), nvo.L)
        lid = li + 1
        tk = nvo.thong_ke()
        J["lan_quet"].append(dict(id=lid, ten=name, qua=d["sid"], key=r["key"], ngay=d["ngay"], phien=d["phien"], dkey=d["dkey"],
                                  cam=d["cam"], fold=int(r["fold"]), gt_so_hoc=int(r["GT"]), gt_hoc_nho=int(r["hoc_nho"]),
                                  so_hoc_gan=sorted({int(v) for v in np.unique(nvo.L) if 1 <= v <= 9}), hoc_lep=nvo.hoc_lep(),
                                  # lep_ro: so hoc thay - hoc lep = GT -> dau lep tin duoc; False = chua biet hoc nao lep
                                  # (vd N1V4C1-MOC, N1V11C3 27/08) -> train bo qua thuoc tinh lep cua lan quet nay
                                  so_hoc_train=len(tk["hoc_train"]), lep_ro=tk["co_mui_train"] == int(r["GT"]),
                                  ban_do_vo=f"vo/{name}.png", n_hang=nvo.n, ranh_vo_gan_dung=ranh_tren_vo(nvo.L)))
        ops = nvo.song()
        lep = set(nvo.hoc_lep(ops))
        for k in nvo.d["khung_train"]:                   # goc da cap nhat theo goc_quay.py
            img = cv2.imread(os.path.join(kd, k["ten"] + ".jpg"))
            if img is None:
                log(f"  [thieu anh] {k['ten']}")
                continue
            F = c.mat_na_qua(img)
            lab, muc = nvo.lop_khung(k["vi"], buoc=1, ops=ops)
            hoc = (lab >= 1) & (lab <= 9)
            out = np.where(F, np.where(hoc, lab, 255), 0).astype(np.uint8)
            _, khe, _ = nv.lap_khe(np.where(hoc, lab, 0).astype(np.uint8), F & (lab != nv.BO))   # khe hep giua 2 hoc khac so
            muc = muc & F
            img = xoa_muc(img, muc)
            y = nhan_3_lop(out, ban, khe=khe)
            ten = k["ten"]
            goc = int(round(k["theta"])) % 360
            cv2.imwrite(os.path.join(tmp, "anh", ten + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(tmp, "nhan", ten + ".png"), y)
            iid = len(J["images"]) + 1
            J["images"].append(dict(id=iid, file_name=f"anh/{ten}.jpg", mask=f"nhan/{ten}.png", width=c.WW, height=c.WH,
                                    lan_quet_id=lid, goc=goc, theta=k["theta"], vong=k["vong"], fold=int(r["fold"]),
                                    phu_khoanh=round(float(((lab != 0) & F).sum() / max(1, F.sum())), 4), co_muc=bool(muc.any())))
            hoc_k = sorted({int(v) for v in np.unique(out) if 1 <= v <= 9})
            for so in hoc_k:
                m = out == so
                seg = da_giac(m)
                if not seg:
                    continue
                ys, xs = np.nonzero(m)
                J["annotations"].append(dict(id=len(J["annotations"]) + 1, image_id=iid, category_id=1, so_hoc=so, lep=so in lep,
                                             segmentation=seg, area=int(m.sum()), iscrowd=0,
                                             bbox=[int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]))
            seg = da_giac(out == 255)
            if seg:
                J["bo_qua"].append(dict(image_id=iid, segmentation=seg))
            rows.append(dict(ten=ten, qua=d["sid"], key=r["key"], ngay=d["dkey"], cam=d["cam"], goc=goc, vong=k["vong"],
                             fold=r["fold"], hoc=" ".join(map(str, hoc_k)), phu_khoanh=round(float(((lab != 0) & F).sum() / max(1, F.sum())), 4),
                             ti_le_ranh=round(float((y == 2).mean()), 4), ti_le_bo=round(float((y == 255).mean()), 4)))
            if len(xem_anh) < xem:
                v = img.copy()
                col = np.array([(0, 0, 0), (0, 200, 0), (0, 0, 255)], np.uint8)
                mm = (y == 1) | (y == 2)
                v[mm] = (0.6 * v[mm] + 0.4 * col[y[mm]]).astype(np.uint8)
                v[y == 255] = (0.5 * v[y == 255]).astype(np.uint8)
                xem_anh.append(cv2.resize(v, (480, 360), interpolation=cv2.INTER_AREA))
        log(f"  [{li + 1}/{len(ds)}] {name}: {len(d['khung_train'])} khung train ({time.time() - t0:.0f}s)")
    c.ghi_csv(os.path.join(tmp, "meta.csv"), rows)
    with open(os.path.join(tmp, "nhan.json"), "w", encoding="utf-8") as fh:
        json.dump(J, fh, ensure_ascii=False)
    if xem_anh:
        while len(xem_anh) % 3:
            xem_anh.append(np.zeros_like(xem_anh[0]))
        cv2.imwrite(os.path.join(tmp, "xem.jpg"), np.vstack([np.hstack(xem_anh[i:i + 3]) for i in range(0, len(xem_anh), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)
    zp = out_dir + ".zip"
    with zipfile.ZipFile(zp + ".tmp", "w", zipfile.ZIP_STORED) as z:
        for f in glob.glob(os.path.join(out_dir, "**", "*"), recursive=True):
            if os.path.isfile(f) and not f.endswith("xem.jpg"):
                z.write(f, os.path.relpath(f, out_dir))
    os.replace(zp + ".tmp", zp)
    kq = dict(so_khung=len(rows), so_lan_quet=len(ds), so_qua=len({r["key"] for r in rows}),
              ti_le_ranh=round(float(np.mean([r["ti_le_ranh"] for r in rows])), 4) if rows else 0.0,
              ti_le_bo=round(float(np.mean([r["ti_le_bo"] for r in rows])), 4) if rows else 0.0,
              zip=zp, zip_mb=round(os.path.getsize(zp) / 1e6, 1), du_lieu=out_dir)
    log(f"da xuat {kq['so_khung']} khung / {kq['so_lan_quet']} lan quet / {kq['so_qua']} qua -> {zp} ({kq['zip_mb']:.1f} MB); "
        f"ranh {100 * kq['ti_le_ranh']:.1f}%, bo qua {100 * kq['ti_le_bo']:.1f}% anh; xem: {os.path.join(out_dir, 'xem.jpg')}")
    return kq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ban", type=int, default=BAN)
    ap.add_argument("--xem", type=int, default=12, help="so khung ghep vao anh kiem tra du_lieu/xem.jpg")
    a = ap.parse_args()
    xuat(a.ban, a.xem)


if __name__ == "__main__":
    main()
