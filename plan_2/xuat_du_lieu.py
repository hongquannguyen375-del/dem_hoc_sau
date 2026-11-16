"""Xuat du lieu train tu nhan to vung -> outputs/du_lieu/ + outputs/du_lieu.zip (tai len Google Drive cho Colab).

Moi khung da to (outputs/nhan_vung/khung/*_nhan.png):
  - anh 960x720 da XOA MUC (vung co muc nguoi to, no them 2 px, cv2.inpaint Telea) -> anh/<ten>.jpg
  - nhan 3 lop -> nhan/<ten>.png: 0 nen, 1 than hoc, 2 ranh gioi (dai +-BAN px quanh cho 2 so hoc khac nhau
    gap nhau, ben trong qua), 255 bo qua (vung "khong chac", vung chua gan / xung dot, dai sat vung bo qua)
  - meta.csv: ten, qua, key, ngay, cam, goc, vong, fold (chia_tap.csv), cac hoc thay trong khung
Khung thuoc tap kiem tra cuoi -> KHONG xuat (bao loi).

  python xuat_du_lieu.py [--ban 5] [--xem 12]
"""
import argparse
import glob
import os
import shutil
import zipfile

import cv2
import numpy as np

import chung as c

DU_LIEU = os.path.join(c.OUT, "du_lieu")
BAN = 5            # px (960x720): nua be rong dai ranh gioi


def nhan_3_lop(lab, ban=BAN):
    """lab: 0 nen, 1..9 so hoc, 255 bo qua -> 0 nen, 1 than hoc, 2 ranh gioi, 255 bo qua."""
    hoc = (lab >= 1) & (lab <= 9)
    out = np.where(hoc, 1, np.where(lab == 255, 255, 0)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ban + 1, 2 * ban + 1))
    ranh = np.zeros(lab.shape, bool)
    for so in np.unique(lab[hoc]):
        m = (lab == so).astype(np.uint8)
        ranh |= (cv2.dilate(m, k) > 0) & hoc & (lab != so)
    gan_bo = (cv2.dilate((lab == 255).astype(np.uint8), k) > 0) & hoc
    out[ranh] = 2
    out[gan_bo & ~ranh] = 255
    return out


def xoa_muc(img, muc, no=2):
    if muc is None or not muc.any():
        return img
    m = cv2.dilate((muc > 0).astype(np.uint8), np.ones((2 * no + 1, 2 * no + 1), np.uint8))
    return cv2.inpaint(img, m, 5, cv2.INPAINT_TELEA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ban", type=int, default=BAN)
    ap.add_argument("--xem", type=int, default=12, help="so khung ghep vao anh kiem tra du_lieu/xem.jpg")
    a = ap.parse_args()
    tap = {(r["qua"], r["dkey"]): r for r in c._doc_csv(c.CHIA_TAP)}
    if os.path.isdir(DU_LIEU):
        shutil.rmtree(DU_LIEU)
    for d in ("anh", "nhan"):
        os.makedirs(os.path.join(DU_LIEU, d))
    rows, xem, loi = [], [], 0
    for p in sorted(glob.glob(os.path.join(c.NHAN_VUNG, "*.json"))):
        d = c.doc_json(p)
        r = tap.get((d["sid"], d["dkey"]))
        if r is None or r["tap"] != "train":
            print(f"  [BO] {os.path.basename(p)}: tap '{r and r['tap']}' (chi xuat tap train)")
            loi += r is not None and r["tap"] == "kiem_tra"
            continue
        name = os.path.basename(p)[:-5]
        for k in d["khung"]:
            sp = os.path.join(c.KHUNG, f"{name}_g{int(round(k['theta'])) % 360:03d}_v{k['vong']}")
            img = cv2.imread(sp + "_anh.jpg")
            lab = cv2.imread(sp + "_nhan.png", cv2.IMREAD_UNCHANGED)
            if img is None or lab is None:
                print(f"  [thieu file] {sp}_*")
                continue
            muc = cv2.imread(sp + "_muc.png", cv2.IMREAD_UNCHANGED) if os.path.exists(sp + "_muc.png") else None
            img = xoa_muc(img, muc)
            y = nhan_3_lop(lab, a.ban)
            ten = os.path.basename(sp)
            cv2.imwrite(os.path.join(DU_LIEU, "anh", ten + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(DU_LIEU, "nhan", ten + ".png"), y)
            rows.append(dict(ten=ten, qua=d["sid"], key=r["key"], ngay=d["dkey"], cam=d["cam"], goc=k["theta"],
                             vong=k["vong"], fold=r["fold"], hoc=" ".join(map(str, k.get("hoc", []))),
                             ti_le_ranh=round(float((y == 2).mean()), 4), ti_le_bo=round(float((y == 255).mean()), 4)))
            if len(xem) < a.xem:
                v = img.copy()
                col = np.array([(0, 0, 0), (0, 200, 0), (0, 0, 255)], np.uint8)
                m = (y == 1) | (y == 2)
                v[m] = (0.65 * v[m] + 0.35 * col[y[m]]).astype(np.uint8)
                v[y == 255] = (0.5 * v[y == 255]).astype(np.uint8)
                xem.append(cv2.resize(v, (480, 360), interpolation=cv2.INTER_AREA))
    if loi:
        raise SystemExit(f"CO {loi} lan quet thuoc TAP KIEM TRA CUOI da bi to nhan -> kiem tra lai truoc khi train")
    if not rows:
        raise SystemExit("chua co khung nao da to (outputs/nhan_vung/*.json)")
    c.ghi_csv(os.path.join(DU_LIEU, "meta.csv"), rows)
    if xem:
        while len(xem) % 3:
            xem.append(np.zeros_like(xem[0]))
        cv2.imwrite(os.path.join(DU_LIEU, "xem.jpg"), np.vstack([np.hstack(xem[i:i + 3]) for i in range(0, len(xem), 3)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    zp = os.path.join(c.OUT, "du_lieu.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for f in glob.glob(os.path.join(DU_LIEU, "**", "*"), recursive=True):
            if os.path.isfile(f) and not f.endswith("xem.jpg"):
                z.write(f, os.path.relpath(f, DU_LIEU))
    n_qua = len({r["key"] for r in rows})
    print(f"da xuat {len(rows)} khung / {len({(r['qua'], r['ngay']) for r in rows})} lan quet / {n_qua} qua -> {zp} "
          f"({os.path.getsize(zp) / 1e6:.1f} MB); ranh gioi trung binh {100 * np.mean([r['ti_le_ranh'] for r in rows]):.1f}% "
          f"anh; xem kiem tra: {os.path.join(DU_LIEU, 'xem.jpg')}")


if __name__ == "__main__":
    main()
