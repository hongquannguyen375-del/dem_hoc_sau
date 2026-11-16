"""Kiem cach treo qua tu bong qua tren rgb.mp4 (CAM_TREN): qua co treo doc (cuong -> dit doc truc quay) khong.

Moi phuong phap (DEM quet dai, ranh tu duong vien, gan nhan) gia thiet truc qua = truc quay, ranh chay doc
truc. Truc quay nam ngang tren anh. Qua treo doc: truc dai cua bong qua luon gan nam ngang. Qua nghieng
goc beta: huong truc dai lac +-beta theo vong quay. Treo ngang (beta ~ 90): phan lon thoi gian bong dung.

Chi so: % khung (trong 1 vong, bong du dai > 1.15) co truc dai lech > 45 do so voi phuong ngang.
  qua treo kep (doc): 0-1 %; treo ngang: 50-92 %.

  python kiem_treo.py                 # cac lan quet treo moc (ten co MOC)
  python kiem_treo.py N1V4C2-MOC N1V11C2
  python kiem_treo.py --tat-ca        # moi lan quet (~5 s / lan quet, doc rgb.mp4 tren o ngoai)
Ket qua: outputs/kiem_treo.csv. Lan quet treo ngang -> them tay vao outputs/ranh_video/nhan/bo_qua.csv.
"""
import argparse
import csv
import os

import cv2
import numpy as np

import thu_nghiem_pushbroom as tn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "kiem_treo.csv")


def cac_lan_quet(names, tat_ca):
    for day in sorted(os.listdir(tn.ROOT)):
        dd = os.path.join(tn.ROOT, day)
        if not (day.isdigit() and os.path.isdir(dd)):
            continue
        for s in sorted(os.listdir(dd)):
            if s.startswith("._") or not os.path.isdir(os.path.join(dd, s)):
                continue
            if names and s not in names:
                continue
            if not names and not tat_ca and "MOC" not in s.upper():
                continue
            for ses in sorted(os.listdir(os.path.join(dd, s))):
                p = os.path.join(dd, s, ses, "CAM_TREN", "rgb.mp4")
                if not ses.startswith("._") and os.path.exists(p) and os.path.getsize(p) > 0:
                    yield day, s, ses, p


def huong_bong(p, t0=5.0, t1=25.0, buoc=3):
    """Huong truc dai (do, 0 = ngang) va do dai/rong cua bong qua, moi `buoc` frame trong [t0, t1] giay."""
    cap = cv2.VideoCapture(p)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    th, el = [], []
    for i in range(int((t1 - t0) * fps)):
        if i % buoc:
            cap.grab()
            continue
        ok, fr = cap.read()
        if not ok:
            break
        hsv = cv2.cvtColor(cv2.resize(fr, None, fx=0.2, fy=0.2, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        nl, lab, st, _ = cv2.connectedComponentsWithStats((hsv[..., 1] > 60).astype(np.uint8))   # nen ~10, vo ~120
        if nl < 2:
            continue
        ys, xs = np.nonzero(lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
        w, v = np.linalg.eigh(np.cov(np.vstack([xs, ys]).astype(float)))
        th.append((np.degrees(np.arctan2(v[1, 1], v[0, 1])) + 90) % 180 - 90)
        el.append(np.sqrt(w[1] / max(w[0], 1e-9)))
    cap.release()
    return np.array(th), np.array(el)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qua", nargs="*")
    ap.add_argument("--tat-ca", action="store_true")
    args = ap.parse_args()
    rows = []
    print(f"{'lan quet':36s} dai/rong  % khung dung  lac p90   ket luan")
    for day, s, ses, p in cac_lan_quet(set(args.qua), args.tat_ca):
        th, el = huong_bong(p)
        ok = el > 1.15
        if not ok.any():
            print(f"{s} {day}: khong do duoc (bong qua tron / khong doc duoc video)")
            continue
        dung = 100 * float(np.mean(np.abs(th[ok]) > 45))
        lac = float(np.percentile(np.abs(th[ok]), 90))
        kl = "TREO NGANG" if dung >= 45 else ("nghieng? xem lai" if dung >= 10 else "doc")
        print(f"{s + ' ' + day + ' ' + ses[-4:]:36s} {np.median(el):5.2f}   {dung:6.0f} %    {lac:5.0f}    {kl}", flush=True)
        rows.append(dict(qua=s, ngay=day, phien=ses, dai_rong=round(float(np.median(el)), 2),
                         pt_khung_dung=round(dung), lac_p90=round(lac), ket_luan=kl))
    if rows:
        with open(OUT, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("->", OUT)


if __name__ == "__main__":
    main()
