"""Do do lech cua phep chieu vo qua giua 2 khung (truoc khi dung nhan chieu tu vo de xuat khung train).

Cap khung A (goc thetaA) va B (thetaB = thetaA -+ delta), cung 1 lan quet: moi pixel cua B -> (hang, goc vo) ->
pixel cua A (nhan_vo.vo_ve_anh) -> "xoay" anh A sang goc nhin cua B. Neu hinh hoc dung, anh xoay trung anh B that.
Do lech con lai bang phase correlation tren tung manh 64x64 (anh loc thong cao, gai qua la van ro), chia theo |phi|
(goc nhin tai manh, 0 = giua anh, ~70 = mep qua). Moc so sanh: delta 0 = cung goc o vong 2 (qua lac, nhieu do
tu do sau ~ khong the nho hon).

  python do_lech_chieu.py [--so 5] [--buoc-goc 45] [--k 0.9]
--k: ban kinh mat vo / ban kinh bong qua (mac dinh chung.K_VO). 2026-11-18, 5 lan quet dau hang doi:
  k = 1 -> lech co dau ~-5..-6 px o delta 10; k 0.85 -> ~-1 px. NHUNG van gai bi thi sai cua gai danh lua: moc that
  tren vo (do_moc.py) cho k = 1 dung hon -> dung do_moc.py de do sai so phep chieu; script nay chi con de tham khao.
Ket qua: in bang, outputs/do_lech_chieu_k<k*100>.csv (+ _tho), outputs/do_lech_chieu_xem.jpg
"""
import argparse
import csv
import gc
import os
import time

import cv2
import numpy as np

import chung as c
import nhan_vo as nv

DELTAS = (0, 10, 20, 30, 40)
BINS = (0, 15, 30, 45, 60, 75)
P = 64            # manh vuong (px 960x720)
STEP = 32


def loc(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return g - cv2.GaussianBlur(g, (0, 0), 6)


def xoay_sang(lq, fA, fB, gA):
    """Anh A (da loc) nhin tu goc cua B + mat na hop le (HxW)."""
    J, PSI, PH, GAN = lq.ban_do_vo(fB["theta"], fB["ru"], fB["rd"], buoc=1)
    imgB = lq.anh(lq_key(lq, fB))
    m = ~GAN & c.mat_na_qua(imgB)
    mx = np.full(J.shape, -1, np.float32)
    my = np.full(J.shape, -1, np.float32)
    x, y, vis, _ = nv.vo_ve_anh(lq, J[m], PSI[m], fA["theta"], fA["ru"], fA["rd"])
    mx[m], my[m] = x.astype(np.float32), y.astype(np.float32)
    ok = np.zeros(J.shape, bool)
    ok[m] = vis
    w = cv2.remap(gA, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return w, ok, PH, imgB


def lq_key(lq, f):
    return next(k for k, v in lq.frames.items() if v is f)


def do_cap(lq, fA, fB, rows, meta, xem=None):
    gA = loc(lq.anh(lq_key(lq, fA)))
    w, ok, PH, imgB = xoay_sang(lq, fA, fB, gA)
    gB = loc(imgB)
    han = cv2.createHanningWindow((P, P), cv2.CV_32F)
    g = lq.geo
    H, W = ok.shape
    for y0 in range(0, H - P, STEP):
        for x0 in range(0, W - P, STEP):
            if ok[y0:y0 + P, x0:x0 + P].mean() < 0.95:
                continue
            # ban sao: phaseCorrelate nhan cua so Hanning TAI CHO vao dau vao (manh chong nhau -> hong anh)
            a, b = gB[y0:y0 + P, x0:x0 + P].copy(), w[y0:y0 + P, x0:x0 + P].copy()
            if a.std() < 4 or b.std() < 4:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(a, b, han)
            ph = float(abs(PH[y0 + P // 2, x0 + P // 2]))
            du = (dx + g.a * dy) * g.c                  # doc truc
            dd = (dy - g.a * dx) * g.c                  # vuong goc truc = huong quay
            rows.append(dict(meta, phi=round(ph, 1), du=round(float(du), 2), dd=round(float(dd), 2),
                             resp=round(float(resp), 3)))
    if xem is not None:
        v = np.clip(np.hstack([gB, w, np.abs(gB - w) * ok]) * 4 + 128, 0, 255).astype(np.uint8)
        xem.append(cv2.resize(v, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))


def bang(rows, resp_min):
    r = [q for q in rows if q["resp"] >= resp_min]
    out = []
    print(f"\nDo lech con lai (px anh 960x720), trung vi |huong quay| / |doc truc|, so manh; resp >= {resp_min}")
    print("delta \\ |phi| " + "".join(f"{f'{BINS[i]}-{BINS[i + 1]}':>18s}" for i in range(len(BINS) - 1)))
    for dl in DELTAS:
        line = f"{('0 (vong 2)' if dl == 0 else str(dl)):>13s} "
        for i in range(len(BINS) - 1):
            q = [x for x in r if x["delta"] == dl and BINS[i] <= x["phi"] < BINS[i + 1]]
            if len(q) < 10:
                line += f"{'-':>18s}"
                continue
            dd = np.median([abs(x["dd"]) for x in q])
            du = np.median([abs(x["du"]) for x in q])
            line += f"{f'{dd:.1f} / {du:.1f} ({len(q)})':>18s}"
            out.append(dict(delta=dl, phi=f"{BINS[i]}-{BINS[i + 1]}", dd=round(float(dd), 2), du=round(float(du), 2),
                            p90_dd=round(float(np.percentile([abs(x["dd"]) for x in q], 90)), 2),
                            dd_co_dau=round(float(np.median([x["dd"] * x["dau"] for x in q])), 2),
                            du_co_dau=round(float(np.median([x["du"] * x["dau"] for x in q])), 2), n=len(q)))
        print(line)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", type=int, default=5, help="so lan quet (lay tu dau hang doi, moi qua 1 lan)")
    ap.add_argument("--buoc-goc", type=float, default=45.0)
    ap.add_argument("--resp", type=float, default=0.15, help="nguong do tin phase correlation")
    ap.add_argument("--k", type=float, default=c.K_VO, help="ban kinh mat vo / ban kinh bong qua")
    a = ap.parse_args()
    cache = c.ds_cache()
    ds, seen = [], set()
    for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv")):
        if r["qua"] in seen or f"{r['qua']}_{r['dkey']}_{r['cam']}" not in cache:
            continue
        seen.add(r["qua"])
        ds.append(r)
        if len(ds) >= a.so:
            break
    rows, xem = [], []
    for r in ds:
        t0 = time.time()
        s = dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"])
        lq = c.LanQuet(s, r["cam"], k_vo=a.k)
        for tb in np.arange(0, 360, a.buoc_goc):
            fB = lq.frames[lq.tim(1, tb)]
            for dl in DELTAS:
                for sg in ((1,) if dl == 0 else (-1, 1)):
                    fA = lq.frames[lq.tim(2, tb)] if dl == 0 else lq.frames[lq.tim(1, (tb + sg * dl) % 360)]
                    if fA is fB:
                        continue
                    do_cap(lq, fA, fB, rows, dict(lan_quet=lq.name, thetaB=round(fB["theta"], 1), delta=dl, dau=sg),
                           xem if (len(xem) < 3 and dl == 20 and sg == 1) else None)
        print(f"  {lq.name}: {sum(q['lan_quet'] == lq.name for q in rows)} manh ({time.time() - t0:.0f}s)", flush=True)
        del lq
        gc.collect()
    print(f"\nban kinh mat vo k = {a.k:.2f} x ban kinh bong qua")
    tong = bang(rows, a.resp)
    for q in tong:
        q["k"] = a.k
    duoi = f"_k{int(round(100 * a.k)):03d}"
    c.ghi_csv(os.path.join(c.OUT, f"do_lech_chieu{duoi}.csv"), tong)
    c.ghi_csv(os.path.join(c.OUT, f"do_lech_chieu{duoi}_tho.csv"), rows)
    for q in tong:
        print(f"  delta {q['delta']:>2} |phi| {q['phi']:>5}: co dau (huong quay / doc truc) {q['dd_co_dau']:+.1f} / "
              f"{q['du_co_dau']:+.1f}  p90 huong quay {q['p90_dd']:.1f}")
    if xem:
        cv2.imwrite(os.path.join(c.OUT, "do_lech_chieu_xem.jpg"), np.vstack(xem), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"\n-> {os.path.join(c.OUT, f'do_lech_chieu{duoi}.csv')}, anh xem (B | A xoay sang B | |hieu|): do_lech_chieu_xem.jpg")


if __name__ == "__main__":
    main()
