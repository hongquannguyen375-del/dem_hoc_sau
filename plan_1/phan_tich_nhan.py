"""Phan tich nhan ranh (gan_nhan.py): nhan co du khong, va duoi ranh bi sot co tin hieu gi.

  python phan_tich_nhan.py

1. Tong ket tung lan quet: ranh thuat toan (lan_ranh tren ban do vien), so bi danh sai, so nhan, nhan
   trung ranh thuat toan (< TRUNG do) hay la ranh SOT; tong = ranh thuat toan giu lai + ranh sot, so voi GT.
2. Tin hieu duoi ranh, theo 3 nhom: ranh thuat toan dung (giu lai), ranh sot (nguoi ve them), ranh thuat
   toan bi danh sai. Moi ranh: do tuong phan doc duong ranh (hang 25-75 % truc)
       c = v(goc) - (v(goc - D) + v(goc + D)) / 2   (chia do lech chuan cua hang)
   xep hang so voi cung duong ranh dich di moi goc khac (tranh cac ranh da biet): hang ~0 = lom ro
   (nhu ranh), ~0.5 = nhu goc ngau nhien, ~1 = loi.
3. Nguong dem: moi cuc tieu cua profile ban do vien (trung binh hang 25-75 %) co do noi (prominence / bien
   do). Dem cac cuc tieu co do noi >= t, so voi GT; chon t bo-mot-qua (leave-one-fruit-out).
Bo qua cac lan quet trong outputs/ranh_video/nhan/bo_qua.csv. Mau = cac lan quet FFT dem sai (thien lech),
GT cua bo kiem tra da dung -> so lieu chi de chan doan, khong phai do chinh xac moi.
Ket qua: outputs/ranh_video/nhan/tong_ket.csv, phan_tich.txt
"""
import csv
import glob
import json
import os

import numpy as np
from scipy.signal import find_peaks

import gan_nhan as gn
import ranh_video as rv
from dem_ghep import wrap180

TRUNG = 15.0      # do: nhan cach ranh thuat toan giu lai < TRUNG -> cung 1 ranh
D = 15.0          # do: khoang lay nen hai ben ranh
KHOP = 12.0       # do: cuc tieu profile cach ranh that < KHOP -> trung ranh
OUT_TXT = os.path.join(rv.NHAN, "phan_tich.txt")
_log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    _log.append(s)


def cd(a, b):
    return abs(float(wrap180(a - b)))


def cac_lan_quet():
    """[(sid, dkey, cam, hang csv)] co file nhan, khong nam trong bo_qua."""
    with open(gn.DS, encoding="utf-8-sig", newline="") as fh:
        ds = {(r["qua"], r["ngay"], r["phien"]): r for r in csv.DictReader(fh)}
    bq = gn.doc_bo_qua()
    bo = {(q, n) for q, n, _ in bq}
    out = []
    for p in sorted(glob.glob(os.path.join(rv.NHAN, "*.json"))):
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
        sid, dkey, cam = d["sid"], d["day"], d["cam"]
        if (sid, dkey[:8]) in bo:
            continue
        r = ds.get((sid, dkey[:8], d.get("phien", "")))
        if r is None or not os.path.exists(os.path.join(rv.CACHE, f"{sid}_{dkey}_{cam}.npz")):
            say(f"  [bo] {sid} {dkey}: khong co trong danh sach / chua co cache")
            continue
        out.append((sid, dkey, cam, r))
    return out


def ban_do(z, sig):
    """Cac ban do (hang x 180 goc, he goc vo) de do tuong phan."""
    M = {"vien": rv.ban_do_vien(sig)}
    for k in ("vien_tren", "vien_duoi", "toi_0", "toi_1", "noi_0", "noi_1"):
        M[k] = rv._bp(np.stack(sig[k]), 2, 18)
    M["dem"] = rv._bp(z["dem"], 2, 18)
    return M


def tuong_phan(M, rows, ang, shift=0.0):
    n, na = M.shape
    rows, ang = np.asarray(rows), np.asarray(ang, float)
    sel = (rows >= 0.25 * n) & (rows <= 0.75 * n)
    if sel.sum() < 3:
        sel = np.ones(len(rows), bool)
    j = rows[sel].astype(int)
    G = M[j]
    ok = ~np.isnan(G).any(1)
    if not ok.any():
        return np.full(np.shape(shift), np.nan)
    G, a = G[ok], ang[sel][ok]
    G = G / (G.std(1, keepdims=True) + 1e-9)
    r = np.arange(len(G))
    st = 360.0 / na

    def v(x):                                       # noi suy tuan hoan tung hang, x: (so dich, so hang) do
        x = (x % 360) / st
        i0 = np.floor(x).astype(int) % na
        w = x - np.floor(x)
        return G[r, i0] * (1 - w) + G[r, (i0 + 1) % na] * w
    x = a[None, :] + np.atleast_1d(shift)[:, None]
    c = (v(x) - 0.5 * (v(x - D) + v(x + D))).mean(1)
    return c if np.ndim(shift) else float(c[0])


def hang_xep(M, g, biet):
    """Hang cua tuong phan tai ranh g so voi cung duong dich di cac goc khong trung ranh da biet."""
    c0 = tuong_phan(M, g["rows"], g["ang"])
    s = np.array([s for s in np.arange(4, 360, 4) if all(cd(g["goc"] + s, b) >= KHOP for b in biet)], float)
    null = tuong_phan(M, g["rows"], g["ang"], s) if len(s) else np.array([])
    null = null[np.isfinite(null)]
    if not np.isfinite(c0) or len(null) < 10:
        return np.nan
    return float(np.mean(null < c0))


def cuc_tieu(C):
    """Cac cuc tieu cua profile trung binh hang 25-75 % (nhu lan_ranh): [(goc, do noi / bien do)]."""
    n, na = C.shape
    with np.errstate(all="ignore"):
        q = -np.nanmean(C[int(0.25 * n):int(0.75 * n)], 0)
    pk, pr = find_peaks(np.r_[q, q, q], prominence=1e-6)
    sel = (pk >= na) & (pk < 2 * na)
    return [(float((p - na) * 360.0 / na), float(m / np.ptp(q))) for p, m in zip(pk[sel], pr["prominences"][sel])]


def main():
    ds = cac_lan_quet()
    say(f"{len(ds)} lan quet co nhan (da bo cac lan trong bo_qua.csv)\n")
    say(f"{'lan quet':24s} GT nho | thuat toan  sai giu | nhan trung sot | tong  vs GT | ve 2 lan (lech)")
    rows_csv, nhom, prof = [], {"dung": [], "sot": [], "sai": []}, []
    for sid, dkey, cam, r in ds:
        z = rv.load(os.path.join(rv.CACHE, f"{sid}_{dkey}_{cam}.npz"))
        sig = rv.signals(z)
        M = ban_do(z, sig)
        gr = rv.lan_ranh(M["vien"])
        nh, sai = rv.doc_nhan(sid, dkey, cam)
        bi_sai = [g for g in gr if any(cd(g["goc"], s) < 5 for s in sai)]
        giu = [g for g in gr if all(g is not b for b in bi_sai)]
        trung = [h for h in nh if any(cd(h["goc"], g["goc"]) < TRUNG for g in giu)]
        sot = [h for h in nh if all(h is not t for t in trung)]
        tong = len(giu) + len(sot)
        gt, nho = int(r["GT"]), int(r["hoc_nho"])
        lap = [f"{h['lech']:.0f}" for h in nh if h["so_lan"] > 1]
        xong = "" if r["da_gan"].strip() else "  (chua bam x)"
        say(f"{sid + ' ' + dkey[:4]:24s} {gt:2d} {nho:3d} | {len(gr):5d} {len(bi_sai):6d} {len(giu):3d} | {len(nh):4d}"
            f" {len(trung):5d} {len(sot):3d} | {tong:4d}  {'=' if tong == gt else ('+' if tong > gt else '-') + str(abs(tong - gt))}"
            f"   | {len(lap)} ({', '.join(lap)}){xong}")
        rows_csv.append(dict(qua=sid, ngay=dkey, GT=gt, hoc_nho=nho, thuat_toan=len(gr), danh_sai=len(bi_sai),
                             giu=len(giu), nhan=len(nh), nhan_trung=len(trung), sot=len(sot), tong=tong,
                             lech_GT=tong - gt, goc_giu=" ".join(f"{g['goc']:.0f}" for g in giu),
                             goc_sot=" ".join(f"{h['goc']:.0f}" for h in sot),
                             goc_sai=" ".join(f"{g['goc']:.0f}" for g in bi_sai)))
        biet = [g["goc"] for g in giu] + [h["goc"] for h in sot] + [g["goc"] for g in bi_sai]
        for ten, ds_ in (("dung", giu), ("sot", sot), ("sai", bi_sai)):
            for g in ds_:
                nhom[ten].append({k: hang_xep(Mk, g, [b for b in biet if cd(b, g["goc"]) >= 1]) for k, Mk in M.items()})
        that = [g["goc"] for g in giu] + [h["goc"] for h in sot]
        prof.append(dict(sid=sid, dkey=dkey, gt=gt, that=that, sai=[g["goc"] for g in bi_sai],
                         ct=cuc_tieu(M["vien"]), ct_dem=cuc_tieu(M["dem"])))
    with open(os.path.join(rv.NHAN, "tong_ket.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_csv[0]))
        w.writeheader()
        w.writerows(rows_csv)
    lech = np.array([x["lech_GT"] for x in rows_csv])
    say(f"\ntong (thuat toan giu lai + ranh sot) = GT: {np.sum(lech == 0)}/{len(lech)}; thieu {np.sum(lech < 0)},"
        f" thua {np.sum(lech > 0)}")

    # ---- 2. tin hieu duoi ranh
    say(f"\nTin hieu duoi ranh: hang xep trung vi (0 = lom ro nhu ranh, 0.5 = nhu goc ngau nhien, 1 = loi);"
        f" [% ranh co hang < 0.1]")
    keys = list(nhom["dung"][0]) if nhom["dung"] else []
    say(f"{'nhom':6s} {'so':>4s}  " + "  ".join(f"{k:>11s}" for k in keys))
    for ten, L in nhom.items():
        if not L:
            continue
        cells = []
        for k in keys:
            v = np.array([x[k] for x in L], float)
            v = v[np.isfinite(v)]
            cells.append(f"{np.median(v):.2f} [{100 * np.mean(v < 0.1):3.0f}%]" if len(v) else "-")
        say(f"{ten:6s} {len(L):4d}  " + "  ".join(f"{c:>11s}" for c in cells))

    # ---- 3. nguong dem tren profile cuc tieu
    for ten_ct in ("ct", "ct_dem"):
        say(f"\nCuc tieu profile {'ban do vien' if ten_ct == 'ct' else 'DEM depth (2-18)'}:")
        pos, neg = [], []
        for p in prof:
            for a, m in p[ten_ct]:
                (pos if any(cd(a, b) < KHOP for b in p["that"]) else neg).append(m)
            nth = sum(any(cd(a, b) < KHOP for a, _ in p[ten_ct]) for b in p["that"])
            p[ten_ct + "_bat"] = (nth, len(p["that"]))
        bat = sum(p[ten_ct + "_bat"][0] for p in prof)
        tong_that = sum(p[ten_ct + "_bat"][1] for p in prof)
        say(f"  ranh that (giu + sot) co cuc tieu trong +-{KHOP:.0f} do: {bat}/{tong_that}")
        say(f"  do noi cuc tieu trung ranh: trung vi {np.median(pos):.2f}; khong trung: {np.median(neg):.2f}"
            f" ({len(pos)} / {len(neg)} cuc tieu)")
        ts = np.round(np.arange(0.01, 0.61, 0.01), 2)
        dem = np.array([[sum(m >= t for _, m in p[ten_ct]) for t in ts] for p in prof])
        gt = np.array([p["gt"] for p in prof])
        dung = dem == gt[:, None]
        i = int(np.argmax(dung.sum(0)))
        say(f"  dem = so cuc tieu co do noi >= t: t=0.05 (nhu lan_ranh) dung {dung[:, np.where(ts == 0.05)[0][0]].sum()}"
            f"/{len(prof)}; t tot nhat {ts[i]:.2f} dung {dung[:, i].sum()}/{len(prof)} (chon tren chinh mau nay)")
        loo = 0
        for k in range(len(prof)):
            m = np.ones(len(prof), bool)
            m[k] = False
            loo += dung[k, int(np.argmax(dung[m].sum(0)))]
        say(f"  bo-mot-qua (chon t tren cac lan quet con lai): dung {loo}/{len(prof)}")
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(_log) + "\n")
    print("->", OUT_TXT)


if __name__ == "__main__":
    main()
