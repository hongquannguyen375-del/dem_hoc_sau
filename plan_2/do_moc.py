"""Do sai so phep chieu anh <-> vo bang MOC THAT tren vo (cham muc, khe toi giua cac chop gai).

Vi sao: do bang van gai (do_lech_chieu.py) bi thi sai cua gai danh lua (goi y ban kinh 0.85, sai). Moc tren vo thi
khong: 1 cham toi nho gan giua anh (|phi| < 15) duoc do qua tung buoc 2 do toi +-40 do bang khop mau (cap nhat mau
moi buoc); chi giu vet co hinh dang on dinh (NCC trung vi >= 0.85, dai >= +-20 do) = dau nam tren vo, khong phai bong.
Moi khung: chieu nguoc vi tri QUAN SAT ve goc vo psi. Hinh hoc dung -> psi khong doi. Sai so = psi - psi(khung goc),
chia theo |phi| quan sat va theo phia (tren: phi < 0, duoi: phi > 0).

  python do_moc.py [--so 6] [--buoc-goc 30] [--toi-da-moi-khung 4]
Bien the hinh hoc so sanh: 'hang' = goc mep tung hang (rv.limb_angles, hien dung); 'chung' = 1 goc mep cho ca qua
(phi_s tu hieu chinh depth, calibrate_view). Ket qua: outputs/do_moc.csv (tung diem), outputs/do_moc_tong.csv.
"""
import argparse
import copy
import gc
import os
import time

import cv2
import numpy as np

import chung as c

BINS = (0, 15, 30, 45, 60, 75)
T, W = 16, 30            # nua mau, nua cua so tim (px 960x720)


def bien_the(lq):
    """{ten: HinhHoc} cac bien the hinh hoc can so."""
    out = {"hang": lq}
    g = copy.copy(lq)
    g.lim_up_bong = np.full(lq.n_rows, lq.phi_s)
    g.lim_dn_bong = np.full(lq.n_rows, lq.phi_s)
    g.dat_k(lq.k_vo)
    out["chung"] = g
    return out


def xam(lq, k):
    return cv2.cvtColor(lq.anh(k), cv2.COLOR_BGR2GRAY).astype(np.float32)


def ung_vien(lq, k, f, n_max):
    """Cham toi nho, tuong phan cao, gan giua anh (|phi| < 15) cua khung k."""
    img = lq.anh(k)
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    nen = cv2.GaussianBlur(L, (0, 0), 8)
    toi = ((nen - L) > 25) & (L < 70)
    J, PSI, PH, GAN = lq.ban_do_vo(f["theta"], f["ru"], f["rd"], buoc=1)
    with np.errstate(invalid="ignore"):
        giua = ~GAN & (np.abs(PH) < 15)
    m = (toi & giua & c.mat_na_qua(img)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    cand = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if 12 <= a <= 250:
            x, y = cen[i]
            if T + W < x < c.WW - T - W and T + W < y < c.WH - T - W:
                cand.append((float((nen - L)[lab == i].mean()), x, y))
    cand.sort(reverse=True)
    chon = []
    for _, x, y in cand:                                      # cach nhau >= 40 px
        if all(np.hypot(x - a, y - b) >= 40 for a, b in chon):
            chon.append((x, y))
        if len(chon) >= n_max:
            break
    return chon


def do_vet(lq, g0, p0, xa=40, buoc=2):
    out = {0: (lq.tim(1, g0), np.array(p0, float), 1.0)}
    for sg in (-1, 1):
        p, kprev = np.array(p0, float), lq.tim(1, g0)
        A = xam(lq, kprev)
        for n in range(1, xa // buoc + 1):
            k = lq.tim(1, (g0 + sg * n * buoc) % 360)
            B = xam(lq, k)
            x, y = int(round(p[0])), int(round(p[1]))
            tpl = A[y - T:y + T, x - T:x + T]
            win = B[y - T - W:y + T + W, x - T - W:x + T + W]
            if tpl.shape != (2 * T, 2 * T) or win.shape != (2 * (T + W), 2 * (T + W)):
                break
            r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(r)
            if mv < 0.7:
                break
            q = np.array([x - W + ml[0], y - W + ml[1]], float)
            # khop nguoc: mau o B tai q, tim lai trong A -> phai ve dung p (+-2 px), khong thi vet da troi
            xq, yq = int(round(q[0])), int(round(q[1]))
            tq = B[yq - T:yq + T, xq - T:xq + T]
            wa = A[yq - T - W:yq + T + W, xq - T - W:xq + T + W]
            if tq.shape != (2 * T, 2 * T) or wa.shape != (2 * (T + W), 2 * (T + W)):
                break
            _, _, _, mb = cv2.minMaxLoc(cv2.matchTemplate(wa, tq, cv2.TM_CCOEFF_NORMED))
            if np.hypot(xq - W + mb[0] - p[0], yq - W + mb[1] - p[1]) > 2.0:
                break
            p = q
            out[sg * n * buoc] = (k, p, mv)
            kprev, A = k, B
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", type=int, default=6)
    ap.add_argument("--buoc-goc", type=float, default=30.0)
    ap.add_argument("--toi-da-moi-khung", type=int, default=4)
    ap.add_argument("--bo-qua", type=int, default=0, help="bo qua bay nhieu qua dau hang doi")
    a = ap.parse_args()
    cache = c.ds_cache()
    ds, seen = [], set()
    for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv")):
        if r["qua"] in seen or f"{r['qua']}_{r['dkey']}_{r['cam']}" not in cache:
            continue
        seen.add(r["qua"])
        ds.append(r)
    ds = ds[a.bo_qua:a.bo_qua + a.so]
    rows = []
    for r in ds:
        t0 = time.time()
        s = dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"])
        lq = c.LanQuet(s, r["cam"])
        bt = bien_the(lq)
        n_vet = 0
        for g0 in np.arange(0, 360, a.buoc_goc):
            k0 = lq.tim(1, g0)
            f0 = lq.frames[k0]
            for p0 in ung_vien(lq, k0, f0, a.toi_da_moi_khung):
                vet = do_vet(lq, f0["theta"], p0)
                ncc = np.median([v[2] for d, v in vet.items() if d])
                if min(vet) > -20 or max(vet) < 20 or ncc < 0.85:
                    continue
                n_vet += 1
                for ten, h in bt.items():
                    j0, psi0, ph0, _ = h.ve_vo(np.array([p0[0]]), np.array([p0[1]]), f0["theta"], f0["ru"], f0["rd"])
                    for dl, (k, p, mv) in vet.items():
                        if dl == 0:
                            continue
                        f = lq.frames[k]
                        jf, psi, ph, gan = h.ve_vo(np.array([p[0]]), np.array([p[1]]), f["theta"], f["ru"], f["rd"])
                        if gan[0] or not np.isfinite(psi[0]):
                            continue
                        rows.append(dict(lan_quet=lq.name, bien_the=ten, vet=f"{g0:.0f}_{p0[0]:.0f}_{p0[1]:.0f}",
                                         hang=round(float(j0[0]), 1), delta=dl, phi=round(float(ph[0]), 1),
                                         sai_psi=round(float(c.wrap180(psi[0] - psi0[0])), 2), ncc=round(float(mv), 3)))
        print(f"  {lq.name}: {n_vet} vet ({time.time() - t0:.0f}s)", flush=True)
        del lq, bt
        gc.collect()
    c.ghi_csv(os.path.join(c.OUT, "do_moc.csv"), rows)
    tong = []
    print(f"\nSai so goc vo (do) = psi(quan sat) - psi(khung goc); trung vi |.| / p90 |.| (so diem), theo |phi| quan sat")
    print(f"{'bien the':>9s} {'phia':>5s} " + "".join(f"{f'{BINS[i]}-{BINS[i + 1]}':>18s}" for i in range(len(BINS) - 1)))
    for ten in ("hang", "chung"):
        for phia, sel in (("tren", lambda q: q["phi"] < 0), ("duoi", lambda q: q["phi"] > 0), ("ca", lambda q: True)):
            line = f"{ten:>9s} {phia:>5s} "
            for i in range(len(BINS) - 1):
                q = [x for x in rows if x["bien_the"] == ten and sel(x) and BINS[i] <= abs(x["phi"]) < BINS[i + 1]]
                if len(q) < 10:
                    line += f"{'-':>18s}"
                    continue
                e = np.abs([x["sai_psi"] for x in q])
                line += f"{f'{np.median(e):.1f} / {np.percentile(e, 90):.1f} ({len(q)})':>18s}"
                tong.append(dict(bien_the=ten, phia=phia, phi=f"{BINS[i]}-{BINS[i + 1]}", trung_vi=round(float(np.median(e)), 2),
                                 p90=round(float(np.percentile(e, 90)), 2), n=len(q),
                                 co_dau=round(float(np.median([x["sai_psi"] * np.sign(x["phi"]) for x in q])), 2)))
            print(line)
    c.ghi_csv(os.path.join(c.OUT, "do_moc_tong.csv"), tong)
    print(f"\n-> {os.path.join(c.OUT, 'do_moc.csv')}, do_moc_tong.csv  (co_dau > 0: mo hinh day phi ra xa giua hon that)")


if __name__ == "__main__":
    main()
