"""GOC QUAY THAT cua tung khung video: 0 do = tu the qua dung yen ngay truoc khi bat dau xoay.

Vi sao: plan_1 (thu_nghiem_pushbroom.estimate_timing) lay t0 theo muc thay doi depth -> co luc lay nham luc den chop
/ nguoi thao tac (qua con dung yen), va coi toc do deu ngay tu t0 trong khi motor tang toc ~3 s dau, giam toc ~4 s cuoi.

Cach do (chi dung video RGB, anh xam 160x120 da chuan hoa do sang):
  1. ts, te = doan chuyen dong dai nhat (lech anh giua 2 khung lien tiep).
  2. P = chu ky: khung i trong doan deu giong nhat khung i + P.
  3. Tu the dung yen (truoc ts) giong nhat khung nao o vong 2 (toc do deu) -> luc do la 360 do. Trong doan deu:
     theta(t) = 360 (t - t0_eff) / P, t0_eff = t_khop - P.
  4. Doan tang toc: so tung khung voi vong 2; doan giam toc: so voi 1 vong truoc -> theta do duoc, khong suy tu thoi gian.

  python goc_quay.py N1V11C2 27082026        # thu 1 lan quet (ca 2 camera)
  python goc_quay.py --danh-sach             # moi dong hang doi gan nhan (chay tiep tu cho dung)
  python goc_quay.py --sua                   # sau khi do: doi chieu 2 camera, gan nguon goc (chay lai duoc)
Ket qua: outputs/goc_quay/<ten>.npz (t, theta tung khung video), outputs/goc_quay.csv
"""
import argparse
import os
import time

import cv2
import numpy as np

import chung as c
from chung import rv, wrap180

DIR = os.path.join(c.OUT, "goc_quay")
CSV = os.path.join(c.OUT, "goc_quay.csv")
W, H = 160, 120
LECH_KHOP = 1.5              # do: duong goc 2 camera coi la trung nhau (p95 ca luot quay)


def doc_video(camdir):
    """(t tung khung - cung anh xa nhu chung.LanQuet, anh xam chuan hoa N x HW, t tuyet doi khung dau)."""
    t = rv.frame_times(camdir)
    t_dau = float(np.genfromtxt(os.path.join(camdir, "frame_transforms.csv"), delimiter=",", skip_header=1, usecols=1,
                                max_rows=1))
    cap = cv2.VideoCapture(os.path.join(camdir, "rgb.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    F, ts = np.empty((n + 8, W * H), np.float32), []      # cap phat 1 lan: may it RAM
    while len(ts) < len(F) and cap.grab():
        g = cv2.cvtColor(cv2.resize(cap.retrieve()[1], (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = g.astype(np.float32)
        F[len(ts)] = ((g - g.mean()) / (g.std() + 1e-6) * 40).astype(np.float32).ravel()
        ts.append(t[min(len(t) - 1, int(round((len(ts)) * (len(t) - 1) / max(1, n - 1))))])
    cap.release()
    return np.array(ts), F[:len(ts)], t_dau


def khop(F, f, j0, j1, t):
    """Thoi diem (noi suy) trong [j0, j1) co anh giong f nhat, va do khac nho nhat."""
    j0, j1 = max(0, j0), min(len(F), j1)
    if j1 - j0 < 3:
        return np.nan, np.nan
    d = np.abs(F[j0:j1] - f).mean(1)
    k = int(np.argmin(d))
    tk = t[j0 + k]
    if 0 < k < len(d) - 1:
        a, b, e = d[k - 1], d[k], d[k + 1]
        den = a - 2 * b + e
        if den > 0:
            s = 0.5 * (a - e) / den
            tk += s * (t[j0 + k + 1] - t[j0 + k - 1]) / 2
    return float(tk), float(d[k])


def do_goc(t, F):
    """theta (do, tong cong 0..~720) tung khung + thong tin."""
    dt = float(np.median(np.diff(t)))
    m = np.r_[0.0, [np.abs(F[i + 1] - F[i]).mean() for i in range(len(F) - 1)]]
    ms = np.convolve(m, np.ones(5) / 5, mode="same")
    cao = np.percentile(ms, 60)
    on = ms > 0.15 * cao
    segs, s0 = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and s0 is None:
            s0 = i
        elif not v and s0 is not None:
            segs.append((s0, i))
            s0 = None
    a, b = max(segs, key=lambda q: q[1] - q[0])
    ts, te = t[a], t[min(b, len(t) - 1)]
    ix = lambda x: int(np.searchsorted(t, x))
    # den chop / nguoi thao tac ngay truoc khi xoay co the dinh lien doan xoay: lay luc chuyen dong vuot nua muc deu
    # roi lui ve cho yen nhat trong 5 s truoc do = luc qua dung yen ngay truoc khi xoay
    len_ = np.convolve(ms > 0.5 * cao, np.ones(int(2 / dt)), mode="full")[int(2 / dt) - 1:]      # 2 s lien tuc
    k0 = int(np.argmax(len_[a:b] >= 0.9 * int(2 / dt))) + a
    w = slice(max(0, k0 - int(5 / dt)), max(1, k0))
    yen = int(np.argmin(np.convolve(ms, np.ones(5) / 5, mode="same")[w])) + w.start
    len_yen = ms < max(0.06 * cao, 1.5 * ms[yen])
    i = yen
    while i < k0 and len_yen[i]:
        i += 1
    ts = t[i]
    # chu ky
    ps = []
    for i in range(ix(ts + 6), max(ix(ts + 6) + 1, ix(te - 6 - 22)), 3):
        tk, _ = khop(F, F[i], ix(t[i] + 17), ix(t[i] + 23), t)
        if np.isfinite(tk):
            ps.append(tk - t[i])
    P = float(np.median(ps)) if ps else np.nan
    # tu the dung yen -> vong 2
    nghi = F[max(0, yen - 3):yen + 4].mean(0)
    tm, dm = khop(F, nghi, ix(ts + P - 1.5), ix(ts + P + 7), t)
    t0e = tm - P
    lin = 360.0 * (t - t0e) / P
    th = lin.copy()
    d0, d1 = ix(t0e - 4.5), min(len(t), ix(t0e + 5))                 # tang toc nam trong [t0_eff - 4.5, + 5] s
    th[:d0] = 0.0
    for i in range(d0, d1):                                          # so voi vong 2
        tk, _ = khop(F, F[i], ix(max(t[i], t0e) + P - 1.5), ix(t0e + P + max(0.0, t[i] - t0e) + 2.5), t)
        if np.isfinite(tk):
            th[i] = 360.0 * (tk - t0e) / P - 360.0
    for i in range(ix(te - 7), len(t)):                              # giam toc + dung: so voi 1 vong truoc
        x = min(t[i], te)
        tk, _ = khop(F, F[i], ix(x - P - 6), ix(x - P + 1.5), t)
        if np.isfinite(tk):
            th[i] = 360.0 * (tk - t0e) / P + 360.0
    for lo, hi in ((d0, d1), (ix(te - 7), len(t))):                  # khu nhieu le + don dieu
        v = np.array([np.median(th[max(0, i - 2):i + 3]) for i in range(lo, hi)])
        th[lo:hi] = np.maximum.accumulate(v)
    th[:d1] = np.maximum(th[:d1], 0.0)
    ts = float(t[int(np.argmax(th > 0.7))])                          # luc qua bat dau xoay (theo anh)
    ke = float(np.median(np.abs(np.diff(F[ix(ts + 8):ix(te - 8)], axis=0)).mean(1)))
    return th, dict(ts=ts, te=te, t_yen=float(t[yen]), P=P, P_tan=float(np.percentile(np.abs(np.array(ps) - P), 90)) if ps else np.nan, t0_eff=t0e,
                    tre=t0e - ts, theta_dau=float(th[max(0, ix(ts) - 1)]), theta_cuoi=float(np.median(th[-15:])),
                    khac_nghi=dm, khac_ke=ke, dt=dt)


def mot_camera(s, cam):
    name = c.ten(s, cam)
    t, F, t_dau = doc_video(c.thu_muc(s, cam))
    th, q = do_goc(t, F)
    os.makedirs(DIR, exist_ok=True)
    np.savez_compressed(os.path.join(DIR, name + ".npz"), t=t, theta=th.astype(np.float32), theta_anh=th.astype(np.float32))
    h = c.HinhHoc(name)
    q.update(ten=name, t_dau=t_dau, t0_cu=h.t0, P_cu=h.P, lech_cu=float(wrap180(360.0 * (h.t0 - q["t0_eff"]) / q["P"])))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in q.items()}


def so_hai_camera(nT, nD, rows, db):
    """So ca duong goc theta(t) cua 2 camera tren cung 1 dong ho (cung 1 motor -> phai trung nhau).
    Dong ho: den chop (dong_bo.csv); khong co den thi khop t0_eff - khi do doan deu trung theo cach dung, nhung sai goc 0
    cua 1 camera van lo ra o doan tang toc va tong goc."""
    a, b = rows[nT], rows[nD]
    f = lambda r, k: float(r[k])
    sid, dk = nT[:-len("_CAM_TREN")].rsplit("_", 1)
    d = db.get((sid, dk))
    den = bool(d) and str(d["den_ok"]) == "True"
    dt = f(b, "t_dau") + float(d["lech_dong_ho"]) - f(a, "t_dau") if den else f(a, "t0_eff_anh") - f(b, "t0_eff_anh")
    zT, zD = np.load(os.path.join(DIR, nT + ".npz")), np.load(os.path.join(DIR, nD + ".npz"))
    thT, thD = zT["theta_anh"], zD["theta_anh"]
    tb = zD["t"] + dt
    m = (tb > zT["t"][0]) & (tb < zT["t"][-1]) & (thD > 0.5)
    e = np.interp(tb[m], zT["t"], thT) - thD[m]
    giua = (thD[m] > 30) & (thD[m] < 640)
    lech = float(np.percentile(np.abs(e), 95)) if m.any() else 999.0
    med = float(np.median(e[giua])) if giua.any() else 999.0
    tan = float(np.percentile(np.abs(e[giua] - med), 95)) if giua.any() else 999.0
    dP = abs(f(a, "P_anh") - f(b, "P_anh"))
    dc = abs(f(a, "theta_cuoi") - f(b, "theta_cuoi"))
    return dict(den=den, dt=dt, lech=lech, giua=med, tan=tan, dP=dP, dc=dc, khop=lech < LECH_KHOP and dP < 0.05 and dc < 2.0)


def sua_theo_camera_kia():
    """Doi chieu 2 camera cua tung lan quet (so_hai_camera), chay lai bao nhieu lan cung cho cung ket qua (goc do tu anh
    giu nguyen o theta_anh / t0_eff_anh / P_anh):
      - duong goc trung nhau -> "anh" (dung goc tu do cua moi camera);
      - khong trung, dung 1 camera dat nguong don le (tot) -> camera kia muon goc qua den chop: "camera kia";
      - con lai -> "KHONG CHAC"; neu hai duong chi lech nhau 1 hang so (sai goc 0) thi van quy ve chung 1 goc 0 (camera
        khop tu the nghi tot hon) de so hoc 2 camera an khop."""
    rows = {r["ten"]: r for r in c._doc_csv(CSV)}
    db = {(r["qua"], r["dkey"]): r for r in c._doc_csv(os.path.join(c.OUT, "dong_bo.csv"))}
    for n, q in rows.items():
        p = os.path.join(DIR, n + ".npz")
        with np.load(p) as z:
            z = {k: z[k] for k in z.files}
        for k in ("t0_eff", "P", "lech_cu"):
            q[k + "_anh"] = q.get(k + "_anh") or q[k]
            q[k] = q[k + "_anh"]
        if "theta_anh" not in z or not np.array_equal(z["theta"], z["theta_anh"]):
            z["theta"] = z.setdefault("theta_anh", z["theta"])
            np.savez_compressed(p, **z)
        q.update(nguon="", khop_2cam="", lech_2cam="")

    def muon(n, kia, dt):                                 # t(n) + dt = t(kia)
        z, k = np.load(os.path.join(DIR, n + ".npz")), np.load(os.path.join(DIR, kia + ".npz"))
        z = {x: z[x] for x in z.files}
        th = np.interp(z["t"] + dt, k["t"], k["theta_anh"])
        np.savez_compressed(os.path.join(DIR, n + ".npz"), t=z["t"], theta=th.astype(np.float32), theta_anh=z["theta_anh"])
        q, r = rows[n], rows[kia]
        t0 = float(r["t0_eff"]) - dt
        q.update(t0_eff=round(t0, 4), P=r["P"], lech_cu=round(float(wrap180(360.0 * (float(q["t0_cu"]) - t0) / float(r["P"]))), 2))

    for n, q in rows.items():
        if not n.endswith("CAM_TREN"):
            continue
        kia = n[:-len("CAM_TREN")] + "CAM_DUOI"
        if kia not in rows:
            continue
        r, s = rows[kia], so_hai_camera(n, kia, rows, db)
        q["lech_2cam"] = r["lech_2cam"] = round(s["lech"], 2)
        q["khop_2cam"] = r["khop_2cam"] = ("den" if s["den"] else "khong den") if s["khop"] else "KHONG"
        if s["khop"]:
            q["nguon"] = r["nguon"] = "anh"
            continue
        tq, tr = tot(q), tot(r)
        mo_ta = f"{n[:-9]}: 2 camera lech {s['lech']:.1f} do (giua {s['giua']:+.1f} +- {s['tan']:.1f}, P lech {s['dP']:.2f} s)"
        if s["den"] and tq != tr:
            if tq:
                q["nguon"], r["nguon"] = "anh", "camera kia"
                muon(kia, n, s["dt"])
            else:
                q["nguon"], r["nguon"] = "camera kia", "anh"
                muon(n, kia, -s["dt"])
            print(f"  {mo_ta} -> muon goc {'CAM_TREN' if tq else 'CAM_DUOI'}")
            continue
        q["nguon"] = r["nguon"] = "KHONG CHAC"
        ghi = ""
        if s["den"] and s["tan"] < LECH_KHOP and s["dP"] < 0.05:
            ti = lambda x: float(x["khac_nghi"]) / float(x["khac_ke"])
            if ti(q) <= ti(r):
                muon(kia, n, s["dt"])
            else:
                muon(n, kia, -s["dt"])
            ghi = f", chung goc 0 theo {'CAM_TREN' if ti(q) <= ti(r) else 'CAM_DUOI'}"
        print(f"  {mo_ta} -> KHONG CHAC{ghi}")
    for n, q in rows.items():                             # camera le (camera kia chua / khong do duoc)
        if not q["nguon"]:
            q["nguon"] = "anh" if tot(q) else "KHONG CHAC"
            print(f"  {n}: chi co 1 camera -> {q['nguon']}")
    c.ghi_csv(CSV, list(rows.values()), list(dict.fromkeys(k for r in rows.values() for k in r)))
    print({v: sum(r["nguon"] == v for r in rows.values()) for v in sorted({r["nguon"] for r in rows.values()})})


def in_dong(q):
    print(f"  {q['ten']}: xoay {q['ts']:.1f}-{q['te']:.1f}s, P {q['P']:.3f} (cu {q['P_cu']:.2f}), tre tang toc {q['tre']:.2f}s, "
          f"goc cuoi {q['theta_cuoi']:.1f}, khop tu the nghi {q['khac_nghi']:.1f} (khung ke nhau {q['khac_ke']:.1f}); "
          f"goc 0 cu lech {q['lech_cu']:+.0f} do" + ("" if tot(q) else "   <<< doi chieu camera kia (--sua)"), flush=True)


def tot(q):
    """Nguong don le cua 1 camera (chat: motor khong phai luc nao cung quay dung 720 do) - chi dung de chon camera dang
    tin khi 2 camera khong trung nhau, xem sua_theo_camera_kia."""
    f = lambda k: float(q[k])
    return abs(f("theta_cuoi") - 720) < 2.5 and f("khac_nghi") < 1.4 * f("khac_ke") and 0.8 < f("tre") < 3.2 and abs(f("P") - 20) < 0.4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("qua", nargs="?")
    ap.add_argument("ngay", nargs="?")
    ap.add_argument("--danh-sach", action="store_true")
    ap.add_argument("--sua", action="store_true", help="doi chieu 2 camera -> nguon goc tung camera (sau khi chay het)")
    a = ap.parse_args()
    if a.sua:
        sua_theo_camera_kia()
        return
    if a.danh_sach:
        ds = [(dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"]), r["cam"])
              for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv"))]
    else:
        s = c.tim_lan_quet(a.qua, a.ngay)
        ds = [(s, cam) for cam in c.CAMS]
    rows = {r["ten"]: r for r in c._doc_csv(CSV)}
    t0 = time.time()
    for i, (s, cam) in enumerate(ds):
        name = c.ten(s, cam)
        if a.danh_sach and name in rows and os.path.exists(os.path.join(DIR, name + ".npz")):
            continue
        try:
            q = mot_camera(s, cam)
        except Exception as e:
            print(f"  [{i + 1}/{len(ds)}] {name}: LOI {type(e).__name__}: {e}", flush=True)
            continue
        rows[name] = q
        c.ghi_csv(CSV, list(rows.values()), list(dict.fromkeys(k for r in rows.values() for k in r)))
        print(f"[{i + 1}/{len(ds)}] {time.time() - t0:.0f}s", end="")
        in_dong(q)


if __name__ == "__main__":
    main()
