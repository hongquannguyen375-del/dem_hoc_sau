"""DONG BO 2 CAMERA cua tung lan quet -> goc lech Delta giua he goc vo CAM_TREN va CAM_DUOI: psi_DUOI = psi_TREN + Delta.

Moi lan quet co sync.json (sync_method = manual_light_flash): den tat roi bat lai 1 lan, ca hai rgb.mp4 deu quay duoc.
  1. Canh den: do sang trung binh tung khung (96x72), 30 s dau video; lay buoc giam manh nhat roi buoc tang manh nhat
     trong 0.3-3 s sau. Thoi diem = luc do sang cat muc giua (noi suy), theo timestamp_unix cua frame_transforms.csv
     va cung cach anh xa khung video -> timestamp nhu chung.LanQuet. Hop le khi thoi gian tat den 2 camera lech
     < 0.15 s. Lech dong ho = trung binh 2 canh (dong ho DUOI + lech = dong ho TREN).
  2. Lech pha: A_X = timestamp khung dau + t0 (meta cache hinh hoc), quy ve dong ho TREN; lp = 360 (A_D - A_T) / P.
     Ca 2 camera tinh goc theo thoi gian quay (khong lat chieu goc): psi = beta - omega A - alpha
     -> Delta = Delta_gia - lp, Delta_gia = goc lech co dinh giua 2 vi tri dat camera tren gia quay.
  3. Uoc luong doc lap tu do sau: s = plan_1 dem_hai_camera.align (loc hai bac 2..10, hang 15-85 %, lat DUOI, tuong
     quan vong) tren DEM cua cache hinh hoc: TREN(a + s) ~ DUOI(a) -> Delta_dem = -s. Tung lan quet co the lech tron
     1 hoc (~72 do); Delta_gia = trung vi vong tron cua (Delta_dem + lp) qua cac lan quet co canh den.
  4. Delta tung lan quet = Delta_gia - lp (co canh den), khong co thi Delta_dem (co "khong chac").
Hang doc truc: vi tri chuan hoa trong doan hang DEM hop le, DUOI lat nguoc (plan_1 FLIP_AX).

  python dong_bo.py [--so 3] [--tat-ca]      # mac dinh: cac lan quet trong hang doi gan nhan (chay tiep tu cho dung)
  python dong_bo.py --tong-hop               # chi tinh lai Delta_gia / Delta tu dong_bo.csv (khong doc video)
Ket qua: outputs/dong_bo.csv (tung lan quet), outputs/dong_bo.json (Delta_gia, do tan).
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

import chung as c
from chung import rv, wrap180
import dem_hai_camera as h2

GIAY_DOC = 30.0
LECH_TAT_MAX = 0.15          # s: thoi gian tat den 2 camera phai gan bang nhau
DEM_LECH = 20.0              # do: |Delta_dem - Delta| lon hon -> co "dem_lech"
CSV = os.path.join(c.OUT, "dong_bo.csv")
JSON = os.path.join(c.OUT, "dong_bo.json")


def do_sang(camdir, giay=GIAY_DOC):
    """(t_tuyet_doi tung khung video, do sang trung binh) cho `giay` dau, anh xa khung -> timestamp nhu LanQuet."""
    t_abs = np.genfromtxt(os.path.join(camdir, "frame_transforms.csv"), delimiter=",", skip_header=1, usecols=1)
    t_rel = rv.frame_times(camdir)
    cap = cv2.VideoCapture(os.path.join(camdir, "rgb.mp4"))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ts, L = [], []
    vi = 0
    while cap.grab():
        di = min(len(t_rel) - 1, int(round(vi * (len(t_rel) - 1) / max(1, n_vid - 1))))
        if t_rel[di] > giay:
            break
        fr = cap.retrieve()[1]
        L.append(float(cv2.resize(fr, (96, 72), interpolation=cv2.INTER_AREA).mean()))
        ts.append(t_abs[0] + t_rel[di])
        vi += 1
    cap.release()
    return np.array(ts), np.array(L), float(t_abs[0])


def cat_muc(ts, L, k0, k1, muc, giam):
    """Thoi diem (noi suy) dau tien trong [k0, k1) do sang cat muc `muc` (giam: tu tren xuong)."""
    for k in range(max(0, k0), min(len(L) - 1, k1)):
        a, b = L[k], L[k + 1]
        if (giam and a >= muc > b) or (not giam and a <= muc < b):
            return ts[k] + (ts[k + 1] - ts[k]) * (a - muc) / (a - b)
    return None


def canh_den(ts, L):
    """(t_tat, t_bat, do_sau_canh) hoac None."""
    if len(L) < 20:
        return None
    d2 = L[2:] - L[:-2]
    k = int(np.argmin(d2))
    if d2[k] > -6:
        return None
    truoc = float(np.median(L[max(0, k - 6):k + 1]))
    fps = 1.0 / max(1e-3, float(np.median(np.diff(ts))))
    lo, hi = k + 3, min(len(d2), k + int(3.0 * fps))
    if hi <= lo:
        return None
    j = lo + int(np.argmax(d2[lo:hi]))
    if d2[j] < 6 or ts[j] - ts[k] < 0.3:
        return None
    tat = float(np.median(L[k + 3:j])) if j > k + 3 else float(L[k + 2])
    sau = float(np.median(L[j + 3:j + 9])) if j + 9 < len(L) else float(L[min(len(L) - 1, j + 2)])
    t_tat = cat_muc(ts, L, k - 2, j, (truoc + tat) / 2, True)
    t_bat = cat_muc(ts, L, j - 2, j + 6, (tat + sau) / 2, False)
    if t_tat is None or t_bat is None:
        return None
    return t_tat, t_bat, min(truoc, sau) - tat


def hang_hop_le(dem):
    ok = np.where(~np.isnan(np.nanmean(dem, 0)).any(1))[0]
    return int(ok[0]), int(ok[-1])


def mot_lan_quet(r):
    s = dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"])
    out = dict(qua=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"])
    hh, den = {}, {}
    for cam in c.CAMS:
        hh[cam] = c.HinhHoc(c.ten(s, cam))
        ts, L, t_dau = do_sang(c.thu_muc(s, cam))
        den[cam] = (canh_den(ts, L), t_dau)
    T, D = hh["CAM_TREN"], hh["CAM_DUOI"]
    out.update(P_T=round(float(T.P), 3), P_D=round(float(D.P), 3), t0_T=round(float(T.t0), 3), t0_D=round(float(D.t0), 3))
    (eT, tdT), (eD, tdD) = den["CAM_TREN"], den["CAM_DUOI"]
    out["den_ok"] = False
    if eT and eD:
        out.update(tat_T=round(eT[1] - eT[0], 3), tat_D=round(eD[1] - eD[0], 3), sau_T=round(eT[2], 1), sau_D=round(eD[2], 1))
        if abs((eT[1] - eT[0]) - (eD[1] - eD[0])) < LECH_TAT_MAX:
            lech = 0.5 * ((eT[0] - eD[0]) + (eT[1] - eD[1]))          # dong ho DUOI + lech = dong ho TREN
            A_T = tdT + T.t0
            A_D = tdD + D.t0 + lech
            out.update(den_ok=True, lech_dong_ho=round(lech, 4), lp=round(float(wrap180(360.0 * (A_D - A_T) / T.P)), 2))
    # DEM trong cache theo goc cu -> delta_dem theo goc cu, doi sang goc that o tong_hop_goc_that (lech_vo)
    sd, cd = h2.align(dict(slit=T._z["dem"]), dict(slit=D._z["dem"]))
    out.update(delta_dem=round(float((-sd) % 360.0), 2), r_dem=round(cd, 3))
    out["hang_T0"], out["hang_T1"] = hang_hop_le(T._z["dem"])
    out["hang_D0"], out["hang_D1"] = hang_hop_le(D._z["dem"])
    return out


def trung_vi_vong(a):
    """Trung vi vong tron (do) + do tan (trung vi |lech|)."""
    a = np.asarray(a, np.float64) % 360.0
    cand = np.arange(0, 360, 0.25)
    cost = np.array([np.median(np.abs(wrap180(a - x))) for x in cand])
    m = float(cand[int(np.argmin(cost))])
    return m, float(cost.min())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--so", type=int, default=0, help="chi lam N lan quet dau (0 = het)")
    ap.add_argument("--tat-ca", action="store_true", help="moi lan quet khong bi loai (ca tap kiem tra cuoi)")
    ap.add_argument("--tong-hop", action="store_true", help="chi tong hop tu dong_bo.csv, khong doc video")
    a = ap.parse_args()
    if a.tong_hop:
        tong_hop(c._doc_csv(CSV))
        return
    if a.tat_ca:
        ds = [r for r in c._doc_csv(c.CHIA_TAP) if r["tap"] != "loai"]
    else:
        seen, ds = set(), []
        for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv")):
            if (r["qua"], r["dkey"]) not in seen:
                seen.add((r["qua"], r["dkey"]))
                ds.append(r)
    if a.so:
        ds = ds[:a.so]
    cu = {(r["qua"], r["dkey"]): r for r in c._doc_csv(CSV)} if not a.so else {}
    rows = []
    t0 = time.time()
    for i, r in enumerate(ds):
        k = (r["qua"], r["dkey"])
        if k in cu and cu[k].get("delta_dem"):
            rows.append(cu[k])
            continue
        try:
            q = mot_lan_quet(r)
        except Exception as e:                       # 1 lan quet loi (thieu cache / video) khong dung ca dot
            print(f"  [{i + 1}/{len(ds)}] {r['qua']} {r['dkey']}: LOI {type(e).__name__}: {e}", flush=True)
            continue
        rows.append(q)
        if not a.so:                                 # ghi sau moi lan quet: bi dung giua chung thi chay tiep duoc
            c.ghi_csv(CSV, rows, list(dict.fromkeys(k for q_ in rows for k in q_)))
        print(f"  [{i + 1}/{len(ds)}] {q['qua']} {q['dkey']}: den {'OK' if q['den_ok'] else 'KHONG'} "
              f"tat T/D {q.get('tat_T', '-')}/{q.get('tat_D', '-')} s, lech dong ho {q.get('lech_dong_ho', '-')} s, "
              f"lp {q.get('lp', '-')}, Delta_dem {q['delta_dem']} (r {q['r_dem']}) ({time.time() - t0:.0f}s)", flush=True)
    tong_hop(rows)


def tong_hop_goc_that(rows):
    """Theo goc that (goc_quay.py, 0 = luc qua bat dau xoay - CUNG 1 thoi diem o ca 2 camera): Delta la HANG SO cua gia
    quay. Hang so = trung vi vong tron cua uoc luong tu DEM (da doi sang goc that). Den chop chi con de kiem lai."""
    gq = {r["ten"]: r for r in c._doc_csv(os.path.join(c.OUT, "goc_quay.csv"))}
    v, kt = [], []
    for q in rows:
        nT, nD = f"{q['qua']}_{q['dkey']}_CAM_TREN", f"{q['qua']}_{q['dkey']}_CAM_DUOI"
        q["delta_dem_moi"] = q["lp_moi"] = ""
        if nT not in gq and nD not in gq:            # ca 2 camera con o goc cu: delta cu (den) van dung voi goc cu
            q["do_goc"] = False
            continue
        q["do_goc"] = True
        if nT not in gq or nD not in gq:             # 1 camera goc moi, 1 camera goc cu: khong so duoc
            q.update(nguon="chua do goc", delta="")
            continue
        lvT, lvD = (c.tinh_lech_vo(c.bang_goc(n), float(gq[n]["t0_cu"]), float(gq[n]["P_cu"])) for n in (nT, nD))
        q["delta_dem_moi"] = round(float((float(q["delta_dem"]) + lvD - lvT) % 360.0), 2)
        nguon = [gq[n].get("nguon") for n in (nT, nD)]
        chac = "KHONG CHAC" not in nguon
        q["nguon"] = "goc" if chac else "khong chac"
        if not chac:
            continue
        v.append(float(q["delta_dem_moi"]))
        if str(q["den_ok"]) == "True" and nguon == ["anh", "anh"]:     # muon goc qua den thi khong con doc lap
            a, b = gq[nT], gq[nD]
            q["lp_moi"] = round(float(wrap180(360.0 * (float(b["t_dau"]) + float(b["t0_eff"]) + float(q["lech_dong_ho"])
                                                       - float(a["t_dau"]) - float(a["t0_eff"])) / float(a["P"]))), 2)
            kt.append(float(q["lp_moi"]))
    hs, tan = trung_vi_vong(v)
    for q in rows:
        if q["do_goc"] and q["nguon"] != "chua do goc":
            q["delta"] = round(hs, 2)
            q["dem_lech"] = bool(abs(float(wrap180(float(q["delta_dem_moi"]) - hs))) > DEM_LECH)
    c.ghi_csv(CSV, rows, list(dict.fromkeys(k for q in rows for k in q)))
    lech = np.abs(wrap180(np.array(v) - hs))
    kt = np.abs(np.array(kt))
    tom = dict(tao_luc=time.strftime("%Y-%m-%d %H:%M:%S"), delta=round(hs, 2), do_tan=round(tan, 2), n=len(v),
               n_trong_5do=int((lech <= 5).sum()), n_trong_15do=int((lech <= 15).sum()), n_lech_30do=int((lech > 30).sum()),
               kiem_den=dict(n=len(kt), trung_vi=round(float(np.median(kt)), 2), p90=round(float(np.percentile(kt, 90)), 2),
                             lon_nhat=round(float(kt.max()), 2)) if len(kt) else None,
               ghi_chu="psi_DUOI = psi_TREN + delta (hang so, goc that cua goc_quay.py); hang chuan hoa trong [hang_0, hang_1], "
                       "DUOI lat nguoc")
    with open(JSON, "w", encoding="utf-8") as fh:
        json.dump(tom, fh, ensure_ascii=False, indent=1)
    print(json.dumps(tom, ensure_ascii=False, indent=1))


def tong_hop(rows):
    if os.path.exists(os.path.join(c.OUT, "goc_quay.csv")):
        tong_hop_goc_that(rows)
    else:
        tong_hop_cu(rows)


def tong_hop_cu(rows):
    """Delta_gia (trung vi vong tron qua cac lan quet co canh den) -> Delta tung lan quet; ghi csv + json."""
    for q in rows:                                   # csv doc lai -> chuoi
        q["den_ok"] = str(q["den_ok"]) == "True"
    dung = [q for q in rows if q["den_ok"]]
    kq = {}
    for dau in (+1, -1):                             # Delta = Delta_gia - dau * lp: chon dau cho cum chat hon
        m, tan = trung_vi_vong([float(q["delta_dem"]) + dau * float(q["lp"]) for q in dung]) if dung else (0.0, 999.0)
        kq[dau] = (m, tan)
    dau = min(kq, key=lambda d: kq[d][1])
    dg, tan = kq[dau]
    for q in rows:
        if q["den_ok"]:
            q["delta"] = round(float((dg - dau * float(q["lp"])) % 360.0), 2)
            q["nguon"] = "den"
        else:
            q["delta"] = float(q["delta_dem"])
            q["nguon"] = "dem (khong chac)"
        q["dem_lech"] = bool(abs(float(wrap180(float(q["delta_dem"]) - q["delta"]))) > DEM_LECH)
    c.ghi_csv(CSV, rows, list(dict.fromkeys(k for q in rows for k in q)))
    lech = [abs(float(wrap180(float(q["delta_dem"]) + dau * float(q["lp"]) - dg))) for q in dung]
    tom = dict(tao_luc=time.strftime("%Y-%m-%d %H:%M:%S"), delta_gia=round(dg, 2), dau_lp=dau, do_tan=round(tan, 2),
               do_tan_dau_kia=round(kq[-dau][1], 2), n=len(rows), n_den=len(dung),
               n_trong_5do=int(sum(x <= 5 for x in lech)), n_trong_15do=int(sum(x <= 15 for x in lech)),
               n_dem_lech=int(sum(q["dem_lech"] for q in rows)),
               ghi_chu="psi_DUOI = psi_TREN + delta (tung lan quet o dong_bo.csv); hang: vi tri chuan hoa trong "
                       "[hang_0, hang_1], DUOI lat nguoc")
    with open(JSON, "w", encoding="utf-8") as fh:
        json.dump(tom, fh, ensure_ascii=False, indent=1)
    print(f"\nDelta_gia = {dg:.1f} do (dau lp {dau:+d}); do tan trung vi {tan:.1f} do (dau kia {kq[-dau][1]:.1f}); "
          f"{len(dung)}/{len(rows)} lan quet co canh den; trong 5 do: {tom['n_trong_5do']}, trong 15 do: {tom['n_trong_15do']}; "
          f"dem lech > {DEM_LECH:.0f} do: {tom['n_dem_lech']}")
    print(f"-> {CSV}, {JSON}")


if __name__ == "__main__":
    main()
