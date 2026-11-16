"""Dem hoc theo "vet go" tren DEM: giu duoc ca hoc nho (thap, chi phinh o mot doan).

Hoc nho chi de lai go cao 0.5-3 mm (hoc lon 15-40 mm) va chi o mot doan doc qua, nen cach dem
cu (hai troi k=3..5, mode so dinh tren doan 25-75%) bo qua. O day:
 1. DEM: tren truc ("slit") hoac ghep nhieu duong quet ("fused", dem_ghep.fused_dem), loc hai bac
    2..K, tuy chon lam muot doc truc (Gauss S hang) de trung binh gai.
 2. Nguong theo nhieu cua chinh lan quet: sigma = MAD((vong1 - vong2)/sqrt2); dinh moi hang can
    prominence >= c*sigma (khong dung nguong mm tuyet doi).
 3. Noi dinh qua cac hang thanh vet (lech <= TOL do, ho <= GAP hang), xet ca chieu dai A->B.
 4. Giu vet dai >= Lmin * so hang hop le va lap lai o tung vong quay (>= SUPPORT so hang cua vet
    co dinh gan do trong DEM cua vong do).
 5. Gop vet cach nhau < MERGE do. So hoc = so vet. Vet dai >= 50% va cao >= 30% vet cao nhat la
    hoc lon, con lai la hoc nho.

Chay:
  python dem_theo_vet.py --tao-cache [sample ...]   # doc du lieu (can o), luu DEM vao outputs/theo_vet/cache
  python dem_theo_vet.py --luoi                     # quet tham so tren cache (bo dev)
  python dem_theo_vet.py [--cfg src=fused,K=14,c=3,Lmin=0.2,S=3]   # dem, ghi ket_qua.csv + anh DEM co vet
"""
import argparse
import csv
import glob
import itertools
import json
import os
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

import so_sanh_anh_goc as ss
import thu_nghiem_pushbroom as tn
from dem_ghep import K_WIDE, AxisGeo, fused_dem, offset_lines

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "theo_vet")
CACHE = os.path.join(OUT, "cache")
NA = int(round(360 / tn.ANG_STEP))
TOL, GAP, MERGE, SUPPORT = 6.0, 2, 15.0, 0.5     # do, hang, do, ti le
BIG_LEN, BIG_H = 0.5, 0.3
CFG = dict(src="slit", K=14, S=3.0, feat="k", s=8.0, c=1.0, Lmin=0.25)
# go hoc nho chi 0.5-3 mm, ngang nhieu tung o (sigma 0.6-1.9 mm): no noi len nho lap lai qua nhieu hang,
# nen nguong moi hang thap (c < 2) va dua vao do dai vet + lap lai o 2 vong.
# feat: "h" = dinh do cao, "k" = dinh do loi (LoG thang s do). Vong ngoai = cach loc, vong trong = nguong.
# DEM ghep lam mo hoc nho (bi che khi nhin xien) -> luoi chi dung DEM tren truc.
GRID_PREP = dict(src=("slit",), K=(10, 14, 18), S=(0.0, 3.0), feat=("h", "k", "g"), s=(6.0, 10.0))
GRID_THR = dict(c=(0.5, 1.0, 2.0), Lmin=(0.15, 0.25, 0.35))
MAGENTA, GRAY = (255, 0, 255), (150, 150, 150)


# ---------------------------------------------------------------- cache DEM
def dev_sessions():
    for day, sid in tn.DEFAULT_SAMPLES:
        for sd in sorted(glob.glob(os.path.join(tn.ROOT, day, sid, "*") + os.sep)):
            if not os.path.basename(sd.rstrip("\\/")).startswith("._"):
                yield day, sid, sd


def cache_path(day, sid, session, cam):
    return os.path.join(CACHE, f"{sid}_{day}_{session}_{cam}.npz")


def build_cache(day, sid, session_dir, cam, gtd):
    session = os.path.basename(session_dir.rstrip("\\/"))
    camdir = os.path.join(session_dir, cam)
    path = cache_path(day, sid, session, cam)
    if not os.path.isdir(camdir) or os.path.exists(path):
        return None
    t_run = time.time()
    r = tn.analyze_cam(camdir)
    geo = AxisGeo(r["a"], r["b"], r["cols"], r["D"].shape[1:])
    lines = offset_lines(r["D"], r["t"], r["t0"], r["t1"], r["P"], r["H"], geo)
    fused, n_lines = fused_dem(r["revs"], lines)
    slit = [tn.bandpass(G, 2, K_WIDE) for G in r["revs"]]
    n_fft, _ = tn.fft_count(r["Hm"])
    loc = gtd.get(tn.gt_key(sid))
    meta = dict(day=day, sid=sid, session=session, cam=cam, gt=len(loc) if loc else None,
                n_small=tn.small_count(loc) if loc else None, n_fft=n_fft, P=float(r["P"]),
                corr=float(r["corr"]) if r["corr"] == r["corr"] else None, n_lines=n_lines,
                shifts=[(l["f"], None if l["shift"] is None else float(l["shift"]),
                         None if l["corr"] is None else float(l["corr"])) for l in lines])
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, slit=np.stack(slit), fused=np.stack(fused), meta=json.dumps(meta))
    return path, n_lines, time.time() - t_run


def load_caches(srcs=("slit", "fused")):
    out = []
    for p in sorted(glob.glob(os.path.join(CACHE, "*.npz"))):
        with np.load(p) as z:
            out.append(dict(meta=json.loads(str(z["meta"])), **{k: z[k] for k in srcs}))
    return out


# ---------------------------------------------------------------- dem theo vet
def smooth_rows(G, S):
    """Lam muot Gauss doc truc (theo hang) tren tung doan hang hop le lien tiep."""
    if not S:
        return G
    out = G.copy()
    idx = np.where(~np.isnan(G).any(1))[0]
    for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        if len(run) > 1:
            out[run] = gaussian_filter1d(G[run], S, axis=0, mode="nearest")
    return out


def convexity(G, K, s_deg):
    """Do loi theo goc: -d2h/da2 lam muot Gauss thang s_deg (LoG), giu hai bac 2..K.

    Go hoc nho nam trong long ranh rong giua 2 hoc lon thuong khong phai dinh do cao (chi lam day
    ranh phang ra), nhung van la dinh cua do loi.
    """
    out = np.full_like(G, np.nan)
    k = np.arange(G.shape[1] // 2 + 1)
    w = (k * np.pi / 180.0) ** 2 * np.exp(-0.5 * (k * np.radians(s_deg)) ** 2)   # mm/do^2
    w[:2] = 0
    w[K + 1:] = 0
    for j, g in enumerate(G):
        if not np.isnan(g).any():
            out[j] = np.fft.irfft(np.fft.rfft(g) * w, len(g))
    return out


def prep(revs_wide, K, S, feat="h", s_deg=8.0):
    if feat == "k":
        revs = [smooth_rows(convexity(G, K, s_deg), S) for G in revs_wide]
    elif feat == "g":                                # ranh = do lom (-do loi)
        revs = [smooth_rows(-convexity(G, K, s_deg), S) for G in revs_wide]
    else:
        revs = [smooth_rows(tn.bandpass(G, 2, K), S) for G in revs_wide]
    with np.errstate(all="ignore"):
        H = np.nanmean(np.stack(revs), 0)
    return H, revs


def noise_sigma(revs, H):
    """Do lech chuan nhieu cua 1 o DEM: tu chenh lech 2 vong (thieu vong 2 -> chenh lech 2 hang ke)."""
    d = (revs[0] - revs[1]) if len(revs) >= 2 else np.diff(H, axis=0)
    d = d[np.isfinite(d)] / np.sqrt(2)
    return float(1.4826 * np.median(np.abs(d - np.median(d)))) if len(d) else 1.0


def row_peaks(H, thr, absolute=False):
    """Dinh tren tung hang (vong tron), prominence >= thr; absolute: gia tri dinh cung phai >= thr."""
    out = []
    for row in H:
        if np.isnan(row).any():
            out.append(None)
            continue
        n = len(row)
        p, _ = find_peaks(np.concatenate([row, row, row]), prominence=thr, height=thr if absolute else None)
        out.append(p[(p >= n) & (p < 2 * n)] - n)
    return out


def cdist(a, b):
    d = abs(a - b) % NA
    return min(d, NA - d)


def link(peaks, tol, gap):
    """Noi dinh qua cac hang: moi vet = {'rows': [...], 'pos': [...]} (pos = o goc)."""
    tracks, active = [], []
    for j, pk in enumerate(peaks):
        if pk is not None and len(pk):
            cand = sorted((cdist(tr["pos"][-1], p), ti, pi)
                          for ti, tr in enumerate(active) for pi, p in enumerate(pk))
            ut, up = set(), set()
            for dd, ti, pi in cand:
                if dd > tol or ti in ut or pi in up:
                    continue
                tr = active[ti]
                tr["rows"].append(j)
                tr["pos"].append(int(pk[pi]))
                tr["last"] = j
                ut.add(ti)
                up.add(pi)
            for pi, p in enumerate(pk):
                if pi not in up:
                    tr = dict(rows=[j], pos=[int(p)], last=j)
                    tracks.append(tr)
                    active.append(tr)
        active = [tr for tr in active if j - tr["last"] <= gap]
    return tracks


def circ_mean(pos):
    a = np.asarray(pos) * 2 * np.pi / NA
    return float(np.arctan2(np.sin(a).mean(), np.cos(a).mean()) * NA / (2 * np.pi)) % NA


def support(tr, rpk, tol):
    hit = tot = 0
    for j, p in zip(tr["rows"], tr["pos"]):
        if rpk[j] is None:
            continue
        tot += 1
        hit += bool(len(rpk[j])) and min(cdist(p, q) for q in rpk[j]) <= tol
    return hit / tot if tot else 0.0


def merge(tracks, dist):
    """Gop cac vet co vi tri trung binh cach nhau < dist (o goc) - cung mot hoc bi dut doan."""
    parent = list(range(len(tracks)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in itertools.combinations(range(len(tracks)), 2):
        if cdist(tracks[i]["mean"], tracks[j]["mean"]) < dist:
            parent[find(i)] = find(j)
    groups = {}
    for i, tr in enumerate(tracks):
        groups.setdefault(find(i), []).append(tr)
    out = []
    for g in groups.values():
        rows = [r for tr in g for r in tr["rows"]]
        pos = [p for tr in g for p in tr["pos"]]
        out.append(dict(rows=rows, pos=pos, mean=circ_mean(pos), sup=min(tr["sup"] for tr in g)))
    return out


def count_vet(revs_wide, K, c, Lmin, S, feat="h", s_deg=8.0):
    H, revs = prep(revs_wide, K, S, feat, s_deg)
    res = count_from(H, revs, c, Lmin, absolute=feat == "g")
    res["Hh"] = H if feat == "h" else prep(revs_wide, K, S)[0]     # DEM do cao de ve
    return res


def count_from(H, revs, c, Lmin, absolute=False):
    """Dem vet tren ban do dac trung H (do cao, do loi hoac do lom) va ban do tung vong revs.

    absolute=True (dem ranh): dinh do lom phai lom that (gia tri >= nguong), khong chi nho hon xung quanh.
    """
    valid = ~np.isnan(H).any(1)
    nv = max(1, int(valid.sum()))
    sigma = noise_sigma(revs, H)
    thr = c * sigma
    tol = TOL / tn.ANG_STEP
    tracks = link(row_peaks(H, thr, absolute), tol, GAP)
    rpks = [row_peaks(R, thr, absolute) for R in revs] if len(revs) >= 2 else []
    keep, drop = [], []
    for tr in tracks:
        tr["mean"] = circ_mean(tr["pos"])
        tr["sup"] = min((support(tr, rp, tol) for rp in rpks), default=1.0)
        L = len(set(tr["rows"])) / nv
        (keep if L >= Lmin and tr["sup"] >= SUPPORT else drop).append(tr)
    keep = merge(keep, MERGE / tn.ANG_STEP)
    for tr in keep:
        tr["L"] = len(set(tr["rows"])) / nv
        tr["h"] = float(np.median([H[j, p] for j, p in zip(tr["rows"], tr["pos"])]))
    hmax = max((tr["h"] for tr in keep), default=0.0)
    for tr in keep:
        tr["big"] = tr["L"] >= BIG_LEN and tr["h"] >= BIG_H * hmax
    keep.sort(key=lambda tr: tr["mean"])
    nb = sum(tr["big"] for tr in keep)
    # do on dinh giua 2 vong; chi 1 vong thi sigma (tu hang ke) qua nho -> khong dung de chon camera
    snr = float(np.nanstd(H[valid]) / (sigma + 1e-12)) if valid.any() and len(revs) >= 2 else 0.0
    return dict(n=len(keep), n_big=nb, n_small=len(keep) - nb, tracks=keep, dropped=drop, sigma=sigma, thr=thr, H=H, snr=snr)


# ---------------------------------------------------------------- danh gia
def evaluate(caches, cfg):
    rows = []
    for z in caches:
        m = z["meta"]
        res = count_vet(z[cfg["src"]], cfg["K"], cfg["c"], cfg["Lmin"], cfg["S"], cfg.get("feat", "h"), cfg.get("s", 8.0))
        rows.append((m, res))
    return rows


def summary(rows, key="n"):
    """(dung, tong) cho nhom co hoc nho / khong co hoc nho; chi tinh lan quet co GT."""
    s = {"co": [0, 0], "khong": [0, 0]}
    for m, res in rows:
        if m["gt"] is None:
            continue
        pred = res[key] if isinstance(res, dict) else res
        g = s["co" if m["n_small"] else "khong"]
        g[0] += pred == m["gt"]
        g[1] += 1
    return s


def per_fruit(rows):
    """Moi qua 1 ket qua: lay camera co snr cao nhat (2 vong khop nhau nhat)."""
    best = {}
    for m, res in rows:
        k = (m["sid"], m["day"], m["session"])
        if k not in best or res["snr"] > best[k][1]["snr"]:
            best[k] = (m, res)
    return list(best.values())


def fmt_sum(s):
    a, b = s["co"], s["khong"]
    return f"tong {a[0] + b[0]}/{a[1] + b[1]}   co hoc nho {a[0]}/{a[1]}   khong co {b[0]}/{b[1]}"


def run_grid(caches):
    base = [(z["meta"], z["meta"]["n_fft"]) for z in caches]
    print("FFT cu (k=3..5), theo lan quet:", fmt_sum(summary(base)))
    print("FFT cu, theo qua (chi CAM_TREN):", fmt_sum(summary([b for b in base if b[0]["cam"] == "CAM_TREN"])), flush=True)
    results = []
    pk, tk = list(GRID_PREP), list(GRID_THR)
    keys = pk + tk
    head = keys + ["qua_dung", "qua_co_nho", "qua_khong_nho", "lan_quet_dung", "quet_co_nho", "quet_khong_nho"]

    def csv_row(fq_tot, sc_tot, cfg, sm, fq):
        return [cfg[k] for k in keys] + [fq_tot, f"{fq['co'][0]}/{fq['co'][1]}", f"{fq['khong'][0]}/{fq['khong'][1]}",
                                         sc_tot, f"{sm['co'][0]}/{sm['co'][1]}", f"{sm['khong'][0]}/{sm['khong'][1]}"]

    os.makedirs(OUT, exist_ok=True)
    tam = open(os.path.join(OUT, "luoi_tam.csv"), "w", newline="", encoding="utf-8-sig")   # ghi dan, phong bi dung giua chung
    wt = csv.writer(tam)
    wt.writerow(head)
    combos = []
    for pv in itertools.product(*(GRID_PREP[k] for k in pk)):
        pc = dict(zip(pk, pv))
        if pc["feat"] == "h":
            pc["s"] = 0.0
        if tuple(pc.values()) not in combos:
            combos.append(tuple(pc.values()))
    n_thr = int(np.prod([len(v) for v in GRID_THR.values()]))
    print(f"{len(combos)} cach loc x {n_thr} nguong = {len(combos) * n_thr} cau hinh", flush=True)
    t_start = time.time()
    seen = set()
    for pv in itertools.product(*(GRID_PREP[k] for k in pk)):
        pc = dict(zip(pk, pv))
        if pc["feat"] == "h":
            pc["s"] = 0.0                       # s chi dung cho do loi
        key = tuple(pc.values())
        if key in seen:
            continue
        seen.add(key)
        prepped = [(z["meta"], prep(z[pc["src"]], pc["K"], pc["S"], pc["feat"], pc["s"])) for z in caches]
        for tv in itertools.product(*(GRID_THR[k] for k in tk)):
            tc = dict(zip(tk, tv))
            rows = [(m, count_from(H, revs, tc["c"], tc["Lmin"], pc["feat"] == "g")) for m, (H, revs) in prepped]
            sm = summary(rows)
            fq = summary(per_fruit(rows))
            r = (fq["co"][0] + fq["khong"][0], sm["co"][0] + sm["khong"][0], {**pc, **tc}, sm, fq)
            results.append(r)
            wt.writerow(csv_row(*r))
        tam.flush()
        best = max(results, key=lambda x: (x[0], x[1]))
        print(f"[{len(seen)}/{len(combos)}] {time.time() - t_start:4.0f}s  "
              + " ".join(f"{k}={v}" for k, v in pc.items())
              + f"  | tot nhat den gio: {best[0]} qua dung", flush=True)
    tam.close()
    results.sort(key=lambda x: (-x[0], -x[1]))
    with open(os.path.join(OUT, "luoi.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(head)
        for r in results:
            w.writerow(csv_row(*r))
    print()
    print(f"{len(results)} cau hinh; 15 cau hinh tot nhat:")
    for fq_tot, sc_tot, cfg, sm, fq in results[:15]:
        print("  ", " ".join(f"{k}={v}" for k, v in cfg.items()))
        print("      theo qua:", fmt_sum(fq), "| theo lan quet:", fmt_sum(sm))
    for k, vals in list(GRID_PREP.items()):
        for v in vals:
            best = next((r for r in results if r[2][k] == v), None)
            if best:
                print(f"tot nhat voi {k}={v}:", " ".join(f"{kk}={vv}" for kk, vv in best[2].items()),
                      "-> theo qua", fmt_sum(best[4]))


def draw_tracks(H, res, title):
    img = ss.make_dem_panel(H, peaks=False)
    x0, y0 = 22, 24
    px = lambda p: int(x0 + p * ss.DEM_PX + ss.DEM_PX // 2)
    py = lambda j: int(y0 + j * ss.DEM_ROW_PX + ss.DEM_ROW_PX // 2)
    for tr in res["dropped"]:
        for j, p in zip(tr["rows"], tr["pos"]):
            cv2.circle(img, (px(p), py(j)), 1, GRAY, -1)
    for tr in res["tracks"]:
        col = ss.WHITE if tr["big"] else MAGENTA
        for j, p in zip(tr["rows"], tr["pos"]):
            cv2.circle(img, (px(p), py(j)), 2, col, -1)
        ss.text(img, f"{tr['mean'] * tn.ANG_STEP:.0f}", (min(px(tr["mean"]) + 4, img.shape[1] - 40), y0 + 16), 0.5, col, 2, bg=ss.BLACK)
    head = np.full((52, img.shape[1], 3), 255, np.uint8)
    ss.text(head, title, (8, 20), 0.6, ss.BLACK, 2)
    ss.text(head, "trang = vet hoc lon, hong = vet hoc nho, xam = dinh bi loai (ngan hoac khong lap lai o 2 vong)",
            (8, 43), 0.45, (60, 60, 60))
    return np.vstack([head, img])


def run_cfg(caches, cfg):
    rows = evaluate(caches, cfg)
    base = [(m, m["n_fft"]) for m, _ in rows]
    tag = " ".join(f"{k}={v}" for k, v in cfg.items())
    print(f"cau hinh: {tag}")
    print(f"{'qua':14s} {'cam':8s} GT nho FFT  vet(lon+nho)  sigma")
    out_rows = []
    for m, res in rows:
        gt = m["gt"]
        mark = lambda v: "" if gt is None else ("v" if v == gt else "x")
        print(f"{m['sid']:14s} {m['cam']:8s} {gt if gt is not None else '?':>2} {m['n_small'] if m['n_small'] is not None else '?':>3}"
              f" {m['n_fft']:>3}{mark(m['n_fft']):1s} {res['n']:>4}{mark(res['n']):1s} ({res['n_big']}+{res['n_small']})"
              f"  {res['sigma']:.2f}mm  goc: " + " ".join(f"{tr['mean'] * tn.ANG_STEP:.0f}{'' if tr['big'] else '*'}" for tr in res["tracks"]))
        name = f"{m['sid']}_{m['day']}_{m['cam']}"
        title = (f"{m['sid']} {m['day']} {m['cam']}  GT={gt if gt is not None else '?'} (nho {m['n_small'] if m['n_small'] is not None else '?'})"
                 f"  FFT={m['n_fft']}  vet={res['n']} ({res['n_big']} lon + {res['n_small']} nho)  sigma={res['sigma']:.2f}mm   [{tag}]")
        cv2.imwrite(os.path.join(OUT, name + ".png"), draw_tracks(res["Hh"], res, title))
        out_rows.append(dict(day=m["day"], sample_id=m["sid"], session=m["session"], cam=m["cam"], gt=gt,
                             gt_small=m["n_small"], n_fft=m["n_fft"], n_vet=res["n"], n_big=res["n_big"],
                             n_small=res["n_small"], sigma=round(res["sigma"], 3),
                             goc=" ".join(f"{tr['mean'] * tn.ANG_STEP:.0f}{'' if tr['big'] else '*'}" for tr in res["tracks"])))
    print("FFT cu :", fmt_sum(summary(base)))
    print("theo vet:", fmt_sum(summary(rows)))
    pf = per_fruit(rows)
    print("theo qua (camera snr cao hon):", fmt_sum(summary(pf)), "  camera chon:",
          " ".join(f"{m['sid']}:{m['cam'][4:]}" for m, _ in pf))
    print("FFT cu theo qua (chi CAM_TREN):", fmt_sum(summary([b for b in base if b[0]["cam"] == "CAM_TREN"])))
    with open(os.path.join(OUT, "ket_qua.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)


def parse_cfg(s):
    cfg = dict(CFG)
    for kv in filter(None, (s or "").split(",")):
        k, v = kv.split("=")
        cfg[k] = v if k in ("src", "feat") else float(v) if "." in v or k != "K" else int(v)
    cfg["K"] = int(cfg["K"])
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("samples", nargs="*")
    ap.add_argument("--tao-cache", action="store_true", help="doc du lieu goc, luu DEM (can o du lieu)")
    ap.add_argument("--luoi", action="store_true", help="quet luoi tham so tren cache")
    ap.add_argument("--cfg", help="vd src=fused,K=14,c=3,Lmin=0.2,S=3")
    args = ap.parse_args()
    if args.tao_cache:
        gtd = tn.read_gt_detail()
        for day, sid, sd in dev_sessions():
            if args.samples and sid not in args.samples:
                continue
            for cam in ("CAM_TREN", "CAM_DUOI"):
                res = build_cache(day, sid, sd, cam, gtd)
                if res:
                    print(f"{sid:14s} {day} {cam:8s} {res[1]} duong lech  {res[2]:.0f}s -> {os.path.basename(res[0])}", flush=True)
        return
    caches = load_caches(("slit",) if args.luoi else ("slit", "fused"))
    if args.samples:
        caches = [z for z in caches if z["meta"]["sid"] in args.samples]
    if not caches:
        print("chua co cache - chay --tao-cache truoc")
        return
    if args.luoi:
        run_grid(caches)
    else:
        run_cfg(caches, parse_cfg(args.cfg))


if __name__ == "__main__":
    main()
