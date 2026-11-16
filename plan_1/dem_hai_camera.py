"""Xac nhan hoc (nhat la hoc nho) bang 2 camera.

Go hoc nho (0.5-3 mm) gan bang muc nhieu depth cua 1 camera (0.6-1.9 mm), nen nguong tren 1 camera
khong tach duoc go that voi nhieu. Nhieu cua CAM_TREN va CAM_DUOI doc lap, con go that thi o ca
hai -> chi tin vet ma ca hai camera cung thay o cung mot goc.

 1. Can goc: DEM 2 camera (loc hai bac 2..10, doan 15-85% chieu dai, dua ve cung so hang) tuong
    quan vong -> goc lech s: TREN(a + s) ~ DUOI(a). Chieu doc truc cua camera duoi bi lat (camera
    tren: dau B o phia kep cuong, camera duoi: dau A o phia kep). Chieu goc giu nguyen vi ca hai
    deu tinh goc theo thoi gian quay.
 2. Vet cua tung camera (dem_theo_vet.count_vet), doi goc vet cua camera duoi sang he goc camera
    tren, ghep 1-1 cac vet cach nhau <= MATCH do -> so vet duoc xac nhan.
 3. Quy tac dem:
      "ca2"      = so vet duoc ca 2 camera xac nhan
      "ca2+lon"  = vet xac nhan + vet hoc lon (dai, cao) chi 1 camera thay
      "fft|ca2"  = max(FFT, ca2): FFT lam nen (on dinh voi hoc lon), chi tang khi 2 camera cung
                   thay nhieu vet hon
    FFT nen: "T" = FFT camera tren, "2" = pho FFT trung binh cua 2 camera.

Ket qua (17 qua dev, 2026-11-10): khong hon FFT. Vet hoc lon cua 2 camera lech nhau 10-25 do, va
--do-khop cho thay chi tiet hep hon ~60 do (hai bac k >= 6, dung co hoc nho) lap lai giua 2 vong
cua cung camera (tuong quan ~0.5-0.7) nhung KHONG khop giua 2 camera (bang muc so voi qua khac),
trong khi cau truc hoc lon (k 2..5) khop tot. Chi tiet min cua DEM phu thuoc goc nhin (gai, nhieu
depth) chu khong phai hinh dang vo -> hoc nho khong tach duoc tren DEM depth nay.

Chay:  python dem_hai_camera.py            # bang tung qua + tong ket cho vai cau hinh vet
       python dem_hai_camera.py --do-khop  # do khop DEM theo dai hai bac: giua 2 vong / giua 2 camera
"""
import sys

import numpy as np

import dem_theo_vet as v
import thu_nghiem_pushbroom as tn
from dem_ghep import shift_rows

FLIP_AX = True            # lat chieu doc truc cua camera duoi khi so voi camera tren
NR = 64                   # so hang chung khi can goc
MATCH = 12.0              # do: 2 vet (2 camera) cach nhau <= MATCH la cung 1 hoc
CFGS = {                  # cau hinh vet tren tung camera (tu luoi 1 camera: A tot nhat, B bat nhieu hoc nho nhat)
    "A": dict(src="slit", K=10, S=0.0, feat="h", s=0.0, c=0.5, Lmin=0.25),
    "B": dict(src="slit", K=18, S=0.0, feat="k", s=10.0, c=2.0, Lmin=0.35),
    "C": dict(src="slit", K=10, S=0.0, feat="g", s=10.0, c=2.0, Lmin=0.35),
    "D": dict(src="slit", K=14, S=3.0, feat="k", s=8.0, c=1.0, Lmin=0.25),
}


def dem_mean(z, kmax=10):
    with np.errstate(all="ignore"):
        return tn.bandpass(np.nanmean(z["slit"], 0), 2, kmax)


def grid_rows(G, lo=0.15, hi=0.85, nr=NR, flip=False):
    """Dua doan [lo, hi] cua cac hang hop le ve nr hang (noi suy theo hang); flip: dao chieu doc truc."""
    ok = np.where(~np.isnan(G).any(1))[0]
    a, b = ok[0] + lo * (ok[-1] - ok[0]), ok[0] + hi * (ok[-1] - ok[0])
    y = np.linspace(a, b, nr)
    out = np.stack([np.interp(y, ok, G[ok, c]) for c in range(G.shape[1])], 1)
    return out[::-1] if flip else out


def align(zT, zD):
    """Goc lech s (do) sao cho TREN(a + s) ~ DUOI(a), kem tuong quan chuan hoa."""
    A = grid_rows(dem_mean(zT))
    B = grid_rows(dem_mean(zD), flip=FLIP_AX)
    c = np.fft.irfft(np.fft.rfft(A, axis=1) * np.conj(np.fft.rfft(B, axis=1)), A.shape[1], axis=1).sum(0)
    c /= np.linalg.norm(A) * np.linalg.norm(B)
    i = int(np.argmax(c))
    k = float(i)
    den = c[i - 1] - 2 * c[i] + c[(i + 1) % len(c)]
    if den < 0:
        k += 0.5 * (c[i - 1] - c[(i + 1) % len(c)]) / den
    return (k * tn.ANG_STEP) % 360.0, float(c[i])


def fft_spec(z):
    G = dem_mean(z)
    n = G.shape[0]
    return tn.fft_count(G[int(0.25 * n):int(0.75 * n)])


def fft_two(zT, zD):
    (_, sT), (_, sD) = fft_spec(zT), fft_spec(zD)
    s = np.nan_to_num(np.array(sT)) + np.nan_to_num(np.array(sD))
    return (3, 4, 5)[int(np.argmax(s))]


def match(trT, trD, shift_deg, tol_deg=MATCH):
    """Ghep 1-1 vet camera tren voi vet camera duoi (da doi goc). Tra ve list cap (iT, iD)."""
    sh = shift_deg / tn.ANG_STEP
    cand = sorted((v.cdist(a["mean"], (b["mean"] + sh) % v.NA), i, j)
                  for i, a in enumerate(trT) for j, b in enumerate(trD))
    used_t, used_d, pairs = set(), set(), []
    for d, i, j in cand:
        if d * tn.ANG_STEP > tol_deg or i in used_t or j in used_d:
            continue
        used_t.add(i)
        used_d.add(j)
        pairs.append((i, j))
    return pairs


def pairs_of(caches):
    by = {}
    for z in caches:
        m = z["meta"]
        by.setdefault((m["sid"], m["day"], m["session"]), {})[m["cam"]] = z
    return [(k, d["CAM_TREN"], d["CAM_DUOI"]) for k, d in sorted(by.items()) if len(d) == 2]


def run(caches):
    fruits = pairs_of(caches)
    al = {k: align(zT, zD) for k, zT, zD in fruits}
    f2 = {k: fft_two(zT, zD) for k, zT, zD in fruits}
    gt = {k: (zT["meta"]["gt"], zT["meta"]["n_small"]) for k, zT, _ in fruits}
    fT = {k: zT["meta"]["n_fft"] for k, zT, _ in fruits}
    print("can goc 2 camera (TREN(a+s) ~ DUOI(a)):")
    for k, _, _ in fruits:
        print(f"   {k[0]:14s} s={al[k][0]:5.0f} do  tuong quan={al[k][1]:.2f}")

    rules = {}
    detail = {}
    for name, cfg in CFGS.items():
        for k, zT, zD in fruits:
            rT = v.count_vet(zT["slit"], cfg["K"], cfg["c"], cfg["Lmin"], cfg["S"], cfg["feat"], cfg["s"])
            rD = v.count_vet(zD["slit"], cfg["K"], cfg["c"], cfg["Lmin"], cfg["S"], cfg["feat"], cfg["s"])
            pr = match(rT["tracks"], rD["tracks"], al[k][0])
            n2 = len(pr)
            mt, md = {i for i, _ in pr}, {j for _, j in pr}
            lone_big = sum(tr["big"] for i, tr in enumerate(rT["tracks"]) if i not in mt) + \
                sum(tr["big"] for j, tr in enumerate(rD["tracks"]) if j not in md)
            out = {"T": rT["n"], "D": rD["n"], "ca2": n2, "ca2+lon": n2 + lone_big,
                   "fftT|ca2": max(fT[k], n2), "fft2|ca2": max(f2[k], n2)}
            detail[(name, k)] = out
            for rule, n in out.items():
                rules.setdefault((name, rule), {})[k] = n

    def score(pred):
        s = {"co": [0, 0], "khong": [0, 0]}
        for k, n in pred.items():
            g, ns = gt[k]
            if g is None:
                continue
            grp = s["co" if ns else "khong"]
            grp[0] += n == g
            grp[1] += 1
        return s

    print()
    print("nen FFT camera tren :", v.fmt_sum(score(fT)))
    print("nen FFT 2 camera    :", v.fmt_sum(score(f2)))
    for name in CFGS:
        print(f"\ncau hinh vet {name}: " + " ".join(f"{a}={b}" for a, b in CFGS[name].items()))
        for rule in ("T", "D", "ca2", "ca2+lon", "fftT|ca2", "fft2|ca2"):
            print(f"   {rule:9s}", v.fmt_sum(score(rules[(name, rule)])))

    print("\nchi tiet (GT, so hoc nho GT | FFT tren, FFT 2 cam | moi cau hinh: tren/duoi -> ca2):")
    for k, _, _ in fruits:
        g, ns = gt[k]
        cells = " | ".join(f"{name}:{detail[(name, k)]['T']}/{detail[(name, k)]['D']}->{detail[(name, k)]['ca2']}" for name in CFGS)
        print(f"   {k[0]:14s} GT={g if g is not None else '?'} nho={ns if ns is not None else '?'} | "
              f"FFT {fT[k]},{f2[k]} | {cells}")
    return rules, detail


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def band_agreement(caches, bands=((2, 5), (6, 10), (11, 18)), step=2.0):
    """Do khop DEM theo dai hai bac (trung vi cac qua):
    giua 2 vong cung camera | giua 2 camera (tuong quan lon nhat khi do goc lech) | muc ngau nhien
    (camera duoi cua qua khac) | so qua co goc tot nhat lech <= 6 do so voi goc can bang k 2..5.
    """
    fruits = pairs_of(caches)
    shifts = np.arange(0, 360, step)
    for lo, hi in bands:
        rev, same, other, near = [], [], [], 0
        grids = []
        for _, zT, zD in fruits:
            with np.errstate(all="ignore"):
                grids.append((grid_rows(tn.bandpass(np.nanmean(zT["slit"], 0), lo, hi)),
                              grid_rows(tn.bandpass(np.nanmean(zD["slit"], 0), lo, hi), flip=FLIP_AX)))
            for z in (zT, zD):
                if z["slit"].shape[0] >= 2:
                    rev.append(_corr(tn.bandpass(z["slit"][0], lo, hi), tn.bandpass(z["slit"][1], lo, hi)))
        for i, (_, zT, zD) in enumerate(fruits):
            A, B = grids[i]
            cs = [_corr(A, shift_rows(B, s)) for s in shifts]
            j = int(np.argmax(cs))
            same.append(cs[j])
            near += abs((shifts[j] - align(zT, zD)[0] + 180) % 360 - 180) <= 6
            Bo = grids[(i + len(fruits) // 3) % len(fruits)][1]
            other.append(max(_corr(A, shift_rows(Bo, s)) for s in shifts))
        print(f"hai bac {lo:2d}-{hi:2d}: giua 2 vong {np.median(rev):.2f} | giua 2 camera {np.median(same):.2f}"
              f" | qua khac (ngau nhien) {np.median(other):.2f} | goc khop goc can: {near}/{len(fruits)} qua")


if __name__ == "__main__":
    caches = v.load_caches(("slit",))
    if "--do-khop" in sys.argv:
        band_agreement(caches)
    else:
        run(caches)
