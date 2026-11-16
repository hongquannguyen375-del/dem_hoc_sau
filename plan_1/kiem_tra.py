"""Chay MOT LAN tren bo kiem tra: cac qua co GT khong thuoc bo dev (DEFAULT_SAMPLES).

Phuong phap da chot tren dev (truoc khi chay): FFT hai bac troi k=3..5 tren doan 25-75% DEM camera tren.
Bao kem: camera duoi, va FFT 2 camera (cong pho chuan hoa cua 2 camera). Tach nhom qua co / khong co
hoc nho (theo GT tung hoc). Cac lan quet lai chinh qua dev (ngay khac) bao rieng, khong tinh vao bo
kiem tra.

Chay tuan tu tung camera (gioi han RAM), ghi ngay tung dong vao outputs/kiem_tra/ket_qua.csv va luu
DEM (tung vong, loc hai bac 2..30) vao outputs/kiem_tra/cache -> bi dung giua chung thi chay lai se
tiep tu cho do.

  python kiem_tra.py               # chay (bo qua camera da xong) roi tong ket
  python kiem_tra.py --tong-ket    # chi tong ket tu ket_qua.csv
"""
import csv
import gc
import json
import os
import sys
import time

import numpy as np

import thu_nghiem_pushbroom as tn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "kiem_tra")
CACHE = os.path.join(OUT, "cache")
CSV = os.path.join(OUT, "ket_qua.csv")
FIELDS = ["nhom", "day", "sample_id", "session", "cam", "key", "gt", "gt_small", "n_fft",
          "spec_k3", "spec_k4", "spec_k5", "period", "n_rev", "rev_corr", "giay"]
DEV_KEYS = {tn.gt_key(s) for _, s in tn.DEFAULT_SAMPLES}


def list_scans(gtd):
    """Moi session co GT: (nhom, day, sample_id, session_dir, key). nhom = dev / quet_lai_dev / kiem_tra."""
    dev = set(tn.DEFAULT_SAMPLES)
    out = []
    for day in sorted(os.listdir(tn.ROOT)):
        dd = os.path.join(tn.ROOT, day)
        if not os.path.isdir(dd):
            continue
        for sid in sorted(os.listdir(dd)):
            sd0 = os.path.join(dd, sid)
            key = tn.gt_key(sid)
            if sid.startswith("._") or not os.path.isdir(sd0) or key not in gtd:
                continue
            for ses in sorted(os.listdir(sd0)):
                sd = os.path.join(sd0, ses)
                if ses.startswith("._") or not os.path.isdir(sd):
                    continue
                nhom = "dev" if (day, sid) in dev else "quet_lai_dev" if key in DEV_KEYS else "kiem_tra"
                out.append((nhom, day, sid, sd, key))
    return out


def done_keys():
    if not os.path.exists(CSV):
        return set()
    with open(CSV, encoding="utf-8-sig") as f:
        return {(r["day"], r["sample_id"], r["session"], r["cam"]) for r in csv.DictReader(f)}


def run_cam(nhom, day, sid, sd, key, cam, gtd):
    t_run = time.time()
    session = os.path.basename(sd)
    r = tn.analyze_cam(os.path.join(sd, cam))
    n_fft, spec = tn.fft_count(r["Hm"])
    loc = gtd[key]
    row = dict(nhom=nhom, day=day, sample_id=sid, session=session, cam=cam, key=key, gt=len(loc),
               gt_small=tn.small_count(loc), n_fft=n_fft, spec_k3=spec[0], spec_k4=spec[1], spec_k5=spec[2],
               period=round(float(r["P"]), 3), n_rev=len(r["revs"]),
               rev_corr=round(float(r["corr"]), 3) if r["corr"] == r["corr"] else "",
               giay=round(time.time() - t_run, 1))
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(os.path.join(CACHE, f"{sid}_{day}_{session}_{cam}.npz"),
                        slit=np.stack([tn.bandpass(G, 2, 30) for G in r["revs"]]), meta=json.dumps(row))
    del r
    gc.collect()
    new = not os.path.exists(CSV)
    with open(CSV, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
    return row


def summarize():
    with open(CSV, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ses = {}
    for r in rows:
        ses.setdefault((r["nhom"], r["day"], r["sample_id"], r["session"]), {})[r["cam"]] = r

    def fft2(d):
        s = np.zeros(3)
        for r in d.values():
            v = np.array([float(r[k]) if r[k] not in ("", "nan") else 0.0 for k in ("spec_k3", "spec_k4", "spec_k5")])
            s += np.nan_to_num(v)
        return (3, 4, 5)[int(np.argmax(s))]

    for nhom in ("kiem_tra", "quet_lai_dev"):
        S = {k: d for k, d in ses.items() if k[0] == nhom}
        if not S:
            continue
        print(f"\n=== {nhom}: {len(S)} lan quet, {len({d[next(iter(d))]['key'] for d in S.values()})} qua ===")
        for name, pick in (("FFT camera tren (phuong phap chinh)", lambda d: int(d["CAM_TREN"]["n_fft"]) if "CAM_TREN" in d else None),
                           ("FFT camera duoi", lambda d: int(d["CAM_DUOI"]["n_fft"]) if "CAM_DUOI" in d else None),
                           ("FFT 2 camera", lambda d: fft2(d) if len(d) == 2 else None)):
            g = {"co": [0, 0], "khong": [0, 0]}
            conf = {}
            for d in S.values():
                r0 = next(iter(d.values()))
                p = pick(d)
                if p is None:
                    continue
                gt, sm = int(r0["gt"]), int(r0["gt_small"])
                grp = g["co" if sm else "khong"]
                grp[0] += p == gt
                grp[1] += 1
                conf[(gt, p)] = conf.get((gt, p), 0) + 1
            a, b = g["co"], g["khong"]
            tot = a[1] + b[1]
            print(f"  {name:36s} dung {a[0] + b[0]}/{tot} ({100 * (a[0] + b[0]) / max(tot, 1):.0f}%)"
                  f"   co hoc nho {a[0]}/{a[1]}   khong co {b[0]}/{b[1]}")
            print("      GT->dem: " + "  ".join(f"{gt}->{p}:{n}" for (gt, p), n in sorted(conf.items())))
        gts = [int(next(iter(d.values()))["gt"]) for d in S.values()]
        vals, cnt = np.unique(gts, return_counts=True)
        best = int(vals[np.argmax(cnt)])
        print(f"  {'doan moi qua = ' + str(best) + ' hoc (moc so sanh)':36s} dung {max(cnt)}/{len(gts)} ({100 * max(cnt) / len(gts):.0f}%)"
              f"   phan bo GT: " + " ".join(f"{v}:{c}" for v, c in zip(vals, cnt)))


def main():
    if "--tong-ket" not in sys.argv:
        gtd = tn.read_gt_detail()
        scans = [s for s in list_scans(gtd) if s[0] != "dev"]
        done = done_keys()
        todo = [(s, cam) for s in scans for cam in ("CAM_TREN", "CAM_DUOI")
                if os.path.isdir(os.path.join(s[3], cam)) and (s[1], s[2], os.path.basename(s[3]), cam) not in done]
        print(f"{len(scans)} lan quet ({sum(s[0] == 'kiem_tra' for s in scans)} kiem tra, "
              f"{sum(s[0] == 'quet_lai_dev' for s in scans)} quet lai qua dev); con {len(todo)} camera", flush=True)
        t0 = time.time()
        for i, ((nhom, day, sid, sd, key), cam) in enumerate(todo, 1):
            try:
                r = run_cam(nhom, day, sid, sd, key, cam, gtd)
                eta = (time.time() - t0) / i * (len(todo) - i) / 60
                print(f"[{i}/{len(todo)}] {sid:14s} {day} {cam:8s} GT={r['gt']} (nho {r['gt_small']})  FFT={r['n_fft']}"
                      f"  vong={r['n_rev']} corr={r['rev_corr']}  {r['giay']}s  con ~{eta:.0f} phut", flush=True)
            except Exception as e:                      # 1 camera loi khong lam dung ca lan chay
                print(f"[{i}/{len(todo)}] {sid} {day} {cam}: LOI {type(e).__name__}: {e}", flush=True)
    summarize()


if __name__ == "__main__":
    main()
