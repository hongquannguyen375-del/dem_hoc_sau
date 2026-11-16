"""Cache hinh hoc tung camera (truc quay, chu ky, hieu chinh goc nhin, ban do vien) cho plan_2.

Cung dinh dang cache cua plan_1 (ranh_video.process_cam) nhung ghi vao plan_2/outputs/cache:
  python hinh_hoc.py --chep                 # chep 43 cache san co tu plan_1 (khong can o du lieu)
  python hinh_hoc.py [--cam CAM_TREN] [--tap train] [--toi-da 10]
      # tinh cac camera con thieu (can cam o DurianScan; ~1 phut / camera, doc ca depth -> chay tuan tu)
"""
import argparse
import gc
import glob
import json
import os
import shutil
import time

import numpy as np

import chung as c


def tinh(s, cam):
    """Tinh cache hinh hoc cho 1 camera (rv.process_cam), ghi tam roi doi ten."""
    name = c.ten(s, cam)
    camdir = c.thu_muc(s, cam)
    if not os.path.isdir(camdir):
        raise FileNotFoundError(f"khong thay {camdir} (cam o du lieu chua?)")
    os.makedirs(c.CACHE, exist_ok=True)
    t0 = time.time()
    z = c.rv.process_cam(camdir, debug_path=os.path.join(c.CACHE, name + "_mask.jpg"))
    tmp = os.path.join(c.CACHE, name + ".tmp.npz")
    np.savez_compressed(tmp, **z)
    os.replace(tmp, os.path.join(c.CACHE, name + ".npz"))
    m = json.loads(z["meta"])
    del z
    gc.collect()
    print(f"  {name}: sigma={m['sigma']:+d} rho={m['rho']:.2f} chu ky {m['P']:.2f}s ({time.time() - t0:.0f}s)", flush=True)


def chep():
    os.makedirs(c.CACHE, exist_ok=True)
    n = 0
    for p in glob.glob(os.path.join(c.CACHE_P1, "*.npz")):
        q = os.path.join(c.CACHE, os.path.basename(p))
        if not p.endswith(".tmp.npz") and not os.path.exists(q):
            shutil.copy2(p, q)
            n += 1
    print(f"da chep {n} cache tu plan_1 -> {c.CACHE}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chep", action="store_true")
    ap.add_argument("--cam", choices=c.CAMS, default="CAM_TREN")
    ap.add_argument("--tap", default="train,kiem_tra", help="tap trong chia_tap.csv (phan cach bang dau phay)")
    ap.add_argument("--toi-da", type=int, default=0, help="tinh toi da bay nhieu camera roi dung (0 = het)")
    a = ap.parse_args()
    if a.chep:
        chep()
        return
    tap = set(a.tap.split(","))
    rows = [r for r in c._doc_csv(c.CHIA_TAP) if r["tap"] in tap]
    have = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(c.CACHE, "*.npz"))}
    todo = [r for r in rows if f"{r['qua']}_{r['dkey']}_{a.cam}" not in have]
    print(f"{len(rows)} lan quet ({a.tap}), da co cache {len(rows) - len(todo)}, con thieu {len(todo)} ({a.cam})")
    if todo and not os.path.isdir(c.tn.ROOT):
        raise SystemExit(f"khong thay {c.tn.ROOT}: cam o du lieu (hoac dat bien moi truong DURIAN_ROOT) roi chay lai")
    if a.toi_da:
        todo = todo[:a.toi_da]
    for i, r in enumerate(todo):
        s = dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"])
        print(f"[{i + 1}/{len(todo)}] {r['qua']} {r['dkey']} {a.cam}", flush=True)
        try:
            tinh(s, a.cam)
        except Exception as e:                      # 1 camera loi (o ngoai treo, thieu file) khong dung ca dot
            print(f"  LOI: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
