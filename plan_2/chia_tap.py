"""Chia tap TRUOC khi train (co dinh seed), theo QUA (cac lan quet lai cung qua di chung):

- ~15 qua lam tap KIEM TRA CUOI: khong gan nhan, khong xem trong luc chinh, chay 1 lan duy nhat khi da chot.
  Chi chon trong cac qua chua gan nhan o plan_1, phan tang theo (so hoc GT, co / khong hoc nho).
- Cac qua con lai: 5 fold theo qua (danh gia cheo "ngoai fold").
- Hang doi gan nhan outputs/danh_sach_gan.csv (CAM_TREN): dot 1 = 27 lan quet da co nhan ranh o plan_1
  (dien san duoc) + 20 lan quet moi (moi qua 1 lan); dot 2 = phan con lai cua tap train.

  python chia_tap.py            # tao moi (tu choi neu da co, tranh vo tinh doi tap kiem tra)
  python chia_tap.py --xem      # in tom tat
"""
import argparse
import glob
import os
import random
from collections import Counter, defaultdict

import chung as c

SEED = 2026
N_KIEM_TRA = 15
N_FOLD = 5
N_MOI_DOT1 = 20
DS_GAN = os.path.join(c.OUT, "danh_sach_gan.csv")


def nhan_plan1():
    """{ten camera} da co nhan ranh o plan_1."""
    return {os.path.basename(p)[:-5] for p in glob.glob(os.path.join(c.rv.NHAN, "*.json"))}


def tao():
    rnd = random.Random(SEED)
    ds = c.danh_sach_lan_quet()
    bo = c.doc_bo_qua()
    dung = [s for s in ds if (s["sid"], s["ngay"], s["phien"]) not in bo]
    p1 = nhan_plan1()
    qua = defaultdict(list)
    for s in dung:
        qua[s["key"]].append(s)
    co_nhan = {k for k, ss in qua.items() if any(c.ten(s, cam) in p1 for s in ss for cam in c.CAMS)}
    tang = lambda k: (qua[k][0]["gt"], qua[k][0]["gt_nho"] > 0)

    # tap kiem tra cuoi: phan tang theo ti le cua toan bo qua
    ung_vien = sorted(k for k in qua if k not in co_nhan)
    nhom = defaultdict(list)
    for k in ung_vien:
        nhom[tang(k)].append(k)
    tong = Counter(tang(k) for k in qua)
    kiem_tra = []
    for t in sorted(nhom):
        rnd.shuffle(nhom[t])
        kiem_tra += nhom[t][:max(0, round(N_KIEM_TRA * tong[t] / len(qua)))]
    du = sorted(set(ung_vien) - set(kiem_tra))
    rnd.shuffle(du)
    while len(kiem_tra) < N_KIEM_TRA and du:
        kiem_tra.append(du.pop())
    kiem_tra = set(kiem_tra[:N_KIEM_TRA])

    # 5 fold theo qua, phan tang: xep theo tang roi chia vong
    train = sorted(k for k in qua if k not in kiem_tra)
    rnd.shuffle(train)
    train.sort(key=lambda k: tang(k))
    fold = {k: i % N_FOLD for i, k in enumerate(train)}

    rows = []
    for s in ds:
        bq = bo.get((s["sid"], s["ngay"], s["phien"]))
        tap = "loai" if bq else ("kiem_tra" if s["key"] in kiem_tra else "train")
        rows.append(dict(qua=s["sid"], key=s["key"], ngay=s["ngay"], phien=s["phien"], dkey=s["dkey"], GT=s["gt"],
                         hoc_nho=s["gt_nho"], tap=tap, fold=fold.get(s["key"], "") if tap == "train" else "",
                         nhan_plan1="co" if c.ten(s, "CAM_TREN") in p1 else "", fft_tren=s.get("fft_tren", ""),
                         ly_do_loai=bq or ""))
    c.ghi_csv(c.CHIA_TAP, rows)

    # hang doi gan nhan (CAM_TREN)
    tr = [r for r in rows if r["tap"] == "train"]
    dot1 = [r for r in tr if r["nhan_plan1"]]
    qua_dot1 = {r["key"] for r in dot1}
    con = [r for r in tr if not r["nhan_plan1"]]
    rnd.shuffle(con)
    moi = []
    for r in con:
        if len(moi) < N_MOI_DOT1 and r["key"] not in qua_dot1:
            moi.append(r)
            qua_dot1.add(r["key"])
    dot2 = [r for r in con if r not in moi]
    q = []
    for dot, rr in ((1, dot1 + moi), (2, dot2)):
        for r in rr:
            q.append(dict(stt=len(q) + 1, dot=dot, qua=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"],
                          cam="CAM_TREN", GT=r["GT"], hoc_nho=r["hoc_nho"], fold=r["fold"],
                          dien_san_plan1=r["nhan_plan1"], da_gan=""))
    c.ghi_csv(DS_GAN, q)


def xem():
    rows = c._doc_csv(c.CHIA_TAP)
    for tap in ("train", "kiem_tra", "loai"):
        rr = [r for r in rows if r["tap"] == tap]
        qq = {r["key"]: r for r in rr}
        print(f"{tap:9s}: {len(rr):3d} lan quet, {len(qq):3d} qua; GT " +
              ", ".join(f"{k} hoc: {v}" for k, v in sorted(Counter(r['GT'] for r in qq.values()).items())) +
              f"; qua co hoc nho {sum(int(r['hoc_nho']) > 0 for r in qq.values())}")
    tr = [r for r in rows if r["tap"] == "train"]
    print("fold (so qua): " + ", ".join(f"{f}: {n}" for f, n in sorted(Counter(r['fold'] for r in {r['key']: r for r in tr}.values()).items())))
    q = c._doc_csv(DS_GAN)
    print(f"hang doi gan nhan: dot 1 {sum(r['dot'] == '1' for r in q)} lan quet "
          f"({sum(bool(r['dien_san_plan1']) for r in q)} co nhan ranh plan_1), dot 2 {sum(r['dot'] == '2' for r in q)}, "
          f"da gan {sum(bool(r['da_gan']) for r in q)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xem", action="store_true")
    ap.add_argument("--lam-lai", action="store_true", help="tao lai (CHI khi chua train / chua xem tap kiem tra)")
    a = ap.parse_args()
    if not a.xem:
        if os.path.exists(c.CHIA_TAP) and not a.lam_lai:
            print(f"da co {c.CHIA_TAP} -> giu nguyen (them --lam-lai neu that su muon chia lai)")
        else:
            tao()
    xem()


if __name__ == "__main__":
    main()
