"""DANH GIA BUOC DAU tren moi camera cua hang doi (tru loai, KHONG co tap kiem tra cuoi).

Doc outputs/dem_ml/u34_dot1/dem_tat_ca.csv (dem_hoc_ml.py --tat-ca) va chia 3 nhom:
  dot1      : 40 camera da to va dung de train; dem bang fold chua thay qua (ngoai fold)
  quet_lai  : lan quet khac cua qua da train (ngay khac / treo moc); fold chua thay qua
  moi       : qua chua tung dung de train; mo hinh toan_bo
So voi GT (sheet "Thong tin tung hoc (2)", cot GT cua hang doi), "luon 5", FFT plan_1 (chi doc).
Ghi: outputs/dem_ml/u34_dot1/danh_gia_tat_ca.csv (moi lan quet 1 dong) va in bang tong hop.

  python danh_gia_tat_ca.py
"""
import collections
import csv
import json
import os
import sys

import chung as c
import dem_hoc_ml as dm

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(dm.DEM_ML, "u34_dot1")
FFT_CSV = os.path.join(HERE, "..", "plan_1", "outputs", "kiem_tra", "ket_qua.csv")   # chi doc


def doc_fft():
    out = {}
    if os.path.exists(FFT_CSV):
        for r in csv.DictReader(open(FFT_CSV, encoding="utf-8-sig")):
            out.setdefault((r["sample_id"], r["day"], r["session"], r["cam"]), int(r["n_fft"]))
    return out


def ty(a, b):
    return f"{a}/{b} ({100 * a / max(1, b):.0f}%)"


def main():
    rows = c._doc_csv(os.path.join(DIR, "dem_tat_ca.csv"))
    hd = {c.ten(dict(sid=r["qua"], ngay=r["ngay"], phien=r["phien"], dkey=r["dkey"]), r["cam"]): r
          for r in c._doc_csv(os.path.join(c.OUT, "danh_sach_gan.csv")) if r["da_gan"] != "loai"}
    xuat = c.doc_json(os.path.join(c.OUT, "du_lieu", "nhan.json"))["lan_quet"]
    train_scan = {(x["qua"], x["dkey"]) for x in xuat}
    train_qua = {dm.qua_goc(x["qua"]) for x in xuat}
    fft = doc_fft()
    lq = collections.OrderedDict()
    for r in rows:
        h = hd[r["ten"]]
        nhom = "dot1" if (h["qua"], h["dkey"]) in train_scan else ("quet_lai" if dm.qua_goc(h["qua"]) in train_qua else "moi")
        k = lq.setdefault((h["qua"], h["dkey"]), dict(qua=h["qua"], ngay=h["ngay"], dkey=h["dkey"], nhom=nhom,
                                                       GT=int(h["GT"]), hoc_nho=int(h["hoc_nho"] or 0),
                                                       moc=int("MOC" in h["qua"].upper())))
        tag = "tren" if r["cam"] == "CAM_TREN" else "duoi"
        k[f"dem_{tag}"] = int(r["dem"])
        k[f"mo_hinh_{tag}"] = r["mo_hinh"]
        k[f"nhan_{tag}"] = r["so_hoc_nhan"] or ""
        k[f"fft_{tag}"] = fft.get((h["qua"], h["ngay"], h["phien"], r["cam"]), "")
    L = list(lq.values())
    for k in L:
        d = [k.get("dem_tren"), k.get("dem_duoi")]
        d = [x for x in d if x is not None]
        k["so_cam"] = len(d)
        k["khop_2_cam"] = int(len(d) == 2 and d[0] == d[1])
        k["dung_ca_2"] = int(all(x == k["GT"] for x in d))
        k["max"] = max(d)
    c.ghi_csv(os.path.join(DIR, "danh_gia_tat_ca.csv"), L)

    def bang(sel, ten):
        cams = [(k, t) for k in sel for t in ("tren", "duoi") if k.get(f"dem_{t}") is not None]
        n = len(cams)
        dung = sum(k[f"dem_{t}"] == k["GT"] for k, t in cams)
        l5 = sum(k["GT"] == 5 for k, t in cams)
        ff = [(k[f"fft_{t}"] == k["GT"], k[f"dem_{t}"] == k["GT"]) for k, t in cams if k[f"fft_{t}"] != ""]
        hai = [k for k in sel if k["so_cam"] == 2]
        khop = [k for k in hai if k["khop_2_cam"]]
        lech = [k for k in hai if not k["khop_2_cam"]]
        print(f"\n== {ten}: {len(sel)} lan quet / {n} camera")
        print(f"  camera dung GT: mo hinh {ty(dung, n)} | luon 5 {ty(l5, n)} | "
              f"FFT {ty(sum(a for a, _ in ff), len(ff))} (mo hinh tren cung {len(ff)} camera: {ty(sum(b for _, b in ff), len(ff))})")
        print(f"  lan quet (2 camera): ca 2 dung {ty(sum(k['dung_ca_2'] for k in hai), len(hai))}; "
              f"2 camera cung so {ty(len(khop), len(hai))} -> dung {ty(sum(k['dung_ca_2'] for k in khop), len(khop))}; "
              f"lech nhau {len(lech)} -> co 1 camera dung {sum(k['GT'] in (k['dem_tren'], k['dem_duoi']) for k in lech)}, "
              f"so lon hon dung {sum(k['max'] == k['GT'] for k in lech)}")
        sai = collections.Counter(k[f"dem_{t}"] - k["GT"] for k, t in cams if k[f"dem_{t}"] != k["GT"])
        print(f"  sai (dem - GT): {dict(sorted(sai.items()))}")
        for g in sorted({k["GT"] for k in sel}):
            cc = [(k, t) for k, t in cams if k["GT"] == g]
            print(f"    GT {g}: {ty(sum(k[f'dem_{t}'] == g for k, t in cc), len(cc))}")
        for nm, f in (("khong hoc nho", lambda k: k["hoc_nho"] == 0), ("co hoc nho", lambda k: k["hoc_nho"] > 0),
                      ("treo moc (MOC)", lambda k: k["moc"]), ("khong MOC", lambda k: not k["moc"])):
            cc = [(k, t) for k, t in cams if f(k)]
            print(f"    {nm}: {ty(sum(k[f'dem_{t}'] == k['GT'] for k, t in cc), len(cc))}")

    for nhom, ten in (("dot1", "Dot 1 (da to, ngoai fold)"), ("quet_lai", "Quet lai qua da train (ngoai fold)"),
                      ("moi", "Qua chua train (toan_bo)")):
        bang([k for k in L if k["nhom"] == nhom], ten)
    bang(L, "TAT CA")
    bang([k for k in L if k["nhom"] != "dot1"], "TAT CA tru dot 1 (chua to)")
    print("\nLan quet co camera sai:")
    for k in L:
        if not k["dung_ca_2"]:
            print(f"  {k['nhom']:8s} {k['qua']:14s} {k['ngay']} GT {k['GT']} nho {k['hoc_nho']} | dem {k.get('dem_tren')}/"
                  f"{k.get('dem_duoi')} | nhan {k['nhan_tren']}/{k['nhan_duoi']} | fft {k['fft_tren']}/{k['fft_duoi']}")


if __name__ == "__main__":
    sys.exit(main())
