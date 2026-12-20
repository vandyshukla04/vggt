#!/usr/bin/env python3
"""Laptop: score pred.txt files against WildLIFT's tracking ground truth with WildLIFT's own metric code.

  python eval_sam3_tracks.py --pred_root <folder with <animal>/<seq>/pred.txt> --name "SAM 3" [--hota]

Uses /home/shuklva/CUT3R/eval_tracking.py unchanged (evaluate, compute_hota, load_gt) and the aggregation
of the paper's table (eval_cut3r_table.py): MOTA, IDF1 and Recall are means over sequences weighted by
ground-truth detections; ID switches, fragments and predicted identities are sums; HOTA and AssA are means.
Only the paper's 27 sequences enter the table.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/shuklva/CUT3R")
import eval_tracking  # noqa: E402

GT_ROOT = Path("/mnt/d/3DBOX/Results_13_04_26_CUT3R/results/paper_final/gt_annotations")
GROUP = {"giraffes": "Giraffe", "zebras": "Zebra", "zebras_KABR": "Zebra",
         "elephants": "Elephant", "rhinos": "Rhino", "rhinos_cami": "Rhino"}
ORDER = ["Giraffe", "Zebra", "Elephant", "Rhino"]
NOT_IN_PAPER = {"elephants/elep-2_1"}


def load_pred_txt(path):
    pred = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        p = line.split(",")
        pred[int(p[0])].append((int(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])))
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_root", required=True)
    ap.add_argument("--name", default="SAM 3")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--hota", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    rows = []
    for adir in sorted(GT_ROOT.iterdir()):
        if adir.name not in GROUP:
            continue
        for sdir in sorted(adir.iterdir()):
            key = f"{adir.name}/{sdir.name}"
            if not (sdir / "gt.txt").is_file() or key in NOT_IN_PAPER:
                continue
            pf = Path(a.pred_root) / key / "pred.txt"
            if not pf.is_file():
                sys.exit(f"no prediction for {key}: {pf}")
            gt, _ = eval_tracking.load_gt(str(sdir))
            pred = load_pred_txt(pf)
            m = eval_tracking.evaluate(gt, pred, a.iou)
            r = {"key": key, "species": GROUP[adir.name], **{k: m[k] for k in (
                "MOTA", "IDF1", "Recall", "Precision", "ID_Sw", "Fragments", "FP", "FN", "GT_Dets", "GT_IDs", "Pred_IDs")}}
            if a.hota:
                r.update(eval_tracking.compute_hota(gt, pred))
            rows.append(r)

    print(f"{a.name}: {len(rows)} sequences, IoU threshold {a.iou}")
    print(f"{'sequence':26}{'MOTA':>7}{'IDF1':>7}{'Rec':>7}{'Prec':>7}{'IDS':>5}{'Frag':>5}{'FP':>6}{'FN':>6}{'GTid':>5}{'Pred':>5}")
    for r in rows:
        print(f"{r['key']:26}{r['MOTA']:7.3f}{r['IDF1']:7.3f}{r['Recall']:7.3f}{r['Precision']:7.3f}{r['ID_Sw']:5d}"
              f"{r['Fragments']:5d}{r['FP']:6d}{r['FN']:6d}{r['GT_IDs']:5d}{r['Pred_IDs']:5d}")
    print(f"\n{'':10}{'MOTA':>7}{'IDF1':>7}{'IDS':>5}{'Frag':>6}{'Rec':>7}{'Pred':>6}{'GTid':>6}{'FP':>6}{'FN':>6}"
          + ("   HOTA   AssA" if a.hota else ""))
    summary = {}
    for sp in ORDER + ["All"]:
        R = [r for r in rows if sp == "All" or r["species"] == sp]
        w = np.array([r["GT_Dets"] for r in R], float)
        s = {"MOTA": float(np.average([r["MOTA"] for r in R], weights=w)),
             "IDF1": float(np.average([r["IDF1"] for r in R], weights=w)),
             "Rec": float(np.average([r["Recall"] for r in R], weights=w)),
             "IDS": sum(r["ID_Sw"] for r in R), "Frag": sum(r["Fragments"] for r in R),
             "Pred": sum(r["Pred_IDs"] for r in R), "GTid": sum(r["GT_IDs"] for r in R),
             "FP": sum(r["FP"] for r in R), "FN": sum(r["FN"] for r in R), "n": len(R)}
        line = (f"{sp:10}{s['MOTA']:7.3f}{s['IDF1']:7.3f}{s['IDS']:5d}{s['Frag']:6d}{s['Rec']:7.3f}{s['Pred']:6d}"
                f"{s['GTid']:6d}{s['FP']:6d}{s['FN']:6d}")
        if a.hota:
            s["HOTA"] = float(np.mean([r["HOTA"] for r in R])); s["AssA"] = float(np.mean([r["AssA"] for r in R]))
            line += f"{s['HOTA']:7.3f}{s['AssA']:7.3f}"
        summary[sp] = s
        print(line)
    if a.out:
        Path(a.out).write_text(json.dumps({"name": a.name, "iou": a.iou, "sequences": rows, "summary": summary}, indent=1))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
