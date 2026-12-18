#!/usr/bin/env python3
"""Synthetic release with known animals, for the per-animal scripts.
  python tests/make_fake_animals.py <out_dir>   -> <out_dir>/fake_animals/..., <out_dir>/masks/fake_animals/...
Scene: background at 30 m, two "animals": one slanted from 8 to 12 m, one flat at 20 m. LiDAR on 8 % of the pixels,
millimetres. Mask 1 is the 10 m animal plus a 4 px halo of background (as a loose mask would be); mask 2
the 20 m animal exactly. 12 frames; run make_clips.py with --clip_len 12 --min_len 6.
Also writes predictions under <out_dir>/preds for three test "methods" and <out_dir>/eval.json with their
clip scales: exact (the true depth), double (twice the true depth, scale 0.5), flat (true depth, but each
animal replaced by a constant: its relief is lost)."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1]); R = out / "fake_animals"
rng = np.random.default_rng(0)
W, H, n = 960, 540, 12
(R / "calibration").mkdir(parents=True, exist_ok=True)
np.savetxt(R / "calibration" / "intrinsic_1080p_rectified.txt", np.array([[450.0, 0, 480], [0, 450.0, 270], [0, 0, 1]]))
seq = "Jul/zebra_1"
(R / seq / "rgb").mkdir(parents=True); (R / seq / "depthm").mkdir()
(R / seq / "metadata.txt").write_text("species: zebra\nvehicle: no\n")
yy, xx = np.mgrid[0:H, 0:W]
labels = np.zeros((n, H, W), np.uint8)
dense = {m: np.zeros((n, H, W), np.float32) for m in ('exact', 'double', 'flat')}
for i in range(n):
    z = np.full((H, W), 30.0)
    A = (xx >= 200 + 5 * i) & (xx < 400 + 5 * i) & (yy >= 250) & (yy < 350)        # 10 m animal, moving
    B = (xx >= 600) & (xx < 720) & (yy >= 260) & (yy < 330)                        # 20 m animal
    z[A] = 10.0 + 2.0 * (xx[A] - 300 - 5 * i) / 100                                # 8..12 m along its length
    z[B] = 20.0
    dense['exact'][i] = z; dense['double'][i] = 2 * z
    zf = z.copy(); zf[A] = 10.0; dense['flat'][i] = zf
    halo = (xx >= 196 + 5 * i) & (xx < 404 + 5 * i) & (yy >= 246) & (yy < 354)
    labels[i][halo] = 1; labels[i][B] = 2
    img = np.stack([np.where(A, 200, 90), np.where(B, 200, 120), np.full((H, W), 60)], -1).astype(np.uint8)
    Image.fromarray(img).save(R / seq / "rgb" / f"{1000 + i}.jpg", quality=92)
    d = np.zeros((H, W), np.uint16)
    m = rng.random((H, W)) < 0.08
    d[m] = (z[m] * 1000).astype(np.uint16)
    Image.fromarray(d).save(R / seq / "depthm" / f"{1000 + i}.png")
(out / "masks" / "fake_animals").mkdir(parents=True)
np.savez_compressed(out / "masks" / "fake_animals" / "Jul__zebra_1@000000.npz", labels=labels, obj_ids=np.array([0, 1]),
                    prompts=np.array(["zebra", "zebra"]), scores=np.array([0.9, 0.8], np.float32),
                    frames=np.array([str(1000 + i) for i in range(n)]))
stems = np.array([str(1000 + i) for i in range(n)])
for m, d in dense.items():
    (out / "preds" / m / "fake_animals").mkdir(parents=True)
    np.savez_compressed(out / "preds" / m / "fake_animals" / "Jul__zebra_1@000000.npz", depth=d,
                        geom=np.array([1.0, 1.0, 0.0, 0.0], np.float32), frames=stems, metric=False)
json.dump({"methods": {m: {"clips": [{"release": "fake_animals", "id": "Jul/zebra_1@000000",
                                      "log_scale": float(np.log(0.5)) if m == "double" else 0.0}]} for m in dense}},
          open(out / "eval.json", "w"))
print(R)
