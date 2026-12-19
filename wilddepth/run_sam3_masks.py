#!/usr/bin/env python3
"""Per-animal task, Step 2: SAM 3 video masks for every clip.

  python run_sam3_masks.py --clips clips/*.json --list_prompts          # no GPU: show the prompt per snippet
  python run_sam3_masks.py --clips clips/longleat_v2_part2.json --sam3_repo /storage3/3DOM/vshukla/sam3

SAM 3 is used as in the WildBox pipeline (sam3 repo, scripts/generate_sam3_masks.py): video predictor
from build_sam3_video_predictor, one session per clip on a folder of sequentially named frames, a text
prompt on frame 0, one propagation in both directions. A snippet whose `species` names several animals
gets one session per prompt; object ids are made unique across prompts.

Output per clip, <masks_dir>/<release>/<clip>.npz:
  labels   uint8 (S, H, W)   0 = background, k = k-th tracked object (constant over the clip)
  obj_ids  int   (n,)        SAM 3 object id of label k = index + 1
  prompts  str   (n,)        prompt that produced each object
  scores   float (n,)        mean SAM 3 score of the object over its frames (nan if SAM 3 gives none)
  frames   str   (S,)        frame stems, as in the clip list
Resumable: clips with an existing file are skipped. Where two objects overlap, the later one wins.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from wdcommon import gpu_budget_gb, load_clips, pred_path  # noqa: E402

# species word (as written in metadata.txt, lower case) -> text prompt. Fixed before any model metric
# is seen; a synonym tried after an empty result is recorded in the study record.
PROMPT = {
    "graffe": "giraffe", "giraffe": "giraffe", "zebra": "zebra", "lion": "lion", "lioness": "lion",
    "tiger": "tiger", "wolf": "wolf", "cheetah": "cheetah", "camel": "camel", "rhino": "rhinoceros",
    "tortoise": "tortoise", "grysbok": "antelope", "oryx": "antelope", "ankle cow": "cow", "ankole cow": "cow",
    "donkey": "donkey", "goat": "goat", "warthog": "warthog", "plover bird": "bird", "plover": "bird",
    "three banded plover bird": "bird", "bird": "bird",
}

# Snippets whose metadata species contradicts the frames. Found by looking at the mask contact sheets
# (2026-12-19), never from model scores: both snippets show the giraffe enclosure, no zebra.
SPECIES_OVERRIDE = {
    ("longleat_v2_part1", "July07/zebra_1"): "giraffe",
    ("longleat_v2_part1", "July07/zebra_2"): "giraffe",
}


def species_of(release: str, clip: dict) -> str:
    return SPECIES_OVERRIDE.get((release, clip["seq"]), clip["meta"].get("species", ""))


def species_parts(species: str) -> list[str]:
    """Split a metadata species value into single names. The whole value is tried first (hyphens read as spaces),
    so "three-banded plover bird" stays one name while "goat-donkey" and "oryx / ankle cow" are split."""
    s = species.strip().lower()
    if s.replace("-", " ") in PROMPT:
        return [s.replace("-", " ")]
    return [p.strip() for p in re.split(r"\s*(?:/|,|&|\band\b|_|-)\s*", s) if p.strip()]


def prompts_for(species: str) -> list[str]:
    """metadata species value -> prompts, in a fixed order; unknown words are used as they are."""
    out = []
    for part in species_parts(species):
        p = PROMPT.get(part, part)
        if p not in out:
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--masks_dir", default="/storage2/3DOM/vshukla/data/WildDepth_masks")
    ap.add_argument("--sam3_repo", default="/storage3/3DOM/vshukla/sam3")
    ap.add_argument("--ckpt", default="", help="local sam3.pt; without it SAM 3 downloads from Hugging Face (gated, needs a login)")
    ap.add_argument("--list_prompts", action="store_true", help="print snippet -> species -> prompts and stop")
    ap.add_argument("--gpu_mem_gb", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    clipsets = [load_clips(c) for c in a.clips]
    if a.list_prompts:
        seen = {}
        for C in clipsets:
            for clip in C["clips"]:
                seen[(C["release"], clip["seq"])] = (clip["meta"].get("species", ""), species_of(C["release"], clip))
        for (rel, seq), (meta_sp, sp) in sorted(seen.items()):
            known = all(w in PROMPT for w in species_parts(sp))
            print(f"  {rel:<18s} {seq:<28s} species={sp!r:<34} prompts={prompts_for(sp)}{'' if known else '   <-- not in table'}"
                  f"{'' if sp == meta_sp else f'   <-- override, metadata says {meta_sp!r}'}")
        return

    import torch
    total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    budget_gb, source = gpu_budget_gb(a.gpu_mem_gb)
    torch.cuda.set_per_process_memory_fraction(min(1.0, budget_gb / total_gb), 0)
    print(f"{torch.cuda.get_device_name(0)} {total_gb:.1f} GB; capped at {budget_gb:.1f} GB ({source})", flush=True)
    sys.path.insert(0, a.sam3_repo)
    from sam3.model_builder import build_sam3_video_predictor
    kw = {"checkpoint_path": a.ckpt} if a.ckpt else {}
    if a.ckpt and not Path(a.ckpt).is_file():
        sys.exit(f"checkpoint not found: {a.ckpt}")
    predictor = build_sam3_video_predictor(gpus_to_use=list(range(torch.cuda.device_count())), **kw)

    done = 0
    try:
        for C in clipsets:
            root, release = C["root"], C["release"]
            for clip in C["clips"]:
                out = pred_path(a.masks_dir, "", release, clip["id"])
                if out.is_file():
                    continue
                if a.limit and done >= a.limit:
                    return
                prompts = prompts_for(species_of(release, clip))
                if not prompts:
                    print(f"  {release}/{clip['id']}: no species in metadata, skipped", flush=True)
                    continue
                W, H = clip["image_size"]
                S = clip["n_frames"]
                labels = np.zeros((S, H, W), np.uint8)
                obj_ids, obj_prompts, score_sum, score_n = [], [], {}, {}
                t0 = time.time()
                torch.cuda.reset_peak_memory_stats()
                with tempfile.TemporaryDirectory(prefix="sam3_wd_") as tmp:
                    for i, f in enumerate(clip["frames"]):
                        os.symlink(os.path.abspath(root / f["rgb"]), os.path.join(tmp, f"{i:06d}.jpg"))
                    for prompt in prompts:
                        key = {}                                   # SAM 3 object id -> label for this prompt
                        sid = predictor.handle_request(request=dict(
                            type="start_session", resource_path=tmp,
                            offload_video_to_cpu=False, offload_state_to_cpu=False))["session_id"]
                        predictor.handle_request(request=dict(
                            type="add_prompt", session_id=sid, frame_index=0, text=prompt))
                        for resp in predictor.handle_stream_request(request=dict(
                                type="propagate_in_video", session_id=sid, propagation_direction="both")):
                            fi, o = resp["frame_index"], resp["outputs"]
                            ids, masks = o.get("out_obj_ids"), o.get("out_binary_masks")
                            if ids is None or masks is None or len(ids) == 0:
                                continue
                            masks = masks.cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
                            probs = o.get("out_probs")
                            probs = probs.cpu().numpy() if hasattr(probs, "cpu") else probs
                            for j, (oid, m) in enumerate(zip(ids, masks)):
                                oid = int(oid.item()) if hasattr(oid, "item") else int(oid)
                                if oid not in key:
                                    if len(obj_ids) >= 255:
                                        continue
                                    obj_ids.append(oid); obj_prompts.append(prompt)
                                    key[oid] = len(obj_ids)
                                k = key[oid]
                                m = np.asarray(m).reshape(m.shape[-2:]).astype(bool)
                                if m.shape != (H, W):
                                    sys.exit(f"mask shape {m.shape} differs from the frame {(H, W)}")
                                labels[fi][m] = k
                                if probs is not None and j < len(probs):
                                    score_sum[k] = score_sum.get(k, 0.0) + float(np.ravel(probs[j])[0])
                                    score_n[k] = score_n.get(k, 0) + 1
                        predictor.handle_request(request=dict(type="close_session", session_id=sid))
                scores = np.array([score_sum[k] / score_n[k] if k in score_n else np.nan
                                   for k in range(1, len(obj_ids) + 1)], np.float32)
                out.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(out, labels=labels, obj_ids=np.array(obj_ids, int),
                                    prompts=np.array(obj_prompts), scores=scores,
                                    prompts_requested=np.array(prompts),
                                    frames=np.array([f["stem"] for f in clip["frames"]]))
                done += 1
                cover = float((labels > 0).mean())
                print(f"  {release}/{clip['id']:<34s} prompts {prompts}  objects {len(obj_ids)}  "
                      f"mask share {100*cover:.1f}%  {time.time()-t0:5.0f}s  "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB", flush=True)
    finally:
        predictor.shutdown()
    print(f"done: {done} new clips")


if __name__ == "__main__":
    main()
