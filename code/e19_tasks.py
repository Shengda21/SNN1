"""E19 task list: STE layer-placement ablation (block w19), JSON lines read by e16_train.py.

python e19_tasks.py --out ../logs/e19_tasks.jsonl

Two mixed configurations, original (non-detached) reset, E16 protocol, seeds 0-2, both platforms:
  w19_steL1_s<seed>    layer 1: straight-through (g == 1); layers 2-3: triangular, HWHM 0.25
  w19_steL23_s<seed>   layer 1: triangular, HWHM 0.25; layers 2-3: straight-through
(HWHM 0.25 peak-normalized = manuscript delta = 0.5.)  References: w16_tri_h0.25 (all window),
runs25 dm_ste (all STE, original protocol).  Same format as e16_tasks.w17(): one dict per member.
"""
import argparse
import json

NARROW = 0.25
PLATFORMS = ["sim", "sarcos"]   # sim runs are longer: all sim tasks are queued first


def w19(plat, placement, seed, narrow=NARROW):
    ste = ["ste", None, True]
    tri = ["tri", float(narrow), True]
    layers = [ste, tri, tri] if placement == "steL1" else [tri, ste, ste]
    return {"platform": plat, "member_id": f"w19_{placement}_s{seed}", "block": "w19", "experiment": "E19",
            "kind": "snn", "seed": seed, "family": "tri", "hwhm": float(narrow), "hwhm_narrow": narrow,
            "placement": placement, "peak_normalized": True, "peak": 1.0,
            "surrogate": "ste_triangular_layerwise", "width": None, "layers": layers,
            "hwhm_layers": [None if l[0] == "ste" else float(l[1]) for l in layers],
            "membrane_noise": 0.0, "aug_scale": 0.0, "activation": "spike", "detach_reset": False,
            "stage": "e19"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    T = [w19(p, pl, sd) for p in PLATFORMS for sd in (0, 1, 2) for pl in ("steL1", "steL23")]
    with open(args.out, "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    print(len(T), "tasks")


if __name__ == "__main__":
    main()
