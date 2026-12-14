"""E37 task list (JSON lines read by e37_train.py).

python e37_tasks.py --out ../logs/e37_tasks.jsonl [--seeds 0,1,2,3,4] [--seed0_only]

Two platforms x {all-layer STE, all-layer triangular (peak 1, HWHM 0.25 = original width d = 0.5,
i.e. the triangular member of D-M)} x third-layer initial threshold {0.8, 1.0, 1.2} x seeds 0-4.
Layers 1-2 start at threshold 1; membrane decay 0.9; original (non-detached) reset.
Member ids: w37_<ste|tri>_t<theta>_s<seed>.  Queue order: seed-major (all 12 cells of seed 0 first),
sim before sarcos inside a cell because sim runs are longer.
"""
import argparse
import json

PLATFORMS = ["sim", "sarcos"]
THETAS = [0.8, 1.0, 1.2]
SUR = ["ste", "tri"]


def task(plat, sur, theta, seed):
    layers = [["ste", None, True]] * 3 if sur == "ste" else [["tri", 0.25, True]] * 3
    return {"platform": plat, "member_id": f"w37_{sur}_t{float(theta)!r}_s{seed}", "block": "w37", "experiment": "E37",
            "kind": "snn", "seed": seed, "family": sur, "hwhm": None if sur == "ste" else 0.25,
            "peak_normalized": True, "peak": 1.0, "surrogate": "ste" if sur == "ste" else "triangular",
            "width": None if sur == "ste" else 0.5, "layers": layers,
            "hwhm_layers": None if sur == "ste" else [0.25] * 3, "theta3": float(theta),
            "thr_init": [1.0, 1.0, float(theta)], "membrane_noise": 0.0, "aug_scale": 0.0, "activation": "spike",
            "detach_reset": False, "stage": "e37", "dm_counterpart": f"dm_{'ste' if sur == 'ste' else 'triangular'}_s{seed}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--thetas", default=None)
    ap.add_argument("--platforms", default=None)
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    thetas = [float(x) for x in args.thetas.split(",")] if args.thetas else THETAS
    plats = args.platforms.split(",") if args.platforms else PLATFORMS
    T = [task(p, su, th, sd) for sd in seeds for p in plats for su in SUR for th in thetas]
    with open(args.out, "w") as f:
        for t in T:
            f.write(json.dumps(t) + "\n")
    print(len(T), "tasks")


if __name__ == "__main__":
    main()
