"""Pack stored member predictions of one role and condition into the 'preds' input of
e31_rules.py:  P [M, N, d] float32 (standardised; clipped to the torque limits on the arm),
names [M], Y [N, d] (standardised labels), unit [N] (sim: trajectory id; sarcos: 100-row block).

python e31_pack_preds.py --platform sarcos --data_dir .. --runs ../runs25/sarcos --role test \
       --cond O1:0.5 --members dm,ds --out /tmp/test_O1_0.5.npz
For new data (E38) any producer may write the same four arrays directly; the rows must be
sorted by unit.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2x_common import cname, unit_layout  # noqa: E402
from e32_dump_cross import load_data, clipper, member_list  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--role", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--members", default="dm,ds")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    D = load_data(args.platform, args.data_dir)
    clip = clipper(args.platform, D)
    names = member_list(args.platform, args.members.split(","))
    P = np.stack([clip(np.load(os.path.join(args.runs, m, f"pred_{args.role}_{cname(args.cond)}.npy")).astype(np.float64))
                  for m in names]).astype(np.float32)
    sub, _ = unit_layout(args.platform, D, args.role, seg=1)
    np.savez(args.out, P=P, names=np.array(names), Y=D["Y"][args.role].astype(np.float32), unit=sub)
    print("wrote", args.out, P.shape)


if __name__ == "__main__":
    main()
