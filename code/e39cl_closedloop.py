"""E39-A (closed loop, exploratory): admittance loop of E28 with the inner PD loop decoupled from the
predictor input.

Identical to e28_admittance.py (free episodes, human off) except that the PD feedback terms may use a
causal first-order low-pass of the noisy observation,
    y_k = y_{k-1} + a (x_k - y_{k-1}),  a = 1 - exp(-2 pi f_c Ts),  y_0 = x_0,
applied to q_obs and qd_obs, while the predictor (feedforward f_hat(q_obs, qd_obs, qdd_r) and the
interaction-torque estimate f_hat(q_obs[k-1], qd_obs[k-1], qdd[k-1]) - tau_motor[k-1]) still receives
the raw noisy O1-M state.

Several settings (filter x B_d, plus the true-state-feedback diagnostic) run in one batch; every
setting uses the same 30 start poses and the same noise draws (the free-episode draws of E28:
default_rng(noise_seed).standard_normal((30, n, 7)) for q, then for qd).
Setting tokens: F0_c20 (no filter, B_d = 20 s_l), F15_c35 (15 Hz, 35 s_l), TF_c20 (true-state feedback).

Per episode it records the E28 free-episode metrics plus the first step at which the admittance
drift D(k) = max_j |q_r,j(k) - q_0,j| exceeds 0.5 rad, D at fixed times and the drift series every
0.1 s (npz).

python e39cl_closedloop.py --data_dir ../data_sim --xml_dir ../mujoco_menagerie/franka_emika_panda \
    --runs ../runs25/sim --frozen ../runs25/sim/frozen.json --cfg e27_candidates.json \
    --settings F0_c20,F15_c20 --names D-S:W-Q5 --seeds 0 --out ../results/sim/e39cl_parts/x.csv
"""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

import e27_common as C
from sim.panda_env import PandaSim, TORQUE_LIMIT, FAIL_ERR, N_STEPS, sample_reference

DEV_NOISE_SEED = 901          # E28 / E13 O1-M noise seed
E = 30                        # episodes (start poses) per setting
DRIFT_THR = 0.5
CHECK_T = [0.5, 1.0, 2.0, 5.0]   # s


def parse_setting(tok):
    f, c = tok.split("_")
    assert c.startswith("c")
    cbd = float(c[1:])
    if f == "TF":
        return {"setting": tok, "filter_hz": 0.0, "c_bd": cbd, "fb": "true"}
    assert f.startswith("F")
    fc = float(f[1:])
    return {"setting": tok, "filter_hz": fc, "c_bd": cbd, "fb": "filtered" if fc > 0 else "noisy"}


def start_poses(data_dir, ref_seed, lo, hi):
    if ref_seed is None:
        rn = np.load(os.path.join(data_dir, "closed_refs.npz"))
        return rn["q"][:E, 0].copy(), None
    rng = np.random.default_rng(ref_seed)
    refs = [sample_reference(rng, lo=lo, hi=hi) for _ in range(E)]
    hashes = []
    for r in refs:
        h = hashlib.sha256()
        for k in ("A", "f", "ph", "c"):
            h.update(np.ascontiguousarray(r["params"][k], dtype=np.float64).tobytes())
        hashes.append(h.hexdigest())
    return np.stack([r["q"][0] for r in refs]), hashes


class MultiSettingLoop:
    def __init__(self, xml_dir, q0, settings, ys, noise_seed, rho, q_scale, qd_scale, leq=20.0, n_steps=N_STEPS):
        S = len(settings)
        self.S, self.n = S, n_steps
        self.B = S * E
        self.ep = np.tile(np.arange(E), S)
        self.q0s = np.tile(q0, (S, 1))
        self.sims = [PandaSim(xml_dir, 0.0) for _ in range(self.B)]
        self.idsim = PandaSim(xml_dir, 0.0)
        self.lo, self.hi = self.sims[0].lo, self.sims[0].hi
        Bd = np.stack([s["c_bd"] * ys for s in settings])          # [S, 7]
        Md = leq * Bd * C.TS / 2.0
        self.Bd = np.repeat(Bd, E, 0); self.Md = np.repeat(Md, E, 0)
        a = np.array([C.lp_alpha(s["filter_hz"]) if s["fb"] == "filtered" else 1.0 for s in settings])
        self.a = np.repeat(a, E)[:, None]
        self.filt = np.repeat(np.array([s["fb"] == "filtered" for s in settings]), E)
        self.tfb = np.repeat(np.array([s["fb"] == "true" for s in settings]), E)
        rng = np.random.default_rng(noise_seed)
        nq = rng.standard_normal((E, n_steps, 7)) * rho * q_scale
        nqd = rng.standard_normal((E, n_steps, 7)) * rho * qd_scale
        self.noise_q = nq[self.ep]; self.noise_qd = nqd[self.ep]

    def run(self, ff=None, oracle=False):
        B, n = self.B, self.n
        for b in range(B):
            self.sims[b].reset(self.q0s[b], np.zeros(7))
        q_r = self.q0s.copy(); qd_r = np.zeros((B, 7)); qdd_r = np.zeros((B, 7))
        prev_obs = None; prev_qdd = None; prev_tau = None; prev_th = np.zeros((B, 7))
        alive = np.ones(B, bool); fail_step = np.full(B, -1)
        L = {k: np.zeros((B, n, 7)) for k in ["q", "q_r", "tau_hat", "tau_app", "e_trk"]}
        limit_hit = np.zeros(B, bool); sat = np.zeros(B)
        qf = qdf = None
        fm = self.filt[:, None]; tm = self.tfb[:, None]
        for k in range(n):
            q = np.stack([s.data.qpos for s in self.sims]).copy(); qd = np.stack([s.data.qvel for s in self.sims]).copy()
            q_obs = q + self.noise_q[:, k]; qd_obs = qd + self.noise_qd[:, k]
            if k == 0:
                th = np.zeros((B, 7))
            elif oracle == "true":
                th = prev_th.copy()
            elif oracle == "id":
                th = np.stack([self.idsim.inverse_dynamics(prev_obs[0][b], prev_obs[1][b], prev_qdd[b]) for b in range(B)]) - prev_tau
            else:
                X = np.concatenate([prev_obs[0], prev_obs[1], prev_qdd], 1)
                th = ff(X) - prev_tau
            th_f = th
            qdd_r = (th_f - self.Bd * qd_r) / self.Md
            qd_r = qd_r + C.TS * qdd_r
            q_r = q_r + C.TS * qd_r
            out_lo = q_r < self.lo; out_hi = q_r > self.hi
            hit = out_lo | out_hi
            if hit.any():
                q_r = np.clip(q_r, self.lo, self.hi); qd_r[hit] = 0.0; qdd_r[hit] = 0.0
                limit_hit |= hit.any(1)
            # feedback state: raw noisy (E28), causal first-order low-pass of the noisy state, or true state
            if k == 0:
                qf = q_obs.copy(); qdf = qd_obs.copy()
            else:
                qf = qf + self.a * (q_obs - qf); qdf = qdf + self.a * (qd_obs - qdf)
            q_fb = np.where(tm, q, np.where(fm, qf, q_obs))
            qd_fb = np.where(tm, qd, np.where(fm, qdf, qd_obs))
            tau = C.KP * (q_r - q_fb) + C.KD * (qd_r - qd_fb)
            if oracle:
                tff = np.stack([self.idsim.inverse_dynamics(q_obs[b], qd_obs[b], qdd_r[b]) for b in range(B)])
            else:
                tff = ff(np.concatenate([q_obs, qd_obs, qdd_r], 1))
            tau = tau + tff
            qdd_now = np.zeros((B, 7)); tau_app = np.zeros((B, 7))
            for b in range(B):
                if not alive[b]:
                    continue
                s = self.sims[b]
                s.data.qfrc_applied[:] = 0.0
                qdd_b, ta, _ = s.apply_and_step(tau[b])
                qdd_now[b] = qdd_b; tau_app[b] = ta
                e = q[b] - q_r[b]
                if (not np.all(np.isfinite(s.data.qpos))) or np.max(np.abs(e)) > FAIL_ERR:
                    alive[b] = False; fail_step[b] = k
            sat += (np.abs(tau) > TORQUE_LIMIT).mean(1)
            for key, val in [("q", q), ("q_r", q_r), ("tau_hat", th), ("tau_app", tau_app), ("e_trk", q - q_r)]:
                L[key][:, k] = val
            prev_obs = (q_obs, qd_obs); prev_qdd = qdd_now; prev_tau = tau_app; prev_th = np.zeros((B, 7))
        L["failed"] = fail_step >= 0; L["fail_step"] = fail_step; L["limit_hit"] = limit_hit; L["sat"] = sat / n
        return L


def episode_metrics(L, q0s):
    """E28 free-episode metrics (same definitions) plus first-passage and early-window drift."""
    B, n, _ = L["q"].shape
    D = np.abs(L["q_r"] - q0s[:, None, :]).max(2)                   # [B, n] drift of the reference
    rows = []
    Dts = np.full((B, n // 10), np.nan, np.float32)
    for b in range(B):
        fs = int(L["fail_step"][b])
        end = n if fs < 0 else fs + 1
        qr, q = L["q_r"][b, :end], L["q"][b, :end]
        d_final = qr[-1] - q0s[b]
        r = {"failed": bool(L["failed"][b]), "fail_step": fs, "limit_hit": bool(L["limit_hit"][b]),
             "saturation": float(L["sat"][b]),
             "drift_final_max": float(np.abs(d_final).max()), "drift_final_rms": float(np.sqrt((d_final ** 2).mean())),
             "drift_max": float(np.abs(qr - q0s[b]).max()), "q_drift_max": float(np.abs(q - q0s[b]).max()),
             "trk_rmse": float(np.sqrt((L["e_trk"][b, :end] ** 2).mean())),
             "tau_hat_rms": float(np.sqrt((L["tau_hat"][b, 1:end] ** 2).mean())) if end > 1 else np.nan,
             "tau_rms": float(np.sqrt((L["tau_app"][b, :end] ** 2).mean()))}
        th5 = C.lowpass(L["tau_hat"][b:b + 1, 1:end], 5.0)[0] if end > 2 else np.zeros((1, 7))
        r["tau_hat5_rms"] = float(np.sqrt((th5 ** 2).mean()))
        for l in range(7):
            r[f"drift_final_j{l + 1}"] = float(d_final[l])
            r[f"tau_hat_mean_j{l + 1}"] = float(L["tau_hat"][b, 1:end, l].mean()) if end > 1 else np.nan
        if fs >= 0:
            r["drift_final_max"] = max(r["drift_final_max"], FAIL_ERR)
        # first passage of the drift threshold within the valid steps (step index; -1 if never)
        over = np.where(D[b, :end] > DRIFT_THR)[0]
        r["drift_cross_step"] = int(over[0]) if len(over) else -1
        for tt in CHECK_T:
            kk = int(round(tt * 100)) - 1
            r[f"D_{tt:g}s"] = float(D[b, kk]) if kk < end else np.nan
        kw = min(199, end - 1)
        r["early_tw_s"] = (kw + 1) * C.TS
        r["early_rate"] = float(D[b, kw] / ((kw + 1) * C.TS))
        r["early_rate_alive2s"] = float(D[b, 199] / 2.0) if end > 199 else np.nan
        Dts[b, :end // 10] = D[b, 9:end:10][:end // 10]
        rows.append(r)
    return rows, Dts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True); ap.add_argument("--xml_dir", required=True)
    ap.add_argument("--runs", required=True); ap.add_argument("--frozen", required=True)
    ap.add_argument("--cfg", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--settings", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--oracles", default="", help="comma list of ID-exact,oracle")
    ap.add_argument("--ref_seed", type=int, default=None, help="None: E28 start poses (closed_refs.npz)")
    ap.add_argument("--noise_seed", type=int, default=DEV_NOISE_SEED)
    ap.add_argument("--leq", type=float, default=20.0)
    args = ap.parse_args()
    t00 = time.time()
    ctx = C.setup(args.data_dir, args.frozen)
    cfg = C.load_config(args.cfg)
    xs, ys = ctx["xs"], ctx["ys"]
    settings = [parse_setting(t) for t in args.settings.split(",")]
    probe = PandaSim(args.xml_dir, 0.0)
    q0, hashes = start_poses(args.data_dir, args.ref_seed, probe.lo, probe.hi)
    meta = {"settings": settings, "ref_seed": args.ref_seed, "noise_seed": args.noise_seed, "rho": ctx["rho"],
            "L_eq": args.leq, "n_episodes": E, "q0": q0.tolist(), "ref_param_sha256": hashes,
            "alpha": {s["setting"]: (C.lp_alpha(s["filter_hz"]) if s["fb"] == "filtered" else None) for s in settings}}
    json.dump(meta, open(args.out.replace(".csv", "_meta.json"), "w"), indent=1)
    rows, series = [], {}

    def run_one(seed, name, ff=None, oracle=False, extra=None):
        t0 = time.time()
        loop = MultiSettingLoop(args.xml_dir, q0, settings, ys, args.noise_seed, ctx["rho"], xs[:7], xs[7:14], leq=args.leq)
        L = loop.run(ff, oracle=oracle)
        ms, Dts = episode_metrics(L, loop.q0s)
        wall = time.time() - t0
        for b, m in enumerate(ms):
            st = settings[b // E]
            rows.append({"seed": seed, "candidate": name, "setting": st["setting"], "filter_hz": st["filter_hz"],
                         "c_bd": st["c_bd"], "fb": st["fb"], "episode": int(loop.ep[b]), **m, **(extra or {}), "wall_s": wall})
        series[f"{name}|{seed}"] = Dts
        for si, st in enumerate(settings):
            sub = ms[si * E:(si + 1) * E]
            print(f"seed {seed} {name} {st['setting']}: fail {np.mean([m['failed'] for m in sub]):.3f} "
                  f"comp {np.mean([m['failed'] or m['drift_final_max'] > 0.5 for m in sub]):.3f} "
                  f"drift {np.mean([m['drift_final_max'] for m in sub]):.4f}", flush=True)
        print(f"  wall {wall:.0f}s total {time.time() - t00:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(args.out, index=False)
        np.savez_compressed(args.out.replace(".csv", "_drift_ts.npz"), **series)

    for o in [x for x in args.oracles.split(",") if x]:
        run_one(-1, o, oracle={"ID-exact": "id", "oracle": "true"}[o])
    for seed in [int(s) for s in args.seeds.split(",") if s != ""]:
        mem = C.Members(ctx, args.runs, seed)
        cs = C.cal_split(ctx, "O1M", 0)
        ctag = "cal:O1M:g0"
        for name in [x for x in args.names.split(",") if x]:
            items, w = C.candidate_weights(ctx, cfg, mem, name, cs, ctag)
            ff, n_exec = C.make_ff(ctx, mem, items, w, cs["W"])
            run_one(seed, name, ff, extra={**C.weight_summary(items, w), "w": json.dumps(np.round(np.asarray(w), 4).tolist())})
        mem.drop("cal:")
    print("E39CL_DONE", time.time() - t00, flush=True)


if __name__ == "__main__":
    main()
