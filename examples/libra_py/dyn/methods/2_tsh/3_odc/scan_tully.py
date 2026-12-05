"""Baseline FSSH branching probabilities against initial momentum k.

Day 3 of the ODC plan: for each k, run an ensemble on a Tully model and
classify every trajectory at the end as transmitted/reflected on the
lower/upper adiabatic state. Compare with Tully, J. Chem. Phys. 93, 1061 (1990).

Run from this folder with PYTHONPATH pointing at the repository src:

    PYTHONPATH=../../../../../../src python scan_tully.py --model 1 --ntraj 100

Atomic units throughout. Mass 2000, dt 0.5, as in the Libra examples.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libra_py.dyn.engine import DynamicsEngine, dynamics_defaults
from libra_py.dyn.initialization import (
    make_independent_trajectory_ensemble,
    sample_gaussian_initial_conditions,
)
from libra_py.dyn.models import TullyModel1, TullyModel2, TullyModel3

MODELS = {1: TullyModel1, 2: TullyModel2, 3: TullyModel3}
MASS = 2000.0
DT = 0.5
X_START = -10.0   # start well outside the coupling region
X_EXIT = 10.0     # a trajectory counts as finished once |q| > X_EXIT

# Same switches as examples/libra_py/dyn/methods/2_tsh/2_decoherence/run.py
DECOHERENCE = {
    "coherent": {"decoherence_algo": -1, "decoherence_times_type": -1},
    "ida": {"decoherence_algo": 1, "instantaneous_decoherence_variant": 1,
            "collapse_option": 0, "decoherence_times_type": -1},
    "sdm": {"decoherence_algo": 0, "decoherence_times_type": 1,
            "decoherence_C_param": 1.0, "decoherence_eps_param": 0.1,
            "sdm_norm_tolerance": 1.0e-10},
    # Overlap decoherence correction (Granucci, Persico, Zoccante 2010).
    "odc": {"decoherence_algo": 10, "decoherence_times_type": -1,
            "odc_sigma": 1.0, "odc_smin": 0.005, "odc_nd": 10},
}


def run_one_k(model_cls, k, ntraj, correction, seed, integrator=0):
    """Return [T_lower, T_upper, R_lower, R_upper] for one initial momentum."""
    q, p = sample_gaussian_initial_conditions(
        ntraj=ntraj, q_mean=X_START, q_sigma=0.0, p_mean=k, p_sigma=0.0,
        rng=np.random.default_rng(seed),
    )
    storage, traj = make_independent_trajectory_ensemble(
        q=q, p=p, masses=MASS, amplitudes=[1.0 + 0.0j, 0.0 + 0.0j], active_state=0,
    )
    options = dict(
        tsh_method=0, rep_tdse=1, rep_sh=1, force_method=1,
        hop_acceptance_algo=20, momenta_rescaling_algo=200,
        electronic_integrator=integrator, num_electronic_substeps=4, dt=DT,
    )
    options.update(DECOHERENCE[correction])
    params = dynamics_defaults(options)

    # Rough upper bound on the time needed: cross 2*|X_START| at the initial speed,
    # times 3 to allow for slowing down and reflection.
    max_steps = int(3 * 2 * abs(X_START) * MASS / (k * DT))
    chunk = 500
    with DynamicsEngine(traj, storage, model_cls(), params=params, method="tsh",
                        rng=np.random.default_rng(seed + 1)) as engine:
        done = 0
        while done < max_steps:
            engine.run(nsteps=chunk, dt=DT)
            done += chunk
            x = np.asarray(storage.q[traj.id, traj.tbf_ids, 0])
            if np.all(np.abs(x) > X_EXIT) and done > chunk:
                break
    x = np.asarray(storage.q[traj.id, traj.tbf_ids, 0])
    s = np.asarray(storage.act_states[traj.id, traj.tbf_ids])
    unfinished = int(np.sum(np.abs(x) <= X_EXIT))
    if unfinished:
        print(f"  warning: k={k}: {unfinished} trajectories still in the interaction region")
    trans, refl = x > 0, x < 0
    return [np.mean(trans & (s == 0)), np.mean(trans & (s == 1)),
            np.mean(refl & (s == 0)), np.mean(refl & (s == 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--ntraj", type=int, default=100)
    ap.add_argument("--kmin", type=float, default=8.0)
    ap.add_argument("--kmax", type=float, default=30.0)
    ap.add_argument("--kstep", type=float, default=2.0)
    ap.add_argument("--corrections", nargs="+", default=["coherent", "sdm"],
                    choices=list(DECOHERENCE))
    ap.add_argument("--output", default="scan_output")
    ap.add_argument("--integrator", type=int, default=0,
                    help="electronic_integrator option (see dyn/control_params.py)")
    args = ap.parse_args()

    out = Path(args.output) / f"tully{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    ks = np.arange(args.kmin, args.kmax + 1e-9, args.kstep)
    labels = ["T lower", "T upper", "R lower", "R upper"]
    results = {}
    for corr in args.corrections:
        rows = []
        for i, k in enumerate(ks):
            probs = run_one_k(MODELS[args.model], float(k), args.ntraj, corr, seed=100 + i,
                              integrator=args.integrator)
            rows.append(probs)
            print(f"{corr:9s} k={k:5.1f}  " + "  ".join(f"{l}={v:.3f}" for l, v in zip(labels, probs)))
        results[corr] = np.array(rows)
        np.savetxt(out / f"{corr}.txt", np.column_stack([ks, results[corr]]),
                   header="k T_lower T_upper R_lower R_upper")

    for j, lab in enumerate(labels):
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        for corr, arr in results.items():
            ax.plot(ks, arr[:, j], "o-", label=corr)
        ax.set(xlabel="Initial momentum k (a.u.)", ylabel="Probability",
               title=f"Tully model {args.model}: {lab}", ylim=(-0.02, 1.02))
        ax.legend()
        fig.savefig(out / f"{lab.replace(' ', '_').lower()}.png", dpi=150)
        plt.close(fig)
    json.dump(vars(args), open(out / "settings.json", "w"), indent=2)
    print(f"Saved text files and plots to {out.resolve()}")


if __name__ == "__main__":
    main()
