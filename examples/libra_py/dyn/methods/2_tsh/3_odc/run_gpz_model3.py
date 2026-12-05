"""Granucci-Persico-Zoccante model III (2D conical intersection): FSSH, SDM, ODC.

Paper (J. Chem. Phys. 133, 134111, Sec. III.C): Mx = 20000, My = 10000, start
on the upper state in the harmonic ground state of H22 at (3, 0), 1000
trajectories, dt = 0.001 fs, ODC with n_D = 100, S_min = 0.005, sigma = 0.05.
Here: dt = 0.01 fs and n_D = 10 (same 0.1 fs between ODC checks), fewer
trajectories by default. Libra's GranucciPersicoModel2 defaults equal the
paper's parameters.

Records t, electronic p_upper (average |C_2|^2) and fraction of trajectories on
the upper state; the two agree only if the method is internally consistent.

Run from this folder:
    PYTHONPATH=../../../../../../src python run_gpz_model3.py --ntraj 200
"""
import argparse
from pathlib import Path
import numpy as np
from libra_py.dyn.engine import DynamicsEngine, dynamics_defaults
from libra_py.dyn.initialization import make_independent_trajectory_ensemble, sample_gaussian_initial_conditions
from libra_py.dyn.models import GranucciPersicoModel2

FS = 41.341374575751
MASS = np.array([20000.0, 10000.0])
D2, ALP2, K = 0.11, 0.674, 0.09
OMEGA = np.array([np.sqrt(2 * D2 * ALP2 ** 2 / MASS[0]), np.sqrt(K / MASS[1])])
METHODS = {
    "fssh": {"decoherence_algo": -1},
    "sdm": {"decoherence_algo": 0, "decoherence_times_type": 1, "decoherence_C_param": 1.0,
            "decoherence_eps_param": 0.1, "sdm_norm_tolerance": 1.0e-10},
    "odc": {"decoherence_algo": 10},
}


def run(method, ntraj, t_fs, dt_fs, sigma, smin, nd, seed=7):
    sq, sp = np.sqrt(1 / (2 * MASS * OMEGA)), np.sqrt(MASS * OMEGA / 2)     # Wigner widths
    q, p = sample_gaussian_initial_conditions(ntraj=ntraj, q_mean=[3.0, 0.0], q_sigma=sq,
                                              p_mean=[0.0, 0.0], p_sigma=sp, ndof=2,
                                              rng=np.random.default_rng(seed))
    st, tr = make_independent_trajectory_ensemble(q=q, p=p, masses=MASS,
                                                  amplitudes=[0j, 1 + 0j], active_state=1)
    dt = dt_fs * FS
    o = dict(tsh_method=0, rep_tdse=1, rep_sh=1, force_method=1, hop_acceptance_algo=20,
             momenta_rescaling_algo=200, electronic_integrator=0, num_electronic_substeps=4, dt=dt)
    o.update(METHODS[method])
    if method == "odc":
        o.update(odc_sigma=sigma, odc_smin=smin, odc_nd=nd)
    nsteps = int(round(t_fs / dt_fs))
    rec = []
    with DynamicsEngine(tr, st, GranucciPersicoModel2(), params=dynamics_defaults(o),
                        method="tsh", rng=np.random.default_rng(seed + 1)) as e:
        for n in range(nsteps):
            e.step(dt)
            if (n + 1) % int(round(0.5 / dt_fs)) == 0:
                c = np.asarray(st.ampl_adi[0, tr.tbf_ids]); s = np.asarray(st.act_states[0, tr.tbf_ids])
                rec.append([(n + 1) * dt_fs, np.mean(np.abs(c[:, 1]) ** 2), np.mean(s == 1)])
                if (n + 1) % int(round(20 / dt_fs)) == 0:
                    print(f"  {method}: t={(n + 1) * dt_fs:.0f} fs  fraction on upper={rec[-1][2]:.3f}", flush=True)
    return np.array(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntraj", type=int, default=100)
    ap.add_argument("--t_fs", type=float, default=160.0)
    ap.add_argument("--dt_fs", type=float, default=0.01)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--smin", type=float, default=0.005)
    ap.add_argument("--nd", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=["fssh", "sdm", "odc"], choices=list(METHODS))
    ap.add_argument("--output", default="model3_output")
    a = ap.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    for m in a.methods:
        r = run(m, a.ntraj, a.t_fs, a.dt_fs, a.sigma, a.smin, a.nd)
        tag = m if m != "odc" else f"odc_sigma{a.sigma:g}" + (f"_nd{a.nd}" if a.nd != 10 else "") \
            + (f"_smin{a.smin:g}" if a.smin != 0.005 else "")
        np.savetxt(out / f"{tag}.txt", r, header="t_fs p_upper_electronic frac_on_upper")
        print(f"{tag:14s} t={r[-1,0]:.0f} fs  p_upper(electronic)={r[-1,1]:.3f}  "
              f"fraction on upper={r[-1,2]:.3f}", flush=True)
