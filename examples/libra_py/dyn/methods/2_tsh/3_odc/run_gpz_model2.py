"""Granucci-Persico-Zoccante model II (JCP 133, 134111, Sec. III.B): plain FSSH vs ODC.

Paper settings: M = 10000, start on the lower adiabatic state in a Gaussian with
omega = 0.01 at x0 = 3 (Wigner-sampled), dt = 0.01 fs, n_D = 20.  Quantum result:
lower-state population plateaus at 0.359 for t > 140 fs (paper, Fig. 6 line).

The paper lists a2, alpha1, alpha2, x_c, b, beta, gamma, Delta E but not a1;
a1 follows from H11(x_c) = H22(x_c).  Libra's GranucciPersicoModel1 defaults
(a1=0.006, b=0.013) are NOT the values of this paper, so they are passed here.
"""
import argparse, json
from pathlib import Path
import numpy as np
from libra_py.dyn.engine import DynamicsEngine, dynamics_defaults
from libra_py.dyn.initialization import make_independent_trajectory_ensemble, sample_gaussian_initial_conditions
from libra_py.dyn.models import GranucciPersicoModel1

FS = 41.341374575751          # a.u. of time per fs
A2, ALP1, ALP2, XC, DE = 0.5, 0.2, 0.5, 5.0, 0.03
A1 = (A2 * np.exp(-ALP2 * XC) - DE) / np.exp(-ALP1 * XC)
PARAMS = dict(a1=A1, a2=A2, alp1=ALP1, alp2=ALP2, dE=DE, b=0.0013, beta=0.2, gamma=0.0002, x_c=XC)
MASS, OMEGA, X0 = 10000.0, 0.01, 3.0

def run(correction, ntraj, t_fs, sigma, smin, nd, seed=3):
    sx, sp = np.sqrt(1 / (2 * MASS * OMEGA)), np.sqrt(MASS * OMEGA / 2)   # Wigner widths
    q, p = sample_gaussian_initial_conditions(ntraj=ntraj, q_mean=X0, q_sigma=sx, p_mean=0.0,
                                              p_sigma=sp, rng=np.random.default_rng(seed))
    st, tr = make_independent_trajectory_ensemble(q=q, p=p, masses=MASS,
                                                  amplitudes=[1 + 0j, 0j], active_state=0)
    dt = 0.01 * FS
    o = dict(tsh_method=0, rep_tdse=1, rep_sh=1, force_method=1, hop_acceptance_algo=20,
             momenta_rescaling_algo=200, electronic_integrator=0, num_electronic_substeps=1, dt=dt)
    if correction == "odc":
        o.update(decoherence_algo=10, odc_sigma=sigma, odc_smin=smin, odc_nd=nd)
    nsteps = int(t_fs / 0.01)
    rec = []
    with DynamicsEngine(tr, st, GranucciPersicoModel1(params=PARAMS), params=dynamics_defaults(o),
                        method="tsh", rng=np.random.default_rng(seed + 1)) as e:
        for n in range(nsteps):
            e.step(dt)
            if n % 100 == 0 or n == nsteps - 1:
                c = np.asarray(st.ampl_adi[0, tr.tbf_ids]); s = np.asarray(st.act_states[0, tr.tbf_ids])
                rec.append([(n + 1) * 0.01, np.mean(np.abs(c[:, 0]) ** 2), np.mean(s == 0)])
    return np.array(rec)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntraj", type=int, default=200); ap.add_argument("--t_fs", type=float, default=200.0)
    ap.add_argument("--sigma", type=float, default=1.0); ap.add_argument("--smin", type=float, default=0.005)
    ap.add_argument("--nd", type=int, default=20); ap.add_argument("--output", default="gp_model2_output")
    ap.add_argument("--corrections", nargs="+", default=["coherent", "odc"])
    a = ap.parse_args(); out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    print(f"a1 from crossing condition = {A1:.6f}")
    for corr in a.corrections:
        r = run(corr, a.ntraj, a.t_fs, a.sigma, a.smin, a.nd)
        np.savetxt(out / f"{corr}.txt", r, header="t_fs p1_electronic Pi1_fraction_on_lower")
        print(f"{corr:9s} t={r[-1,0]:.0f} fs  p1(electronic)={r[-1,1]:.3f}  Pi1(fraction on lower)={r[-1,2]:.3f}   quantum plateau 0.359", flush=True)
