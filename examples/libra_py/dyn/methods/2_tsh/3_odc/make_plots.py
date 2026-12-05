"""Comparison plots for the ODC examples. Run after the scripts in this folder.

Reads (default output folders of the run scripts):
  scan_output/tully{1,3}/{coherent,ida,sdm,odc}.txt     scan_tully.py
  exact_output/tully{1,3}_exact.txt                      reference/exact_tully.py
  gp_model2_output/{coherent,odc}.txt                    run_gpz_model2.py
  model3_output/{fssh,sdm,odc_sigma*}.txt, exact.txt     run_gpz_model3.py, reference/exact_gpz_model3.py
Missing inputs are skipped. Figures and a summary go to plots/.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("plots"); OUT.mkdir(exist_ok=True)
STYLE = {"coherent": ("#999999", "s", "FSSH"), "fssh": ("#999999", "s", "FSSH"),
         "ida": ("#4c72b0", "^", "ID-A"), "sdm": ("#55a868", "v", "SDM"), "odc": ("#c44e52", "o", "ODC")}
lines = []


def load(p):
    p = Path(p)
    return np.loadtxt(p) if p.exists() else None


def tully(model):
    ex = load(f"exact_output/tully{model}_exact.txt")
    runs = {c: load(f"scan_output/tully{model}/{c}.txt") for c in ("coherent", "ida", "sdm", "odc")}
    runs = {c: r for c, r in runs.items() if r is not None}
    if not runs:
        return
    labs = ["T lower", "T upper", "R lower", "R upper"]
    cols = [2, 3, 0, 1] if model == 3 else [1, 0]
    fig, axs = plt.subplots(1, len(cols), figsize=(4.3 * len(cols), 4), layout="constrained")
    for ax, j in zip(np.atleast_1d(axs), cols):
        if ex is not None:
            ax.plot(ex[:, 0], ex[:, j + 1], "k-", lw=2.5, label="exact wavepacket")
        for c, a in runs.items():
            col, mk, name = STYLE[c]
            ax.plot(a[:, 0], a[:, j + 1], marker=mk, color=col, lw=2 if c == "odc" else 1.2, label=name)
        ax.set(xlabel="k (a.u.)", ylabel="probability", title=f"Tully {model}: {labs[j]}")
    np.atleast_1d(axs)[0].legend(fontsize=8)
    fig.savefig(OUT / f"tully{model}_comparison.png", dpi=150); plt.close(fig)
    if ex is not None:
        lines.append(f"Tully {model}: RMS deviation from exact (k = {ex[0, 0]:g} to {ex[-1, 0]:g})")
        for c, a in runs.items():
            ks = [k for k in a[:, 0] if k in ex[:, 0]]
            ia = np.isin(a[:, 0], ks); ie = np.isin(ex[:, 0], ks)
            d = a[ia, 1:5] - ex[ie, 1:5]
            rms = np.sqrt((d ** 2).mean(axis=0))
            lines.append(f"  {STYLE[c][2]:5s} " + "  ".join(f"{l} {v:.3f}" for l, v in zip(labs, rms)))


def model2():
    runs = {c: load(f"gp_model2_output/{c}.txt") for c in ("coherent", "odc")}
    runs = {c: r for c, r in runs.items() if r is not None}
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for c, g in runs.items():
        col, _, name = STYLE[c]
        ax.plot(g[:, 0], g[:, 2], color=col, lw=2, label=f"{name}: fraction on lower")
        ax.plot(g[:, 0], g[:, 1], "--", color=col, lw=1, label=f"{name}: electronic p1")
        lines.append(f"Model II at {g[-1, 0]:.0f} fs, {name}: fraction on lower {g[-1, 2]:.3f}, electronic {g[-1, 1]:.3f}")
    ax.axhline(0.359, color="k", ls=":", label="quantum plateau 0.359 (paper)")
    ax.set(xlabel="t (fs)", ylabel="lower-state population", title="Granucci-Persico-Zoccante model II")
    ax.legend(fontsize=8); fig.savefig(OUT / "gpz_model2.png", dpi=150); plt.close(fig)


def model3():
    """Two panels: methods compared (left), ODC parameter sensitivity (right)."""
    ex = load("model3_output/exact.txt")
    files = sorted(Path("model3_output").glob("*.txt")) if Path("model3_output").exists() else []
    runs = {f.stem: np.loadtxt(f) for f in files if f.stem != "exact"}
    if not runs:
        return
    lines.append("Model III, time-averaged error vs exact, Eq. 13, t_max = 120 fs: electronic p_upper | fraction on upper")
    err = {}
    for name, r in runs.items():
        if ex is not None:
            m = r[:, 0] <= 120.0
            ref = np.interp(r[m, 0], ex[:, 0], ex[:, 1])
            err[name] = (np.mean(np.abs(r[m, 1] - ref)), np.mean(np.abs(r[m, 2] - ref)))
            lines.append(f"  {name:20s} {err[name][0]:.4f} | {err[name][1]:.4f}   "
                         f"(at {r[-1, 0]:.0f} fs: electronic {r[-1, 1]:.3f}, fraction {r[-1, 2]:.3f})")

    def tag(name):
        return f" (error {err[name][0]:.3f})" if name in err else ""

    fig, (axl, axr) = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True, layout="constrained")
    for ax in (axl, axr):
        if ex is not None:
            ax.plot(ex[:, 0], ex[:, 1], "k-", lw=2.5, label="exact wavepacket")
        ax.set(xlabel="t (fs)")
    axl.set(ylabel="upper-state population")

    # Left: the methods, solid = fraction of trajectories, dashed = electronic population
    for name, col, lab in (("fssh", "#999999", "FSSH"), ("sdm", "#55a868", "SDM"),
                           ("odc_sigma0.05", "#c44e52", "ODC, \u03c3 = 0.05")):
        if name in runs:
            r = runs[name]
            axl.plot(r[:, 0], r[:, 2], color=col, lw=2, label=f"{lab}{tag(name)}")
            axl.plot(r[:, 0], r[:, 1], "--", color=col, lw=1.2)
    axl.set_title("Model III: methods (solid: fraction on upper, dashed: electronic)", fontsize=10)
    axl.legend(fontsize=8)

    # Right: ODC sensitivity, electronic population only (for ODC it equals the fraction within noise)
    sig = sorted([(float(n[len("odc_sigma"):]), n) for n in runs
                  if n.startswith("odc_sigma") and "_" not in n[len("odc_sigma"):]])
    cmap = plt.get_cmap("viridis")
    for i, (s, n) in enumerate(sig):
        col = cmap(i / max(1, len(sig) - 1) * 0.9)
        axr.plot(runs[n][:, 0], runs[n][:, 1], color=col, lw=2.2 if s == 0.05 else 1.5,
                 label=f"\u03c3 = {s:g}{tag(n)}")
    other = {"odc_sigma0.05_nd1": ("#e377c2", "\u03c3 = 0.05, n_D = 1"),
             "odc_sigma0.05_nd50": ("#ff7f0e", "\u03c3 = 0.05, n_D = 50"),
             "odc_sigma0.05_smin1e-09": ("#8c564b", "\u03c3 = 0.05, S_min = 1e-9")}
    for n, (col, lab) in other.items():
        if n in runs:
            axr.plot(runs[n][:, 0], runs[n][:, 1], ":", color=col, lw=1.8, label=f"{lab}{tag(n)}")
    axr.set_title("Model III: ODC sensitivity (electronic population)", fontsize=10)
    axr.legend(fontsize=7.5, ncol=2)
    fig.savefig(OUT / "gpz_model3.png", dpi=150); plt.close(fig)


for m in (1, 3):
    tully(m)
model2()
model3()
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print(f"Plots and summary in {OUT.resolve()}")
