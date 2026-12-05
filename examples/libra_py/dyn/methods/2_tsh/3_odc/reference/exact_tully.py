"""Exact two-state wavepacket reference for Tully models 1-3 (1D).

Independent of Libra: the Tully potentials are typed in here from Tully,
J. Chem. Phys. 93, 1061 (1990), so the reference does not share code with
what it is used to validate.

Method (cf. split-operator TDWP):
  * diabatic representation on a uniform grid, mass M = 2000 a.u.
  * second-order split operator: exp(-iV dt/2) exp(-iT dt) exp(-iV dt/2),
    with the 2x2 potential exponential done exactly at every grid point
  * initial state: Gaussian on the LOWER ADIABATIC state at x0 < 0,
        g(x) = (2 pi s^2)^(-1/4) exp[-(x-x0)^2/(4 s^2) + i k (x-x0)],  s = 20/k
    (same width convention as Tully 1990, i.e. momentum spread k/20)
  * absorbing masks near both grid edges; whatever the masks remove is
    projected onto the local adiabatic states and accumulated as
    T_lower, T_upper (right edge) and R_lower, R_upper (left edge)

Output: k, T_lower, T_upper, R_lower, R_upper for each k, plus the norm left
on the grid (should be ~0).

Run length: the propagation stops as soon as less than 1e-5 of the norm is
left on the grid, and at the latest after tmax_factor times the time a packet
moving at the initial speed needs to reach the absorber. Just above a channel
threshold (Tully 3 at k = 28 and 30, where the upper-state transmission opens
at k = 28.3) the transmitted upper-state packet is very slow, so the default
tmax_factor is 16. With the old value of 4, 11% (k = 28) and 5% (k = 30) of
the norm was still on the grid when the run stopped.

Usage:
    python exact_tully.py --model 1 --kmin 8 --kmax 30 --kstep 1
"""

import argparse
from pathlib import Path

import numpy as np

MASS = 2000.0


# ---------------------------------------------------------------- potentials
def tully(model, x):
    """Return diabatic V11, V22, V12 on the grid x (atomic units)."""
    if model == 1:          # simple avoided crossing
        A, B, C, D = 0.01, 1.6, 0.005, 1.0
        v11 = np.where(x > 0, A * (1 - np.exp(-B * x)), -A * (1 - np.exp(B * x)))
        return v11, -v11, C * np.exp(-D * x * x)
    if model == 2:          # dual avoided crossing
        A, B, C, D, E0 = 0.10, 0.28, 0.015, 0.06, 0.05
        return 0 * x, -A * np.exp(-B * x * x) + E0, C * np.exp(-D * x * x)
    if model == 3:          # extended coupling with reflection
        A, B, C = 6e-4, 0.10, 0.90
        v12 = np.where(x < 0, B * np.exp(C * x), B * (2 - np.exp(-C * x)))
        return A + 0 * x, -A + 0 * x, v12
    raise ValueError(model)


def adiabatic_vectors(v11, v22, v12):
    """Pointwise eigenvectors U[x, diabatic, adiabatic], adiabatic 0 = lower.

    Signs are made continuous along x so the initial state is smooth.
    """
    n = len(v11)
    H = np.zeros((n, 2, 2))
    H[:, 0, 0], H[:, 1, 1], H[:, 0, 1], H[:, 1, 0] = v11, v22, v12, v12
    E, U = np.linalg.eigh(H)                   # ascending energies
    for i in range(1, n):                       # phase continuity
        for a in range(2):
            if np.dot(U[i, :, a], U[i - 1, :, a]) < 0:
                U[i, :, a] *= -1
    return E, U


# ---------------------------------------------------------------- propagation
def run_k(model, k, L=120.0, n=8192, dt=0.5, x0=None, t_max_factor=16.0):
    x = np.linspace(-L, L, n, endpoint=False)
    dx = x[1] - x[0]
    kgrid = 2 * np.pi * np.fft.fftfreq(n, d=dx)

    v11, v22, v12 = tully(model, x)
    E, U = adiabatic_vectors(v11, v22, v12)

    # exact exp(-i V dt/2) for each grid point, V = U diag(E) U^T
    ph = np.exp(-0.5j * dt * E)                                 # (n,2)
    expV = np.einsum("xia,xa,xja->xij", U, ph, U)               # (n,2,2)
    expT = np.exp(-1j * dt * kgrid ** 2 / (2 * MASS))

    s = 20.0 / k
    if x0 is None:
        x0 = -max(15.0, 8 * s)
    g = (2 * np.pi * s * s) ** -0.25 * np.exp(-(x - x0) ** 2 / (4 * s * s) + 1j * k * (x - x0))
    psi = g[:, None] * U[:, :, 0]                               # lower adiabatic

    # absorbing masks (cos^(1/8) style, smooth), width W at both edges
    W = 25.0
    mask = np.ones(n)
    for side in (-1, 1):
        d = side * x - (L - W)
        inside = d > 0
        mask[inside] = np.cos(0.5 * np.pi * d[inside] / W) ** 0.125
    right, left = x > 0, x < 0

    out = np.zeros(4)          # T_lower, T_upper, R_lower, R_upper
    v = k / MASS
    t_max = t_max_factor * (abs(x0) + (L - W)) / v
    nsteps = int(t_max / dt)
    for step in range(nsteps):
        psi = np.einsum("xij,xj->xi", expV, psi)
        psi = np.fft.ifft(expT[:, None] * np.fft.fft(psi, axis=0), axis=0)
        psi = np.einsum("xij,xj->xi", expV, psi)

        # flux into the masks, resolved on adiabatic states
        absorbed = psi * np.sqrt(np.maximum(0.0, 1 - mask ** 2))[:, None]
        ad = np.einsum("xia,xi->xa", U, absorbed)               # real U
        p = np.abs(ad) ** 2 * dx
        out[0] += p[right, 0].sum(); out[1] += p[right, 1].sum()
        out[2] += p[left, 0].sum();  out[3] += p[left, 1].sum()
        psi *= mask[:, None]

        if step % 200 == 0 and np.sum(np.abs(psi) ** 2) * dx < 1e-5:
            break
    remaining = np.sum(np.abs(psi) ** 2) * dx
    return out, remaining


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--kmin", type=float, default=8.0)
    ap.add_argument("--kmax", type=float, default=30.0)
    ap.add_argument("--kstep", type=float, default=1.0)
    ap.add_argument("--output", default="exact_output")
    ap.add_argument("--tmax_factor", type=float, default=16.0,
                    help="maximum run length in units of the time to reach the absorber")
    args = ap.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in np.arange(args.kmin, args.kmax + 1e-9, args.kstep):
        probs, rem = run_k(args.model, float(k), t_max_factor=args.tmax_factor)
        rows.append([k, *probs, rem])
        print(f"exact k={k:5.1f}  T lower={probs[0]:.3f}  T upper={probs[1]:.3f}  "
              f"R lower={probs[2]:.3f}  R upper={probs[3]:.3f}  sum={probs.sum():.4f}  left_on_grid={rem:.1e}",
              flush=True)
    np.savetxt(out / f"tully{args.model}_exact.txt", np.array(rows),
               header="k T_lower T_upper R_lower R_upper norm_left_on_grid")
    print(f"Saved {out / f'tully{args.model}_exact.txt'}")


if __name__ == "__main__":
    main()
