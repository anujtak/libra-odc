"""Exact 2D two-state wavepacket reference for Granucci-Persico-Zoccante model III.

Independent of Libra: the diabatic Hamiltonian (Eq. 15 of J. Chem. Phys. 133,
134111, 2010) is typed in here. Split operator on a 2D grid, diabatic basis,
exact 2x2 potential exponential at each grid point, absorbing mask at large x
(only the lower state can dissociate). Initial state: ground state of the
harmonic approximation of H22 at (x, y) = (3, 0), placed on diabatic state 1,
which is the upper adiabatic state there (Franck-Condon excitation).

Output: t (fs), upper-state adiabatic population, norm left on the grid.

Usage: python exact_gpz_model3.py --t_fs 160
"""
import argparse
from pathlib import Path
import numpy as np

FS = 41.341374575751
MX, MY = 20000.0, 10000.0
P = dict(D1=0.015, D2=0.11, d1=0.05, d2=0.11, a1=1.0, a2=0.674, b1=0.5, b2=1.5,
         g=2.2295e-2, K=0.09, x1=3.9, x2=3.0, x3=5.0)


def diabatic(x, y):
    e1, e2 = np.exp(-P["a1"] * (x - P["x1"])), np.exp(-P["a2"] * (x - P["x2"]))
    h11 = P["D1"] * (e1 * e1 - 2 * e1) + P["d1"] + 0.5 * P["K"] * y * y
    h22 = P["D2"] * (e2 * e2 - 2 * e2) + P["d2"] + 0.5 * P["K"] * y * y
    h12 = P["g"] * y * np.exp(-P["b1"] * (x - P["x3"]) ** 2 - P["b2"] * y * y)
    return h11, h22, h12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t_fs", type=float, default=160.0)
    ap.add_argument("--dt", type=float, default=1.0, help="a.u.")
    ap.add_argument("--nx", type=int, default=512)
    ap.add_argument("--ny", type=int, default=128)
    ap.add_argument("--output", default="model3_output")
    a = ap.parse_args()

    x = np.linspace(1.5, 14.0, a.nx, endpoint=False)
    y = np.linspace(-2.5, 2.5, a.ny, endpoint=False)
    dx, dy = x[1] - x[0], y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")
    kx = 2 * np.pi * np.fft.fftfreq(a.nx, dx)
    ky = 2 * np.pi * np.fft.fftfreq(a.ny, dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")

    h11, h22, h12 = diabatic(X, Y)
    H = np.zeros(X.shape + (2, 2))
    H[..., 0, 0], H[..., 1, 1], H[..., 0, 1], H[..., 1, 0] = h11, h22, h12, h12
    E, U = np.linalg.eigh(H)                       # ascending: index 1 = upper
    expV = np.einsum("...ia,...a,...ja->...ij", U, np.exp(-0.5j * a.dt * E), U)
    expT = np.exp(-1j * a.dt * (KX ** 2 / (2 * MX) + KY ** 2 / (2 * MY)))

    wx = np.sqrt(2 * P["D2"] * P["a2"] ** 2 / MX)
    wy = np.sqrt(P["K"] / MY)
    g = np.exp(-0.5 * MX * wx * (X - 3.0) ** 2 - 0.5 * MY * wy * Y ** 2)
    g /= np.sqrt(np.sum(g * g) * dx * dy)
    psi = np.zeros(X.shape + (2,), complex)
    psi[..., 0] = g                                # diabatic 1 = upper at (3,0)

    W = 3.0                                        # absorber at large x
    d = np.clip((X - (x[-1] - W)) / W, 0, 1)
    mask = np.cos(0.5 * np.pi * d) ** 0.125

    nsteps = int(a.t_fs * FS / a.dt)
    every = max(1, int(0.5 * FS / a.dt))
    rows = []
    for n in range(nsteps + 1):
        if n % every == 0:
            ad = np.einsum("...ia,...i->...a", U, psi)
            pu = np.sum(np.abs(ad[..., 1]) ** 2) * dx * dy
            norm = np.sum(np.abs(psi) ** 2) * dx * dy
            rows.append([n * a.dt / FS, pu, norm])
        psi = np.einsum("...ij,...j->...i", expV, psi)
        psi = np.fft.ifft2(expT[..., None] * np.fft.fft2(psi, axes=(0, 1)), axes=(0, 1))
        psi = np.einsum("...ij,...j->...i", expV, psi)
        psi *= mask[..., None]
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "exact.txt", np.array(rows), header="t_fs p_upper norm_on_grid")
    for r in rows[:: max(1, len(rows) // 16)]:
        print(f"t={r[0]:6.1f} fs  p_upper={r[1]:.3f}  norm={r[2]:.4f}")
    print(f"Saved {out / 'exact.txt'}")


if __name__ == "__main__":
    main()
