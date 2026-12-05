r"""Overlap decoherence correction (ODC) for surface hopping.

Reference
---------
G. Granucci, M. Persico, A. Zoccante, "Including quantum decoherence in
surface hopping", J. Chem. Phys. 133, 134111 (2010).  Equation numbers below
refer to that paper.

Idea
----
Plain FSSH lets every electronic state share one nuclear point, so the
electronic amplitudes never learn that the nuclear wavepackets on different
surfaces have separated.  ODC attaches frozen Gaussian wavepackets (GWs) to
the inactive states and removes population from a state once its GWs no
longer overlap the GW of the running ("leading") trajectory.

Every quantity here is per independent trajectory (one FSSH path).  In the
Libra ``dyn`` storage, independent paths occupy TBF slots, so the batch axis
of every array below is "path" and has length ``npaths = len(traj.tbf_ids)``.

Working equations
-----------------
Gaussian (Eq. 5), one per nuclear DOF alpha, mass-scaled width:

.. math::
   g_\alpha(X) = (2a_\alpha/\pi)^{1/4}\exp[-a_\alpha(X-Q_\alpha)^2 + iXP_\alpha/\hbar],
   \qquad a_\alpha = M_\alpha^{1/2}/(4\sigma^2).

In Libra's ``gwp`` convention ``exp[-alp (r-q)^2]`` this is ``alp = a``.  For a
reader used to a TDWP packet ``exp[-(R-R0)^2/(4 delta^2)]`` it is
``delta = sigma / M^{1/4}``.

Overlap of two such packets (Eq. 10 without the weight ``b``):

.. math::
   |\langle G_1|G_2\rangle| = \prod_\alpha \exp\left[
     -\frac{M_\alpha^{1/2}\Delta Q_\alpha^2}{8\sigma^2}
     -\frac{\sigma^2\Delta P_\alpha^2}{2\hbar^2 M_\alpha^{1/2}}\right]

Ancillary momenta (Eq. 8), position update (Eq. 9):

.. math::
   P_{K} = \max\left(0, \frac{T + E_L - E_K}{T}\right)^{1/2} P_L,\qquad
   Q_{K,i}(t) = Q_{K,i}(t - n_D\Delta t) + P_K(t)\, n_D\Delta t / M

Weights and coefficients (Eq. 7): a GW created at time t' on state K carries the
frozen weight ``W = p_K(t') - p_K(t' - n_D dt)``; inside the state-K packet its
coefficient is ``b_i = N_K W_i / p_K`` with ``N_K`` chosen so <Gamma_K|Gamma_K>=1.

Decoherence event (text after Eq. 10): if ``S_i = b_i |<G_L|G_i>| < S_min`` the
GW is removed and its weight moved to the running state,
``C_L -> C_L sqrt(1 + W_i/p_L)``, ``C_K -> C_K sqrt(1 - W_i/p_K)``.

Implementation choices not fixed by the paper (documented, testable)
--------------------------------------------------------------------
1. Population decrease: GWs are removed newest-first; the last one is only
   partially reduced so that ``sum_i W_{K,i} = p_K`` holds after every check.
   The paper removes whole GWs "until the sum equals" the loss.
2. Hop L -> L': GWs on L' are deleted (paper).  The old running state L gets
   one new GW at the hop point carrying its whole current population p_L
   (the paper does not say what happens to the old leading GW).
3. Capacity: GWs live in a fixed-size packet axis.  If a state's slots are
   full, the new weight is merged into that state's newest GW (a warning is
   counted in ``odc_overflow``).
4. Zero kinetic energy (T = 0): ancillary momenta are set to zero.

Array layout (allocated by ``TensorStorage.allocate_odc``)
---------------------------------------------------------
``odc_q, odc_p``   (..., nstates, npackets, ndof)   GW centres
``odc_w``          (..., nstates, npackets)         frozen weights; 0 marks an empty slot
``odc_birth``      (..., nstates, npackets) int     creation step (orders GWs)
``odc_pop_prev``   (..., nstates)                   p_K at the previous check
``odc_clock``      (...)                            time since previous check

Units: atomic units, hbar = 1.  NumPy only (no PyTorch path yet).
"""

from __future__ import annotations

import numpy as np

from ..gwp.integrals import gwp_overlap_matrix

__all__ = [
    "odc_width",
    "frozen_gaussian_overlap",
    "odc_overlap_matrix",
    "odc_ancillary_momenta",
    "odc_packet_coefficients",
    "odc_initialize",
    "odc_step",
    "odc_hop_reset",
]


# ----------------------------------------------------------------- kernels
def odc_width(mass, sigma):
    """Return the Gaussian exponent ``a = M^{1/2} / (4 sigma^2)`` of Eq. 5."""
    return np.sqrt(np.asarray(mass, dtype=float)) / (4.0 * float(sigma) ** 2)


def frozen_gaussian_overlap(q1, p1, q2, p2, mass, sigma):
    r"""Complex overlap <G1|G2> of two frozen Gaussians of Eq. 5.

    The last axis of ``q``/``p`` is the nuclear DOF; leading axes broadcast.
    ``mass`` has one value per DOF.  For the phase convention ``exp(iXP)`` of
    Eq. 5 the exact result per DOF is

    .. math:: \exp[-a\Delta Q^2/2 - \Delta P^2/(8a) + i\,\bar Q\,\Delta P],

    with ``Delta = 2 - 1`` and ``Qbar = (Q1+Q2)/2``.  Its modulus is Eq. 10.
    """
    a = odc_width(mass, sigma)
    dq = np.asarray(q2) - np.asarray(q1)
    dp = np.asarray(p2) - np.asarray(p1)
    qm = 0.5 * (np.asarray(q1) + np.asarray(q2))
    expo = -0.5 * a * dq * dq - dp * dp / (8.0 * a) + 1j * qm * dp
    return np.exp(np.sum(expo, axis=-1))


def odc_overlap_matrix(qa, pa, qb, pb, mass, sigma):
    r"""Overlap matrix <G_a|G_b> of two sets of ODC packets, via Libra's gwp module.

    ``qa, pa``: (na, ndof); ``qb, pb``: (nb, ndof).  Returns (na, nb) complex.
    This is what the ODC step uses, so the method reuses the existing Gaussian
    integral code instead of duplicating it.  ``gwp`` packets carry the phase
    ``exp[i p (r-q) + i gamma]``; Eq. 5 has ``exp(i r p)``, i.e. ``gamma = p q``
    per DOF.  The closed form :func:`frozen_gaussian_overlap` is kept as an
    independent check (the tests require the two to agree, phase included).
    """
    qa, pa, qb, pb = (np.atleast_2d(np.asarray(v, dtype=float)) for v in (qa, pa, qb, pb))
    a = np.broadcast_to(odc_width(mass, sigma), (qa.shape[-1],))
    return gwp_overlap_matrix(qa.T, pa.T, (pa * qa).T, np.repeat(a[:, None], len(qa), 1),
                              qb.T, pb.T, (pb * qb).T, np.repeat(a[:, None], len(qb), 1))


def odc_ancillary_momenta(p_lead, inverse_mass, energies, active):
    """Momenta of the ancillary points on every state (Eq. 8).

    Parameters
    ----------
    p_lead : (npaths, ndof) momentum of the running trajectory.
    inverse_mass : (npaths, ndof) or (ndof,).
    energies : (npaths, nstates) adiabatic energies at the running geometry.
    active : (npaths,) running state L.

    Returns
    -------
    (npaths, nstates, ndof) array.  Row ``L`` equals ``p_lead``.  States that
    are classically forbidden at the current geometry get zero momentum.
    """
    p = np.asarray(p_lead, dtype=float)
    im = np.broadcast_to(np.asarray(inverse_mass, dtype=float), p.shape)
    e = np.asarray(energies, dtype=float)
    a = np.asarray(active, dtype=int)
    rows = np.arange(len(a))
    kinetic = 0.5 * np.sum(p * p * im, axis=-1)                      # (npaths,)
    ratio = np.zeros_like(e)
    ok = kinetic > 0.0
    ratio[ok] = (kinetic[ok, None] + e[ok, a[ok], None] - e[ok]) / kinetic[ok, None]
    scale = np.sqrt(np.maximum(0.0, ratio))                          # (npaths, nstates)
    return scale[:, :, None] * p[:, None, :]


def odc_packet_coefficients(q, p, w, population, mass, sigma, tiny=1e-14):
    """Coefficients b_i of the GWs of one state (Eq. 7), normalised.

    ``q, p``: (npackets, ndof); ``w``: (npackets,) with 0 for empty slots;
    ``population``: p_K.  Returns (npackets,) real b with zeros for empty
    slots.  ``N_K`` is fixed by <Gamma_K|Gamma_K> = 1 using the full
    nonorthogonal overlap matrix of the GWs.
    """
    w = np.asarray(w, dtype=float)
    used = w > 0.0
    b = np.zeros_like(w)
    if not np.any(used) or population <= tiny:
        return b
    raw = w[used] / population
    s = odc_overlap_matrix(q[used], p[used], q[used], p[used], mass, sigma)
    norm2 = float(np.real(raw @ s @ raw))
    b[used] = raw / np.sqrt(max(norm2, tiny))
    return b


# ----------------------------------------------------------------- bookkeeping
def _free_slot(w_row):
    free = np.flatnonzero(w_row <= 0.0)
    return int(free[0]) if len(free) else -1


def _clear(odc_w, odc_birth, index):
    odc_w[index] = 0.0
    odc_birth[index] = 0


def odc_initialize(amplitudes, pop_prev, w, birth, clock):
    """Reset all GWs and remember the starting populations (in place)."""
    pop_prev[...] = np.abs(np.asarray(amplitudes)) ** 2
    w[...] = 0.0
    birth[...] = 0
    clock[...] = 0.0


def odc_step(amplitudes, active, q_lead, p_lead, inverse_mass, energies,
             odc_q, odc_p, odc_w, odc_birth, odc_pop_prev, odc_clock,
             dt, sigma, s_min, n_d=1, counter=0, overflow=None):
    """Advance the ODC bookkeeping by one nuclear step; apply decoherence.

    Call once per nuclear step after the TDSE update and before hop proposal.
    All arrays are batched over paths and modified in place:

    ``amplitudes`` (npaths, nstates) complex adiabatic C;
    ``active`` (npaths,) running state; ``q_lead, p_lead`` (npaths, ndof);
    ``energies`` (npaths, nstates) adiabatic energies at ``q_lead``;
    ``odc_*`` as in the module docstring; ``counter`` is the global step index
    used both for the n_D cadence and as the creation stamp of new GWs.

    Returns ``(npaths, nstates)`` array of the population moved to the running
    state this step (zero when no GW was culled).
    """
    c = amplitudes
    npaths, nstates = c.shape
    odc_clock += dt
    moved = np.zeros((npaths, nstates))
    if n_d > 1 and counter % n_d != 0:
        return moved

    mass = 1.0 / np.broadcast_to(np.asarray(inverse_mass, dtype=float), q_lead.shape)
    pk = odc_ancillary_momenta(p_lead, inverse_mass, energies, active)

    for t in range(npaths):
        L = int(active[t])
        m_t = mass[t]
        elapsed = float(odc_clock[t])
        pop = np.abs(c[t]) ** 2

        for K in range(nstates):
            if K == L:
                continue
            used = odc_w[t, K] > 0.0
            # Eq. 8-9: move existing GWs (all GWs of state K share P_K)
            if np.any(used):
                odc_p[t, K, used] = pk[t, K]
                odc_q[t, K, used] += pk[t, K] * elapsed / m_t

            delta = pop[K] - odc_pop_prev[t, K]
            if delta > 0.0:
                # Eq. 7: new GW at the running point with frozen weight delta
                slot = _free_slot(odc_w[t, K])
                if slot < 0:
                    newest = int(np.argmax(odc_birth[t, K]))
                    odc_w[t, K, newest] += delta
                    if overflow is not None:
                        overflow[t] += 1
                else:
                    odc_q[t, K, slot] = q_lead[t]
                    odc_p[t, K, slot] = p_lead[t]
                    odc_w[t, K, slot] = delta
                    odc_birth[t, K, slot] = counter
            elif delta < 0.0:
                # population fell: remove newest-first (choice 1)
                lost = -delta
                live = np.flatnonzero(odc_w[t, K] > 0.0)
                order = live[np.argsort(-odc_birth[t, K, live], kind="stable")]
                for slot in order:
                    if lost <= 0.0:
                        break
                    take = min(lost, odc_w[t, K, slot])
                    odc_w[t, K, slot] -= take
                    lost -= take
                    if odc_w[t, K, slot] <= 1e-15:
                        _clear(odc_w, odc_birth, (t, K, slot))

            # Eq. 10 and the decoherence event
            used = odc_w[t, K] > 0.0
            if not np.any(used):
                continue
            b = odc_packet_coefficients(odc_q[t, K], odc_p[t, K], odc_w[t, K],
                                        pop[K], m_t, sigma)
            ov = np.zeros(odc_w.shape[-1])
            ov[used] = np.abs(odc_overlap_matrix(q_lead[t], p_lead[t], odc_q[t, K, used],
                                                 odc_p[t, K, used], m_t, sigma)[0])
            s = b * ov
            for slot in np.flatnonzero(used & (s < s_min)):
                w_i = float(odc_w[t, K, slot])
                pl, pkk = float(np.abs(c[t, L]) ** 2), float(np.abs(c[t, K]) ** 2)
                if pl > 0.0:
                    c[t, L] *= np.sqrt(1.0 + w_i / pl)
                elif w_i > 0.0:
                    c[t, L] = np.sqrt(w_i)
                c[t, K] *= np.sqrt(max(0.0, 1.0 - w_i / pkk)) if pkk > 0.0 else 0.0
                moved[t, K] += w_i
                _clear(odc_w, odc_birth, (t, K, slot))

        odc_pop_prev[t] = np.abs(c[t]) ** 2
        odc_clock[t] = 0.0
    return moved


def odc_hop_reset(amplitudes, initial, accepted, q_lead, p_lead,
                  odc_q, odc_p, odc_w, odc_birth, odc_pop_prev, counter=0):
    """Update GWs after hops (in place).

    For every path that hopped L -> L': delete all GWs on L' (paper), and put
    one GW on the old state L at the hop point carrying p_L (choice 2).
    """
    pop = np.abs(np.asarray(amplitudes)) ** 2
    for t, (old, new) in enumerate(zip(np.asarray(initial), np.asarray(accepted))):
        old, new = int(old), int(new)
        if old == new:
            continue
        _clear(odc_w, odc_birth, (t, new))
        _clear(odc_w, odc_birth, (t, old))
        if pop[t, old] > 0.0:
            odc_q[t, old, 0] = q_lead[t]
            odc_p[t, old, 0] = p_lead[t]
            odc_w[t, old, 0] = pop[t, old]
            odc_birth[t, old, 0] = counter
        odc_pop_prev[t] = pop[t]
