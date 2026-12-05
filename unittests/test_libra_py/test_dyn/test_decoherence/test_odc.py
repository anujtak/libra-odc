"""Tests for the overlap decoherence correction (ODC).

Reference: Granucci, Persico, Zoccante, J. Chem. Phys. 133, 134111 (2010).
Checks use independent references (numerical quadrature, the gwp module, and
conservation laws) rather than re-deriving the implementation's formulas.
"""

import numpy as np
import pytest

from libra_py.dyn.decoherence.odc import (
    frozen_gaussian_overlap,
    odc_ancillary_momenta,
    odc_hop_reset,
    odc_initialize,
    odc_overlap_matrix,
    odc_packet_coefficients,
    odc_step,
    odc_width,
)
from libra_py.dyn.gwp import integrals as gwp


def _packet(x, q, p, a):
    """Eq. 5 of the ODC paper on a grid: (2a/pi)^(1/4) exp[-a(x-q)^2 + i x p]."""
    return (2 * a / np.pi) ** 0.25 * np.exp(-a * (x - q) ** 2 + 1j * x * p)


# ------------------------------------------------------------------ overlap
def test_identical_packets_overlap_to_one():
    q = np.array([0.3, -1.2]); p = np.array([5.0, -2.0]); m = np.array([2000.0, 10000.0])
    assert frozen_gaussian_overlap(q, p, q, p, m, 0.7) == pytest.approx(1.0)


@pytest.mark.parametrize("sigma", [0.05, 0.5, 1.0, 2.5])
def test_overlap_matches_numerical_quadrature(sigma):
    m = 2000.0
    a = odc_width(m, sigma)
    q1, p1, q2, p2 = -0.4, 10.0, 0.3, 12.5
    x = np.linspace(-15, 15, 200001)
    num = np.sum(np.conj(_packet(x, q1, p1, a)) * _packet(x, q2, p2, a)) * (x[1] - x[0])
    ana = frozen_gaussian_overlap([q1], [p1], [q2], [p2], [m], sigma)
    assert ana == pytest.approx(num, abs=1e-8)


def test_overlap_modulus_matches_eq10_and_gwp_module():
    m = np.array([2000.0, 20000.0]); sigma = 1.3
    q1, p1 = np.array([0.0, 0.2]), np.array([20.0, -3.0])
    q2, p2 = np.array([0.5, -0.1]), np.array([18.0, 1.0])
    eq10 = np.prod(np.exp(-np.sqrt(m) * (q1 - q2) ** 2 / (8 * sigma ** 2)
                          - sigma ** 2 * (p1 - p2) ** 2 / (2 * np.sqrt(m))))
    ours = abs(frozen_gaussian_overlap(q1, p1, q2, p2, m, sigma))
    a = odc_width(m, sigma)               # gwp uses exp[-alp (r-q)^2], alp = a
    ref = abs(gwp.gwp_overlap(q1, p1, np.zeros(2), a, q2, p2, np.zeros(2), a))
    assert ours == pytest.approx(eq10, rel=1e-12)
    assert ours == pytest.approx(ref, rel=1e-10)


def test_gwp_overlap_matrix_equals_closed_form_including_phase():
    """The ODC step uses Libra's gwp module; it must equal the Eq. 5 closed form."""
    rng = np.random.default_rng(1)
    m = np.array([20000.0, 10000.0]); sigma = 0.7
    qa, pa = rng.normal(size=(3, 2)), 5 * rng.normal(size=(3, 2))
    qb, pb = rng.normal(size=(4, 2)), 5 * rng.normal(size=(4, 2))
    closed = frozen_gaussian_overlap(qa[:, None], pa[:, None], qb[None], pb[None], m, sigma)
    assert np.allclose(odc_overlap_matrix(qa, pa, qb, pb, m, sigma), closed, rtol=1e-12, atol=1e-14)


# ------------------------------------------------------------------ Eq. 8
def test_ancillary_momenta_conserve_energy_and_floor_forbidden_states():
    p = np.array([[20.0]]); im = np.array([[1 / 2000.0]])
    e = np.array([[0.0, 0.05, 0.5]])          # state 2 is classically forbidden
    pk = odc_ancillary_momenta(p, im, e, np.array([0]))
    t = 0.5 * 20.0 ** 2 / 2000.0
    assert pk[0, 0, 0] == pytest.approx(20.0)
    assert 0.5 * pk[0, 1, 0] ** 2 / 2000.0 + 0.05 == pytest.approx(t + 0.0)
    assert pk[0, 2, 0] == 0.0


# ------------------------------------------------------------------ coefficients
def test_packet_coefficients_normalise_gamma():
    m = 2000.0; sigma = 1.0
    q = np.array([[0.0], [0.4], [0.0]]); p = np.array([[10.0], [10.0], [0.0]])
    w = np.array([0.1, 0.2, 0.0])         # third slot empty
    b = odc_packet_coefficients(q, p, w, 0.3, [m], sigma)
    s = frozen_gaussian_overlap(q[:2, None], p[:2, None], q[None, :2], p[None, :2], [m], sigma)
    assert b[2] == 0.0
    assert np.real(b[:2] @ s @ b[:2]) == pytest.approx(1.0)


# ------------------------------------------------------------------ bookkeeping
def _fresh(npaths=1, nstates=2, npk=8, ndof=1, amplitudes=None):
    c = np.zeros((npaths, nstates), complex)
    c[:, 0] = 1.0
    if amplitudes is not None:
        c[...] = amplitudes
    f = dict(
        odc_q=np.zeros((npaths, nstates, npk, ndof)), odc_p=np.zeros((npaths, nstates, npk, ndof)),
        odc_w=np.zeros((npaths, nstates, npk)), odc_birth=np.zeros((npaths, nstates, npk), int),
        odc_pop_prev=np.zeros((npaths, nstates)), odc_clock=np.zeros(npaths),
    )
    odc_initialize(c, f["odc_pop_prev"], f["odc_w"], f["odc_birth"], f["odc_clock"])
    return c, f


def _step(c, f, q, p, e, active=0, s_min=1e-9, sigma=1.0, counter=0):
    return odc_step(c, np.array([active]), np.array([[q]]), np.array([[p]]),
                    np.array([[1 / 2000.0]]), np.array([e]), f["odc_q"], f["odc_p"],
                    f["odc_w"], f["odc_birth"], f["odc_pop_prev"], f["odc_clock"],
                    dt=1.0, sigma=sigma, s_min=s_min, counter=counter)


def test_weights_track_inactive_population():
    """Invariant of the implementation: sum of W on state K equals p_K."""
    c, f = _fresh()
    rng = np.random.default_rng(3)
    for n, target in enumerate([0.1, 0.25, 0.2, 0.4, 0.05, 0.3]):
        c[0] = [np.sqrt(1 - target), np.sqrt(target) * np.exp(1j * rng.random())]
        _step(c, f, 0.0, 20.0, [0.0, 0.01], counter=n)
        assert f["odc_w"][0, 1].sum() == pytest.approx(abs(c[0, 1]) ** 2)
        assert f["odc_w"][0, 0].sum() == 0.0        # never packets on the running state


def test_separated_packet_is_culled_with_norm_and_phase_preserved():
    c, f = _fresh()
    c[0] = [np.sqrt(0.7) * np.exp(0.3j), np.sqrt(0.3) * np.exp(-1.1j)]
    _step(c, f, 0.0, 20.0, [0.0, 0.01], counter=0)       # creates a packet, weight 0.3
    assert f["odc_w"][0, 1].sum() == pytest.approx(0.3)
    phase = np.angle(c[0, 0])
    moved = _step(c, f, 5.0, 20.0, [0.0, 0.01], s_min=1e-3, counter=1)   # leader jumped away
    assert moved[0, 1] == pytest.approx(0.3)
    assert abs(c[0, 0]) ** 2 == pytest.approx(1.0)
    assert abs(c[0, 1]) == pytest.approx(0.0)
    assert np.angle(c[0, 0]) == pytest.approx(phase)
    assert f["odc_w"][0, 1].sum() == 0.0


def test_zero_threshold_never_changes_amplitudes():
    c, f = _fresh()
    c[0] = [np.sqrt(0.6), np.sqrt(0.4) * 1j]
    before = c.copy()
    for n in range(5):
        _step(c, f, 3.0 * n, 20.0, [0.0, 0.01], s_min=0.0, counter=n)
    assert np.allclose(c, before)


def test_hop_reset_clears_new_state_and_seeds_old_state():
    c, f = _fresh()
    c[0] = [np.sqrt(0.4), np.sqrt(0.6)]
    f["odc_w"][0, 1, :2] = [0.4, 0.2]
    odc_hop_reset(c, np.array([0]), np.array([1]), np.array([[1.5]]), np.array([[18.0]]),
                  f["odc_q"], f["odc_p"], f["odc_w"], f["odc_birth"], f["odc_pop_prev"])
    assert f["odc_w"][0, 1].sum() == 0.0
    assert f["odc_w"][0, 0].sum() == pytest.approx(0.4)
    assert f["odc_q"][0, 0, 0, 0] == 1.5


# ------------------------------------------------------------------ storage
def test_odc_storage_survives_expand():
    from libra_py.dyn.core.storage import TensorStorage
    s = TensorStorage(backend=np, ntraj=1, ndof=1, nstates=2, ntbf_initial=2, ntbf_capacity=2)
    s.allocate_odc(4)
    s.odc_w[0, 1, 1, 2] = 0.25
    s.expand()
    assert s.odc_w.shape == (1, 4, 2, 4)
    assert s.odc_w[0, 1, 1, 2] == 0.25
    assert not np.any(s.odc_w[0, 2:])          # new slots are empty


# ------------------------------------------------------------------ engine
def _run_tully3(extra, nsteps=1000, ntraj=6):
    from libra_py.dyn.engine import DynamicsEngine, dynamics_defaults
    from libra_py.dyn.initialization import (make_independent_trajectory_ensemble,
                                             sample_gaussian_initial_conditions)
    from libra_py.dyn.models import TullyModel3
    q, p = sample_gaussian_initial_conditions(ntraj=ntraj, q_mean=-6.0, q_sigma=0.0,
                                              p_mean=15.0, p_sigma=0.0,
                                              rng=np.random.default_rng(5))
    storage, traj = make_independent_trajectory_ensemble(
        q=q, p=p, masses=2000.0, amplitudes=[1.0 + 0j, 0j], active_state=0)
    opts = dict(tsh_method=0, rep_tdse=1, rep_sh=1, force_method=1,
                hop_acceptance_algo=20, momenta_rescaling_algo=200,
                electronic_integrator=0, num_electronic_substeps=4, dt=0.5)
    opts.update(extra)
    with DynamicsEngine(traj, storage, TullyModel3(), params=dynamics_defaults(opts),
                        method="tsh", rng=np.random.default_rng(11)) as engine:
        results = engine.run(nsteps=nsteps, dt=0.5)
    return storage, traj, results


def test_engine_odc_with_zero_threshold_reproduces_plain_fssh():
    s0, t0, _ = _run_tully3({"decoherence_algo": -1})
    s1, t1, _ = _run_tully3({"decoherence_algo": 10, "odc_smin": 0.0})
    assert np.array_equal(s0.act_states[0, t0.tbf_ids], s1.act_states[0, t1.tbf_ids])
    assert np.allclose(s0.ampl_adi[0, t0.tbf_ids], s1.ampl_adi[0, t1.tbf_ids])


def test_engine_odc_keeps_norm_and_weight_invariant():
    # n_D = 1 so the last step is a check step: with n_D > 1 the weights are
    # only brought up to date every n_D steps and the invariant holds there.
    s, t, _ = _run_tully3({"decoherence_algo": 10, "odc_smin": 0.005, "odc_sigma": 1.0,
                           "odc_nd": 1})
    c = np.asarray(s.ampl_adi[0, t.tbf_ids])
    assert np.allclose(np.sum(np.abs(c) ** 2, axis=1), 1.0, atol=1e-8)
    w = np.asarray(s.odc_w[0, t.tbf_ids]).sum(axis=-1)          # (npaths, nstates)
    act = np.asarray(s.act_states[0, t.tbf_ids])
    for i, a in enumerate(act):
        other = 1 - a
        assert w[i, a] == 0.0
        assert w[i, other] == pytest.approx(abs(c[i, other]) ** 2, abs=1e-8)
