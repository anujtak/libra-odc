# Overlap decoherence correction (ODC)

Surface hopping with the overlap decoherence correction of Granucci, Persico
and Zoccante, J. Chem. Phys. 133, 134111 (2010), selected with
`decoherence_algo = 10`. The scripts here validate it against exact quantum
dynamics on Tully models 1 and 3 and on the paper's models II and III.

## Turning ODC on

Add to the usual TSH options:

```python
decoherence_algo=10,      # ODC
odc_sigma=1.0,            # sigma of Eq. 5 (a.u.); packet width sigma / M^(1/4)
odc_smin=0.005,           # S_min: cull a packet when b_i |<G_L|G_i>| < S_min
odc_nd=10,                # create, move and test packets every n_D steps
odc_max_packets=64,       # packet slots per state and trajectory
electronic_integrator=0,  # integrator 4 gives wrong Tully branching, see below
```

ODC needs `method="tsh"` and `rep_tdse=1`.

## Files

| File | What it does |
| --- | --- |
| `scan_tully.py` | Branching probabilities vs initial momentum k on Tully 1, 2, 3 for coherent FSSH, ID-A, SDM and ODC |
| `run_gpz_model2.py` | The paper's model II (1D, M = 10000), FSSH vs ODC, population vs time |
| `run_gpz_model3.py` | The paper's model III (2D conical intersection), FSSH, SDM, ODC; `--sigma`, `--nd`, `--smin` for sensitivity runs |
| `reference/exact_tully.py` | Exact two-state split-operator wavepacket reference for Tully 1 to 3 |
| `reference/exact_gpz_model3.py` | Exact 2D split-operator reference for model III |
| `make_plots.py` | Comparison figures and error summary in `plots/` |
| `scan_output/`, `exact_output/`, `gp_model2_output/`, `model3_output/` | Saved raw output of every run quoted below |
| `plots/` | The figures and `summary.txt` made from those outputs |

The saved outputs are what the run scripts write, so `python make_plots.py`
redraws every figure and number below in a few seconds without rerunning
anything. Rerunning a script overwrites its saved output with the same numbers.

The reference codes type the potentials in from the original papers and do
not import Libra, so they are an independent check.

## Running

From this folder, with the repository's `src` on the path:

```bash
export PYTHONPATH=../../../../../../src
python scan_tully.py --model 3 --ntraj 100 --corrections coherent ida sdm odc
python scan_tully.py --model 1 --ntraj 100 --corrections odc
python run_gpz_model2.py --ntraj 100
python run_gpz_model3.py --ntraj 200
python run_gpz_model3.py --ntraj 200 --methods odc --sigma 0.5     # sensitivity, any sigma / nd / smin
python reference/exact_tully.py --model 1 --kmin 8 --kmax 28 --kstep 2   # about 1 h
python reference/exact_tully.py --model 3 --kmin 8 --kmax 30 --kstep 2   # about 1.5 h
python reference/exact_gpz_model3.py --t_fs 160
python make_plots.py
```

Seeds are fixed, so the numbers below are reproduced exactly. Laptop times:
about 20 min per correction for a Tully scan, 40 min for model II, 6 to 10 min
per method for model III, 1 to 1.5 h per exact Tully scan, 2 min for exact model III.

## Results

**Tully 3**, RMS deviation from exact over k = 8 to 30 (100 trajectories per k):

| Method | R lower | R upper | T lower | T upper |
| --- | --- | --- | --- | --- |
| FSSH | 0.135 | 0.151 | 0.055 | 0.038 |
| ID-A | 0.043 | 0.058 | 0.059 | 0.040 |
| SDM | 0.024 | 0.046 | 0.058 | 0.043 |
| ODC (sigma 1, S_min 0.005, n_D 10) | 0.025 | 0.042 | 0.061 | 0.038 |

T upper is zero below k = 28.3, where that channel is closed, so its error
comes from k = 28 and 30 only.

**Tully 1**, ODC transmission on the upper state vs exact: RMS 0.035.

**Model II** at 200 fs (quantum plateau 0.359): FSSH fraction on lower 0.400,
electronic 0.452; ODC 0.360 and 0.369.

**Model III**, time-averaged error of p_upper vs exact up to 120 fs (Eq. 13 of
the paper), 200 trajectories, dt = 0.01 fs:

| Run | electronic | fraction on upper |
| --- | --- | --- |
| FSSH | 0.087 | 0.035 |
| SDM | 0.036 | 0.043 |
| ODC sigma 0.05 (paper), n_D 10 | 0.023 | 0.022 |
| ODC sigma 0.01 / 0.02 | 0.160 / 0.060 | 0.160 / 0.060 |
| ODC sigma 0.1 / 0.5 / 2.0 | 0.036 / 0.043 / 0.043 | 0.036 / 0.046 / 0.046 |
| ODC S_min 1e-9 | 0.034 | 0.035 |
| ODC n_D 50 (0.5 fs between checks) | 0.074 | 0.076 |
| ODC n_D 1 (every step) | 0.070 | 0.068 |

With n_D = 1 a packet is created almost every step and the 64 slots per state
fill: about 10,000 merge events (`storage.odc_overflow`) in a 40-trajectory,
40 fs test, against none with n_D = 10. Check `odc_overflow` after a run.

## Notes

- `electronic_integrator=4`, used by the Tully examples in `1_basics` and
  `2_decoherence`, gives a transmission on the upper state of 0.04 for Tully 1
  at k = 20, against 0.49 exact; integrator 0 gives 0.46 to 0.54. Integrators
  3, 4, 5 and 14 propagate with H_vib = E - i NAC, which already contains the
  coupling, and the engine then also applies the local-diabatization overlap
  matrix T, so the coupling is counted twice. With `assume_always_consistent=1`
  (T = identity) integrator 4 gives the right answer (P_upper 0.496 against
  0.019 with T on, 20 trajectories). Integrator 0 uses the energies only and
  brings in the coupling through T alone.
- Libra's `GranucciPersicoModel1` defaults are not the paper's model II
  (a1 = 0.006 vs 0.030017, b = 0.013 vs 0.0013); `run_gpz_model2.py` passes the
  paper's values. `GranucciPersicoModel2` defaults equal the paper's model III.
- Exact Tully 3 at k = 28 and 30 needs a long run: just above the upper-state
  threshold (k = 28.3) the transmitted packet is slow. `exact_tully.py` now runs
  up to 16 times the time to reach the absorber (`--tmax_factor`, was 4). The
  norm left on the grid at the end is 0.008 at k = 28 and 0.001 at k = 30, and
  below 2e-5 everywhere else. With the old limit, 11% and 5% were still on the
  grid and those two points had to be left out.
- With 100 to 200 trajectories each probability has a statistical error of
  about 0.03 to 0.05.
