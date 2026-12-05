# Overlap decoherence correction (ODC) in Libra

This branch adds the overlap decoherence correction of Granucci, Persico and
Zoccante (J. Chem. Phys. 133, 134111, 2010) to the `libra_py/dyn` package of
libra-code, as `decoherence_algo = 10`. It is my submission for Problem 2 of
the postdoc assignment. Everything is one commit on top of `devel` at
`c376833` ("Merged Daeho's new PR").

The written report (theory, implementation, validation, architecture, critical
assessment, use of AI tools, reproduction) is
[`docs/odc_assignment/REPORT.pdf`](docs/odc_assignment/REPORT.pdf).

## Where things are

| What | Where |
| --- | --- |
| The method | `src/libra_py/dyn/decoherence/odc.py` (the module docstring maps each step to an equation of the paper) |
| Packet storage | `src/libra_py/dyn/core/storage.py`, `allocate_odc()` |
| Engine hooks and input checks | `src/libra_py/dyn/engine.py`, `_apply_odc`, `_odc_after_hops` |
| Parameters | `src/libra_py/dyn/control_params.py`: `odc_sigma`, `odc_smin`, `odc_nd`, `odc_max_packets` |
| Tests (16) | `unittests/test_libra_py/test_dyn/test_decoherence/test_odc.py` |
| Examples, exact reference codes, saved results and plots | `examples/libra_py/dyn/methods/2_tsh/3_odc/` (its `README.md` lists every script and result) |
| Report | `docs/odc_assignment/REPORT.pdf` |

To see exactly what I changed: `git diff c376833 --stat`.

## Quick start

The `dyn` package is pure Python, so no C++ build or conda is needed. Python
3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy scipy matplotlib pytest
PYTHONPATH=src python -m pytest -q unittests/test_libra_py/test_dyn/test_decoherence/test_odc.py
```

Expected: `16 passed`.

To redraw every figure and number in the report from the saved outputs (a few
seconds):

```bash
cd examples/libra_py/dyn/methods/2_tsh/3_odc
PYTHONPATH=../../../../../../src python make_plots.py
cat plots/summary.txt
```

The commands that regenerate those outputs from scratch, with run times, are
in that folder's `README.md`. All runs use fixed seeds and give the same
numbers.

## Using ODC in your own run

Add to the usual surface-hopping options (`method="tsh"`, `rep_tdse=1`):

```python
decoherence_algo=10,      # ODC
odc_sigma=1.0,            # sigma of Eq. 5 (a.u.)
odc_smin=0.005,           # S_min
odc_nd=10,                # check every n_D nuclear steps
electronic_integrator=0,  # see the note on integrator 4 in the examples README
```

## Main results

| Test | Result |
| --- | --- |
| Tully 3, RMS error of the reflection probabilities against exact, k = 8 to 30 | FSSH 0.135 / 0.151, SDM 0.024 / 0.046, ODC 0.025 / 0.042 (lower / upper state) |
| Paper's model II, fraction on the lower state at 200 fs (quantum 0.359) | FSSH 0.400, ODC 0.360 |
| Paper's model III (2D conical intersection), Eq. 13 error against exact | FSSH 0.087, SDM 0.036, ODC 0.023 |
