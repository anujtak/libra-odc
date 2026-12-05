# Decoherence

This package is the NumPy translation of three C++ sources:

- `dyn_decoherence_time.cpp` -> `times.py`
- `dyn_decoherence_methods.cpp` -> `methods.py`
- `dyn_methods_dish.cpp` -> `dish.py`

All Python arrays are trajectory-major. Amplitudes have shape
`(ntraj, nstates)`, rates `(ntraj, nstates, nstates)`, and state forces
`(ntraj, nstates, ndof)`. A single-trajectory vector or matrix is accepted by
the elementary functions where it is unambiguous.

The `DynamicsEngine` uses the original integer choices for
`decoherence_times_type`: `-1` off, `0` supplied rates, `1` EDC, `2`
Schwartz-1, `3` Schwartz-2, `4` Schwartz-1 interaction-width, and `5`
Gu--Franco. It likewise preserves `decoherence_algo=0` for SDM, `1` for
instantaneous decoherence, and `7` for revised DISH. Old DISH remains
`tsh_method=5` and, consistently with C++, must be paired with
`decoherence_algo=-1`.

AFSSH, BCSH, and the independent-trajectory exact-factorization primitives
need auxiliary nuclear variables. Their reusable mathematical operations live
in `methods.py`; engine choices requiring orchestration not yet represented by
the Python storage workflow fail explicitly rather than silently doing
nothing.

## Overlap decoherence correction (ODC)

`odc.py` implements the ODC of Granucci, Persico and Zoccante, J. Chem. Phys.
133, 134111 (2010), selected with `decoherence_algo=10`. Each independent
trajectory carries frozen Gaussian wavepackets on its inactive states; when
the weighted overlap of such a packet with the running trajectory's packet
drops below `odc_smin`, its population is returned to the running state.
Parameters: `odc_sigma` (Gaussian width, a.u.), `odc_smin`, `odc_nd` (cadence
in nuclear steps) and `odc_max_packets` (packet slots per state).

Packets are stored in `TensorStorage.allocate_odc()` arrays with the usual
`(ntraj, ntbf, ...)` prefix, so they survive `expand()`/`compact()`. The
engine calls `odc_step` in the pre-hop phase and `odc_hop_reset` in the
post-hop phase. Implementation choices that the paper leaves open (partial
removal of packets when a population falls, what happens to the old running
state's packet on a hop, packet-slot overflow) are listed in the module
docstring. The kernels are NumPy-only for now.
