#!/usr/bin/env python3
"""Rebuild the gas lookup table on the fine grid with the variable-width (here uniform) unsteady
gas column (gas_dynamics/nozzle.py: adiabatic, sonic point resolved, Tw = T_sat(p)), in the same
npz format as results/gas_lut_fine.npz so run_fit / fit_selfconsistent can use it via ENC_LUT.
    OMP_NUM_THREADS=1 PYTHONPATH=. python analysis/build_nozzle_lut.py --workers 150
"""
import argparse, os, sys, time, numpy as np
sys.path.insert(0, os.getcwd()); import run_fit as R
from joblib import Parallel, delayed
from enceladus_plume.gas_dynamics.nozzle import solve_gas_column, p_sat
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=150); ap.add_argument("--src", default=os.path.join(R._RESULTS, "gas_lut_fine.npz"))
ap.add_argument("--out", default=os.path.join(R._RESULTS, "gas_lut_nozzle.npz")); a = ap.parse_args()
d = np.load(a.src); delta, depth, Tb = d["delta"], d["depth"], d["Tb"]
cache = a.out + ".parts"; os.makedirs(cache, exist_ok=True)
def one(i, j, k):
    f = os.path.join(cache, f"{i}_{j}_{k}.npy")
    if os.path.exists(f): return np.load(f)
    dl, Hg, T = float(delta[i]), float(depth[j]), float(Tb[k]); n = 200 if Hg <= 10 else (300 if Hg <= 100 else 500)
    try:
        r = solve_gas_column(lambda z: np.full_like(z, dl), Hg, Tb=T, n=n, dz_top=min(0.1, Hg / 20), t_max=30 + 0.3 * Hg)
        v = np.array([r.p[0] / p_sat(T), r.flux_out / dl, float(r.rho[-1]), r.evap_in / dl])
    except Exception as exc:
        print(f"FAILED {dl*1e3:.2f} mm {Hg:.1f} m {T} K: {exc}", flush=True); v = np.full(4, np.nan)
    np.save(f, v); return v
jobs = [(i, j, k) for k in range(len(Tb)) for j in range(len(depth)) for i in range(len(delta))]
t0 = time.time(); res = Parallel(n_jobs=a.workers, verbose=5)(delayed(one)(*ijk) for ijk in jobs)
out = {k: np.full((len(delta), len(depth), len(Tb)), np.nan) for k in ["r_rec", "phi_rec", "rho_rec", "phi0_rec"]}
for (i, j, k), v in zip(jobs, res):
    out["r_rec"][i, j, k], out["phi_rec"][i, j, k], out["rho_rec"][i, j, k], out["phi0_rec"][i, j, k] = v
np.savez(a.out, Tb=Tb, delta=delta, depth=depth, **out); print(f"wrote {a.out} in {(time.time()-t0)/60:.0f} min; nan: {np.isnan(out['phi_rec']).sum()}", flush=True)
