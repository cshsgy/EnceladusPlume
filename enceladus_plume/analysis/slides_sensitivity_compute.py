#!/usr/bin/env python3
"""Computations for two slides: (1) initial-condition sensitivity: the adopted solution's orbit with
and without a pre-existing constriction in the gas column; (2) ice/vapor: supersaturation along the
column at two phases. Writes results/slides_sensitivity.npz."""
import os, sys, numpy as np, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "analysis")
from joblib import Parallel, delayed
import single_d1_common as C, run_fit as R
from enceladus_plume.utils import build_width_series
from enceladus_plume.liquid_dynamics.solver import liquid_dynamics
from enceladus_plume.gas_dynamics.nozzle import solve_gas_column, p_sat
st = C.setup(); cfg = st["cfg"]
r = R.load_result(os.path.join(R._RESULTS, "diurnal_fit_free_single_sc_fine_d1.json"))
dw, L, we, phi0 = float(r["dw"]), float(r["L"]), float(r["w_eff"]), float(r["phi0"]); cfg.physical.equilibrium_depth = L; D = L / 10; P = cfg.physical.orbital_period
t_in = np.arange(100, P + 1, 200.0); w_in = build_width_series(t_in, 1 + dw / we, we, orbital_period=P)
w, h, t, _ = liquid_dynamics(w_in, t_in, L, cfg); m = t >= t[-1] - P; oc = np.argsort(t[m]); MAc = (t[m][oc] - t[m][oc][0]) / P * 360
obs = (MAc + phi0) % 360; so = np.argsort(obs); obs, hc, wc = obs[so], h[m][oc][so], w[m][oc][so]
phases = np.arange(7.5, 360, 15.0)                                  # 24 phases, observed MA
def one(MA, zt, dt):
    hh = np.interp(MA, obs, hc, period=360); ww = np.interp(MA, obs, wc, period=360); Hg = max(D - hh, 1.0)
    if zt is None or Hg < zt + 9: wf = lambda z: np.full_like(z, ww)
    else: wf = lambda z: ww - (ww - dt) * np.exp(-((z - (Hg - zt)) / 3.0) ** 2)
    res = solve_gas_column(wf, Hg, n=300 if Hg <= 100 else 400, dz_top=0.1, t_max=30 + 0.3 * Hg)
    S = res.p / p_sat(np.where(np.isfinite(res.T), res.T, 273.0))
    return dict(MA=MA, Hg=Hg, w=ww, out=res.flux_out, evap=res.evap_in, dep=res.deposit, z=res.z, p=res.p, T=res.T, S=S, M=res.M)
t0 = time.time()
cases = [(MA, None, None) for MA in phases] + [(MA, 20.0, 1.0e-3) for MA in phases] + [(MA, 20.0, 2.0e-3) for MA in phases]
out = Parallel(n_jobs=min(len(cases), 24))(delayed(one)(*c) for c in cases)
n = len(phases); uni, con1, con2 = out[:n], out[n:2 * n], out[2 * n:]
np.savez(os.path.join(R._RESULTS, "slides_sensitivity.npz"), phases=phases, D=D, dw=dw, L=L, we=we,
         out_uni=[o["out"] for o in uni], out_con1=[o["out"] for o in con1], out_con2=[o["out"] for o in con2], evap=[o["evap"] for o in uni], dep_uni=[o["dep"] for o in uni],
         Hg=[o["Hg"] for o in uni], w=[o["w"] for o in uni],
         prof_main=dict(z=uni[13]["z"], p=uni[13]["p"], T=uni[13]["T"], S=uni[13]["S"], M=uni[13]["M"], Hg=uni[13]["Hg"], MA=uni[13]["MA"]),
         prof_wide=dict(z=uni[2]["z"], p=uni[2]["p"], T=uni[2]["T"], S=uni[2]["S"], M=uni[2]["M"], Hg=uni[2]["Hg"], MA=uni[2]["MA"]), allow_pickle=True)
print(f"done in {(time.time()-t0)/60:.1f} min; orbit-mean out uniform {np.mean([o['out'] for o in uni])*5e5:.0f}, con 1mm {np.mean([o['out'] for o in con1])*5e5:.0f}, con 2mm {np.mean([o['out'] for o in con2])*5e5:.0f} kg/s; evap {np.mean([o['evap'] for o in uni])*5e5:.0f}")
