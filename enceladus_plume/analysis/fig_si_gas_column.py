#!/usr/bin/env python3
"""SI Figure S3: variable-width gas column. (a) fraction of the evaporated vapor that escapes a
uniform slot vs column length and width; (b) the same for a slot of 10 mm with a Gaussian
constriction (half-height 3 m) at depth z_t and width delta_t, 100-m column, relative to the
uniform slot; (c) depth at which the gap closes fastest for the cases of (b)."""
import os, sys, glob, numpy as np
sys.path.insert(0, os.getcwd()); import run_fit as R
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
src = os.path.join(R._RESULTS, "nozzle_survey_v1"); out = os.environ.get("ENC_PAPER_FIGS", "/home/sam/.local/share/slack-agents/qisha/workspace/dev/enceladus_plume_paper/Figures")
D = {os.path.basename(f)[:-4]: np.load(f) for f in glob.glob(os.path.join(src, "*.npz"))}
def fr(t): d = D.get(t); return np.nan if d is None else float(d["flux_out"]) / max(float(d["evap_in"]), 1e-30)
HG = [2.0, 20.0, 100.0, 500.0, 1500.0]; DM = [1.0, 2.0, 4.5, 10.0, 20.0]; ZT = [2.0, 5.0, 20.0, 50.0]; DT = [0.3, 0.5, 1.0, 2.0, 4.5]
fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.1))
A = np.array([[fr(f"u_H{H:g}_m{w:g}") for H in HG] for w in DM])
im = ax[0].imshow(A, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1); plt.colorbar(im, ax=ax[0], fraction=0.046, label="fraction of the evaporated vapor that escapes")
ax[0].set_xticks(range(len(HG))); ax[0].set_xticklabels([f"{h:g}" for h in HG]); ax[0].set_yticks(range(len(DM))); ax[0].set_yticklabels([f"{w:g}" for w in DM])
ax[0].set_xlabel("length of the vapor column $H_g$ [m]"); ax[0].set_ylabel("crack width $\\delta$ [mm]"); ax[0].set_title("(a) uniform slot", loc="left", fontsize=10)
for j in range(len(HG)):
    for i in range(len(DM)):
        if np.isfinite(A[i, j]): ax[0].text(j, i, f"{A[i, j]:.2f}" if A[i, j] >= 0.005 else "0", ha="center", va="center", fontsize=8, color="w" if A[i, j] < 0.6 else "k")
Hg, dm = 100.0, 10.0; u = fr(f"u_H{Hg:g}_m{dm:g}")
B = np.array([[fr(f"t_H{Hg:g}_m{dm:g}_z{z:g}_w{w:g}") / u for z in ZT] for w in DT])
C = np.array([[D[f"t_H{Hg:g}_m{dm:g}_z{z:g}_w{w:g}"]["d"][np.argmax(D[f"t_H{Hg:g}_m{dm:g}_z{z:g}_w{w:g}"]["seal_rate"])] if f"t_H{Hg:g}_m{dm:g}_z{z:g}_w{w:g}" in D else np.nan for z in ZT] for w in DT])
for k, (arr, title, kw, lab, fmt) in enumerate([(B, "(b) constriction: plume relative to the uniform slot", dict(cmap="viridis", vmin=0, vmax=1), "plume / plume of the uniform slot", "{:.2f}"),
                                              (C, "(c) where the gap closes fastest", dict(cmap="magma", norm=LogNorm(0.03, 100)), "depth below the mouth [m]", "{:.2g}")], start=1):
    im = ax[k].imshow(arr, origin="lower", aspect="auto", **kw); plt.colorbar(im, ax=ax[k], fraction=0.046, label=lab)
    ax[k].set_xticks(range(len(ZT))); ax[k].set_xticklabels([f"{z:g}" for z in ZT]); ax[k].set_yticks(range(len(DT))); ax[k].set_yticklabels([f"{w:g}" for w in DT])
    ax[k].set_xlabel("depth of the constriction below the mouth [m]"); ax[k].set_ylabel("width of the constriction [mm]"); ax[k].set_title(title, loc="left", fontsize=10)
    for j in range(len(ZT)):
        for i in range(len(DT)):
            if np.isfinite(arr[i, j]): ax[k].text(j, i, fmt.format(arr[i, j]), ha="center", va="center", fontsize=8, color="w" if (k == 1 and arr[i, j] < 0.6) or (k == 2 and arr[i, j] < 3) else "k")
fig.tight_layout(); f = os.path.join(out, "gas_column_si.pdf"); fig.savefig(f); fig.savefig(f.replace(".pdf", ".png"), dpi=130); print("wrote", f, "uniform(100 m, 10 mm) =", round(u, 3))
