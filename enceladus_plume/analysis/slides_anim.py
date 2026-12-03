#!/usr/bin/env python3
"""Slide graphics for AGU: animated mechanism GIF and static slide-style PNGs, from the
adopted fit (single cosine, free lip, 1 m cap). Writes to enceladus_plume_paper/slides/.
    OMP_NUM_THREADS=1 PYTHONPATH=. python analysis/slides_anim.py
"""
import os, sys, numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "analysis")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrow
import single_d1_common as C, run_fit as R
from enceladus_plume.utils import build_width_series
from enceladus_plume.liquid_dynamics.solver import liquid_dynamics
OUT = os.environ.get("SLIDES_OUT", "/home/sam/.local/share/slack-agents/qisha/workspace/dev/enceladus_plume_paper/slides"); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 17, "legend.fontsize": 13, "font.family": "DejaVu Sans"})
BLUE, RED, GREY, ICE, WATER, VAP = "#1f77b4", "#d62728", "0.35", "#dfe9f3", "#2a6fbd", "#f7f2e8"

st = C.setup(); cfg = st["cfg"]; lut = st["lut"]
r = R.load_result(os.path.join(R._RESULTS, "diurnal_fit_free_single_sc_fine_d1.json"))
dw, L, we, phi0, A, sigma = float(r["dw"]), float(r["L"]), float(r["w_eff"]), float(r["phi0"]), float(r["A"]), float(r["sigma"])
cfg.physical.equilibrium_depth = L; D = L / 10; P = cfg.physical.orbital_period
MA_m, flux_m = R._flux_curve(cfg, L, dw, we, lut); o = np.argsort(MA_m); MA_m, flux_m = MA_m[o], flux_m[o]
g, fse = R._ensemble_smooth(MA_m, flux_m, sigma); gcur = np.linspace(0, 360, 721)
ens = A * np.interp((gcur - phi0) % 360.0, g, fse, period=360.0)
single = A * np.interp((gcur - phi0) % 360.0, MA_m, flux_m, period=360.0)
ma_o, y_o, sig = np.loadtxt(R._DATA, delimiter=",", skiprows=1).T
t_in = np.arange(100, P + 1, 200.0); w_in = build_width_series(t_in, 1 + dw / we, we, orbital_period=P)
w, h, t, _ = liquid_dynamics(w_in, t_in, L, cfg); m = t >= t[-1] - P; oc = np.argsort(t[m]); MAc = (t[m][oc] - t[m][oc][0]) / P * 360
obs = (MAc + phi0) % 360; so = np.argsort(obs); obs, hc, wc = obs[so], np.clip(h[m][oc][so], -D, D), w[m][oc][so]
scale = ens.max(); print(f"adopted: dw={dw*1e3:.2f} mm L={L/1e3:.2f} km delta*={we*1e3:.2f} mm phi0={phi0:.0f} sigma={sigma:.1f}; peak slab {scale:.0f}")

def cutaway(ax, MA):
    """Exaggerated cross-section of the crack at observed mean anomaly MA."""
    hh = np.interp(MA, obs, hc, period=360); ww = np.interp(MA, obs, wc, period=360)
    fl = np.interp(MA, gcur, single) / single.max()
    gap = 0.12 + 0.26 * (ww - we) / dw          # drawn half-width, exaggerated
    ztop, zbot = 1.15, -1.15                      # axis units: 1 = D (surface above equilibrium level)
    ax.clear(); ax.set_xlim(-1.4, 1.4); ax.set_ylim(zbot, ztop + 0.9); ax.axis("off")
    for sgn in (-1, 1):                           # ice walls
        ax.add_patch(Rectangle((sgn * gap if sgn > 0 else -1.4, zbot), 1.4 - gap, 1.0 - zbot, color=ICE, zorder=1))
        ax.plot([sgn * gap, sgn * gap], [zbot, 1.0], color=GREY, lw=2.5, zorder=3)
    ax.plot([-1.4, -gap], [1.0, 1.0], color=GREY, lw=2.5); ax.plot([gap, 1.4], [1.0, 1.0], color=GREY, lw=2.5)
    level = hh / D                                # water level relative to equilibrium (1 = surface)
    ax.add_patch(Rectangle((-gap, zbot), 2 * gap, level - zbot, color=WATER, zorder=2))
    ax.add_patch(Rectangle((-gap, level), 2 * gap, 1.0 - level, color=VAP, zorder=2))
    ax.plot([-gap, gap], [level, level], color="white", lw=1.5, zorder=4)
    ax.plot([-gap - 0.08, gap + 0.08], [0, 0], color=GREY, lw=1, ls=":", zorder=4); ax.text(gap + 0.1, 0, "equilibrium level", fontsize=11, color=GREY, va="center")
    ax.text(-1.35, 1.03, "surface", fontsize=12, color=GREY, va="bottom")
    if fl > 0.02:                                 # plume
        ax.add_patch(Polygon([[-gap, 1.0], [gap, 1.0], [gap * (1 + 2.5 * fl), 1.0 + 0.8 * fl], [-gap * (1 + 2.5 * fl), 1.0 + 0.8 * fl]], color=BLUE, alpha=0.25 + 0.5 * fl, zorder=2))
    ax.annotate("", xy=(-gap - 0.02, 0.6), xytext=(-gap - 0.32, 0.6), arrowprops=dict(arrowstyle="->", lw=2.5, color=RED if ww < we + dw / 2 else BLUE)) if False else None
    dwdt = np.interp(MA + 2, obs, wc, period=360) - np.interp(MA - 2, obs, wc, period=360)
    for sgn in (-1, 1):                           # wall motion arrows: closing (toward center) or opening
        x0 = sgn * (gap + 0.28); x1 = sgn * (gap + 0.04) if dwdt < 0 else sgn * (gap + 0.52)
        ax.annotate("", xy=(x1, 0.55), xytext=(x0, 0.55), arrowprops=dict(arrowstyle="->", lw=2.5, color=RED if dwdt < 0 else "0.3"))
    ax.text(0, zbot - 0.02, f"width {ww*1e3:.1f} mm   water {hh:+.0f} m   column {D-hh:.0f} m", ha="center", va="top", fontsize=12, color=GREY)
    ax.text(0, ztop + 0.75, "closing" if dwdt < 0 else "opening", ha="center", fontsize=15, color=RED if dwdt < 0 else "0.3", fontweight="bold")

def profile(ax, MA=None, title=True):
    ax.clear()
    ax.errorbar(ma_o, y_o, yerr=sig, fmt="o", ms=5, color="k", lw=1.2, capsize=0, label="Cassini (Ingersoll et al. 2020)", zorder=3)
    ax.plot(gcur, ens, color=RED, lw=3, label="model, along-strike average", zorder=4)
    ax.plot(gcur, single, color=RED, lw=1.2, ls="--", alpha=0.6, label="single crack", zorder=2)
    if MA is not None:
        ax.axvline(MA, color=GREY, lw=1); ax.plot([MA], [np.interp(MA, gcur, ens)], "o", color=RED, ms=12, zorder=5)
    ax.set_xlim(0, 360); ax.set_ylim(0, 1.1 * max(ens.max(), (y_o + sig).max())); ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("mean anomaly [deg]"); ax.set_ylabel("plume slab density [kg/km]"); ax.grid(alpha=0.3)
    if title: ax.set_title(f"$\\Delta\\delta$ = {dw*1e3:.1f} mm,  L = {L/1e3:.2f} km,  $\\delta^*$ = {we*1e3:.1f} mm", fontsize=15)
    ax.legend(loc="upper left")

# ---- GIF: mechanism over one orbit
import matplotlib.animation as anim
fig = plt.figure(figsize=(14, 6.5)); ax1 = fig.add_axes([0.02, 0.05, 0.36, 0.9]); ax2 = fig.add_axes([0.45, 0.14, 0.52, 0.76])
frames = np.arange(0, 360, 4)
def draw(i):
    MA = frames[i]; cutaway(ax1, MA); profile(ax2, MA); fig.suptitle(f"One orbit of a self-sealed crack   (MA = {MA:3.0f}°)", fontsize=18, y=0.985); return []
a = anim.FuncAnimation(fig, draw, frames=len(frames), blit=False)
a.save(os.path.join(OUT, "mechanism_orbit.gif"), writer=anim.PillowWriter(fps=12), dpi=80); print("wrote mechanism_orbit.gif"); plt.close(fig)

# ---- PNG: fit, slide style
fig, ax = plt.subplots(figsize=(11, 6)); profile(ax); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fit_slide.png"), dpi=160); plt.close(fig); print("wrote fit_slide.png")
# ---- PNG: three phases A/B/C side by side
fig, axs = plt.subplots(1, 3, figsize=(14, 6))
for ax, (lab, MA) in zip(axs, [("A: widest crack\nwide-crack peak", 38.0), ("B: closing\ntrough", 110.0), ("C: water at the surface\nsurface-approach peak", 200.0)]):
    cutaway(ax, MA); ax.set_title(lab, fontsize=15, pad=14)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "phases_ABC.png"), dpi=160); print("wrote phases_ABC.png")
