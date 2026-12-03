#!/usr/bin/env python3
"""Slide graphics for AGU from the adopted fit (single cosine, free lip, 1 m cap).
Writes to enceladus_plume_paper/slides/: mechanism_orbit.gif, fit_slide.png, phases_ABC.png.
    OMP_NUM_THREADS=1 PYTHONPATH=. python analysis/slides_anim.py
"""
import os, sys, glob, numpy as np
sys.path.insert(0, os.getcwd()); sys.path.insert(0, "analysis")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, Polygon, Ellipse, FancyBboxPatch
import single_d1_common as C, run_fit as R
from enceladus_plume.utils import build_width_series
from enceladus_plume.liquid_dynamics.solver import liquid_dynamics

W = "/home/sam/.local/share/slack-agents/qisha/workspace"
OUT = os.environ.get("SLIDES_OUT", f"{W}/dev/enceladus_plume_paper/slides"); os.makedirs(OUT, exist_ok=True)
for f in glob.glob(f"{W}/external_fonts/inter/*.ttf"): fm.fontManager.addfont(f)
FONT = "Inter" if any("Inter" == x.name for x in fm.fontManager.ttflist) else "DejaVu Sans"
plt.rcParams.update({"font.family": FONT, "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666", "mathtext.fontset": "dejavusans"})
INK, INK2, SURF = "#191919", "#666666", "#ffffff"
WATER, PLUME, MODEL, OBS = "#257de0", "#257de0", "#ec4647", "#191919"      # palette slots 1 and 8 (validated reference palette)
ICE, ICE_EDGE, VAPOR, CLOSE, OPEN = "#e9eef5", "#aab4c2", "#f6f8fb", "#ec4647", "#8a9099"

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
print(f"font {FONT}; adopted: dw={dw*1e3:.2f} mm L={L/1e3:.2f} km delta*={we*1e3:.2f} mm phi0={phi0:.0f} sigma={sigma:.1f}")

def state(MA):
    hh = np.interp(MA, obs, hc, period=360); ww = np.interp(MA, obs, wc, period=360)
    dwdt = np.interp(MA + 2, obs, wc, period=360) - np.interp(MA - 2, obs, wc, period=360)
    fl = np.interp(MA, gcur, single) / single.max()
    return hh, ww, dwdt, fl

def cutaway(ax, MA, show_state=True):
    """Exaggerated cross-section of the crack at observed mean anomaly MA (1 unit = D)."""
    hh, ww, dwdt, fl = state(MA)
    gap = 0.10 + 0.24 * (ww - we) / dw
    ax.clear(); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.0, 2.05); ax.axis("off"); ax.set_aspect("auto")
    for sgn in (-1, 1):
        x0 = gap if sgn > 0 else -1.25
        ax.add_patch(Rectangle((x0, -1.0), 1.25 - gap, 2.0, facecolor=ICE, edgecolor="none", zorder=1))
        ax.plot([sgn * gap, sgn * gap], [-1.0, 1.0], color=ICE_EDGE, lw=2, zorder=3, solid_capstyle="butt")
    ax.plot([-1.25, -gap], [1, 1], color=ICE_EDGE, lw=2); ax.plot([gap, 1.25], [1, 1], color=ICE_EDGE, lw=2)
    level = hh / D
    ax.add_patch(Rectangle((-gap, -1.0), 2 * gap, level + 1.0, facecolor=WATER, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((-gap, level), 2 * gap, 1.0 - level, facecolor=VAPOR, edgecolor="none", zorder=2))
    ax.plot([-gap, gap], [level, level], color=SURF, lw=1.2, zorder=4)
    ax.plot([-gap - 0.06, gap + 0.06], [0, 0], color=INK2, lw=0.8, ls=(0, (2, 3)), zorder=4)
    ax.text(gap + 0.09, 0.0, "equilibrium\nwater level", fontsize=10.5, color=INK2, va="center", linespacing=1.1)
    ax.text(-1.2, 1.04, "surface", fontsize=11, color=INK2, va="bottom")
    if fl > 0.015:                                                            # plume: layered soft fan
        for k, (a_, s_) in enumerate([(0.10, 1.0), (0.16, 0.72), (0.26, 0.45)]):
            hgt = 0.95 * fl * s_; wid = gap * (1 + 2.6 * fl * s_)
            ax.add_patch(Polygon([[-gap, 1.0], [gap, 1.0], [wid, 1.0 + hgt], [-wid, 1.0 + hgt]], closed=True, facecolor=PLUME, edgecolor="none", alpha=a_ + 0.35 * fl, zorder=2))
    closing = dwdt < 0; col = CLOSE if closing else OPEN
    for sgn in (-1, 1):
        x0 = sgn * (gap + 0.30); x1 = sgn * (gap + 0.05) if closing else sgn * (gap + 0.55)
        ax.annotate("", xy=(x1, 0.82), xytext=(x0, 0.82), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=col, mutation_scale=16))
    if show_state:
        ax.text(0, 1.98, "walls closing" if closing else "walls opening", ha="center", va="top", fontsize=14, color=col, fontweight="semibold")
    ax.text(0, -1.05, f"width {ww*1e3:.1f} mm", ha="center", va="top", fontsize=11.5, color=INK)
    ax.text(gap + 0.09, (level - 0.13) if level > 0.85 else (level + 0.02 if abs(level) > 0.12 else 0.14), f"water {hh:+.0f} m", fontsize=11, color=WATER, va="bottom", fontweight="medium")
    if D - hh > 8: ax.text(gap + 0.09, 0.5 * (level + 1.0) + 0.09, f"vapor column\n{D-hh:.0f} m", fontsize=10.5, color=INK2, va="center", linespacing=1.1)
    return closing

def orbit_inset(ax, MA):
    ax.clear(); ax.axis("off"); ax.set_aspect("equal"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.15, 1.15)
    e = 0.35; a_ = 1.0; b_ = a_ * np.sqrt(1 - e * e)
    ax.add_patch(Ellipse((-a_ * e, 0), 2 * a_, 2 * b_, facecolor="none", edgecolor="#c9d0da", lw=1.4))
    ax.add_patch(Ellipse((0, 0), 0.34, 0.34, facecolor="#e8c27a", edgecolor="none")); ax.add_patch(Ellipse((0, 0), 0.62, 0.11, facecolor="none", edgecolor="#c9b07a", lw=1.2))
    E = np.deg2rad(MA)                                                        # draw with MA as the parameter (visual only)
    x, y = a_ * (np.cos(E) - e), b_ * np.sin(E)
    ax.plot([x], [y], "o", ms=9, color=WATER, mec=SURF, mew=1.5)
    ax.text(a_ * (1 - e) + 0.08, -0.02, "peri", fontsize=9.5, color=INK2, ha="left", va="center"); ax.text(-a_ * (1 + e) - 0.08, -0.02, "apo", fontsize=9.5, color=INK2, ha="right", va="center")

def profile(ax, MA=None, subtitle=True):
    ax.clear()
    ax.errorbar(ma_o, y_o, yerr=sig, fmt="o", ms=5.5, color=OBS, ecolor="#b5b5b5", elinewidth=1.2, capsize=0, zorder=3)
    ax.plot(gcur, single, color=MODEL, lw=1.1, ls=(0, (3, 3)), alpha=0.55, zorder=2)
    ax.plot(gcur, ens, color=MODEL, lw=2.6, zorder=4, solid_capstyle="round")
    ymax = 1.08 * max(ens.max(), (y_o + sig).max())
    if MA is not None:
        k = gcur <= MA; ax.fill_between(gcur[k], 0, ens[k], color=MODEL, alpha=0.07, zorder=1)
        ax.axvline(MA, color="#d0d0d0", lw=1, zorder=0)
        ax.plot([MA], [np.interp(MA, gcur, ens)], "o", ms=12, color=MODEL, mec=SURF, mew=2, zorder=6)
    ax.text(232, ens.max() * 0.90, "model\n(along-strike\naverage)", color=MODEL, fontsize=12, ha="left", va="top", linespacing=1.15)
    ax.text(262, 0.31 * ymax, "single crack", color=MODEL, alpha=0.75, fontsize=11, ha="left")
    ax.text(305, 0.42 * ymax, "Cassini ISS\n2005–2017", color=OBS, fontsize=11.5, ha="center", linespacing=1.15)
    ax.set_xlim(0, 360); ax.set_ylim(0, ymax); ax.set_xticks([0, 90, 180, 270, 360]); ax.set_xticklabels(["0°\npericenter", "90°", "180°\napocenter", "270°", "360°"])
    ax.set_yticks([0, 200, 400]); ax.set_xlabel("mean anomaly"); ax.set_ylabel("plume slab density [kg km$^{-1}$]")
    ax.grid(axis="y", color="#eeeeee", lw=0.8); ax.tick_params(length=0)
    if subtitle: ax.set_title(f"Δδ = {dw*1e3:.1f} mm     L = {L/1e3:.2f} km     δ* = {we*1e3:.1f} mm", fontsize=13, color=INK2, loc="left", pad=10)

# ---- GIF: mechanism over one orbit
import matplotlib.animation as anim
fig = plt.figure(figsize=(14, 7), facecolor=SURF)
axc = fig.add_axes([0.03, 0.06, 0.33, 0.80]); axp = fig.add_axes([0.46, 0.16, 0.51, 0.62]); axo = fig.add_axes([0.85, 0.80, 0.12, 0.17])
fig.text(0.03, 0.95, "One orbit of a self-sealed crack", fontsize=21, color=INK, fontweight="semibold", va="top")
sub = fig.text(0.03, 0.895, "", fontsize=13.5, color=INK2, va="top")
fig.text(0.46, 0.84, f"Δδ = {dw*1e3:.1f} mm     L = {L/1e3:.2f} km     δ* = {we*1e3:.1f} mm", fontsize=13, color=INK2, va="top")
frames = np.arange(0, 360, 3)
def draw(i):
    MA = frames[i]; closing = cutaway(axc, MA); profile(axp, MA, subtitle=False); orbit_inset(axo, MA)
    sub.set_text(f"mean anomaly {MA:3.0f}°  ·  the walls {'close' if closing else 'open'}, the water {'rises' if closing else 'falls'}  ·  plume tracks the water's approach to the surface")
    return []
a = anim.FuncAnimation(fig, draw, frames=len(frames), blit=False)
a.save(os.path.join(OUT, "mechanism_orbit.gif"), writer=anim.PillowWriter(fps=15), dpi=90); print("wrote mechanism_orbit.gif"); plt.close(fig)

# ---- PNG: fit, slide style
fig, ax = plt.subplots(figsize=(11, 6), facecolor=SURF); profile(ax); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fit_slide.png"), dpi=180, facecolor=SURF); plt.close(fig); print("wrote fit_slide.png")
# ---- PNG: three phases
fig, axs = plt.subplots(1, 3, figsize=(14, 6.4), facecolor=SURF)
for ax, (lab, MA) in zip(axs, [("A  ·  widest crack\nwide-crack peak", 38.0), ("B  ·  closing\ntrough", 110.0), ("C  ·  water at the surface\nsurface-approach peak", 200.0)]):
    cutaway(ax, MA, show_state=False); ax.set_title(lab, fontsize=15, pad=10, color=INK, loc="center")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "phases_ABC.png"), dpi=180, facecolor=SURF); print("wrote phases_ABC.png")
