#!/usr/bin/env python3
"""Slide: what the depth-resolved (non-uniform) work says. Left: annotated cross-section (not to
scale). Right: rates vs depth below the mouth: wall deposit (IP law), shear heating at the wall
contact, frictional melt by the liquid. Writes enceladus_plume_paper/slides/nonuniform_takeaway.png."""
import os, sys, glob, numpy as np
sys.path.insert(0, os.getcwd())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, Polygon, FancyBboxPatch
from enceladus_plume.physics import find_evap_surface
W = "/home/sam/.local/share/slack-agents/qisha/workspace"; OUT = f"{W}/dev/enceladus_plume_paper/slides"
for f in glob.glob(f"{W}/external_fonts/inter/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "xtick.color": "#666666", "ytick.color": "#666666", "mathtext.fontset": "dejavusans"})
INK, INK2, WATER, RED, ICE, EDGE, VAP, ORANGE, AQUA = "#191919", "#666666", "#257de0", "#ec4647", "#e9eef5", "#aab4c2", "#f6f8fb", "#f47230", "#00b894"
P, Lv, Lf, RHO = 118800.0, 2.84e6, 3.34e5, 917.0

fig = plt.figure(figsize=(15, 7.4), facecolor="white")
ax = fig.add_axes([0.02, 0.03, 0.44, 0.82]); ax.set_xlim(-1.6, 2.6); ax.set_ylim(-1.05, 1.55); ax.axis("off")
gap = 0.13
for sgn, x0 in ((-1, -1.6), (1, gap)):
    ax.add_patch(Rectangle((x0, -1.05), 1.6 - gap, 2.05, facecolor=ICE, edgecolor="none"))
    ax.plot([sgn * gap, sgn * gap], [-1.05, 1.0], color=EDGE, lw=2)
ax.plot([-1.6, -gap], [1, 1], color=EDGE, lw=2); ax.plot([gap, 1.0], [1, 1], color=EDGE, lw=2)
ax.add_patch(Rectangle((-gap, -1.05), 2 * gap, 0.85, facecolor=WATER, edgecolor="none"))       # liquid to the tidal band
ax.add_patch(Rectangle((-gap, -0.20), 2 * gap, 0.50, facecolor=WATER, edgecolor="none", alpha=0.35))  # tidal band
ax.add_patch(Rectangle((-gap, 0.30), 2 * gap, 0.70, facecolor=VAP, edgecolor="none"))
for k, (a_, s_) in enumerate([(0.10, 1.0), (0.16, 0.72), (0.26, 0.45)]):                        # plume
    ax.add_patch(Polygon([[-gap, 1.0], [gap, 1.0], [gap * (1 + 2.2 * s_), 1.0 + 0.42 * s_], [-gap * (1 + 2.2 * s_), 1.0 + 0.42 * s_]], facecolor=WATER, edgecolor="none", alpha=a_ + 0.2))
# lining: thick at the lip, thin below (exaggerated), red = where it is removed by contact heating
for sgn in (-1, 1):
    ax.add_patch(Polygon([[sgn * gap, 1.0], [sgn * gap, 0.30], [sgn * (gap - 0.02), 0.30], [sgn * (gap - 0.07), 0.93], [sgn * (gap - 0.08), 1.0]], facecolor="#c7d4e6", edgecolor="none"))
# zone brackets and annotations
def note(y0, y1, title, body, color=INK, x=0.42):
    ax.plot([x - 0.05, x - 0.05], [y0, y1], color=color, lw=1.6); ax.plot([x - 0.10, x - 0.05], [y0, y0], color=color, lw=1.6); ax.plot([x - 0.10, x - 0.05], [y1, y1], color=color, lw=1.6)
    ax.text(x, (y0 + y1) / 2, title, color=color, fontsize=13, fontweight="semibold", va="bottom", ha="left")
    ax.text(x, (y0 + y1) / 2 - 0.02, body, color=INK2, fontsize=10.5, va="top", ha="left", linespacing=1.25)
note(0.80, 1.0, "lip (top meters)", "deposit 14 mm/orbit, bridges within an orbit\nlid fails under 611 Pa and falls: a self-clearing valve", RED)
note(0.32, 0.78, "exposed wall below the lip", "deposit 0.1–1 mm/orbit (10–100 m), falling as 1/depth\nremoved by shear heating at the wall contact\n~3×10⁷ J m⁻¹ orbit⁻¹ ≈ 80 kg/m ≈ the deposit", ORANGE)
note(-0.20, 0.30, "tidal water band", "water rises to the surface every orbit\nfrictional melt by the liquid: 0.1 kg/m/orbit (×10⁻³)\nliquid at 272.6 K melts nothing", WATER)
note(-1.0, -0.22, "liquid column (1.5–20 km)", "no deposit, no removal needed", INK2)
ax.text(-1.55, 1.04, "surface", fontsize=11, color=INK2, va="bottom")
ax.text(0, 1.47, "vapor front / sonic point: plume escapes only if the column is short", ha="center", fontsize=10.5, color=AQUA, fontweight="medium")
ax.annotate("", xy=(0, 1.02), xytext=(0, 1.42), arrowprops=dict(arrowstyle="-", lw=0.8, color=AQUA, ls=(0, (2, 3))))
ax.text(-1.55, -1.0, "not to scale", fontsize=9.5, color=INK2, va="bottom")

# right: rates vs depth
ax2 = fig.add_axes([0.57, 0.12, 0.40, 0.70])
d = np.geomspace(0.1, 1500, 300)
E = np.array([-find_evap_surface(272.6, 68.0, 5.67e-8, x, 2.4, Lv) for x in d]) / RHO * P * 1e3     # mm per wall per orbit
ax2.plot(E, d, color=INK, lw=2.4, label="wall deposit (conduction-limited)")
Q = 0.3 * 0.1e6 * 1700 * 0.5                                                                           # mu sigma H s, L = 1.55 km
for lc, a_ in ((30, 0.9), (100, 0.5)):
    r = Q / (2 * Lf * lc) / RHO * 1e3; ax2.plot([r, r], [1, lc], color=ORANGE, lw=2.4, alpha=a_)
ax2.text(2.2, 45, "shear heating at\nthe wall contact\n(contact zone\n30 m … 100 m)", color=ORANGE, fontsize=10.5, va="center")
ax2.plot([2e-3, 2e-3], [60, 300], color=WATER, lw=2.4); ax2.text(2.4e-3, 130, "frictional melt\nby the liquid", color=WATER, fontsize=10.5, va="center")
ax2.axhspan(60, 300, color=WATER, alpha=0.06); ax2.text(0.3, 290, "tidal water band (L = 1.55 km)", color=WATER, fontsize=9.5, va="bottom")
ax2.axhline(10, color="#dddddd", lw=0.8); ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(1500, 0.1); ax2.set_xlim(1e-3, 30)
ax2.set_xlabel("rate [mm per wall per orbit]"); ax2.set_ylabel("depth below the mouth [m]"); ax2.grid(axis="x", color="#eeeeee", lw=0.8)
ax2.text(E[0] * 0.5, 0.14, "14 mm/orbit at the lip", color=INK, fontsize=10.5, ha="right", va="center")
ax2.set_title("what grows the lining, and what removes it", fontsize=13, color=INK2, loc="left", pad=10)
fig.text(0.02, 0.955, "Where the ice goes: the depth-resolved picture", fontsize=20, color=INK, fontweight="semibold", va="top")
fig.text(0.02, 0.905, "the deposit is concentrated at the mouth · the lip clears itself · the wall below it needs a heat source", fontsize=12.5, color=INK2, va="top")
fig.savefig(os.path.join(OUT, "nonuniform_takeaway.png"), dpi=170, facecolor="white"); print("wrote nonuniform_takeaway.png")
