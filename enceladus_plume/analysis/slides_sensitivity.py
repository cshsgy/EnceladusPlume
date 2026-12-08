#!/usr/bin/env python3
"""Two slides from results/slides_sensitivity.npz: initial_conditions.png and ice_fraction.png."""
import os, sys, glob, numpy as np
sys.path.insert(0, os.getcwd()); import run_fit as R
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch
from enceladus_plume.gas_dynamics.nozzle import p_sat
W = "/home/sam/.local/share/slack-agents/qisha/workspace"; OUT = f"{W}/dev/enceladus_plume_paper/slides"
for f in glob.glob(f"{W}/external_fonts/inter/*.ttf"): fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "Inter", "font.size": 13, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#9c9c9c", "xtick.color": "#666666", "ytick.color": "#666666", "mathtext.fontset": "dejavusans"})
INK, INK2, BLUE, RED, ORANGE, AQUA, GREY = "#191919", "#666666", "#257de0", "#ec4647", "#f47230", "#00b894", "#9aa3ad"
d = np.load(os.path.join(R._RESULTS, "slides_sensitivity.npz"), allow_pickle=True)
ph = d["phases"]; ou, c1, c2, ev, dep = (np.array(d[k]) * 5e5 for k in ["out_uni", "out_con1", "out_con2", "evap", "dep_uni"])
we, dw = float(d["we"]), float(d["dw"])

# ---------- Figure 1: initial conditions
fig = plt.figure(figsize=(15, 6.6), facecolor="white")
fig.text(0.02, 0.96, "What the evolution forgets, and what it remembers", fontsize=20, color=INK, fontweight="semibold", va="top")
ax = fig.add_axes([0.06, 0.14, 0.26, 0.66])
d0 = np.geomspace(5.0, 1000.0, 200); rate = 0.063                                                   # mm per orbit, uniform narrowing (paper Fig. 4a)
yrs = (d0 - we * 1e3) / rate * 118800 / 3.15576e7
ax.loglog(d0, yrs, color=INK, lw=2.4); ax.set_xlabel("initial crack width [mm]"); ax.set_ylabel("time to reach the closure width [years]")
for x, lab in [(10, "1 cm: 4 months"), (100, "10 cm: 5 years"), (1000, "1 m: 50 years")]:
    y = np.interp(x, d0, yrs); ax.plot(x, y, "o", color=INK, ms=6); ax.annotate(lab, (x, y), xytext=(10, -4), textcoords="offset points", ha="left", va="top", fontsize=10.5, color=INK2)
ax.axhspan(1.5 * 118800 / 3.15576e7, 2.5 * 118800 / 3.15576e7, color=RED, alpha=0.15); ax.text(5.5, 2.5 * 118800 / 3.15576e7 * 1.3, "depth-resolved lining: the lip reaches\nits ceiling in 1–2 orbits for any width", fontsize=10, color=RED, va="bottom")
ax.set_title("the initial width sets the clock,\nnot the destination", fontsize=12.5, color=INK2, loc="left"); ax.grid(axis="y", color="#eeeeee")
ax2 = fig.add_axes([0.40, 0.14, 0.30, 0.66])
ax2.plot(ph, ou, "-", color=INK, lw=2.4, label=f"uniform slot   ·  mean {ou.mean():.0f} kg/s")
ax2.plot(ph, c2, "-", color=ORANGE, lw=2.2, label=f"2 mm constriction at 20 m  ·  {c2.mean():.0f} kg/s")
ax2.plot(ph, c1, "-", color=RED, lw=2.2, label=f"1 mm constriction at 20 m  ·  {c1.mean():.0f} kg/s")
ax2.set_xlim(0, 360); ax2.set_xticks([0, 90, 180, 270, 360]); ax2.set_xlabel("mean anomaly [deg]"); ax2.set_ylabel("vapor leaving the vent [kg s$^{-1}$, 500 km]")
ax2.legend(fontsize=10, loc="upper left", frameon=False); ax2.grid(axis="y", color="#eeeeee")
ax2.set_title("a pre-existing constriction in the gas column\nis remembered in the plume (adopted solution, same crack)", fontsize=12.5, color=INK2, loc="left")
ax3 = fig.add_axes([0.73, 0.12, 0.25, 0.70]); ax3.axis("off")
txt = ("a lined wall is remembered too\n\n"
       "Start the same model from a wall that\nhas already lined up to its ceiling\n(gap 0.5 mm): shear heating at the\ncontact reopens it by only ~0.5 mm\nin 400 orbits; the plume stays near\n13 kg/s.\n\n"
       "Start from a clean wall: the same\nheating holds the exposed wall at\n4–6 mm (L = 5–10 km).\n\n"
       "The attractor is reached from any\ninitial width, but the lining and the\nnear-surface geometry carry hysteresis:\nthe state of the crack when observed\ndepends on its history.")
ax3.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="#f6f8fb", edgecolor="none", transform=ax3.transAxes))
ax3.text(0.05, 0.96, txt, transform=ax3.transAxes, fontsize=11.2, color=INK, va="top", linespacing=1.35)
fig.savefig(os.path.join(OUT, "initial_conditions.png"), dpi=170, facecolor="white"); print("wrote initial_conditions.png"); plt.close(fig)

# ---------- Figure 2: ice / vapor fraction
pm, pw = d["prof_main"].item(), d["prof_wide"].item()
fig = plt.figure(figsize=(15, 6.6), facecolor="white")
fig.text(0.02, 0.96, "Where could ice grains form, and what would they change?", fontsize=20, color=INK, fontweight="semibold", va="top")
ax = fig.add_axes([0.06, 0.14, 0.27, 0.66])
for prof, col, lab in [(pm, RED, f"surface-approach peak (column {pm['Hg']:.0f} m)"), (pw, BLUE, f"wide-crack phase (column {pw['Hg']:.0f} m)")]:
    ok = np.isfinite(prof["S"]) & (prof["p"] > 1e-3); dep_ = prof["Hg"] - prof["z"]
    ax.plot(prof["S"][ok], np.clip(dep_[ok], 0.02, None), color=col, lw=2.2, label=lab)
ax.axvline(1, color=GREY, lw=1, ls=(0, (3, 3))); ax.text(1.1, 0.03, "saturated", color=GREY, fontsize=10, va="top")
ax.axvspan(10, 100, color=AQUA, alpha=0.10); ax.text(12, 0.03, "homogeneous nucleation\n(S > ~10 at ~200 K)", color=AQUA, fontsize=10, va="top")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(200, 0.02); ax.set_xlim(0.1, 100); ax.set_xlabel("supersaturation  p / p$_{sat}$(T$_{gas}$)"); ax.set_ylabel("depth below the mouth [m]")
ax.legend(fontsize=10, loc="lower left", frameon=False); ax.grid(axis="x", color="#eeeeee")
ax.set_title("the column stays below saturation, except the\nlast meter at the surface-approach phase (S ≈ 5)", fontsize=12.5, color=INK2, loc="left")
ax2 = fig.add_axes([0.42, 0.16, 0.26, 0.62])
E, Dp, O = ev.mean(), dep.mean(), ou.mean()
cases = [("model\n(no grains)", O, Dp, 0.0)] + [(f"ice/vapor = {f:g}\n(grains taken from\nthe lip deposit)", O, Dp - f * O, f * O) for f in (0.1, 0.4)]
for i, (lab, o, dp_, g) in enumerate(cases):
    ax2.bar(i, o, color=BLUE, width=0.6); ax2.bar(i, g, bottom=o, color=AQUA, width=0.6); ax2.bar(i, dp_, bottom=o + g, color="#c7d4e6", width=0.6)
    ax2.text(i, o / 2, f"vapor\n{o:.0f}", ha="center", va="center", color="white", fontsize=10)
    if g > 0: ax2.text(i, o + g / 2, f"grains {g:.0f}", ha="center", va="center", color="white", fontsize=9.5)
    ax2.text(i, o + g + dp_ / 2, f"wall deposit\n{dp_:.0f}", ha="center", va="center", color=INK, fontsize=10)
ax2.set_xticks(range(3)); ax2.set_xticklabels([c[0] for c in cases], fontsize=10); ax2.set_ylabel("orbit-mean mass flux [kg s$^{-1}$, 500 km]"); ax2.set_ylim(0, E * 1.08)
ax2.set_title(f"budget of the evaporated vapor ({E:.0f} kg/s)", fontsize=12.5, color=INK2, loc="left"); ax2.tick_params(axis="x", length=0)
ax3 = fig.add_axes([0.72, 0.05, 0.26, 0.79]); ax3.axis("off")
txt = ("what grains would change\n\n"
       "• Grains need supersaturation. With the wall at the\n   local saturation temperature the column stays\n   below S = 1; only the ~1-m column at the surface-\n   approach phase reaches S ≈ 5 near the sonic point,\n   short of homogeneous nucleation. Grains form in\n   the free expansion above the vent.\n\n"
       "• Condensing into grains releases latent heat into\n   the gas (10 % condensed warms it by ~150 K) and\n   quenches further nucleation: the grain fraction\n   is self-limited at the 10–40 % observed.\n\n"
       "• The deep wall budget is untouched: grains can\n   only divert deposit from the lip (14 mm/orbit).\n   Taking 10–40 % of the vapor out as grains\n   lengthens the lid-bridging time by that factor;\n   the attractor and the two peaks are unchanged.\n\n"
       "• Grains that fall back onto the lip stick there:\n   a second, geometry-dependent path for the\n   lid, not modeled.")
ax3.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="#f6f8fb", edgecolor="none", transform=ax3.transAxes))
ax3.text(0.04, 0.97, txt, transform=ax3.transAxes, fontsize=10.3, color=INK, va="top", linespacing=1.3)
fig.savefig(os.path.join(OUT, "ice_fraction.png"), dpi=170, facecolor="white"); print("wrote ice_fraction.png")
