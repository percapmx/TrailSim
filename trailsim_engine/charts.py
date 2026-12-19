"""Gráficas del reporte (matplotlib, PNG)."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .model import hat_basis

NAVY = "#1a365d"
SLATE = "#4a5568"
LIGHT = "#cbd5e0"
GRID = "#e2e8f0"
RED = "#c53030"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#a0aec0", "axes.labelcolor": SLATE,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": NAVY, "axes.titlelocation": "left",
})


def to_png(fig, dpi=170) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def profile(course, res, sections, title="Perfil del recorrido y horas de paso (escenario mediano)"):
    x = np.concatenate([[course.x0.values[0]], course.x1.values]) / 1000
    alt = np.concatenate([[course.alt.values[0]], course.alt.values])
    fig, ax = plt.subplots(figsize=(10, 3.4))
    lo = alt.min() - 0.08 * (alt.max() - alt.min())
    ax.fill_between(x, lo, alt, color=LIGHT, lw=0)
    ax.plot(x, alt, color=NAVY, lw=1.4)
    dark = res.dark_mask_med
    j = 0
    first = True
    while j < len(dark):
        if dark[j]:
            k = j
            while k < len(dark) and dark[k]:
                k += 1
            ax.axvspan(course.x0.values[j] / 1000, course.x1.values[k - 1] / 1000, color="#2d3748", alpha=0.12, lw=0,
                       label="Noche (escenario mediano)" if first else None)
            first = False
            j = k
        else:
            j += 1
    top = alt.max() + 0.12 * (alt.max() - alt.min())
    for _, r in sections.iterrows():
        km = r.km_fin
        ax.axvline(km, color=SLATE, lw=0.6, ls=":")
        name = r.Tramo.split("→")[-1].strip()
        ax.text(km - (x[-1] * 0.004 if km > x[-1] * 0.97 else 0), top, f"{name}\n{r.hora_p50}",
                ha="right" if km > x[-1] * 0.93 else "center",
                va="bottom", fontsize=7.5, color=NAVY)
    ax.set_xlim(0, x[-1])
    ax.set_ylim(lo, top + 0.22 * (alt.max() - alt.min()))
    ax.set_xlabel("km")
    ax.set_ylabel("Altitud (m)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(title)
    if not first:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), frameon=False, fontsize=8)
    return to_png(fig)


def grade_distribution(course):
    bins = [-100, -25, -15, -8, -3, 3, 8, 15, 25, 100]
    labels = ["< −25%", "−25 a −15", "−15 a −8", "−8 a −3", "−3 a 3", "3 a 8", "8 a 15", "15 a 25", "> 25%"]
    km = np.histogram(course.grade.values, bins=bins, weights=course.L.values / 1000)[0]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    cols = [SLATE] * 4 + [LIGHT] + [NAVY] * 4
    ax.bar(range(len(km)), km, color=cols, width=0.7)
    for i, v in enumerate(km):
        ax.text(i, v + km.max() * 0.02, f"{v:.1f}", ha="center", fontsize=7.5, color=SLATE)
    ax.set_xticks(range(len(km)), labels, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("km")
    ax.set_title("Kilómetros por rango de pendiente")
    ax.grid(axis="y", color=GRID, lw=0.6)
    return to_png(fig)


def speed_curve(cal):
    d = cal.data
    eff = d.act.map(cal.fit.effects).fillna(0).values
    fresh = np.exp(d.y.values - cal.fit.b * np.log1p(d.h.values) - eff + cal.level) * 3.6
    g = np.linspace(-40, 40, 161)
    Bg = hat_basis(g)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.scatter(d.grade, fresh, s=3, color=SLATE, alpha=0.18, lw=0, label="Tramos de 200 m de tus actividades")
    if cal.boots:
        curves = np.array([np.exp(Bg @ f.beta + cal.level) * 3.6 for f in cal.boots])
        lo, hi = np.percentile(curves, [10, 90], axis=0)
        ax.fill_between(g, lo, hi, color=NAVY, alpha=0.15, lw=0, label="Incertidumbre (P10–P90)")
    ax.plot(g, np.exp(Bg @ cal.fit.beta + cal.level) * 3.6, color=NAVY, lw=2, label="Tu curva, fresco y a baja altitud")
    ax.set_xlim(-40, 40)
    ax.set_ylim(0, np.percentile(fresh, 99.5) * 1.1)
    ax.set_xlabel("Pendiente (%)")
    ax.set_ylabel("Velocidad en movimiento (km/h)")
    ax.set_title("Tu velocidad según la pendiente")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    return to_png(fig)


def fatigue_curve(cal, target_moving_h):
    hmax = max(target_moving_h * 1.05, cal.max_hours * 1.1, 4)
    h = np.linspace(0, hmax, 200)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    if cal.boots:
        bs = np.array([f.b for f in cal.boots])
        fac = np.exp(np.outer(bs, np.log1p(h))) * 100
        lo, hi = np.percentile(fac, [10, 90], axis=0)
        ax.fill_between(h, lo, hi, color=NAVY, alpha=0.15, lw=0, label="Incertidumbre (P10–P90)")
    ax.plot(h, np.exp(cal.fit.b * np.log1p(h)) * 100, color=NAVY, lw=2, label="Velocidad relativa a fresco")
    ax.axvspan(cal.max_hours, hmax, color=RED, alpha=0.06, lw=0, label="Extrapolación (más allá de tus datos)")
    ax.axvline(cal.max_hours, color=RED, lw=0.8, ls="--")
    ax.axvline(target_moving_h, color=SLATE, lw=0.8, ls=":")
    ax.text(target_moving_h, 103, "carrera (mediana) ", fontsize=7.5, color=SLATE, va="bottom", ha="right")
    ax.set_xlim(0, hmax)
    ax.set_ylim(min(55, ax.get_ylim()[0]), 108)
    ax.set_xlabel("Horas en movimiento")
    ax.set_ylabel("% de tu velocidad fresca")
    ax.set_title("Cuánto cae tu velocidad con las horas")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    return to_png(fig)


def finish_distribution(res, cutoff_h=None):
    f = res.finish_h
    fig, ax = plt.subplots(figsize=(10, 2.9))
    lo, hi = np.percentile(f, [0.5, 99.5])
    ax.hist(f[(f >= lo) & (f <= hi)], bins=60, color=LIGHT, edgecolor="white", lw=0.3)
    for q, lab in zip(np.percentile(f, [10, 50, 90]), ["P10", "Mediana", "P90"]):
        ax.axvline(q, color=NAVY, lw=1.6 if lab == "Mediana" else 0.9, ls="-" if lab == "Mediana" else "--")
        ax.text(q, ax.get_ylim()[1] * 0.97, f" {lab} {q:.1f} h", color=NAVY, fontsize=8, va="top")
    if cutoff_h:
        ax.axvline(cutoff_h, color=RED, lw=1.6)
        right = cutoff_h >= np.median(f)
        ax.text(cutoff_h, ax.get_ylim()[1] * 0.55, (" " if right else "") + f"Corte {cutoff_h:g} h\n"
                + (" " if right else "") + f"{res.p_cutoff(cutoff_h) * 100:.0f}% llega a tiempo" + ("" if right else " "),
                color=RED, fontsize=8, va="top", ha="left" if right else "right",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax.set_xlabel("Tiempo final (h)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title(f"Distribución del tiempo final ({len(f):,} escenarios simulados)")
    return to_png(fig)
