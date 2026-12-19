"""Armado del reporte técnico en PDF (HTML + WeasyPrint)."""
from __future__ import annotations

import base64
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader

from . import charts
from .simulate import clock

TEMPLATES = Path(__file__).parent / "templates"


def _img(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


def fmt_h(h: float) -> str:
    if h is None or not np.isfinite(h):
        return "—"
    hh = int(h)
    mm = int(round((h - hh) * 60))
    if mm == 60:
        hh, mm = hh + 1, 0
    return f"{hh}:{mm:02d}"


def key_messages(res, sections, course_sum, cal, scenarios):
    keys = []
    setup = res.setup
    p50 = float(np.median(res.finish_h))
    if setup.cutoff_h:
        pc = res.p_cutoff(setup.cutoff_h) * 100
        keys.append(f"Probabilidad de terminar dentro del corte de {setup.cutoff_h:g} h: {pc:.0f}%. "
                    f"Llegada más probable: {clock(setup, p50)}.")
    else:
        keys.append(f"Tiempo más probable: {fmt_h(p50)} h; llegada hacia las {clock(setup, p50)}.")
    s = sections.copy()
    s["share"] = s.tramo_p50 / s.tramo_p50.sum()
    hard = s.sort_values("tramo_p50", ascending=False).iloc[0]
    keys.append(f"El tramo que más tiempo pide es {hard.Tramo}: unas {fmt_h(hard.tramo_p50)} h "
                f"({hard.km:.1f} km, +{hard.Dmas:.0f} m), el {hard.share * 100:.0f}% de la carrera.")
    mov50 = float(np.median(res.seg_mov_h))
    if res.extrapolated:
        keys.append(f"Tu actividad más larga registrada tiene {cal.max_hours:.1f} h en movimiento y la carrera pide unas "
                    f"{mov50:.1f} h: la fatiga después de {cal.max_hours:.1f} h es una extrapolación.")
    elif course_sum["ele_max"] > 2500:
        keys.append(f"La altitud llega a {course_sum['ele_max']:.0f} m; si vives a baja altitud, es el factor que más "
                    f"incertidumbre añade.")
    if len(scenarios) > 1:
        best = min(scenarios, key=lambda r: np.median(r.finish_h))
        gain = p50 - float(np.median(best.finish_h))
        if gain > 0.15:
            keys.append(f"El escenario \"{best.scenario.label}\" ahorra unas {fmt_h(gain)} h respecto al principal.")
    return keys[:4]


def build_context(athlete, setup, course, course_sum, cal, res, sections, scenarios, activities, validation,
                  nutrition):
    p10, p50, p90 = np.percentile(res.finish_h, [10, 50, 90])
    mov50 = float(np.median(res.seg_mov_h))
    alt = course.alt.values
    L = course.L.values / 1000
    sec_rows = []
    for _, r in sections.iterrows():
        sec_rows.append(dict(
            tramo=r.Tramo, km=f"{r.km:.1f}", dmas=f"{r.Dmas:.0f}", dmenos=f"{r.Dmenos:.0f}",
            altmax=f"{r.alt_max:.0f}", dur=fmt_h(r.tramo_p50),
            p10=clock(setup, r.llegada_p10), p50=clock(setup, r.llegada_p50), p90=clock(setup, r.llegada_p90),
            corte=(clock(setup, r.corte_h) if pd.notna(r.corte_h) and r.corte_h else "—"),
            pcorte=(f"{r.p_corte * 100:.0f}%" if np.isfinite(r.p_corte) else "—"),
            margen=(fmt_h(r.margen_p50) if np.isfinite(r.margen_p50) and r.margen_p50 >= 0
                    else ("−" + fmt_h(-r.margen_p50) if np.isfinite(r.margen_p50) else "—")),
            fc=r.fc_techo))
    nut_rows = []
    tot = dict(h=0.0, cho=0.0, ml_lo=0.0, ml_hi=0.0, na=0.0)
    for _, r in sections.iterrows():
        h = float(r.tramo_p50)
        row = dict(tramo=r.Tramo, h=fmt_h(h), cho=round(h * nutrition["cho"]),
                   liq=f"{round(h * nutrition['ml_lo'], -1):.0f}–{round(h * nutrition['ml_hi'], -1):.0f}",
                   na=int(round(h * nutrition["na"], -1)))
        tot["h"] += h
        tot["cho"] += h * nutrition["cho"]
        tot["ml_lo"] += h * nutrition["ml_lo"]
        tot["ml_hi"] += h * nutrition["ml_hi"]
        tot["na"] += h * nutrition["na"]
        nut_rows.append(row)
    sc_rows = []
    for r in scenarios:
        q = np.percentile(r.finish_h, [10, 50, 90])
        sc_rows.append(dict(label=r.scenario.label, p10=fmt_h(q[0]), p50=fmt_h(q[1]), p90=fmt_h(q[2]),
                            stops=f"{np.median(r.stops) * 100:.0f}%",
                            pc=(f"{r.p_cutoff(setup.cutoff_h) * 100:.0f}%" if setup.cutoff_h else "—")))
    act_rows = []
    for a in activities:
        act_rows.append(dict(name=a["name"], date=a.get("date") or "—", tipo=a.get("tipo", "—"),
                             km=f"{a['km']:.1f}", up=f"{a['up']:.0f}", h=fmt_h(a["hours"]),
                             stop=(f"{a['stop_frac'] * 100:.0f}%" if np.isfinite(a["stop_frac"]) else "—"),
                             used="Sí" if a.get("used", True) else "No",
                             warn="; ".join(a.get("warnings", []))))
    val_rows, val_summary = [], None
    if validation is not None and len(validation):
        for _, v in validation.iterrows():
            val_rows.append(dict(name=v.Actividad, tipo=v.Tipo, real=fmt_h(v.Real_h), pred=fmt_h(v.Pred_p50_h),
                                 rng=f"{fmt_h(v.P10_h)}–{fmt_h(v.P90_h)}", err=f"{v.Error_pct:+.0f}%",
                                 inside="Sí" if v.Dentro_rango else "No"))
        val_summary = dict(mae=float(np.median(np.abs(validation.Error_pct))),
                           cover=int(validation.Dentro_rango.sum()), n=len(validation))
    fat10 = float(np.exp(cal.fit.b * np.log1p(10)) * 100)
    ctx = dict(
        athlete=athlete, race=setup.name, date=setup.start_local.strftime("%d/%m/%Y"),
        start=setup.start_local.strftime("%H:%M"), tz=setup.tz,
        cutoff=(f"{setup.cutoff_h:g} h" if setup.cutoff_h else "Sin corte indicado"),
        generated=dt.datetime.now().strftime("%d/%m/%Y %H:%M"),
        p10=fmt_h(p10), p50=fmt_h(p50), p90=fmt_h(p90), eta=clock(setup, p50),
        eta_range=f"{clock(setup, p10)} – {clock(setup, p90)}",
        pcut=(f"{res.p_cutoff(setup.cutoff_h) * 100:.0f}%" if setup.cutoff_h else "—"),
        mov50=fmt_h(mov50), stops=f"{np.median(res.stops) * 100:.0f}%",
        keys=key_messages(res, sections, course_sum, cal, scenarios),
        course=dict(km=f"{course_sum['km']:.1f}", up=f"{course_sum['up']:,.0f}", down=f"{course_sum['down']:,.0f}",
                    ke=f"{course_sum['km_effort']:.0f}", dens=f"{course_sum['up'] / course_sum['km']:.0f}",
                    emin=f"{course_sum['ele_min']:,.0f}", emax=f"{course_sum['ele_max']:,.0f}",
                    k2500=f"{L[alt > 2500].sum():.1f}", k3000=f"{L[alt > 3000].sum():.1f}",
                    steep_up=f"{L[course.grade.values >= 15].sum():.1f}",
                    steep_dn=f"{L[course.grade.values <= -15].sum():.1f}",
                    night=f"{float((course.L.values * res.dark_mask_med).sum() / 1000):.1f}"),
        sections=sec_rows, nutrition=nut_rows,
        nut_tot=dict(h=fmt_h(tot["h"]), cho=round(tot["cho"]), liq=f"{tot['ml_lo'] / 1000:.1f}–{tot['ml_hi'] / 1000:.1f} L",
                     na=f"{tot['na'] / 1000:.1f} g"),
        nut=nutrition, scenarios=sc_rows, activities=act_rows, validation=val_rows, val_summary=val_summary,
        calib=dict(nseg=f"{cal.fit.n_seg:,}", nact=len(cal.names), nraces=cal.n_races, b=f"{cal.fit.b:.3f}",
                   fat10=f"{fat10:.0f}", sigma=f"{cal.sigma_day * 100:.0f}", maxh=fmt_h(cal.max_hours),
                   v0=f"{np.exp(cal.fit.curve(np.array([0.0]))[0] + cal.level) * 3.6:.1f}",
                   vam15=f"{np.exp(cal.fit.curve(np.array([15.0]))[0] + cal.level) * 3.6 * 150:.0f}"),
        extrapolated=res.extrapolated, alt_threshold=f"{cal.alt_threshold:,.0f}",
        sc=res.scenario, n=f"{len(res.finish_h):,}",
        img_profile=_img(charts.profile(course, res, sections)),
        img_grades=_img(charts.grade_distribution(course)),
        img_curve=_img(charts.speed_curve(cal)),
        img_fatigue=_img(charts.fatigue_curve(cal, mov50)),
        img_finish=_img(charts.finish_distribution(res, setup.cutoff_h)),
    )
    return ctx


def render_html(ctx) -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True)
    return env.get_template("report.html").render(**ctx)


def render_pdf(ctx) -> bytes:
    html = render_html(ctx)
    try:
        from weasyprint import HTML
        return HTML(string=html, base_url=str(TEMPLATES)).write_pdf()
    except Exception as e:  # sin WeasyPrint o sin Pango en el servidor
        return _fallback_pdf(ctx, str(e))


def _fallback_pdf(ctx, why: str) -> bytes:
    """PDF simple con matplotlib si WeasyPrint no está disponible."""
    import io
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.08, 0.92, f"{ctx['race']} — {ctx['athlete']['name']}", fontsize=16, color=charts.NAVY, weight="bold")
        lines = [f"Tiempo mediano: {ctx['p50']} h  (P10–P90: {ctx['p10']}–{ctx['p90']})",
                 f"Probabilidad de cumplir el corte: {ctx['pcut']}", f"Llegada probable: {ctx['eta']}", ""] + ctx["keys"] + \
                ["", f"(Reporte simplificado: WeasyPrint no disponible: {why[:120]})"]
        for i, l in enumerate(lines):
            fig.text(0.08, 0.86 - i * 0.03, l, fontsize=9, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
        for key in ["img_profile", "img_finish", "img_curve", "img_fatigue"]:
            import base64 as b64
            from PIL import Image
            img = Image.open(io.BytesIO(b64.b64decode(ctx[key].split(",")[1])))
            fig = plt.figure(figsize=(8.27, 11.69))
            ax = fig.add_axes([0.05, 0.35, 0.9, 0.5])
            ax.imshow(img)
            ax.axis("off")
            pdf.savefig(fig)
            plt.close(fig)
    return buf.getvalue()
