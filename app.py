"""TrailSim · simulador de tiempo de carrera de trail running (app Streamlit)."""
from __future__ import annotations

import datetime as dt
import hashlib
import base64
import io

import gpxpy
import gpxpy.gpx
import numpy as np
import pandas as pd
import streamlit as st

import sys
from pathlib import Path

# La carpeta de la app va primero en la ruta de importación, sin importar cómo se llame el repositorio.
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

try:
    from trailsim_engine import __version__
except ModuleNotFoundError:
    import streamlit as st
    st.error("No encuentro la carpeta **trailsim_engine** junto a app.py. Sube esa carpeta completa al repositorio "
             "(con sus 10 archivos y la subcarpeta templates) y vuelve a desplegar.")
    st.write("Archivos que sí hay junto a app.py:", sorted(p.name for p in APP_DIR.iterdir()))
    st.stop()
from trailsim_engine.course import activity_summary, segments, summarize_course
from trailsim_engine.io import read_file
from trailsim_engine.model import calibrate
from trailsim_engine.report import build_context, fmt_h, render_pdf
from trailsim_engine.simulate import TECH, AidStation, RaceSetup, Scenario, clock, sections_table, simulate
from trailsim_engine.validate import leave_one_out

MIN_ACTIVITIES = 5
TZS = ["America/Mexico_City", "America/Monterrey", "America/Chihuahua", "America/Mazatlan", "America/Hermosillo",
       "America/Tijuana", "America/Cancun", "America/Bogota", "America/Lima", "America/Santiago",
       "America/Argentina/Buenos_Aires", "America/New_York", "America/Denver", "America/Los_Angeles", "Europe/Madrid"]

st.set_page_config(page_title="TrailSim · Simulador de trail", page_icon="⛰", layout="wide")

# ---------- acceso del grupo (opcional) ----------
try:
    pwd = st.secrets.get("APP_PASSWORD", None)
except Exception:  # sin archivo de secretos: acceso libre
    pwd = None
if pwd:
    if not st.session_state.get("auth"):
        st.title("TrailSim")
        p = st.text_input("Contraseña del grupo", type="password")
        if p and p == pwd:
            st.session_state.auth = True
            st.rerun()
        elif p:
            st.error("Contraseña incorrecta.")
        st.stop()


@st.cache_data(show_spinner=False, max_entries=64)
def parse(name: str, data: bytes):
    return read_file(name, data)


@st.cache_data(show_spinner=False, max_entries=64)
def dem_fix(name: str, data: bytes):
    from trailsim_engine.dem import correct_track
    return correct_track(read_file(name, data))


def h(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()[:10]


def parse_aid(text: str) -> tuple[list[AidStation], list[str]]:
    aids, errs = [], []
    for i, line in enumerate(text.strip().splitlines(), 1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.replace(",", ";").split(";")]
        try:
            km = float(parts[0])
        except ValueError:
            errs.append(f"Línea {i}: el primer dato debe ser el km.")
            continue
        name = parts[1] if len(parts) > 1 and parts[1] else f"km {km:g}"
        cut = parts[2] if len(parts) > 2 and parts[2] else None
        aids.append(AidStation(km=km, name=name, cutoff=cut))
    return aids, errs


def course_gpx(tr, course, sections, setup) -> bytes:
    g = gpxpy.gpx.GPX()
    trk = gpxpy.gpx.GPXTrack(name=setup.name)
    seg = gpxpy.gpx.GPXTrackSegment()
    step = max(1, len(tr.lat) // 5000)
    for la, lo, el in zip(tr.lat[::step], tr.lon[::step], tr.ele[::step]):
        seg.points.append(gpxpy.gpx.GPXTrackPoint(la, lo, elevation=float(el)))
    trk.segments.append(seg)
    g.tracks.append(trk)
    for _, r in sections.iterrows():
        km = r.km_fin * 1000
        la, lo = np.interp(km, tr.dist, tr.lat), np.interp(km, tr.dist, tr.lon)
        name = r.Tramo.split("→")[-1].strip()
        g.waypoints.append(gpxpy.gpx.GPXWaypoint(la, lo, name=f"{name} {r.hora_p50}",
                                                 description=f"km {r.km_fin:.1f} · llegada P50 {r.hora_p50}"))
    return g.to_xml().encode()


# ---------- encabezado ----------
st.title("⛰ TrailSim")
st.caption(f"Simulador de tiempo de carrera de trail a partir de tus propias actividades · v{__version__}")
with st.expander("Cómo funciona y qué pasa con tus archivos"):
    st.markdown(
        "- Subes **al menos 5 actividades anteriores** (FIT o GPX con tiempos) y el **GPX de la carrera**.\n"
        "- La app aprende tu velocidad según la pendiente, cuánto bajas con las horas y cuánto te detienes.\n"
        "- Simula miles de carreras posibles y te entrega un **PDF** con el tiempo probable, la probabilidad de "
        "cumplir los cortes, el plan por abastos y la nutrición.\n"
        "- **Privacidad:** los archivos se procesan en memoria durante tu sesión y no se guardan.\n"
        "- **Consejo:** incluye al menos 2 carreras. Los FIT de Garmin dan mejores resultados que los GPX.")

# ---------- barra lateral: atleta ----------
with st.sidebar:
    st.header("Tus datos")
    runner = st.text_input("Nombre", value=st.session_state.get("runner", ""))
    lthr = st.number_input("Umbral de FC (ppm)", 120, 200, 168)
    resid = st.number_input("Altitud donde vives (m)", 0, 4000, 50, step=50,
                            help="Para calcular cuánto te afecta la altitud de la carrera.")
    st.header("Nutrición en carrera")
    cho = st.number_input("Carbohidratos (g/h)", 20, 120, 60, step=5)
    na = st.number_input("Sodio (mg/h)", 0, 1500, 500, step=50)
    ml = st.slider("Líquido (ml/h)", 200, 1200, (450, 700), step=50)
    st.divider()
    st.caption("Los resultados son estimaciones con incertidumbre, no garantías.")

# ---------- paso 1: actividades ----------
st.header("1 · Tus actividades anteriores")
files = st.file_uploader(f"Sube {MIN_ACTIVITIES} o más carreras o tiradas largas (FIT o GPX con tiempos)",
                         type=["fit", "gpx"], accept_multiple_files=True, key="acts")
tracks, rows = [], []
for f in files or []:
    data = f.getvalue()
    try:
        tr = parse(f.name, data)
    except Exception as e:
        st.error(f"No pude leer {f.name}: {e}")
        continue
    if not tr.has_time:
        st.warning(f"{f.name} no tiene tiempos (¿es un recorrido?). No sirve para calibrar.")
        continue
    s = activity_summary(tr)
    tracks.append((f.name, data, tr))
    flagged = any("Altímetro" in w for w in s["warnings"])
    rows.append(dict(Usar=True, Tipo="Entrenamiento",
                     Corregir_altitud=flagged, Archivo=f.name, Fecha=s["date"], km=round(s["km"], 1),
                     D_mas=round(s["up"]), Tiempo=fmt_h(s["hours"]),
                     Detenido=f"{s['stop_frac'] * 100:.0f}%", Avisos=" ".join(s["warnings"])))

edited = None
if rows:
    st.write("Cambia el *Tipo* a **Carrera** en tus competencias: definen tu nivel esperado. "
             "Activa *Corregir altitud* si el altímetro falló (requiere internet).")
    edited = st.data_editor(
        pd.DataFrame(rows), hide_index=True, width="stretch", key="act_table",
        disabled=["Archivo", "Fecha", "km", "D_mas", "Tiempo", "Detenido", "Avisos"],
        column_config={"Tipo": st.column_config.SelectboxColumn(options=["Carrera", "Entrenamiento"]),
                       "Corregir_altitud": st.column_config.CheckboxColumn("Corregir altitud"),
                       "D_mas": st.column_config.NumberColumn("D+ (m)"),
                       "Avisos": st.column_config.TextColumn(width="large")})
    n_used = int(edited.Usar.sum())
    n_races = int(((edited.Tipo == "Carrera") & edited.Usar).sum())
    c1, c2 = st.columns(2)
    c1.metric("Actividades usadas", f"{n_used} de {MIN_ACTIVITIES} mínimas")
    c2.metric("Carreras", n_races)
    if n_used < MIN_ACTIVITIES:
        st.info(f"Faltan {MIN_ACTIVITIES - n_used} actividades para poder simular.")
    if n_races == 0:
        st.warning("Marca al menos una carrera: el nivel esperado se toma de tus carreras.")
    elif n_races == 1:
        st.info("Con una sola carrera la proyección es menos confiable. Lo ideal son 2 o más.")

# ---------- paso 2: carrera ----------
st.header("2 · La carrera")
tfile = st.file_uploader("GPX del recorrido", type=["gpx"], key="target")
target = None
fix_target = False
if tfile:
    try:
        target = parse(tfile.name, tfile.getvalue())
        cs = summarize_course(target)
        m = st.columns(5)
        m[0].metric("Distancia", f"{cs['km']:.1f} km")
        m[1].metric("D+ / D−", f"{cs['up']:,.0f} / {cs['down']:,.0f} m")
        m[2].metric("km-esfuerzo", f"{cs['km_effort']:.0f}")
        m[3].metric("Altitud máx.", f"{cs['ele_max']:,.0f} m")
        m[4].metric("Densidad", f"{cs['up'] / cs['km']:.0f} m/km")
        fix_target = st.checkbox("Corregir la altitud del recorrido con el modelo de terreno", value=False)
    except Exception as e:
        st.error(f"No pude leer el GPX: {e}")
        target = None

c1, c2, c3 = st.columns(3)
race_name = c1.text_input("Nombre de la carrera", value=(tfile.name.rsplit(".", 1)[0] if tfile else ""))
race_date = c2.date_input("Fecha", value=dt.date.today() + dt.timedelta(days=60))
race_time = c3.time_input("Hora de salida", value=dt.time(6, 0), step=dt.timedelta(minutes=15))
c1, c2 = st.columns(2)
tz = c1.selectbox("Zona horaria", TZS)
cutoff = c2.number_input("Tiempo límite (h, 0 = sin corte)", 0.0, 60.0, 0.0, step=0.5)
aid_text = st.text_area("Abastos y cortes (uno por línea: km; nombre; corte HH:MM opcional)",
                        placeholder="12.5; Abasto 1\n27; Abasto 2; 13:30\n45; Abasto 3; 18:00", height=120)
aids, aid_errs = parse_aid(aid_text)
for e in aid_errs:
    st.warning(e)

# ---------- paso 3: escenario ----------
st.header("3 · Escenario")
c1, c2, c3 = st.columns(3)
form = c1.slider("Cambio de forma esperado (%)", -15, 15, 0,
                 help="Positivo si llegarás mejor que en tus carreras de referencia; negativo si peor.")
tech = c2.selectbox("Terreno comparado con tus actividades", list(TECH.keys()), index=1)
rain = c3.slider("Probabilidad de lluvia o lodo (%)", 0, 100, 0, step=5)
c1, c2 = st.columns(2)
stop_mode = c1.radio("Tiempo detenido", ["Como en mis carreras", "Objetivo propio"], horizontal=True)
stop_target = c2.slider("Objetivo de tiempo detenido (%)", 2, 25, 8, disabled=stop_mode != "Objetivo propio")
n_sims = st.select_slider("Número de simulaciones", [2000, 5000, 10000], value=5000)

ready = edited is not None and int(edited.Usar.sum()) >= MIN_ACTIVITIES and \
    int(((edited.Tipo == "Carrera") & edited.Usar).sum()) >= 1 and target is not None
if st.button("Simular", type="primary", disabled=not ready, width="stretch"):
    with st.status("Simulando…", expanded=True) as status:
        sel = edited[edited.Usar].reset_index(drop=True)
        by_name = {n: (d, tr) for n, d, tr in tracks}
        trs, warns = [], []
        for _, r in sel.iterrows():
            data, tr = by_name[r.Archivo]
            if r.Corregir_altitud:
                st.write(f"Corrigiendo la altitud de {r.Archivo}…")
                try:
                    tr = dem_fix(r.Archivo, data)
                except Exception as e:
                    warns.append(f"No se pudo corregir la altitud de {r.Archivo} ({e}); se usó la original.")
            trs.append(tr)
        tgt = target
        if fix_target:
            try:
                tgt = dem_fix(tfile.name, tfile.getvalue())
            except Exception as e:
                warns.append(f"No se pudo corregir la altitud del recorrido ({e}).")
        st.write("Calibrando tu perfil…")
        is_race = [t == "Carrera" for t in sel.Tipo]
        sums = [activity_summary(t) for t in trs]
        segs = [segments(t) for t in trs]
        thr = max(1000.0, resid + 500.0)
        cal = calibrate(segs, [t.name for t in trs], is_race, alt_threshold=thr)
        course = segments(tgt)
        cs = summarize_course(tgt)
        setup = RaceSetup(name=race_name or "Carrera", start_local=dt.datetime.combine(race_date, race_time),
                          tz=tz, cutoff_h=(cutoff or None), aid=aids)
        hist = [s["stop_frac"] for s, r in zip(sums, is_race) if r and np.isfinite(s["stop_frac"])]
        st.write("Corriendo las simulaciones…")
        main = Scenario(label="Principal", form_pct=form, technicality=tech, rain_prob=rain / 100,
                        stop_frac=(stop_target / 100 if stop_mode == "Objetivo propio" else None),
                        hist_stops=hist, n=n_sims)
        res = simulate(course, cal, setup, main)
        alt1 = simulate(course, cal, setup, Scenario(label="Forma actual, paradas como en mis carreras",
                                                     technicality=tech, rain_prob=rain / 100, hist_stops=hist,
                                                     n=min(n_sims, 3000)), seed=11)
        alt2 = simulate(course, cal, setup, Scenario(label="Principal con 6% detenido", form_pct=form,
                                                     technicality=tech, rain_prob=rain / 100, stop_frac=0.06,
                                                     n=min(n_sims, 3000)), seed=12)
        st.write("Validando con tus carreras…")
        val = leave_one_out(trs, segs, sums, is_race, thr, tz, n=1000)
        sections = sections_table(course, res, lthr)
        acts = []
        for s, t in zip(sums, sel.Tipo):
            a = dict(s)
            a["tipo"] = t
            acts.append(a)
        st.write("Armando el PDF…")
        ctx = build_context(dict(name=runner or "Corredor", lthr=lthr), setup, course, cs, cal, res, sections,
                            [res, alt1, alt2], acts, val, dict(cho=cho, na=na, ml_lo=ml[0], ml_hi=ml[1]))
        pdf = render_pdf(ctx)
        st.session_state.out = dict(ctx=ctx, pdf=pdf, sections=sections, setup=setup, res=res,
                                    gpx=course_gpx(tgt, course, sections, setup), warns=warns, val=val)
        status.update(label="Listo", state="complete", expanded=False)

# ---------- resultados ----------
out = st.session_state.get("out")
if out:
    ctx, setup = out["ctx"], out["setup"]
    st.header("Resultado")
    for w in out["warns"]:
        st.warning(w)
    m = st.columns(4)
    m[0].metric("Tiempo más probable", f"{ctx['p50']} h")
    m[1].metric("Rango P10–P90", f"{ctx['p10']} a {ctx['p90']}")
    m[2].metric("Prob. de cumplir el corte", ctx["pcut"])
    m[3].metric("Llegada probable", ctx["eta"])
    for k in ctx["keys"]:
        st.markdown(f"- {k}")
    if ctx["extrapolated"]:
        st.warning("La carrera dura más que tu actividad más larga: la fatiga final es una extrapolación.")
    for key in ("img_profile", "img_finish"):
        st.image(base64.b64decode(ctx[key].split(",", 1)[1]), width="stretch")
    sec = out["sections"]
    show = pd.DataFrame({
        "Tramo": sec.Tramo, "km": sec.km.round(1), "D+": sec.Dmas.round(0), "D−": sec.Dmenos.round(0),
        "Duración": sec.tramo_p50.map(fmt_h),
        "P10": sec.llegada_p10.map(lambda x: clock(setup, x)), "Mediana": sec.hora_p50,
        "P90": sec.llegada_p90.map(lambda x: clock(setup, x)),
        "Prob. corte": sec.p_corte.map(lambda p: f"{p * 100:.0f}%" if np.isfinite(p) else "—"),
        "FC máx.": sec.fc_techo})
    st.dataframe(show, hide_index=True, width="stretch")
    base = (setup.name or "carrera").replace(" ", "_")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Descargar PDF", out["pdf"], file_name=f"TrailSim_{base}.pdf", mime="application/pdf",
                       type="primary", width="stretch")
    c2.download_button("Plan por abastos (CSV)", show.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"TrailSim_{base}_abastos.csv", mime="text/csv", width="stretch")
    c3.download_button("Recorrido con abastos (GPX)", out["gpx"], file_name=f"TrailSim_{base}.gpx",
                       mime="application/gpx+xml", width="stretch")
