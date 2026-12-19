"""Simulación de Monte Carlo del tiempo de carrera, tramo por tramo."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .model import Calibration, hat_basis

TECH = {"Menos técnico que mis actividades": -0.03, "Similar": 0.0,
        "Más técnico": 0.05, "Mucho más técnico": 0.10}


@dataclass
class AidStation:
    km: float
    name: str
    cutoff: str | None = None   # "HH:MM" hora de reloj, o None


@dataclass
class RaceSetup:
    name: str
    start_local: dt.datetime     # hora local de salida (sin zona)
    tz: str = "America/Mexico_City"
    cutoff_h: float | None = None
    aid: list = field(default_factory=list)


@dataclass
class Scenario:
    label: str = "Escenario principal"
    form_pct: float = 0.0        # mejora (+) o pérdida (-) de forma esperada, en %
    form_sd: float = 2.5
    stop_frac: float | None = None   # None = usar el historial
    hist_stops: list = field(default_factory=list)
    technicality: str = "Similar"
    rain_prob: float = 0.0
    night_pen: tuple = (0.03, 0.10)
    alt_c: tuple = (0.03, 0.06)   # pérdida por 1,000 m sobre el umbral (residente a baja altitud)
    n: int = 5000


@dataclass
class SimResult:
    finish_h: np.ndarray
    seg_end_h: np.ndarray        # (n, nseg) tiempo transcurrido al final de cada tramo
    seg_mov_h: np.ndarray        # (n,) tiempo en movimiento total
    stops: np.ndarray
    seg_km: np.ndarray
    dark_mask_med: np.ndarray    # tramos de noche en el escenario mediano
    dark_intervals: list
    extrapolated: bool
    setup: RaceSetup
    scenario: Scenario

    def pct(self, q):
        return np.percentile(self.finish_h, q)

    def p_cutoff(self, h):
        return float((self.finish_h <= h).mean()) if h else float("nan")

    def arrival(self, km):
        j = int(np.clip(np.searchsorted(self.seg_km, km - 1e-6), 0, len(self.seg_km) - 1))
        return self.seg_end_h[:, j]


def dark_intervals(lat, lon, start_local: dt.datetime, tz: str, days: int = 3):
    """Intervalos de oscuridad (antes del amanecer civil o después del anochecer civil), en horas desde la salida."""
    from astral import Observer
    from astral.sun import sun

    zi = ZoneInfo(tz)
    obs = Observer(latitude=float(lat), longitude=float(lon))
    st = start_local.replace(tzinfo=zi)
    out = []
    for k in range(-1, days):
        d = (st + dt.timedelta(days=k)).date()
        s = sun(obs, date=d, tzinfo=zi)
        s2 = sun(obs, date=d + dt.timedelta(days=1), tzinfo=zi)
        a = (s["dusk"] - st).total_seconds() / 3600
        b = (s2["dawn"] - st).total_seconds() / 3600
        out.append((a, b))
    return out


def _is_dark(te, intervals):
    m = np.zeros_like(te, dtype=bool)
    for a, b in intervals:
        m |= (te >= a) & (te < b)
    return m


def simulate(course: pd.DataFrame, cal: Calibration, setup: RaceSetup, sc: Scenario, seed: int = 7,
             level: float | None = None) -> SimResult:
    rng = np.random.default_rng(seed)
    n = sc.n
    L = course.L.values
    g = course.grade.values
    A = np.maximum(0.0, course.alt.values - cal.alt_threshold) / 1000.0
    nseg = len(L)

    fits = cal.boots if len(cal.boots) >= 20 else [cal.fit]
    pick = rng.integers(0, len(fits), n)
    Bg = hat_basis(g)
    curves = np.array([Bg @ f.beta for f in fits])          # (nfits, nseg)
    bs = np.array([f.b for f in fits])
    C = curves[pick]
    bvec = bs[pick]

    u = rng.normal(0.0, cal.sigma_day, n)
    form = 1.0 + rng.normal(sc.form_pct, sc.form_sd, n) / 100.0
    c_alt = rng.uniform(*sc.alt_c, n)
    tech = 1.0 - (TECH.get(sc.technicality, 0.0) + rng.normal(0, 0.02, n))
    rain = np.where(rng.random(n) < sc.rain_prob, 1.0 - rng.uniform(0.02, 0.06, n), 1.0)
    night = rng.uniform(*sc.night_pen, n)
    if sc.stop_frac is not None:
        s = np.clip(rng.uniform(sc.stop_frac - 0.015, sc.stop_frac + 0.015, n), 0.0, 0.5)
    elif sc.hist_stops:
        hs = np.array(sc.hist_stops, float)
        s = np.clip(rng.choice(hs, n) + rng.normal(0, 0.015, n), 0.0, 0.5)
    else:
        s = np.clip(rng.uniform(0.06, 0.14, n), 0, 0.5)

    lat, lon = course.lat.mean(), course.lon.mean()
    intervals = dark_intervals(lat, lon, setup.start_local, setup.tz)

    base = (cal.level if level is None else level) + u
    mult = form * tech * rain
    tm = np.zeros(n)
    te = np.zeros(n)
    ends = np.empty((n, nseg), dtype=np.float32)
    for j in range(nseg):
        dark = _is_dark(te, intervals)
        v = np.exp(C[:, j] + base + bvec * np.log1p(tm)) * (1 - c_alt * A[j]) * mult * (1 - night * dark)
        v = np.clip(v, 0.12, 6.0)
        dtj = L[j] / v / 3600.0
        tm += dtj
        te += dtj / (1.0 - s)
        ends[:, j] = te
    med_idx = int(np.argsort(te)[n // 2])
    starts_med = np.concatenate([[0.0], ends[med_idx, :-1]])
    return SimResult(finish_h=te, seg_end_h=ends, seg_mov_h=tm, stops=s,
                     seg_km=course.x1.values / 1000.0,
                     dark_mask_med=_is_dark(starts_med, intervals), dark_intervals=intervals,
                     extrapolated=float(np.median(tm)) > cal.max_hours * 1.05,
                     setup=setup, scenario=sc)


def clock(setup: RaceSetup, hours: float) -> str:
    t = setup.start_local + dt.timedelta(hours=float(hours))
    day = (t.date() - setup.start_local.date()).days
    return t.strftime("%H:%M") + (f" (+{day}d)" if day > 0 else "")


def cutoff_hours(setup: RaceSetup, hhmm: str) -> float | None:
    """Convierte un corte en hora de reloj 'HH:MM' a horas desde la salida (asume el primer momento posterior a la salida)."""
    try:
        hh, mm = [int(x) for x in hhmm.strip().split(":")]
    except Exception:
        return None
    t = setup.start_local.replace(hour=hh, minute=mm, second=0, microsecond=0)
    while t <= setup.start_local:
        t += dt.timedelta(days=1)
    return (t - setup.start_local).total_seconds() / 3600


def sections_table(course: pd.DataFrame, res: SimResult, lthr: float) -> pd.DataFrame:
    setup = res.setup
    total_km = course.x1.values[-1] / 1000
    aid = sorted([a for a in setup.aid if 0 < a.km < total_km], key=lambda a: a.km)
    if not aid:
        aid = [AidStation(km=float(k), name=f"km {k}") for k in range(10, int(total_km), 10)]
    marks = [AidStation(0.0, "Salida")] + aid + [AidStation(total_km, "Meta", None)]
    rows = []
    prev = np.zeros(len(res.finish_h))
    t_med_total = float(np.median(res.finish_h))
    for a, b in zip(marks[:-1], marks[1:]):
        m = (course.x0.values / 1000 >= a.km - 1e-6) & (course.x1.values / 1000 <= b.km + 1e-6)
        arr = res.finish_h if b.name == "Meta" else res.arrival(b.km)
        seg_t = arr - prev
        p10, p50, p90 = np.percentile(arr, [10, 50, 90])
        cut = None
        if b.name == "Meta" and setup.cutoff_h:
            cut = setup.cutoff_h
        elif b.cutoff:
            cut = cutoff_hours(setup, b.cutoff)
        steep = course.grade.values[m] >= 8
        frac_climb = float((course.L.values[m] * steep).sum() / max(course.L.values[m].sum(), 1))
        late = float(np.median(prev)) > 0.6 * t_med_total
        if float(np.median(prev)) < 2:
            cap = 0.90
        elif frac_climb > 0.35:
            cap = 0.90 if late else 0.92
        else:
            cap = 0.88
        rows.append(dict(
            Tramo=f"{a.name} → {b.name}", km_ini=a.km, km_fin=b.km, km=b.km - a.km,
            Dmas=float(course.up.values[m].sum()), Dmenos=float(course.down.values[m].sum()),
            alt_max=float(course.alt.values[m].max()) if m.any() else np.nan,
            tramo_p50=float(np.median(seg_t)),
            llegada_p10=p10, llegada_p50=p50, llegada_p90=p90,
            hora_p50=clock(setup, p50),
            corte_h=cut, p_corte=float((arr <= cut).mean()) if cut else np.nan,
            margen_p50=(cut - p50) if cut else np.nan,
            fc_techo=int(round(lthr * cap)),
        ))
        prev = arr
    return pd.DataFrame(rows)
