"""Limpieza de altitud y segmentación de recorridos y actividades."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import Track

STEP = 50.0       # remuestreo del perfil (m)
SEG = 200.0       # longitud de tramo del modelo (m)
HYST = 5.0        # umbral de histéresis para el desnivel (m)
STOP_SPEED = 0.30 # m/s de desplazamiento neto en una ventana de ±30 s: por debajo se considera detenido
STOP_HALF = 30.0


def _median_filter(x: np.ndarray, w: int = 5) -> np.ndarray:
    if len(x) < w:
        return x
    pad = np.pad(x, w // 2, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, w)
    return np.median(win, axis=1)


def hysteresis_gain(e: np.ndarray, thr: float = HYST) -> tuple[float, float]:
    up = dn = 0.0
    ref = e[0]
    for z in e:
        if z - ref >= thr:
            up += z - ref
            ref = z
        elif ref - z >= thr:
            dn += ref - z
            ref = z
    return up, dn


def moving_dt(tr: Track) -> np.ndarray:
    """Segundos en movimiento de cada intervalo entre puntos.

    Se usa el desplazamiento neto en una ventana de ±30 s, no la distancia recorrida:
    así el ruido del GPS estando parado no cuenta como movimiento. El mismo detector
    se usa para calibrar y para simular, por lo que el resultado es coherente.
    """
    t = tr.t
    lat0 = np.radians(np.mean(tr.lat))
    X = np.radians(tr.lon) * 6371000 * np.cos(lat0)
    Y = np.radians(tr.lat) * 6371000
    ia = np.searchsorted(t, t - STOP_HALF)
    ib = np.clip(np.searchsorted(t, t + STOP_HALF), 0, len(t) - 1)
    span = t[ib] - t[ia]
    v = np.divide(np.hypot(X[ib] - X[ia], Y[ib] - Y[ia]), span, out=np.zeros(len(t)), where=span > 0)
    dtt = np.diff(t)
    mv = (v[:-1] >= STOP_SPEED) & (v[1:] >= STOP_SPEED)
    return np.where(mv, dtt, 0.0)


def altimeter_noise(tr: Track) -> float:
    """Percentil 99 del cambio de altitud por segundo (m/s). Valores >1 sugieren altímetro inestable."""
    if not tr.has_time:
        return float("nan")
    dz = np.abs(np.diff(tr.ele)) / np.maximum(np.diff(tr.t), 1)
    return float(np.percentile(dz, 99))


def clean_profile(tr: Track) -> tuple[np.ndarray, np.ndarray]:
    """Perfil remuestreado cada STEP m, con filtro de mediana contra picos."""
    d = tr.dist
    keep = np.concatenate([[True], np.diff(d) > 0.01])
    d, e = d[keep], _median_filter(tr.ele[keep], 7)
    x = np.arange(0.0, d[-1], STEP)
    x = np.append(x, d[-1]) if d[-1] - x[-1] > 1 else x
    return x, np.interp(x, d, e)


def summarize_course(tr: Track) -> dict:
    x, e = clean_profile(tr)
    up, dn = hysteresis_gain(e)
    km = x[-1] / 1000
    return dict(km=km, up=up, down=dn, km_effort=km + up / 100, ele_min=float(e.min()),
                ele_max=float(e.max()), x=x, e=e)


def segments(tr: Track) -> pd.DataFrame:
    """Tramos de ~SEG m con pendiente, altitud y desnivel. Con tiempo, añade velocidad en movimiento."""
    x, e = clean_profile(tr)
    edges = np.arange(0.0, x[-1], SEG)
    if x[-1] - edges[-1] > SEG * 0.4:
        edges = np.append(edges, x[-1])
    else:
        edges[-1] = x[-1]
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a - 1e-6) & (x <= b + 1e-6)
        ea, eb = np.interp(a, x, e), np.interp(b, x, e)
        up, dn = hysteresis_gain(np.concatenate([[ea], e[m], [eb]]), 2.0)
        rows.append(dict(x0=a, x1=b, L=b - a, grade=(eb - ea) / (b - a) * 100, up=up, down=dn,
                         alt=float((ea + eb) / 2)))
    df = pd.DataFrame(rows)
    mid = (df.x0 + df.x1) / 2
    df["lat"] = np.interp(mid, tr.dist, tr.lat)
    df["lon"] = np.interp(mid, tr.dist, tr.lon)

    if tr.has_time:
        t = tr.t
        moving = moving_dt(tr)
        tm = np.concatenate([[0.0], np.cumsum(moving)])
        te = t - t[0]
        dmon = np.maximum.accumulate(tr.dist)
        tm_a = np.interp(df.x0, dmon, tm)
        tm_b = np.interp(df.x1, dmon, tm)
        df["t_mov0"] = tm_a / 3600
        df["dt_mov"] = tm_b - tm_a
        df["t_el0"] = np.interp(df.x0, dmon, te) / 3600
        df["speed"] = np.divide(df.L, df.dt_mov, out=np.full(len(df), np.nan), where=df.dt_mov > 0)
        if tr.hr is not None:
            hr = tr.hr
            df["hr"] = [np.nanmean(hr[(dmon >= a) & (dmon < b)]) if ((dmon >= a) & (dmon < b)).any() else np.nan
                        for a, b in zip(df.x0, df.x1)]
    return df


def activity_summary(tr: Track) -> dict:
    s = summarize_course(tr)
    out = dict(name=tr.name, source=tr.source, km=s["km"], up=s["up"], down=s["down"],
               km_effort=s["km_effort"], ele_max=s["ele_max"], date=None, hours=np.nan,
               moving_h=np.nan, stop_frac=np.nan, warnings=list(tr.warnings))
    if tr.start_utc is not None:
        out["date"] = tr.start_utc.date().isoformat()
    if tr.has_time:
        dtt = np.diff(tr.t)
        mov = moving_dt(tr).sum()
        el = tr.t[-1] - tr.t[0]
        out.update(hours=el / 3600, moving_h=mov / 3600, stop_frac=1 - mov / el if el > 0 else np.nan)
        if dtt.max() > 1800:
            out["warnings"].append("Pausa de más de 30 min: revisa si fue una parada real de carrera.")
        noise = altimeter_noise(tr)
        out["alt_noise"] = noise
        if noise > 1.0 or s["up"] / max(s["km"], 0.1) > 120:
            out["warnings"].append("Altímetro inestable: el desnivel puede estar inflado. Corrige la altitud con el modelo de terreno o excluye la actividad.")
    else:
        out["warnings"].append("Sin tiempos: no sirve para calibrar.")
    return out
