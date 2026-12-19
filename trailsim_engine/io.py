"""Lectura de archivos FIT y GPX a una estructura común (Track)."""
from __future__ import annotations

import io
import datetime as dt
from dataclasses import dataclass, field

import numpy as np

R_EARTH = 6371000.0
SEMI = 180.0 / 2**31


@dataclass
class Track:
    name: str
    lat: np.ndarray
    lon: np.ndarray
    ele: np.ndarray
    dist: np.ndarray                 # metros acumulados
    t: np.ndarray | None = None      # segundos desde el inicio
    hr: np.ndarray | None = None
    start_utc: dt.datetime | None = None
    source: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def has_time(self) -> bool:
        return self.t is not None and len(self.t) > 1 and self.t[-1] > 0

    @property
    def distance_km(self) -> float:
        return float(self.dist[-1] / 1000) if len(self.dist) else 0.0


def haversine_cum(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    p = np.radians(lat)
    l = np.radians(lon)
    a = np.sin(np.diff(p) / 2) ** 2 + np.cos(p[:-1]) * np.cos(p[1:]) * np.sin(np.diff(l) / 2) ** 2
    d = 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return np.concatenate([[0.0], np.cumsum(d)])


def _finish(name, lat, lon, ele, t, hr, start, dist, source) -> Track:
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    ele = np.asarray(ele, float)
    warnings = []
    if len(lat) < 50:
        raise ValueError(f"{name}: el archivo tiene muy pocos puntos con posición y altitud.")
    if t is not None:
        t = np.asarray(t, float)
        keep = np.concatenate([[True], np.diff(t) > 0])  # quita marcas de tiempo repetidas o hacia atrás
        lat, lon, ele, t = lat[keep], lon[keep], ele[keep], t[keep]
        if hr is not None:
            hr = np.asarray(hr, float)[keep]
        if dist is not None:
            dist = np.asarray(dist, float)[keep]
    geo = haversine_cum(lat, lon)
    if dist is not None and np.all(np.isfinite(dist)) and dist[-1] > 0 and np.all(np.diff(dist) >= -0.5):
        dist = np.maximum.accumulate(np.asarray(dist, float) - dist[0])
    else:
        dist = geo
    if hr is not None:
        hr = np.asarray(hr, float)
        if np.isfinite(hr).sum() < 0.3 * len(hr):
            hr = None
    return Track(name=name, lat=lat, lon=lon, ele=ele, dist=dist, t=t, hr=hr,
                 start_utc=start, source=source, warnings=warnings)


def read_fit(name: str, data: bytes) -> Track:
    import fitparse

    ff = fitparse.FitFile(io.BytesIO(data))
    lat, lon, ele, ts, hr, dist = [], [], [], [], [], []
    for rec in ff.get_messages("record"):
        v = rec.get_values()
        la, lo = v.get("position_lat"), v.get("position_long")
        al = v.get("enhanced_altitude", v.get("altitude"))
        if la is None or lo is None or al is None or v.get("timestamp") is None:
            continue
        lat.append(la * SEMI)
        lon.append(lo * SEMI)
        ele.append(al)
        ts.append(v["timestamp"])
        hr.append(v.get("heart_rate") if v.get("heart_rate") is not None else np.nan)
        dist.append(v.get("distance") if v.get("distance") is not None else np.nan)
    if not ts:
        raise ValueError(f"{name}: el FIT no trae registros con GPS y altitud.")
    start = ts[0].replace(tzinfo=dt.timezone.utc) if ts[0].tzinfo is None else ts[0].astimezone(dt.timezone.utc)
    t = np.array([(x - ts[0]).total_seconds() for x in ts])
    d = np.array(dist, float)
    return _finish(name, lat, lon, ele, t, hr, start, None if np.isnan(d).any() else d, "FIT")


def read_gpx(name: str, data: bytes) -> Track:
    import gpxpy

    g = gpxpy.parse(io.StringIO(data.decode("utf-8", errors="ignore")))
    pts = [p for trk in g.tracks for seg in trk.segments for p in seg.points]
    if not pts:
        pts = [p for r in g.routes for p in r.points]
    pts = [p for p in pts if p.elevation is not None]
    if not pts:
        raise ValueError(f"{name}: el GPX no tiene puntos con altitud.")
    lat = [p.latitude for p in pts]
    lon = [p.longitude for p in pts]
    ele = [p.elevation for p in pts]
    times = [p.time for p in pts]
    hr = []
    for p in pts:
        val = np.nan
        for ext in p.extensions or []:
            for el in ext.iter():
                if el.tag.lower().endswith("hr") and el.text:
                    try:
                        val = float(el.text)
                    except ValueError:
                        pass
        hr.append(val)
    t = start = None
    if all(x is not None for x in times):
        t0 = times[0]
        t = np.array([(x - t0).total_seconds() for x in times])
        start = t0.replace(tzinfo=dt.timezone.utc) if t0.tzinfo is None else t0.astimezone(dt.timezone.utc)
        if t[-1] - t[0] < 60:  # GPX de recorrido con tiempos ficticios
            t = start = None
    return _finish(name, lat, lon, ele, t, hr if t is not None else None, start, None, "GPX")


def read_file(name: str, data: bytes) -> Track:
    low = name.lower()
    if low.endswith(".fit"):
        return read_fit(name, data)
    if low.endswith(".gpx"):
        return read_gpx(name, data)
    raise ValueError(f"{name}: formato no reconocido (usa .fit o .gpx).")
