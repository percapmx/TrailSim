"""Corrección de altitud con un modelo digital del terreno (Copernicus DEM vía la API de Open-Meteo).

Sirve para actividades con el altímetro descompuesto. Requiere internet; si falla, se deja la altitud original.
"""
from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

from .io import Track

API = "https://api.open-meteo.com/v1/elevation?latitude={lat}&longitude={lon}"


def dem_elevations(lat: np.ndarray, lon: np.ndarray, batch: int = 100, pause: float = 0.25) -> np.ndarray:
    out = []
    for i in range(0, len(lat), batch):
        la = ",".join(f"{v:.5f}" for v in lat[i:i + batch])
        lo = ",".join(f"{v:.5f}" for v in lon[i:i + batch])
        with urllib.request.urlopen(API.format(lat=la, lon=lo), timeout=20) as r:
            out.extend(json.loads(r.read().decode())["elevation"])
        time.sleep(pause)
    return np.array(out, float)


def correct_track(tr: Track, step_m: float = 100.0) -> Track:
    x = np.arange(0.0, tr.dist[-1], step_m)
    x = np.append(x, tr.dist[-1])
    la = np.interp(x, tr.dist, tr.lat)
    lo = np.interp(x, tr.dist, tr.lon)
    z = dem_elevations(la, lo)
    if not np.all(np.isfinite(z)):
        raise ValueError("El modelo de terreno devolvió valores vacíos.")
    tr.ele = np.interp(tr.dist, x, z)
    tr.warnings = [w for w in tr.warnings if "Altímetro" not in w] + ["Altitud corregida con el modelo de terreno (Copernicus, 90 m)."]
    return tr
