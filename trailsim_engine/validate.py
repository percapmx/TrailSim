"""Validación dejando una actividad fuera: se predice cada actividad larga sin usarla para calibrar."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .model import calibrate
from .simulate import RaceSetup, Scenario, simulate


def leave_one_out(tracks, seg_list, summaries, is_race, alt_threshold, tz, min_hours=3.0, n=1500):
    rows = []
    idx_all = list(range(len(tracks)))
    only_races = sum(is_race) >= 2   # se valida lo que el simulador predice: carreras
    for i in idx_all:
        s = summaries[i]
        if not (s["hours"] >= min_hours) or tracks[i].start_utc is None:
            continue
        if only_races and not is_race[i]:
            continue
        rest = [k for k in idx_all if k != i]
        if len(rest) < 3:
            continue
        cal = calibrate([seg_list[k] for k in rest], [tracks[k].name for k in rest],
                        [is_race[k] for k in rest], alt_threshold=alt_threshold, n_boot=40)
        stops = [summaries[k]["stop_frac"] for k in rest if is_race[k] and np.isfinite(summaries[k]["stop_frac"])]
        if not stops:
            stops = [summaries[k]["stop_frac"] for k in rest if np.isfinite(summaries[k]["stop_frac"]) and summaries[k]["stop_frac"] < 0.25]
        start_local = tracks[i].start_utc.astimezone(ZoneInfo(tz)).replace(tzinfo=None)
        setup = RaceSetup(name=tracks[i].name, start_local=start_local, tz=tz)
        sc = Scenario(hist_stops=stops, n=n)
        course = seg_list[i][["x0", "x1", "L", "grade", "up", "down", "alt", "lat", "lon"]]
        lvl = cal.level if is_race[i] else cal.level_train
        res = simulate(course, cal, setup, sc, seed=100 + i, level=lvl)
        p10, p50, p90 = np.percentile(res.finish_h, [10, 50, 90])
        mov50 = float(np.median(res.seg_mov_h))
        rows.append(dict(Actividad=tracks[i].name, Tipo='Carrera' if is_race[i] else 'Entrenamiento', Real_h=s["hours"], Pred_p50_h=p50, P10_h=p10, P90_h=p90,
                         Error_pct=(p50 - s["hours"]) / s["hours"] * 100,
                         Dentro_rango=bool(p10 <= s["hours"] <= p90),
                         Mov_real_h=s["moving_h"], Mov_pred_h=mov50,
                         Error_mov_pct=(mov50 - s["moving_h"]) / s["moving_h"] * 100))
    return pd.DataFrame(rows)
