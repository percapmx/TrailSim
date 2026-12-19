"""Calibración del perfil personal: curva velocidad-pendiente, fatiga y variabilidad entre días.

Modelo por tramo (log de la velocidad en movimiento):
    log v = f(pendiente) + b * ln(1 + horas_en_movimiento) + u_actividad + log(factor_altitud) + error
f se representa con funciones "sombrero" (lineales a trozos) con penalización de suavidad.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

KNOTS = np.array([-45, -35, -25, -18, -12, -8, -4, 0, 4, 8, 12, 18, 25, 35, 45], float)
ALT_C0 = 0.035  # pérdida de velocidad por cada 1,000 m sobre el umbral (valor central)


def _minetti(i):
    i = np.asarray(i, float)
    return 155.4 * i**5 - 30.4 * i**4 - 43.3 * i**3 + 46.3 * i**2 + 19.5 * i + 3.6


_DOWN = {0: 1.0, -4: 1.08, -8: 1.12, -12: 1.08, -18: 0.97, -25: 0.82, -35: 0.62, -45: 0.45}


def prior_log_rel(g):
    """Curva de referencia (log de la velocidad relativa al plano) para pendientes con pocos datos.

    Subida: costo energético de Minetti et al. (2002). Bajada: atenuada por la técnica en sendero.
    """
    g = np.asarray(g, float)
    up = -np.log(_minetti(np.clip(g, 0, 45) / 100) / _minetti(0.0))
    kd = np.array(sorted(_DOWN))
    down = np.log(np.interp(np.clip(g, -45, 0), kd, [_DOWN[k] for k in kd]))
    return np.where(g >= 0, up, down)


def hat_basis(g: np.ndarray) -> np.ndarray:
    g = np.clip(np.asarray(g, float), KNOTS[0], KNOTS[-1])
    B = np.zeros((len(g), len(KNOTS)))
    for k in range(len(KNOTS)):
        if k > 0:
            lo, c = KNOTS[k - 1], KNOTS[k]
            m = (g >= lo) & (g <= c)
            B[m, k] = (g[m] - lo) / (c - lo)
        if k < len(KNOTS) - 1:
            c, hi = KNOTS[k], KNOTS[k + 1]
            m = (g >= c) & (g <= hi)
            B[m, k] = np.maximum(B[m, k], (hi - g[m]) / (hi - c))
    return B


def alt_factor(alt, c=ALT_C0, threshold=1000.0):
    return 1.0 - c * np.maximum(0.0, np.asarray(alt, float) - threshold) / 1000.0


@dataclass
class Fit:
    beta: np.ndarray          # coeficientes de la curva (incluye el nivel medio)
    b: float                  # coeficiente de fatiga (negativo)
    effects: dict             # efecto por actividad (centrado)
    sigma_seg: float
    n_seg: int

    def curve(self, g):
        return hat_basis(g) @ self.beta


@dataclass
class Calibration:
    fit: Fit
    boots: list = field(default_factory=list)
    level: float = 0.0        # nivel esperado para la carrera (ponderando carreras)
    sigma_day: float = 0.06
    max_hours: float = 0.0    # esfuerzo en movimiento más largo observado
    alt_threshold: float = 1000.0
    data: pd.DataFrame | None = None
    names: list = field(default_factory=list)
    level_train: float = 0.0  # nivel en entrenamientos (solo para la validación)
    n_races: int = 0


def _prepare(seg_list: list[pd.DataFrame], names: list[str], alt_threshold: float) -> pd.DataFrame:
    frames = []
    for df, n in zip(seg_list, names):
        d = df.copy()
        d["act"] = n
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    ok = (d.speed.between(0.15, 6.5)) & (d.dt_mov > 15) & (d.grade.abs() <= 45)
    d = d[ok].copy()
    d["h"] = d.t_mov0 + d.dt_mov / 7200.0
    d["y"] = np.log(d.speed) - np.log(alt_factor(d.alt, ALT_C0, alt_threshold))
    d["w"] = d.L / 200.0
    return d


def _solve(d: pd.DataFrame, lam: float = 3.0, iters: int = 4) -> Fit:
    acts = list(dict.fromkeys(d.act))
    B = hat_basis(d.grade.values)
    H = np.log1p(d.h.values)[:, None]
    D = np.zeros((len(d), max(len(acts) - 1, 0)))
    for j, a in enumerate(acts[1:]):
        D[:, j] = (d.act.values == a)
    X = np.hstack([B, H, D])
    y = d.y.values
    w = d.w.values.copy()
    K = B.shape[1]
    # penalización de segunda diferencia sobre la curva
    P = np.zeros((K - 2, X.shape[1]))
    for i in range(K - 2):
        P[i, i:i + 3] = [1, -2, 1]
    # referencia fisiológica donde hay pocos datos (pendientes extremas)
    k0 = int(np.where(KNOTS == 0)[0][0])
    support = (B * w[:, None]).sum(axis=0)
    lam_k = 40.0 / (1.0 + support)
    Q = np.zeros((K, X.shape[1]))
    for i in range(K):
        if i != k0:
            Q[i, i] = 1.0
            Q[i, k0] = -1.0
    Q *= np.sqrt(lam_k)[:, None]
    q = np.sqrt(lam_k) * prior_log_rel(KNOTS)
    for _ in range(iters):
        sw = np.sqrt(w)
        A = np.vstack([X * sw[:, None], np.sqrt(lam) * P, Q])
        rhs = np.concatenate([y * sw, np.zeros(K - 2), q])
        coef, *_ = np.linalg.lstsq(A, rhs, rcond=None)
        r = y - X @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        k = 1.345 * s
        hub = np.where(np.abs(r) <= k, 1.0, k / np.abs(r))   # IRLS de Huber
        w = d.w.values * hub
    beta = coef[:K].copy()
    b = float(np.clip(coef[K], -0.6, 0.0))
    u = np.concatenate([[0.0], coef[K + 1:]])
    um = u.mean()
    beta += um
    effects = {a: float(v - um) for a, v in zip(acts, u)}
    return Fit(beta=beta, b=b, effects=effects, sigma_seg=float(s), n_seg=len(d))


def calibrate(seg_list, names, is_race, alt_threshold=1000.0, n_boot=150, seed=1) -> Calibration:
    d = _prepare(seg_list, names, alt_threshold)
    fit = _solve(d)
    rng = np.random.default_rng(seed)
    acts = list(dict.fromkeys(d.act))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(acts, size=len(acts), replace=True)
        if len(set(pick)) < 2:
            continue
        parts = []
        for i, a in enumerate(pick):
            p = d[d.act == a].copy()
            p["act"] = f"{a}#{i}"
            parts.append(p)
        try:
            boots.append(_solve(pd.concat(parts, ignore_index=True), iters=2))
        except np.linalg.LinAlgError:
            continue
    eff = {n: fit.effects.get(n, 0.0) for n in acts}
    race_names = [n for n, r in zip(names, is_race) if r and n in eff]
    train_names = [n for n, r in zip(names, is_race) if not r and n in eff]
    r_eff = np.array([eff[n] for n in race_names])
    t_eff = np.array([eff[n] for n in train_names])
    all_eff = np.array(list(eff.values()))
    level_race = float(r_eff.mean()) if len(r_eff) else float(all_eff.mean())
    level_train = float(t_eff.mean()) if len(t_eff) else float(all_eff.mean())
    # variabilidad entre días, quitando la diferencia sistemática carrera/entrenamiento
    resid = np.concatenate([r_eff - level_race if len(r_eff) else [], t_eff - level_train if len(t_eff) else []])
    dof = max(len(resid) - (len(r_eff) > 0) - (len(t_eff) > 0), 1)
    sigma_day = float(np.clip(np.sqrt(np.sum(resid ** 2) / dof), 0.04, 0.10))
    level = level_race
    max_h = float(d.groupby("act").h.max().max())
    return Calibration(fit=fit, boots=boots, level=level, sigma_day=sigma_day, max_hours=max_h,
                       alt_threshold=alt_threshold, data=d, names=acts,
                       level_train=level_train, n_races=len(r_eff))
