from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
Geometrija prostora kombinacija — v7 kalibracija Perez/circ

Walk-forward kao v6. Gde align_next ≥ ALIGN_THR:
  skuplja se empirijska masa stvarnog kola → p*.
Kalibracija (grid, seed=39):
  zenith, κ_circ, φ0  da L(zenith)·circ(κ,φ0) najbolje
  korelira sa p* (samo „priroda“, ne niski align).

next: mean_sK (walk) · L_cal · circ_cal
CSV: loto7_4652_k57.csv, seed=39.
Ime: ig_hebbian_v7_perezcal.py
"""

import csv
from itertools import combinations
from math import cos, exp, pi
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
LAMBDA_TEMP = 0.35
K_RLM = 5
EPS_EXC = 0.08
DELTA_C = 1e-3
EPS_OT = 0.08
SINKHORN_ITERS = 80
FOLLOW_THR = 0.25
ALIGN_THR = 0.05
ALPHA_C = 2.0
BETA_S = 0.5
WARMUP = 500
STEP = 50
PEREZ_A = 4.0
PEREZ_B = 0.6
PEREZ_C = 1.2
PEREZ_D = 2.5
CIRC_PERIOD = 39
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4652_k57.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def hebbian_weights(draws: np.ndarray, lam: float = LAMBDA_TEMP) -> np.ndarray:
    W = np.zeros((FRONT_N, FRONT_N), dtype=float)
    for d in draws:
        idx = [int(x) - 1 for x in d.tolist()]
        for a, b in combinations(idx, 2):
            W[a, b] += 1.0
            W[b, a] += 1.0
    for t in range(len(draws) - 1):
        a_idx = [int(x) - 1 for x in draws[t].tolist()]
        b_idx = [int(x) - 1 for x in draws[t + 1].tolist()]
        for a in a_idx:
            for b in b_idx:
                if a == b:
                    continue
                W[a, b] += lam
                W[b, a] += lam
    np.fill_diagonal(W, 0.0)
    return W


def hebbian_add_draw(W, prev, cur, lam=LAMBDA_TEMP):
    idx = [int(x) - 1 for x in cur.tolist()]
    for a, b in combinations(idx, 2):
        W[a, b] += 1.0
        W[b, a] += 1.0
    a_idx = [int(x) - 1 for x in prev.tolist()]
    for a in a_idx:
        for b in idx:
            if a == b:
                continue
            W[a, b] += lam
            W[b, a] += lam
    np.fill_diagonal(W, 0.0)


def energy_distribution(W):
    D = W.copy()
    row = D.sum(axis=1, keepdims=True)
    row = np.where(row < 1e-18, 1.0, row)
    return D / row


def learned_cost(W):
    return 1.0 / (W + DELTA_C)


def sinkhorn(a, b, C):
    K = np.exp(-C / EPS_OT)
    u = np.ones(FRONT_N)
    v = np.ones(FRONT_N)
    for _ in range(SINKHORN_ITERS):
        u = a / np.clip(K @ v, 1e-18, None)
        v = b / np.clip(K.T @ u, 1e-18, None)
    return (u[:, None] * K) * v[None, :]


def net_flow(pi):
    return pi.sum(axis=0) - pi.sum(axis=1)


def excite(s, rng):
    noise = rng.random(FRONT_N) * np.sqrt(np.clip(s, 1e-12, None))
    e = s + noise
    return e / e.sum()


def rlm_walk(D, last, seed=SEED):
    rng = np.random.default_rng(seed)
    s = np.zeros(FRONT_N)
    for x in last.tolist():
        s[int(x) - 1] = 1.0 / FRONT_SELECT
    for _ in range(K_RLM):
        s = s @ D
        s = np.clip(s, 0.0, None)
        s = s / s.sum() if s.sum() > 0 else np.ones(FRONT_N) / FRONT_N
        s = (1.0 - EPS_EXC) * s + EPS_EXC * excite(s, rng)
        s = s / s.sum()
    return s


def follow_score(flow, delta_s):
    a = flow - flow.mean()
    b = delta_s - delta_s.mean()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def cos_align(a, b):
    a = a - a.mean()
    b = b - b.mean()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-18 or nb < 1e-18:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def draw_mass(draw):
    m = np.zeros(FRONT_N)
    for x in draw.tolist():
        m[int(x) - 1] = 1.0 / FRONT_SELECT
    return m


def upgrade_path(C, s_prev, s_k, flow):
    residual = (s_k - s_prev) - flow
    boost = np.maximum(residual, 0.0)
    C2 = C / (1.0 + ALPHA_C * boost[None, :])
    s2 = np.clip(s_k + BETA_S * residual, 0.0, None)
    s2 = s2 / s2.sum() if s2.sum() > 0 else s_k.copy()
    flow2 = net_flow(sinkhorn(s_prev, s2, C2))
    return s2, flow2, follow_score(flow2, s2 - s_prev)


def path_at(W, last, seed):
    D = energy_distribution(W)
    s_prev = draw_mass(last)
    s_k = rlm_walk(D, last, seed=seed)
    C = learned_cost(W)
    flow = net_flow(sinkhorn(s_prev, s_k, C))
    follow = follow_score(flow, s_k - s_prev)
    if follow < FOLLOW_THR:
        s_k, flow, follow = upgrade_path(C, s_prev, s_k, flow)
    return s_k, flow, follow


def perez_luminance(sun, zenith):
    L = np.zeros(FRONT_N)
    for i in range(FRONT_N):
        n = i + 1
        gamma = abs(n - sun) / float(FRONT_N)
        theta = abs(n - zenith) / float(FRONT_N)
        L[i] = (1.0 + PEREZ_C * exp(-PEREZ_A * gamma * gamma)) * (
            1.0 + PEREZ_B * exp(-PEREZ_D * theta * theta)
        )
    return L / L.sum()


def circadian_field(t_index, kappa, phi0):
    phi = 2.0 * pi * (t_index % CIRC_PERIOD) / float(CIRC_PERIOD) + phi0
    circ = np.zeros(FRONT_N)
    for i in range(FRONT_N):
        circ[i] = 1.0 + kappa * cos(phi + 2.0 * pi * i / float(FRONT_N))
    return circ


def calibrate_sky(p_star: np.ndarray, sun: float) -> dict:
    """Grid: zenith, κ, φ0 — max corr(L·circ, p*)."""
    best = {"zenith": 20.0, "kappa": 0.25, "phi0": 0.0, "corr": -1.0}
    zeniths = [13.0, 16.0, 20.0, 24.0, 27.0]
    kappas = [0.10, 0.20, 0.25, 0.35, 0.45]
    phi0s = [0.0, pi / 4, pi / 2, pi, 3 * pi / 2]
    t_ref = SEED  # fiksna faza-referenca
    for z in zeniths:
        L = perez_luminance(sun, z)
        for k in kappas:
            for p0 in phi0s:
                circ = circadian_field(t_ref, k, p0)
                field = L * circ
                field = field / field.sum()
                c = cos_align(field, p_star)
                if c > best["corr"]:
                    best = {"zenith": z, "kappa": k, "phi0": p0, "corr": c}
    return best


def walk_and_calibrate(draws):
    T = len(draws)
    W = hebbian_weights(draws[:WARMUP])
    follows, aligns = [], []
    acc_sk = np.zeros(FRONT_N)
    p_star = np.zeros(FRONT_N)
    n_nat = 0
    n_acc = 0
    t = WARMUP
    while t < T - 1:
        if (t - WARMUP) % STEP == 0:
            last = draws[t - 1]
            actual = draws[t]
            s_k, flow, follow = path_at(W, last, seed=SEED + t)
            al = cos_align(s_k, draw_mass(actual))
            follows.append(follow)
            aligns.append(al)
            w = max(al, 0.0) + 0.05
            acc_sk += w * s_k
            n_acc += 1
            if al >= ALIGN_THR:
                p_star += draw_mass(actual)
                n_nat += 1
        hebbian_add_draw(W, draws[t - 1], draws[t])
        t += 1

    follows = np.array(follows)
    aligns = np.array(aligns)
    mean_sk = acc_sk / acc_sk.sum() if acc_sk.sum() > 0 else np.ones(FRONT_N) / FRONT_N
    if p_star.sum() > 0:
        p_star = p_star / p_star.sum()
    else:
        p_star = np.ones(FRONT_N) / FRONT_N

    sun = float(np.mean(draws[-1]))
    cal = calibrate_sky(p_star, sun)
    return {
        "n_eval": len(follows),
        "n_nature": n_nat,
        "mean_follow_cos": float(follows.mean()) if len(follows) else 0.0,
        "mean_align_next": float(aligns.mean()) if len(aligns) else 0.0,
        "frac_follows_nature": float(np.mean(follows >= FOLLOW_THR)) if len(follows) else 0.0,
        "mean_sk": mean_sk,
        "p_star": p_star,
        "cal": cal,
        "sun": sun,
    }


def number_scores(mean_sk, L, circ, ban):
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        if n in ban:
            out[n] = -1e18
        else:
            out[n] = float(mean_sk[i] * L[i] * circ[i])
    return out


def _combo_fit(combo, score, target_sum, pos_means, target_odd, ban):
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(draws, score, ban):
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))
    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))
    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_v7(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    st = walk_and_calibrate(draws)
    cal = st["cal"]
    last = draws[-1]
    ban = set(int(x) for x in last.tolist())
    L = perez_luminance(st["sun"], cal["zenith"])
    circ = circadian_field(len(draws) - 1, cal["kappa"], cal["phi0"])
    score = number_scores(st["mean_sk"], L, circ, ban)
    combo = predict_next(draws, score, ban)

    print(f"CSV: {csv_path.name}")
    print(
        f"Kola: {len(draws)} | seed={SEED} | ALIGN_THR={ALIGN_THR} | ig_hebbian_v7"
    )
    print(f"last: {last.tolist()}")
    print()
    print("=== walk / nature ===")
    print(
        {
            "n_eval": st["n_eval"],
            "n_nature": st["n_nature"],
            "mean_follow_cos": round(st["mean_follow_cos"], 4),
            "mean_align_next": round(st["mean_align_next"], 4),
        }
    )
    print()
    print("=== kalibracija Perez/circ ===")
    print(
        {
            "zenith": cal["zenith"],
            "kappa": cal["kappa"],
            "phi0": round(float(cal["phi0"]), 4),
            "corr_vs_pstar": round(float(cal["corr"]), 4),
            "sun": round(st["sun"], 4),
        }
    )
    print()
    ranked = sorted(
        ((n, float(score[n])) for n in range(1, FRONT_N + 1) if n not in ban),
        key=lambda t: (-t[1], t[0]),
    )
    print("=== top12 skor (mean_sK · L_cal · circ_cal) ===")
    print([(n, round(sc, 6)) for n, sc in ranked[:12]])
    print()
    print("=== next (ig_hebbian_v7) ===")
    print("next:", combo)


if __name__ == "__main__":
    run_v7()



"""
CSV: loto7_4652_k57.csv
Kola: 4652 | seed=39 | ALIGN_THR=0.05 | ig_hebbian_v7
last: [7, 8, 14, 15, 17, 23, 32]

=== walk / nature ===
{'n_eval': 84, 'n_nature': 34, 'mean_follow_cos': 1.0, 'mean_align_next': 0.001}

=== kalibracija Perez/circ ===
{'zenith': 27.0, 'kappa': 0.45, 'phi0': 0.0, 'corr_vs_pstar': 0.1216, 'sun': 16.5714}

=== top12 skor (mean_sK · L_cal · circ_cal) ===
[(26, 0.001064), (24, 0.001009), (28, 0.000997), (25, 0.000979), (29, 0.000968), (30, 0.000929), (27, 0.000926), (31, 0.000916), (22, 0.000906), (21, 0.000856), (33, 0.000835), (34, 0.000774)]

=== next (ig_hebbian_v7) ===
next: [2, 3, 13, 16, 29, 38, 39]
"""



"""
kalibracija Perez/circ iz walk-forward (visok align).

Kalibracija zenith/κ/φ0 iz walk-forward gde je align visok → next.
"""



"""
v7 — kalibracija Perez/circ iz walk-forward
Gde je align_next visok → te tačke uče parametre „neba“ (sunce/zenit/κ). Gde je nizak → ne dira. Zatim next sa kalibrisanim poljem.

To je: prati prirodu → uči; odstupa → ne nameće.
"""
