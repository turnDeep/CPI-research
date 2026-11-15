#!/usr/bin/env python3
"""第50弾 (2026-11-15): P2 の再構成アプローチ自体の見直し。
論点 (i) SMA の定義・平滑化の読み、(v) 4月/10月更新の非対称性を切り分ける。
診断のみ。ビンテージ・正解・比較方法は第47弾と同一。
H1/FY 表は run_p2_wave47.py から再利用 (同一ビンテージ規則)。
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"

# (NEP, HME) in $m。ビンテージ規則は第47弾と同一。
H1 = {
    2020: (406706, 326101, 2023),
    2021: (444109, 380438, 2023),
    2022: (502910, 429818, 2024),
    2023: (539571, 465662, 2023),   # 2024-04 更新用 (2023年版)
    2024: (577368, 508201, 2024),
    2025: (665668, 590373, 2026),   # ★2026年版で代用
}
H1_2023_V2024 = (548107, 473189, 2024)  # 2024-10 以降の更新用 (2024年版)
FY = {
    2020: (826190, 683646, 2024),
    2021: (898044, 782708, 2024),   # ★2024 annual 版で代用
    2022: (1007592, 869054, 2024),  # ★2024 annual 版で代用
    2023: (1096140, 954616, 2024),  # ★2024 annual 版で代用
    2024: (1160417, 1039844, 2024),
    2025: (1313367, 1194003, 2025),
}

UPDATES = [
    ("2023-10", (2022, 2), 2023),  # 移行措置。SMA の基準のみ
    ("2024-04", (2023, 1), 2023),
    ("2024-10", (2023, 2), 2024),
    ("2025-04", (2024, 1), 2024),
    ("2025-10", (2024, 2), 2024),
    ("2026-04", (2025, 1), 2024),
    ("2026-10", (2025, 2), 2024),
]
DEV_UPDATES = ["2024-04", "2024-10", "2025-04"]
OOS_UPDATES = ["2025-10", "2026-04", "2026-10"]


def _r(nep, hme):
    return (nep - hme) / hme


def half_nep_hme(year, half, v23=2023):
    """半期の (NEP, HME)。half=1 は H1、half=2 は FY-H1。"""
    if half == 1:
        if year == 2023 and v23 == 2024:
            nep, hme, _ = H1_2023_V2024
        else:
            nep, hme, _ = H1[year]
        return nep, hme
    nep_fy, hme_fy, _ = FY[year]
    if year == 2023 and v23 == 2024:
        nep_h1, hme_h1, _ = H1_2023_V2024
    else:
        nep_h1, hme_h1, _ = H1[year]
    return nep_fy - nep_h1, hme_fy - hme_h1


def half_r(year, half, v23=2023):
    nep, hme = half_nep_hme(year, half, v23)
    return _r(nep, hme)


def half_r_prem(year, half, v23=2023):
    nep, hme = half_nep_hme(year, half, v23)
    return (nep - hme) / nep


def ttm_nep_hme(end_year, end_half, v23=2023):
    """半期末までの直近12か月の (NEP, HME)。H1 期末 = 前年 H2 + 当年 H1。"""
    if end_half == 2:
        nep, hme, _ = FY[end_year]
        return nep, hme
    nep_h1, hme_h1 = half_nep_hme(end_year, 1, v23)
    nep_fy, hme_fy, _ = FY[end_year - 1]
    nep_h1_prev, hme_h1_prev = half_nep_hme(end_year - 1, 1, v23)
    return (nep_h1 + nep_fy - nep_h1_prev,
            hme_h1 + hme_fy - hme_h1_prev)


def ttm_r(end_year, end_half, v23=2023):
    nep, hme = ttm_nep_hme(end_year, end_half, v23)
    return _r(nep, hme)


def _halves_ending(end_year, end_half, n=4):
    out = []
    y, h = end_year, end_half
    for _ in range(n):
        out.append((y, h))
        if h == 1:
            y, h = y - 1, 2
        else:
            h = 1
    return out[::-1]


def load_actual():
    fr = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"),
                     index_col=0, parse_dates=True)["fr_health"]
    return fr


def evaluate(rel, fr, label):
    """rel: {更新月: REL}。第47弾と同一の比較表を作る。"""
    ups = [u[0] for u in UPDATES]
    recon = {}
    for u in ups[1:]:
        m = rel[u] ** (1 / 6) - 1
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        for mo in months:
            recon[mo] = {"update": u, "rel": rel[u], "m_pct": m * 100}
    windows = []
    for u in ups[1:]:
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        actual = fr.reindex(months)
        k = int(actual.notna().sum())
        act_cum = float(np.prod(1 + actual.dropna() / 100) - 1) * 100 if k else None
        recon_cum_full = (rel[u] - 1) * 100
        recon_cum_k = (rel[u] ** (k / 6) - 1) * 100 if k else None
        windows.append({
            "update": u, "months": [str(d.date())[:7] for d in months],
            "n_observed": k,
            "actual_cum_pct": None if act_cum is None else round(act_cum, 4),
            "recon_cum_full_pct": round(recon_cum_full, 4),
            "recon_cum_k_pct": None if recon_cum_k is None else round(recon_cum_k, 4),
            "sign_match_full": (None if act_cum is None else
                                bool((act_cum > 0) == (recon_cum_full > 0))),
            "monthly_actual_pct": [None if pd.isna(v) else round(float(v), 4)
                                   for v in actual],
            "monthly_recon_pct": round((rel[u] ** (1 / 6) - 1) * 100, 4),
        })
    rows = []
    for mo, info in sorted(recon.items()):
        if mo in fr.index and not pd.isna(fr.loc[mo]):
            rows.append({"month": str(mo.date())[:7], "update": info["update"],
                         "actual": float(fr.loc[mo]), "recon": info["m_pct"]})
    mdf = pd.DataFrame(rows)
    prev_mean = {}
    for i, u in enumerate(ups[1:]):
        if i == 0:
            prev_mean[u] = 0.0
        else:
            prev_u = ups[i]
            start = pd.Timestamp(prev_u + "-01")
            prev_mean[u] = float(
                fr.reindex(pd.date_range(start, periods=6, freq="MS")).mean())
    mdf["naive_persist"] = mdf["update"].map(prev_mean)

    def _stats(d, lbl):
        if len(d) == 0:
            return {"label": lbl, "n": 0}
        err = d["recon"] - d["actual"]
        err0 = 0.0 - d["actual"]
        errp = d["naive_persist"] - d["actual"]
        return {
            "label": lbl, "n": int(len(d)),
            "corr": round(float(np.corrcoef(d["recon"], d["actual"])[0, 1]), 4)
                    if len(d) > 2 else None,
            "rmse_recon": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "rmse_naive0": round(float(np.sqrt(np.mean(err0 ** 2))), 4),
            "rmse_naive_persist": round(float(np.sqrt(np.mean(errp ** 2))), 4),
            "bias_recon": round(float(np.mean(err)), 4),
            "mean_actual": round(float(np.mean(d["actual"])), 4),
            "mean_recon": round(float(np.mean(d["recon"])), 4),
        }

    stats = {
        "all": _stats(mdf, "all (2024-04〜2026-10, 観測月)"),
        "dev": _stats(mdf[mdf["update"].isin(DEV_UPDATES)], "DEV"),
        "oos": _stats(mdf[mdf["update"].isin(OOS_UPDATES)], "OOS"),
    }
    return {"label": label,
            "rel": {u: round(rel[u], 6) for u in ups[1:]},
            "monthly_m_pct": {u: round((rel[u] ** (1 / 6) - 1) * 100, 4)
                              for u in ups[1:]},
            "windows": windows,
            "monthly_stats": stats}


def exp0155(fr):
    """TTM 読み: SMA は直近4半期末の TTM RE 比率の平均。"""
    sma = {}
    for upd, (ey, eh), v23 in UPDATES:
        ends = _halves_ending(ey, eh, n=4)
        rs = [ttm_r(y, h, v23) for (y, h) in ends]
        sma[upd] = {"endpoints": [f"{y}-H{h}" for (y, h) in ends],
                    "r_ttm_values": [round(r, 6) for r in rs],
                    "sma": float(np.mean(rs))}
    ups = [u[0] for u in UPDATES]
    rel = {ups[i]: sma[ups[i]]["sma"] / sma[ups[i - 1]]["sma"]
           for i in range(1, len(ups))}
    out = evaluate(rel, fr, "EXP2-0155 TTM読み")
    out["sma"] = {u: {"endpoints": sma[u]["endpoints"],
                      "r_ttm_values": sma[u]["r_ttm_values"],
                      "sma": round(sma[u]["sma"], 6)} for u in ups}
    out["notes"] = [
        "R_ttm(E) = (TTM NEP - TTM HME)/TTM HME。H1 期末の TTM は前年 H2 + 当年 H1。",
        "SMA は直近4半期末の R_ttm の単純平均 (2年間の TTM 比率の平均)。",
        "REL は直前更新との比較 (第47弾と同じ sequential の読み)。",
    ]
    return out


def exp0156(fr):
    """(a) 分母=保険料 (b) 平滑化なし TTM 逐次比較 (c) 1年 SMA。"""
    ups = [u[0] for u in UPDATES]
    variants = {}
    # (a) R_prem、SMA 直近4半期
    sma_p = {}
    for upd, (ey, eh), v23 in UPDATES:
        halves = _halves_ending(ey, eh, n=4)
        rs = [half_r_prem(y, h, v23) for (y, h) in halves]
        sma_p[upd] = float(np.mean(rs))
    rel_a = {ups[i]: sma_p[ups[i]] / sma_p[ups[i - 1]]
             for i in range(1, len(ups))}
    variants["a_prem_denominator"] = evaluate(rel_a, fr, "(a) 分母=保険料")
    variants["a_prem_denominator"]["sma"] = {
        u: round(sma_p[u], 6) for u in ups}
    # (b) 平滑化なし: REL = R_ttm(u)/R_ttm(u-1)
    rttm_end = {}
    for upd, (ey, eh), v23 in UPDATES:
        rttm_end[upd] = ttm_r(ey, eh, v23)
    rel_b = {ups[i]: rttm_end[ups[i]] / rttm_end[ups[i - 1]]
             for i in range(1, len(ups))}
    variants["b_no_smoothing_ttm"] = evaluate(rel_b, fr, "(b) 平滑化なし TTM")
    variants["b_no_smoothing_ttm"]["r_ttm_endpoint"] = {
        u: round(rttm_end[u], 6) for u in ups}
    # (c) 1年 SMA: 直近2半期の R の単純平均
    sma_1y = {}
    for upd, (ey, eh), v23 in UPDATES:
        halves = _halves_ending(ey, eh, n=2)
        rs = [half_r(y, h, v23) for (y, h) in halves]
        sma_1y[upd] = float(np.mean(rs))
    rel_c = {ups[i]: sma_1y[ups[i]] / sma_1y[ups[i - 1]]
             for i in range(1, len(ups))}
    variants["c_1y_sma"] = evaluate(rel_c, fr, "(c) 1年SMA")
    variants["c_1y_sma"]["sma"] = {u: round(sma_1y[u], 6) for u in ups}
    return variants


def exp0157(fr):
    """組成分解: 第47弾の SMA 表の再計算・照合と ΔSMA の分解、H1-H2 ギャップ。"""
    # 第47弾の再計算 (照合用)
    sma47 = {}
    for upd, (ey, eh), v23 in UPDATES:
        halves = _halves_ending(ey, eh, n=4)
        rs = [half_r(y, h, v23) for (y, h) in halves]
        sma47[upd] = {"halves": [f"{y}-H{h}" for (y, h) in halves],
                      "r_values": [round(r, 6) for r in rs],
                      "sma": float(np.mean(rs))}
    w47 = json.load(open(os.path.join(HERE, "results_p2_wave47.json")))
    check = {}
    for u in sma47:
        check[u] = {"recomputed_sma": round(sma47[u]["sma"], 6),
                    "wave47_sma": w47["exp2_0150"]["sma"][u]["sma"],
                    "match": abs(sma47[u]["sma"]
                                 - w47["exp2_0150"]["sma"][u]["sma"]) < 1e-6}
    ups = [u[0] for u in UPDATES]
    decomp = []
    for i in range(1, len(ups)):
        u, prev = ups[i], ups[i - 1]
        halves_u = _halves_ending(*UPDATES[i][1], n=4)
        halves_p = _halves_ending(*UPDATES[i - 1][1], n=4)
        new_half = [h for h in halves_u if h not in halves_p][0]
        dropped_half = [h for h in halves_p if h not in halves_u][0]
        v23 = UPDATES[i][2]
        r_new = half_r(*new_half, v23)
        r_drop = half_r(*dropped_half, UPDATES[i - 1][2])
        d_sma = sma47[u]["sma"] - sma47[prev]["sma"]
        decomp.append({
            "update": u,
            "sma_prev": round(sma47[prev]["sma"], 6),
            "sma": round(sma47[u]["sma"], 6),
            "delta_sma": round(d_sma, 6),
            "delta_from_composition": round((r_new - r_drop) / 4, 6),
            "identity_holds": abs(d_sma - (r_new - r_drop) / 4) < 1e-9,
            "added_half": f"{new_half[0]}-H{new_half[1]}",
            "added_r": round(r_new, 6),
            "dropped_half": f"{dropped_half[0]}-H{dropped_half[1]}",
            "dropped_r": round(r_drop, 6),
            "added_minus_dropped_pp": round((r_new - r_drop) * 100, 4),
            "same_type_yoy": None,
        })
    # 同種半期同士の前年比 (水準変化の目安): 追加半期 R と 2年前の同種半期 R
    for d in decomp:
        y, h = int(d["added_half"][:4]), int(d["added_half"][-1])
        v23 = [u for u in UPDATES if u[0] == d["update"]][0][2]
        r_same_2y_ago = half_r(y - 2, h, v23)
        d["same_type_yoy"] = {
            "half_2y_ago": f"{y - 2}-H{h}",
            "r_2y_ago": round(r_same_2y_ago, 6),
            "change_pp": round((d["added_r"] - r_same_2y_ago) * 100, 4),
        }
    # H1-H2 ギャップ
    gaps = []
    for y in range(2021, 2026):
        r_h1 = half_r(y, 1, 2024 if y == 2023 else 2023)
        r_h2 = half_r(y, 2, 2024 if y == 2023 else 2023)
        gaps.append({"year": y, "r_h1": round(r_h1, 6), "r_h2": round(r_h2, 6),
                     "gap_pp": round((r_h1 - r_h2) * 100, 4)})
    return {"sma47_recomputed_check": check,
            "decomposition": decomp,
            "h1_h2_gaps": gaps,
            "notes": [
                "ΔSMA = (R_new - R_dropped)/4 は 4半期 SMA の恒等式。",
                "同種半期の前年比は、追加された半期の水準変化の目安 (診断)。",
                "H1 2023 の R は更新により 2023年版/2024年版を使い分ける (第47弾と同一)。",
            ]}


def main():
    fr = load_actual()
    out = {
        "wave": 50,
        "date": "2026-11-15",
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "exp2_0155": exp0155(fr),
        "exp2_0156": exp0156(fr),
        "exp2_0157": exp0157(fr),
    }
    with open(os.path.join(HERE, "results_p2_wave50.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
