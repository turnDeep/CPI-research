#!/usr/bin/env python3
"""第53弾 (2026-11-15): P2-a 公式式 L_H による全更新窓の再測定。
改訂4の最優先・診断。公式式を定義として固定し、第50弾と同一の入力で
式だけを変更する。移行窓 (2023-10) は公式の移行補正込み。
診断のみ。同時点データでの再現度であり、締切前の予測性能ではない。
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_p2_wave50 as w50

UPDATES = w50.UPDATES  # [("2023-10",(2022,2),2023), ("2024-04",(2023,1),2023), ...]
UPS = [u[0] for u in UPDATES]
DEV_UPDATES = w50.DEV_UPDATES
OOS_UPDATES = w50.OOS_UPDATES


def bls_relative(t4):
    """公式式 L_H = (T_H + T_{H-2}) / (T_{H-1} + T_{H-3})。
    t4 = [T_H, T_{H-1}, T_{H-2}, T_{H-3}] (直近4半期末の TTM 比率、新しい順)。"""
    h, h1, h2, h3 = t4
    return (h + h2) / (h1 + h3)


def transition_relative(previous, current):
    """移行補正 relative ((current+previous)/2)/previous。"""
    return ((current + previous) / 2) / previous


def transition_by_appendix(previous2, previous, current):
    """付録の二通りの導出。transition_relative と一致するはず。"""
    sma_old = (previous2 + previous) / 2
    sma_new = (previous + current) / 2
    smoothed_relative = sma_new / sma_old
    next_smoothed_if_constant = current / sma_new
    correction = (current / previous) / (smoothed_relative * next_smoothed_if_constant)
    return smoothed_relative * correction


def ttm_table():
    """各更新の直近4半期末の TTM 比率 (run_p2_wave50.py から import、転記なし)。"""
    out = {}
    for upd, (ey, eh), v23 in UPDATES:
        ends = w50._halves_ending(ey, eh, n=4)
        rs = [w50.ttm_r(y, h, v23) for (y, h) in ends]
        # ends は古い順。新しい順に並べ替え: [T_H, T_{H-1}, T_{H-2}, T_{H-3}]
        out[upd] = {"endpoints_old_to_new": [f"{y}-H{h}" for (y, h) in ends],
                    "r_ttm_old_to_new": [round(r, 6) for r in rs],
                    "r_ttm_new_to_old": [round(r, 6) for r in rs[::-1]],
                    "sma4": float(np.mean(rs))}
    return out


def load_g():
    """CPIMEDNS 初回値前月比 (%)。第49弾 sam_firstrel.csv と
    第51弾の ALFRED 取得値 (results_p2_wave51.json) から読む。転記しない。"""
    g = {}
    sam = pd.read_csv(os.path.join(HERE, "sam_firstrel.csv"))
    for _, row in sam.iterrows():
        if pd.notna(row["mom_nsa_cpimedns_fr"]):
            g[str(row["month"])] = float(row["mom_nsa_cpimedns_fr"])
    w51 = json.load(open(os.path.join(HERE, "results_p2_wave51.json")))
    for row in w51["exp2_0158"]["transition_window"]["alt_a_prime_annual_x_benefit"]["g_nsa"]:
        m = row["month"]
        if m not in g:
            g[m] = float(row["g_nsa_pct"])
        else:
            assert abs(g[m] - float(row["g_nsa_pct"])) < 1e-9, f"g mismatch {m}"
    return g


def evaluate_windows(rel, fr, label):
    """rel: {更新月: REL} (全7更新)。更新別の6か月累積を主表とする。"""
    windows = []
    recon_monthly = {}
    for u in UPS:
        m = rel[u] ** (1 / 6) - 1
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        for mo in months:
            recon_monthly[mo] = {"update": u, "m_pct": m * 100}
    for u in UPS:
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        actual = fr.reindex(months)
        k = int(actual.notna().sum())
        act_cum = float(np.prod(1 + actual.dropna() / 100) - 1) * 100 if k else None
        windows.append({
            "update": u,
            "months": [str(d.date())[:7] for d in months],
            "n_observed": k,
            "actual_cum_pct": None if act_cum is None else round(act_cum, 4),
            "recon_cum_full_pct": round((rel[u] - 1) * 100, 4),
            "recon_cum_k_pct": None if k == 0 else round((rel[u] ** (k / 6) - 1) * 100, 4),
            "sign_match_full": (None if act_cum is None else
                                bool((act_cum > 0) == ((rel[u] - 1) > 0))),
            "sign_match_k": (None if act_cum is None else
                             bool((act_cum > 0) == ((rel[u] ** (k / 6) - 1) > 0))),
            "monthly_actual_pct": [None if pd.isna(v) else round(float(v), 4)
                                   for v in actual],
            "monthly_recon_pct": round((rel[u] ** (1 / 6) - 1) * 100, 4),
        })
    rows = []
    for mo, info in sorted(recon_monthly.items()):
        if mo in fr.index and not pd.isna(fr.loc[mo]):
            rows.append({"month": str(mo.date())[:7], "update": info["update"],
                         "actual": float(fr.loc[mo]), "recon": info["m_pct"]})
    mdf = pd.DataFrame(rows)
    prev_mean = {}
    for i, u in enumerate(UPS):
        if i == 0:
            prev_mean[u] = 0.0
        else:
            prev_u = UPS[i - 1]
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
        "all35": _stats(mdf, "all (2023-10〜2026-10, 観測35か月)"),
        "all29": _stats(mdf[mdf["update"].isin(UPS[1:])],
                        "all29 (2024-04〜2026-10, 観測29か月・第50弾と同一月集合)"),
        "dev": _stats(mdf[mdf["update"].isin(DEV_UPDATES)], "DEV"),
        "oos": _stats(mdf[mdf["update"].isin(OOS_UPDATES)], "OOS"),
    }
    return {"label": label,
            "rel": {u: round(rel[u], 6) for u in UPS},
            "monthly_m_pct": {u: round((rel[u] ** (1 / 6) - 1) * 100, 4)
                              for u in UPS},
            "windows": windows,
            "monthly_stats": stats}


def exp0164(fr, ttm):
    """P2-a 主表: 公式式 L_H の留保利益のみの再構成。"""
    rel_official = {}
    rel_plain_migration = None
    details = {}
    for upd in UPS:
        rs_new = ttm[upd]["r_ttm_new_to_old"]  # [T_H, T_{H-1}, T_{H-2}, T_{H-3}]
        rel_official[upd] = bls_relative(rs_new)
        details[upd] = {"t4_new_to_old": rs_new,
                        "numerator_T_H_plus_T_H-2": round(rs_new[0] + rs_new[2], 6),
                        "denominator_T_H-1_plus_T_H-3": round(rs_new[1] + rs_new[3], 6),
                        "rel_official": round(rel_official[upd], 6)}
    # 移行窓は公式の移行補正込みの relative を使う。素の L_H は参照として併記。
    r_fy2021 = w50.ttm_r(2021, 2, 2023)
    r_fy2022 = w50.ttm_r(2022, 2, 2023)
    r_fy2020 = w50.ttm_r(2020, 2, 2023)
    rel_plain_migration = rel_official["2023-10"]
    rel_corrected = transition_relative(r_fy2021, r_fy2022)
    rel_corrected_alt = transition_by_appendix(r_fy2020, r_fy2021, r_fy2022)
    rel_official["2023-10"] = rel_corrected
    out = evaluate_windows(rel_official, fr, "EXP2-0164 公式式 L_H (留保利益のみ)")
    out["ttm_table"] = ttm
    out["formula_details"] = details
    out["migration_window"] = {
        "plain_L_H": round(rel_plain_migration, 6),
        "plain_L_H_cum_pct": round((rel_plain_migration - 1) * 100, 4),
        "r_fy2020": round(r_fy2020, 6),
        "r_fy2021": round(r_fy2021, 6),
        "r_fy2022": round(r_fy2022, 6),
        "corrected_relative": round(rel_corrected, 6),
        "corrected_relative_alt_derivation": round(rel_corrected_alt, 6),
        "two_derivations_agree": bool(abs(rel_corrected - rel_corrected_alt) < 1e-12),
        "corrected_cum_pct": round((rel_corrected - 1) * 100, 4),
    }
    # 第50弾の単純平均版との対照 (式だけの変更の効果の分離)。
    w50res = json.load(open(os.path.join(HERE, "results_p2_wave50.json")))
    w50_rel = {u: w50res["exp2_0155"]["rel"][u] for u in UPS[1:]}
    w50_sma = {u: w50res["exp2_0155"]["sma"][u]["sma"] for u in UPS}
    diff = {}
    for u in UPS[1:]:
        diff[u] = {
            "rel_official": round(rel_official[u], 6),
            "rel_wave50_simple_avg": round(w50_rel[u], 6),
            "rel_diff": round(rel_official[u] - w50_rel[u], 6),
            "cum_official_pct": round((rel_official[u] - 1) * 100, 4),
            "cum_wave50_pct": round((w50_rel[u] - 1) * 100, 4),
            "cum_diff_pp": round((rel_official[u] - w50_rel[u]) * 100, 4),
            "sma4_recomputed": round(ttm[u]["sma4"], 6),
            "sma4_wave50_json": w50_sma[u],
            "sma4_match": bool(abs(ttm[u]["sma4"] - w50_sma[u]) < 1e-6),
        }
    out["formula_effect_vs_wave50"] = diff
    out["notes"] = [
        "公式式 L_H=(T_H+T_{H-2})/(T_{H-1}+T_{H-3}) を定義として固定。第50弾と同一の入力で式だけを変更。",
        "移行窓 (2023-10) の主表の relative は移行補正込み ((R_FY2022+R_FY2021)/2)/R_FY2021。素の L_H は参照として併記。",
        "主表は更新別の6か月累積。月次相関・RMSE は補助。診断であり締切前の予測性能ではない。",
    ]
    return out


def exp0165(fr, ttm, rel_official, g):
    """P2-a 完全形: 公式式 L_H × 同時点の医療給付因子 (CPIMEDNS)。"""
    # 月次 m_full を作る (m_RE は窓ごとに一定、g は月ごとに変動)。
    m_full = {}
    for u in UPS:
        m_re = rel_official[u] ** (1 / 6) - 1
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        for mo in months:
            ms = str(mo.date())[:7]
            gv = g.get(ms)
            m_full[mo] = {"update": u, "m_re_pct": m_re * 100,
                          "g_pct": gv,
                          "m_full_pct": None if gv is None else
                          ((1 + m_re) * (1 + gv / 100) - 1) * 100}
    windows = []
    for u in UPS:
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        actual = fr.reindex(months)
        k = int(actual.notna().sum())
        act_cum = float(np.prod(1 + actual.dropna() / 100) - 1) * 100 if k else None
        # 観測月かつ g がある月での複利累積
        vals = [m_full[mo]["m_full_pct"] for mo in months
                if mo in fr.index and not pd.isna(fr.loc[mo])
                and m_full[mo]["m_full_pct"] is not None]
        cum_k = (float(np.prod([1 + v / 100 for v in vals]) - 1) * 100
                 if len(vals) == k and k else None)
        vals_all = [m_full[mo]["m_full_pct"] for mo in months]
        cum_full = (float(np.prod([1 + v / 100 for v in vals_all]) - 1) * 100
                    if all(v is not None for v in vals_all) else None)
        windows.append({
            "update": u,
            "months": [str(d.date())[:7] for d in months],
            "n_observed": k,
            "actual_cum_pct": None if act_cum is None else round(act_cum, 4),
            "recon_cum_full_pct": None if cum_full is None else round(cum_full, 4),
            "recon_cum_k_pct": None if cum_k is None else round(cum_k, 4),
            "sign_match_k": (None if act_cum is None or cum_k is None else
                             bool((act_cum > 0) == (cum_k > 0))),
            "monthly_actual_pct": [None if pd.isna(v) else round(float(v), 4)
                                   for v in actual],
            "monthly_recon_pct": [None if m_full[mo]["m_full_pct"] is None else
                                  round(m_full[mo]["m_full_pct"], 4) for mo in months],
            "monthly_g_pct": [m_full[mo]["g_pct"] for mo in months],
        })
    rows = []
    for mo, info in sorted(m_full.items()):
        if (mo in fr.index and not pd.isna(fr.loc[mo])
                and info["m_full_pct"] is not None):
            rows.append({"month": str(mo.date())[:7], "update": info["update"],
                         "actual": float(fr.loc[mo]), "recon": info["m_full_pct"]})
    mdf = pd.DataFrame(rows)
    prev_mean = {}
    for i, u in enumerate(UPS):
        if i == 0:
            prev_mean[u] = 0.0
        else:
            prev_u = UPS[i - 1]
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
        "all35": _stats(mdf, "all (2023-10〜2026-10, 観測35か月)"),
        "all29": _stats(mdf[mdf["update"].isin(UPS[1:])],
                        "all29 (2024-04〜2026-10, 観測29か月)"),
        "dev": _stats(mdf[mdf["update"].isin(DEV_UPDATES)], "DEV"),
        "oos": _stats(mdf[mdf["update"].isin(OOS_UPDATES)], "OOS"),
    }
    return {"label": "EXP2-0165 完全形 (公式式 L_H × 同時点 CPIMEDNS)",
            "rel_re_only": {u: round(rel_official[u], 6) for u in UPS},
            "windows": windows,
            "monthly_stats": stats,
            "g_source": ("sam_firstrel.csv (mom_nsa_cpimedns_fr) + "
                         "results_p2_wave51.json の ALFRED 取得値 (2023-10〜2024-02)。"
                         "2025-10・2025-11 は CPI 未公表のため g なし。"),
            "notes": [
                "m_full(t)=(1+m_RE(t))×(1+g_nsa(t))-1 (第49弾の式と同一)。",
                "CPIMEDNS は予測対象の医療保険自体を含む医療全体の指数であり、BLS の公式の医療給付因子とは一致しない。",
                "同時点版は診断専用。origin 時点で入手不可のため予測特徴量としての有効性とは混同しない。",
            ]}


def exp0166(fr, ttm, rel_official, g):
    """照合目標の独立検証。(i) 公表された丸め済み入力からの再計算。
    (ii) 自前の NAIC 集計 (TTM 表) からの独立な組み直し。"""
    arith = json.load(open(
        "/home/hatch/workspace/goals/cpi-bot-cpi-research/hidden_files/"
        "wave51_review_bundle/cpi_phase2_wave51_review/arithmetic_results.json"))
    # --- (i) 公表された丸め済み入力 (PHASE2.md 本文の第50弾 SMA 値) ---
    r21, r22, avg4_text = 0.147355, 0.159412, 0.155376
    denom = r21 + r22
    apr_rel_text = (4 * avg4_text - denom) / denom
    eps = 0.0000005
    apr_min = (4 * (avg4_text - eps) - (denom + 2 * eps)) / (denom + 2 * eps)
    apr_max = (4 * (avg4_text + eps) - (denom - 2 * eps)) / (denom - 2 * eps)
    # --- (ii) 自前の TTM 表からの組み直し ---
    rs44 = ttm["2024-04"]["r_ttm_new_to_old"]  # [T_H, T_{H-1}, T_{H-2}, T_{H-3}]
    avg4_own = ttm["2024-04"]["sma4"]
    apr_rel_own = bls_relative(rs44)
    apr_rel_own_via_avg = (4 * avg4_own - denom) / denom
    # 移行窓: (b) 移行補正 + 同じ医療価格代理変数
    trans_rel = transition_relative(r21, r22)
    med_pct = [g[m] for m in ["2023-10", "2023-11", "2023-12",
                              "2024-01", "2024-02", "2024-03"]]
    med_factor = float(np.prod([1 + x / 100 for x in med_pct]))
    corrected_plus_proxy = 100 * (trans_rel * med_factor - 1)
    # 実績側 SEME 水準との照合
    actual_transition_levels = 100 * (142.123 / 133.557 - 1)
    actual_april_levels = 100 * (143.544 / 142.123 - 1)
    # fr_health からの実績累積 (再計算)
    mig_months = pd.date_range("2023-10-01", periods=6, freq="MS")
    actual_transition_fr = float(
        np.prod(1 + fr.reindex(mig_months).dropna() / 100) - 1) * 100
    apr_months = pd.date_range("2024-04-01", periods=6, freq="MS")
    actual_april_fr = float(
        np.prod(1 + fr.reindex(apr_months).dropna() / 100) - 1) * 100
    # BLS 数値例の検証
    bls_ex = bls_relative([14000 / 198000, 13000 / 195000,
                           12000 / 191000, 10000 / 184000])
    trans_ex = transition_by_appendix(0.2, 0.4, 0.25)
    return {
        "label": "EXP2-0166 照合目標の独立検証",
        "unit_checks": {
            "bls_worked_example_relative": round(bls_ex, 12),
            "bls_worked_example_expected": 1.10345705542746,
            "bls_example_match": bool(abs(bls_ex - 1.10345705542746) < 1e-12),
            "transition_appendix_example": round(trans_ex, 12),
            "transition_appendix_expected": 0.8125,
            "transition_example_match": bool(abs(trans_ex - 0.8125) < 1e-12),
        },
        "target_a_apr2024": {
            "published_rounded_inputs": {"R21": r21, "R22": r22,
                                         "avg4_text_PHASE2md": avg4_text},
            "from_text_inputs_relative": round(apr_rel_text, 6),
            "from_text_inputs_sixmonth_pct": round(100 * (apr_rel_text - 1), 4),
            "rounding_bound_sixmonth_pct": [round(100 * (apr_min - 1), 4),
                                            round(100 * (apr_max - 1), 4)],
            "user_target_sixmonth_pct": 2.60,
            "user_arithmetic_results_value": arith["apr2024"]["official_re_only_sixmonth_pct"],
            "text_inputs_reproduce_user_target": bool(
                abs(100 * (apr_rel_text - 1)
                    - arith["apr2024"]["official_re_only_sixmonth_pct"]) < 0.01),
            "own_ttm_table": {"t4_new_to_old": rs44, "avg4_own": round(avg4_own, 6)},
            "from_own_inputs_relative": round(apr_rel_own, 6),
            "from_own_inputs_sixmonth_pct": round(100 * (apr_rel_own - 1), 4),
            "from_own_inputs_via_avg_relative": round(apr_rel_own_via_avg, 6),
            "own_vs_text_avg4_diff": round(avg4_own - avg4_text, 6),
            "text_avg4_matches_own": bool(abs(avg4_own - avg4_text) < 1e-6),
            "actual_sixmonth_pct_fr_health": round(actual_april_fr, 4),
            "actual_sixmonth_pct_levels": round(actual_april_levels, 4),
            "wave50_simple_avg_sixmonth_pct": -2.5851,
        },
        "target_b_migration": {
            "corrected_relative": round(trans_rel, 6),
            "corrected_re_only_sixmonth_pct": round(100 * (trans_rel - 1), 4),
            "medical_proxy_monthly_pct": [round(x, 4) for x in med_pct],
            "medical_proxy_factor": round(med_factor, 6),
            "corrected_plus_proxy_sixmonth_pct": round(corrected_plus_proxy, 4),
            "user_target_sixmonth_pct": 6.2747,
            "user_arithmetic_results_value": arith["transition_oct2023_mar2024"]["corrected_plus_proxy_sixmonth_pct"],
            "reproduces_user_target": bool(
                abs(corrected_plus_proxy
                    - arith["transition_oct2023_mar2024"]["corrected_plus_proxy_sixmonth_pct"]) < 0.01),
            "actual_sixmonth_pct_fr_health": round(actual_transition_fr, 4),
            "actual_sixmonth_pct_levels": round(actual_transition_levels, 4),
            "gap_to_actual_pp": round(corrected_plus_proxy - actual_transition_fr, 4),
            "wave51_annual_plus_proxy_sixmonth_pct": 10.4518,
        },
        "notes": [
            "(i) 公表された丸め済み入力からの再計算はユーザーの算術を再現する。",
            "(ii) 自前の TTM 表からの組み直しは一次データ (NAIC 集計・run_p2_wave50.py) に基づく。",
            "(i) と (ii) が一致しない場合、一次データに整合する (ii) を正とする。",
        ],
    }


def main():
    fr = w50.load_actual()
    ttm = ttm_table()
    # 第50弾 REL の再現確認 (式だけの変更の前提)。
    w50res = json.load(open(os.path.join(HERE, "results_p2_wave50.json")))
    rel50_check = {}
    for u in UPS[1:]:
        rs = ttm[u]["r_ttm_old_to_new"]
        sma = float(np.mean(rs))
        rel50_check[u] = {"recomputed_sma4": round(sma, 6),
                          "json_sma4": w50res["exp2_0155"]["sma"][u]["sma"],
                          "sma_match": bool(abs(sma - w50res["exp2_0155"]["sma"][u]["sma"]) < 1e-6)}
    e164 = exp0164(fr, ttm)
    rel_official = {u: e164["rel"][u] for u in UPS}
    g = load_g()
    e165 = exp0165(fr, ttm, rel_official, g)
    e166 = exp0166(fr, ttm, rel_official, g)
    out = {
        "wave": 53,
        "date": "2026-11-15",
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "wave50_reproduction_check": rel50_check,
        "exp2_0164": e164,
        "exp2_0165": e165,
        "exp2_0166": e166,
    }
    with open(os.path.join(HERE, "results_p2_wave53.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
