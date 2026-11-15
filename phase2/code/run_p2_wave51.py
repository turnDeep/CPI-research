#!/usr/bin/env python3
"""第51弾 (2026-11-15): P2 の (ii)/(iii)/(iv) 切り分け。
事前固定は PHASE2.md「第51弾の事前固定」セクションに従う。診断のみ。
- EXP2-0158: (ii) 2023年10月移行措置の再読み (移行窓 + 2024-04 持ち越し)。
- EXP2-0159: (iii)+(iv) のバウンディング。
- EXP2-0160: (iii)/(iv) データ入手可能性の確認 (別途ブラウザ検索で実施し、
  本スクリプトはプレースホルダを出す。結果は後から JSON へ追記する)。
H1/FY 表・ビンテージ規則は第47弾と同一 (run_p2_wave50.py から import)。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from run_p2_wave50 import (  # noqa: E402
    FY, H1, UPDATES, evaluate, half_r, load_actual, ttm_r, _halves_ending,
)
import run_p2_wave50 as _w50  # noqa: E402

# Alt B の後方延長 (TTM 期末 2020-H1) には FY2019 が必要で、第47/50弾の表には
# ない。p2_naic/naic_health_aggregates.csv (第46弾の取得値) から補う。
# FY2019 は 2024 annual 版、H1 2019 は 2023 mid-year 版で、第47弾の
# ビンテージ規則と同一の選び方。既存の値は一切変えない。
_w50.H1[2019] = (374079, 318456, 2023)
_w50.FY[2019] = (734993, 632412, 2024)
from run_p2_wave49 import (  # noqa: E402
    _mom, _series_from_alfred, fetch_alfred,
)

PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"


def _r(nep, hme):
    return (nep - hme) / hme


def _fy_r(year):
    nep, hme, _ = FY[year]
    return _r(nep, hme)


def _sma_semi(end_year, end_half, v23=2023):
    halves = _halves_ending(end_year, end_half, n=4)
    rs = [half_r(y, h, v23) for (y, h) in halves]
    return float(np.mean(rs)), halves, rs


def _sma_ttm(end_year, end_half, v23=2023):
    ends = _halves_ending(end_year, end_half, n=4)
    rs = [ttm_r(y, h, v23) for (y, h) in ends]
    return float(np.mean(rs)), ends, rs


# ---------------------------------------------------------------- EXP2-0158
def exp0158(fr):
    w47 = json.load(open(os.path.join(HERE, "results_p2_wave47.json")))
    rel47 = w47["exp2_0150"]["rel"]
    sma47 = w47["exp2_0150"]["sma"]

    # 移行窓の実績累積 (2023-10〜2024-03) を再計算・照合
    tw_months = pd.date_range("2023-10-01", periods=6, freq="MS")
    tw_actual = fr.reindex(tw_months)
    assert int(tw_actual.notna().sum()) == 6
    tw_cum = float(np.prod(1 + tw_actual / 100) - 1) * 100

    # 第47弾 SMA の再計算・照合
    sma_202310, _, _ = _sma_semi(2022, 2, 2023)
    sma_202404, _, _ = _sma_semi(2023, 1, 2023)
    sma_check = {
        "2023-10": {"recomputed": round(sma_202310, 6),
                    "wave47": sma47["2023-10"]["sma"],
                    "match": abs(sma_202310 - sma47["2023-10"]["sma"]) < 1e-6},
        "2024-04": {"recomputed": round(sma_202404, 6),
                    "wave47": sma47["2024-04"]["sma"],
                    "match": abs(sma_202404 - sma47["2024-04"]["sma"]) < 1e-6},
    }

    # 対照 C0: 半期 SMA を1更新分だけ後方へ延長
    sma_202210, halves_202210, r_202210 = _sma_semi(2021, 2, 2023)
    rel_c0 = sma_202310 / sma_202210

    # Alt A: 年次 relative
    r_fy2021 = _fy_r(2021)
    r_fy2022 = _fy_r(2022)
    rel_a = r_fy2022 / r_fy2021

    # Alt A': 年次 relative × 医療給付インフレ (完全形。第49弾の式と同一)
    sam = pd.read_csv(os.path.join(HERE, "sam_firstrel.csv"), index_col=0)
    rd = pd.read_csv(os.path.join(HERE, "release_dates2.csv"),
                     index_col=0, dtype=str)

    def _release_date(month):
        row = rd.loc[month]
        v = row["cpi_bls"]
        if pd.isna(v) or v == "":
            v = row["cpi_alfred"]
        return v

    m_re = rel_a ** (1 / 6) - 1
    g_rows = []
    fetch_failures = []
    for mo in tw_months:
        ms = str(mo.date())[:7]
        if ms in sam.index:
            g = float(sam.loc[ms, "mom_nsa_cpimedns_fr"])
            src = "sam_firstrel.csv"
        else:
            vd = _release_date(ms)
            try:
                path = fetch_alfred("CPIMEDNS", vd)
                lv = _series_from_alfred(path)
                g = _mom(lv, ms)
                src = f"ALFRED vintage {vd}"
            except Exception as e:  # noqa: BLE001 - 取得失敗は欠測として記録
                g = None
                src = None
                fetch_failures.append({"month": ms, "vintage_date": vd,
                                       "error": str(e)[:200]})
        g_rows.append({"month": ms, "g_nsa_pct": g, "source": src})
    m_full = []
    for row in g_rows:
        if row["g_nsa_pct"] is None:
            m_full.append(None)
        else:
            m_full.append(((1 + m_re) * (1 + row["g_nsa_pct"] / 100) - 1) * 100)
    cum_a_prime = None
    if all(v is not None for v in m_full):
        cum_a_prime = float(np.prod([1 + v / 100 for v in m_full]) - 1) * 100

    # Alt B: TTM-SMA を1更新分だけ後方へ延長
    sma_ttm_202310, _, _ = _sma_ttm(2022, 2, 2023)
    sma_ttm_202210, ends_202210, r_ttm_202210 = _sma_ttm(2021, 2, 2023)
    rel_b = sma_ttm_202310 / sma_ttm_202210

    transition = {
        "window_months": [str(d.date())[:7] for d in tw_months],
        "actual_cum_pct": round(tw_cum, 4),
        "actual_monthly_pct": [round(float(v), 4) for v in tw_actual],
        "sma_check_wave47": sma_check,
        "control_c0_semi_sma": {
            "sma_2022-10": round(sma_202210, 6),
            "halves_2022-10": [f"{y}-H{h}" for (y, h) in halves_202210],
            "r_values_2022-10": [round(r, 6) for r in r_202210],
            "sma_2023-10": round(sma_202310, 6),
            "rel_2023-10": round(rel_c0, 6),
            "cum_pct": round((rel_c0 - 1) * 100, 4),
            "monthly_m_pct": round((rel_c0 ** (1 / 6) - 1) * 100, 4),
        },
        "alt_a_annual": {
            "r_fy2021": round(r_fy2021, 6),
            "r_fy2022": round(r_fy2022, 6),
            "rel": round(rel_a, 6),
            "cum_pct": round((rel_a - 1) * 100, 4),
            "monthly_m_pct": round((rel_a ** (1 / 6) - 1) * 100, 4),
        },
        "alt_a_prime_annual_x_benefit": {
            "monthly_m_re_pct": round(m_re * 100, 4),
            "g_nsa": g_rows,
            "monthly_m_full_pct": [None if v is None else round(v, 4)
                                   for v in m_full],
            "cum_pct": None if cum_a_prime is None else round(cum_a_prime, 4),
            "fetch_failures": fetch_failures,
        },
        "alt_b_ttm_sma": {
            "sma_ttm_2022-10": round(sma_ttm_202210, 6),
            "endpoints_2022-10": [f"{y}-H{h}" for (y, h) in ends_202210],
            "r_ttm_values_2022-10": [round(r, 6) for r in r_ttm_202210],
            "sma_ttm_2023-10": round(sma_ttm_202310, 6),
            "rel_2023-10": round(rel_b, 6),
            "cum_pct": round((rel_b - 1) * 100, 4),
            "monthly_m_pct": round((rel_b ** (1 / 6) - 1) * 100, 4),
        },
    }

    # 持ち越し: 2024-04 の relative を移行整合的な分母で計算し直す
    d1 = float(np.mean([r_fy2021, r_fy2022]))
    d2 = r_fy2022
    carry = {}
    for label, denom in (("D1_annual_sma", d1), ("D2_annual_ratio", d2)):
        rel_new = sma_202404 / denom
        rel = {u: float(v) for u, v in rel47.items()}
        rel["2024-04"] = rel_new
        ev = evaluate(rel, fr, f"EXP2-0158 carry-forward {label}")
        w202404 = [w for w in ev["windows"] if w["update"] == "2024-04"][0]
        carry[label] = {
            "denominator": round(denom, 6),
            "sma_2024-04": round(sma_202404, 6),
            "rel_2024-04": round(rel_new, 6),
            "rel_2024-04_wave47": rel47["2024-04"],
            "window_2024-04": w202404,
            "monthly_stats": ev["monthly_stats"],
            "sign_flipped_2024-04": bool(w202404["sign_match_full"]),
        }

    out = {
        "label": "EXP2-0158 (ii) 移行措置の再読み",
        "transition_window": transition,
        "carry_forward": carry,
        "notes": [
            "移行窓の実績累積は fr_health (初回値代用) から再計算した複利累積。",
            "C0/A/B は比率のみの再構成 (第47弾と同一の比較軸)。A' のみ第49弾の完全形。",
            "持ち越し D1/D2 は 2024-04 の分母だけを差し替え、他の更新の REL は第47弾の値のまま。",
            "論理的な上限: 移行措置は 2024-04 の分母にしか影響せず、2025-04 の分母 (SMA_2024-10) は移行措置と無関係である。",
            "Alt B の後方延長に必要な FY2019・H1 2019 は p2_naic/naic_health_aggregates.csv (第46弾の取得値) から補った。FY2019 は 2024 annual 版 (NEP 734993、HME 632412)、H1 2019 は 2023 mid-year 版 (NEP 374079、HME 318456) で、第47弾のビンテージ規則と同一の選び方。既存の表の値は変えていない。",
        ],
    }
    print("EXP2-0158:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


# ---------------------------------------------------------------- EXP2-0159
def exp0159(fr):
    w47 = json.load(open(os.path.join(HERE, "results_p2_wave47.json")))
    rel47 = w47["exp2_0150"]["rel"]
    win47 = {w["update"]: w for w in w47["exp2_0150"]["windows"]}
    targets = [
        ("2024-04", rel47["2024-04"], win47["2024-04"]["actual_cum_pct"]),
        ("2025-04", rel47["2025-04"], win47["2025-04"]["actual_cum_pct"]),
    ]
    # 実績累積の再計算・照合
    check = {}
    for upd, main_rel, act_cum in targets:
        months = pd.date_range(pd.Timestamp(upd + "-01"), periods=6, freq="MS")
        act = fr.reindex(months)
        cum = float(np.prod(1 + act.dropna() / 100) - 1) * 100
        check[upd] = {"actual_cum_wave47": act_cum,
                      "actual_cum_recomputed": round(cum, 4),
                      "match": abs(cum - act_cum) < 1e-3}
    weights = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    rows = []
    for upd, main_rel, act_cum in targets:
        actual_rel = 1 + act_cum / 100
        for w in weights:
            rest_rel = (actual_rel / (main_rel ** (1 - w))) ** (1 / w)
            rows.append({
                "update": upd,
                "main_rel": round(main_rel, 6),
                "main_cum_pct": round((main_rel - 1) * 100, 4),
                "actual_cum_pct": act_cum,
                "w_rest": w,
                "required_rest_rel": round(float(rest_rel), 6),
                "required_rest_cum_pct": round(float((rest_rel - 1) * 100), 4),
            })
    # 判定 (事前固定): w=0.20 でいずれかの窓の必要変化率が +10% を超えるか
    w20 = [r for r in rows if r["w_rest"] == 0.20]
    exceeds = any(r["required_rest_cum_pct"] > 10.0 for r in w20)
    out = {
        "label": "EXP2-0159 (iii)+(iv) バウンディング",
        "actual_cum_check": check,
        "rows": rows,
        "judgement_w020": {
            "required_rest_cum_pct": {r["update"]: r["required_rest_cum_pct"]
                                      for r in w20},
            "any_exceeds_10pct": bool(exceeds),
            "verdict": ("(iii)/(iv) 単独説明は棄却 (w=0.20 で必要な rest の"
                        " 6か月変化率が +10% を超える)"
                        if exceeds else
                        "(iii)/(iv) の可能性は残るが未定量化"),
        },
        "notes": [
            "集計 relative = main^(1-w) × rest^w は BLS の集計手順そのものではなく、必要量を見積もるための近似。",
            "確からしさの目安 (第46弾の記録): A&H earned premium 増加率 +7.4% (2024年版)・+8.7% (2025年版、年率・保険料)。CA の全米生保加入シェア約1割、Part D 保険料シェア約7%、LTC 約1〜2%。主計算以外の重みは 15〜20% 程度とみるのが妥当で 30% には届かない。",
        ],
    }
    print("EXP2-0159:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    fr = load_actual()
    out = {
        "wave": 51,
        "date": "2026-11-15",
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "exp2_0158": exp0158(fr),
        "exp2_0159": exp0159(fr),
        "exp2_0160": {"status": "pending_search",
                      "note": "ブラウザ検索で実施し、後から追記する。"},
    }
    with open(os.path.join(HERE, "results_p2_wave51.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave51.json", flush=True)


if __name__ == "__main__":
    main()
