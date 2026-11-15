#!/usr/bin/env python3
"""第48弾 (P2 第3波): EXP2-0151.

事前固定は PHASE2.md「第48弾の事前固定」セクションに従う。
- EXP2-0151: 「sequential trailing 12 month relative」の代替の読み。
  REL^alt_u = SMA_u / SMA_{u-2} (同じ更新の1年前のデータ期末の SMA との
  比較)。4月更新は前年 H1 基準、10月更新は前年 FY 基準。SMA の定義と
  ビンテージ系列は第47弾と同一。月次 m^alt_u = REL^alt_u^(1/6)-1 を
  更新月から6か月適用。診断のみ。合否ゲートなし。
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ データ
# 第47弾と同一の (NEP, HME) ($m) とビンテージ規則。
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


def _r(nep, hme):
    return (nep - hme) / hme


def half_r(year, half, h1_2023_vintage=2023):
    """半期 RE 比率。half=1 は H1、half=2 は FY-H1。"""
    if half == 1:
        if year == 2023 and h1_2023_vintage == 2024:
            nep, hme, _ = H1_2023_V2024
        else:
            nep, hme, _ = H1[year]
        return _r(nep, hme)
    nep_fy, hme_fy, _ = FY[year]
    if year == 2023 and h1_2023_vintage == 2024:
        nep_h1, hme_h1, _ = H1_2023_V2024
    else:
        nep_h1, hme_h1, _ = H1[year]
    return _r(nep_fy - nep_h1, hme_fy - hme_h1)


# 更新: (更新月, データ期末 (年, 半期), H1-2023 のビンテージ) — 第47弾と同一。
UPDATES = [
    ("2024-04", (2023, 1), 2023),
    ("2024-10", (2023, 2), 2024),
    ("2025-04", (2024, 1), 2024),
    ("2025-10", (2024, 2), 2024),
    ("2026-04", (2025, 1), 2024),
    ("2026-10", (2025, 2), 2024),
]


def _halves_ending(end_year, end_half):
    """データ期末までの直近4半期 [(年, 半期), ...] (古い順)。"""
    out = []
    y, h = end_year, end_half
    for _ in range(4):
        out.append((y, h))
        if h == 1:
            y, h = y - 1, 2
        else:
            h = 1
    return out[::-1]


def _prev_year_end(ey, eh):
    """データ期末の12か月前 (同じ更新の1年前)。"""
    return (ey - 1, eh)


def sma_for(end_year, end_half, h1_2023_vintage):
    halves = _halves_ending(end_year, end_half)
    rs = [half_r(y, h, h1_2023_vintage=h1_2023_vintage) for (y, h) in halves]
    return {"halves": [f"{y}-H{h}" for (y, h) in halves],
            "r_values": [round(r, 6) for r in rs],
            "sma": float(np.mean(rs))}


def exp0151():
    # SMA_u と SMA_{u-2} (分母は分子と同じ更新 u のビンテージ系列から計算)
    sma_u, sma_prev_year = {}, {}
    for upd, (ey, eh), v23 in UPDATES:
        sma_u[upd] = sma_for(ey, eh, v23)
        py, ph = _prev_year_end(ey, eh)
        sma_prev_year[upd] = sma_for(py, ph, v23)
    rel_alt = {}
    for upd, _, _ in UPDATES:
        rel_alt[upd] = sma_u[upd]["sma"] / sma_prev_year[upd]["sma"]

    # 第47弾の REL (並べ比較用)
    w47 = json.load(open(os.path.join(HERE, "results_p2_wave47.json")))
    rel47 = w47["exp2_0150"]["rel"]

    # 月次再構成前月比
    recon = {}
    for upd, _, _ in UPDATES:
        m = rel_alt[upd] ** (1 / 6) - 1
        start = pd.Timestamp(upd + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        for mo in months:
            recon[mo] = {"update": upd, "rel_alt": rel_alt[upd],
                         "m_pct": m * 100}

    # 正解: firstrel_items.csv の fr_health (CUUR0000SEME NSA、初回値代用)
    fr = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"),
                     index_col=0, parse_dates=True)["fr_health"]

    # 更新窓ごとの累積比較 (第47弾と並べる)
    windows = []
    for upd, _, _ in UPDATES:
        start = pd.Timestamp(upd + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        actual = fr.reindex(months)
        k = int(actual.notna().sum())
        act_cum = float(np.prod(1 + actual.dropna() / 100) - 1) * 100 if k else None
        recon_cum_full = (rel_alt[upd] - 1) * 100
        recon_cum_k = (rel_alt[upd] ** (k / 6) - 1) * 100 if k else None
        rel47_full = (rel47[upd] - 1) * 100
        windows.append({
            "update": upd, "months": [str(d.date())[:7] for d in months],
            "n_observed": k,
            "actual_cum_pct": None if act_cum is None else round(act_cum, 4),
            "recon_alt_cum_full_pct": round(recon_cum_full, 4),
            "recon_alt_cum_k_pct": None if recon_cum_k is None else round(recon_cum_k, 4),
            "recon_w47_cum_full_pct": round(rel47_full, 4),
            "sign_match_alt_full": (None if act_cum is None else
                                    bool((act_cum > 0) == (recon_cum_full > 0))),
            "sign_match_w47_full": (None if act_cum is None else
                                    bool((act_cum > 0) == (rel47_full > 0))),
            "monthly_actual_pct": [None if pd.isna(v) else round(float(v), 4)
                                   for v in actual],
            "monthly_recon_alt_pct": round((rel_alt[upd] ** (1 / 6) - 1) * 100, 4),
            "monthly_recon_w47_pct": round((rel47[upd] ** (1 / 6) - 1) * 100, 4),
        })

    # 月次比較 (観測月のみ)
    rows = []
    for mo, info in sorted(recon.items()):
        if mo in fr.index and not pd.isna(fr.loc[mo]):
            rows.append({"month": str(mo.date())[:7], "update": info["update"],
                         "actual": float(fr.loc[mo]),
                         "recon_alt": info["m_pct"],
                         "recon_w47": round((rel47[info["update"]] ** (1 / 6) - 1) * 100, 4)})
    mdf = pd.DataFrame(rows)
    # ナイーブ (ii) 直前更新窓の実績月平均の持続 (第47弾と同じ定義)
    ups = [u[0] for u in UPDATES]
    prev_mean = {}
    for i, u in enumerate(ups):
        if i == 0:
            prev_mean[u] = 0.0
        else:
            prev_u = ups[i - 1]
            start = pd.Timestamp(prev_u + "-01")
            prev_mean[u] = float(
                fr.reindex(pd.date_range(start, periods=6, freq="MS")).mean())
    mdf["naive_persist"] = mdf["update"].map(prev_mean)

    def _stats(d, label, col):
        if len(d) == 0:
            return {"label": label, "n": 0}
        err = d[col] - d["actual"]
        err0 = 0.0 - d["actual"]
        errp = d["naive_persist"] - d["actual"]
        return {
            "label": label, "n": int(len(d)),
            "corr": round(float(np.corrcoef(d[col], d["actual"])[0, 1]), 4)
                    if len(d) > 2 else None,
            "rmse_recon": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "rmse_naive0": round(float(np.sqrt(np.mean(err0 ** 2))), 4),
            "rmse_naive_persist": round(float(np.sqrt(np.mean(errp ** 2))), 4),
            "bias_recon": round(float(np.mean(err)), 4),
            "mean_actual": round(float(np.mean(d["actual"])), 4),
            "mean_recon": round(float(np.mean(d[col])), 4),
        }

    dev_updates = ["2024-04", "2024-10", "2025-04"]
    oos_updates = ["2025-10", "2026-04", "2026-10"]
    stats_alt = {
        "all": _stats(mdf, "all (2024-04〜2026-10, 観測月)", "recon_alt"),
        "dev": _stats(mdf[mdf["update"].isin(dev_updates)], "DEV", "recon_alt"),
        "oos": _stats(mdf[mdf["update"].isin(oos_updates)], "OOS", "recon_alt"),
    }
    stats_w47 = {
        "all": _stats(mdf, "all (2024-04〜2026-10, 観測月)", "recon_w47"),
        "dev": _stats(mdf[mdf["update"].isin(dev_updates)], "DEV", "recon_w47"),
        "oos": _stats(mdf[mdf["update"].isin(oos_updates)], "OOS", "recon_w47"),
    }
    out = {
        "sma_u": {u: {**sma_u[u], "sma": round(sma_u[u]["sma"], 6)}
                  for u in ups},
        "sma_prev_year": {u: {**sma_prev_year[u], "sma": round(sma_prev_year[u]["sma"], 6)}
                          for u in ups},
        "rel_alt": {u: round(rel_alt[u], 6) for u in ups},
        "rel_w47": {u: round(rel47[u], 6) for u in ups},
        "monthly_m_alt_pct": {u: round((rel_alt[u] ** (1 / 6) - 1) * 100, 4)
                              for u in ups},
        "monthly_m_w47_pct": {u: round((rel47[u] ** (1 / 6) - 1) * 100, 4)
                              for u in ups},
        "windows": windows,
        "monthly_stats_alt": stats_alt,
        "monthly_stats_w47_same_months": stats_w47,
        "monthly_rows": mdf.round(4).to_dict("records"),
        "notes": [
            "分母の SMA_{u-2} は更新 u 時点のビンテージ系列からの測り直しであり、1年前に実際に計算された SMA ではない (診断上の近似)。",
            "H1 2025 は 2026 mid-year 版で代用 (2025 mid-year 未取得)。",
            "FY2021・FY2022・FY2023 は 2024 annual 版で代用 (2022/2023 annual 版は未取得)。",
            "医療給付インフレを掛ける BLS 式の完全形は本波では扱わない (CUSR0000SAM 未整備)。",
        ],
    }
    print("EXP2-0151:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    r151 = exp0151()
    res = {"wave": 48, "date": "2026-11-15",
           "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                        "core": "EXP2-0027", "core_oos": 0.1497},
           "exp2_0151": r151}
    with open(os.path.join(HERE, "results_p2_wave48.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave48.json", flush=True)


if __name__ == "__main__":
    main()
