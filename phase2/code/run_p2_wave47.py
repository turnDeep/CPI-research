#!/usr/bin/env python3
"""第47弾 (P2 第2波): EXP2-0149 / EXP2-0150.

事前固定は PHASE2.md「第47弾の事前固定」セクションに従う。
- EXP2-0149: 2026 mid-year レポート Table 1 (2026年版) の H1 2022-2026 を
  naic_health_aggregates.csv へ追加。2025 mid-year は未取得のため H1 2025 は
  2026年版で代用 (フラグ付き)。2026-2Q Industry Snapshot で照合。
- EXP2-0150: 留保利益率の再構成 relative (SMA 比率の6乗根) と初回値 SEME
  の対応を診断する。合否ゲートなし。
"""
import json
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"

# ---------------------------------------------------------------- EXP2-0149
# 2026 mid-year Table 1 (Financial Summary: June 30, 2026-2022) を第1ページ
# 描画から読み取った値 ($ millions)。出典:
# https://content.naic.org/sites/default/files/health-2026-mid-year-industry-report.pdf
# PDF CreationDate 2026-10-14。
MY2026 = {
    2026: dict(dwp=735785, nep=671899, nii=7563, uw=25096, ni=27655, hme=580656,
                lr=86.0, adm=69168, admr=10.3, cr=96.3, pm=4.1, enr=294,
                ppmpm=385, cpmpm=332, cfo=41686, nco=1151),
    2025: dict(dwp=681883, nep=665668, nii=6893, uw=8906, ni=12153, hme=590373,
                lr=88.6, adm=67373, admr=10.1, cr=98.7, pm=1.8, enr=298,
                ppmpm=380, cpmpm=338, cfo=4963, nco=1156),
    2024: dict(dwp=590021, nep=577368, nii=6914, uw=12123, ni=15821, hme=508201,
                lr=87.1, adm=63434, admr=10.9, cr=97.9, pm=2.7, enr=269,
                ppmpm=364, cpmpm=318, cfo=9082, nco=1147),
    2023: dict(dwp=557138, nep=548107, nii=5916, uw=17649, ni=18425, hme=473189,
                lr=85.6, adm=61921, admr=11.2, cr=96.8, pm=3.3, enr=278,
                ppmpm=333, cpmpm=287, cfo=66974, nco=1179),
    2022: dict(dwp=509645, nep=502910, nii=2966, uw=18625, ni=17210, hme=429818,
                lr=85.0, adm=57168, admr=11.3, cr=96.3, pm=3.4, enr=262,
                ppmpm=321, cpmpm=275, cfo=26334, nco=1163),
}
MY2026_URL = ("https://content.naic.org/sites/default/files/"
              "health-2026-mid-year-industry-report.pdf")
SNAP_URL = "https://content.naic.org/sites/default/files/2026-2q-snapshots.pdf"


def exp0149():
    agg_path = os.path.join(HERE, "p2_naic", "naic_health_aggregates.csv")
    df = pd.read_csv(agg_path)
    n_before = len(df)
    cols = list(df.columns)
    new_rows = []
    for y in sorted(MY2026):
        v = MY2026[y]
        re_ = v["nep"] - v["hme"]
        row = {
            "period": "H1", "year": y, "half": 1, "vintage_report": 2026,
            "direct_written_premium_m": v["dwp"],
            "net_earned_premium_m": v["nep"],
            "net_investment_income_m": v["nii"],
            "underwriting_gain_m": v["uw"], "net_income_m": v["ni"],
            "total_hosp_med_exp_m": v["hme"], "loss_ratio_reported_pct": v["lr"],
            "admin_expenses_m": v["adm"], "admin_expense_ratio_pct": v["admr"],
            "combined_ratio_pct": v["cr"], "profit_margin_pct": v["pm"],
            "enrollment_m": v["enr"], "premium_pmpm": v["ppmpm"],
            "claims_pmpm": v["cpmpm"], "cash_flow_ops_m": v["cfo"],
            "n_companies": v["nco"], "capital_surplus_m": None, "roe_pct": None,
            "net_invested_assets_m": None, "net_admitted_assets_m": None,
            "net_inv_inc_realized_m": None, "investment_yield_pct": None,
            "retained_earnings_m": re_, "re_to_benefits": re_ / v["hme"],
            "re_to_premium": re_ / v["nep"],
            "source_url": MY2026_URL, "retrieved": "2026-11-15",
        }
        new_rows.append({c: row.get(c) for c in cols})
    df2 = pd.concat([df, pd.DataFrame(new_rows, columns=cols)], ignore_index=True)
    df2.to_csv(agg_path, index=False)

    # 照合 (a): 2026年版の 2Q2024・2Q2023 vs 2024年版の既存行
    checks = {}
    for y in (2024, 2023):
        old = df[(df.period == "H1") & (df.year == y)
                 & (df.vintage_report == 2024)].iloc[0]
        new = df2[(df2.period == "H1") & (df2.year == y)
                  & (df2.vintage_report == 2026)].iloc[0]
        same = all(old[c] == new[c] for c in
                   ["net_earned_premium_m", "total_hosp_med_exp_m",
                    "direct_written_premium_m", "underwriting_gain_m",
                    "net_income_m"])
        checks[f"h1_{y}_2024vint_vs_2026vint_identical"] = bool(same)
    # 照合 (b): 2026-2Q スナップショット (テキスト層) の Health Entities 表
    import subprocess
    txt = subprocess.run(["pdftotext", "-layout",
                          os.path.join(HERE, "p2_naic",
                                       "naic_2026_2q_snapshots.pdf"), "-"],
                         capture_output=True, text=True).stdout
    snap_vals = {}
    for line in txt.splitlines():
        if line.strip().startswith("Net Earned Premium"):
            parts = line.split()
            snap_vals["nep_2q2026"] = int(parts[-5].replace("$", "").replace(",", ""))
            snap_vals["nep_2q2025"] = int(parts[-4].replace("$", "").replace(",", ""))
        if line.strip().startswith("Total Hospital & Medical Exp."):
            parts = line.split()
            snap_vals["hme_2q2026"] = int(parts[-5].replace("$", "").replace(",", ""))
            snap_vals["hme_2q2025"] = int(parts[-4].replace("$", "").replace(",", ""))
    checks["snapshot_nep_hme_match_2026_table"] = bool(
        snap_vals.get("nep_2q2026") == 671899
        and snap_vals.get("nep_2q2025") == 665668
        and snap_vals.get("hme_2q2026") == 580656
        and snap_vals.get("hme_2q2025") == 590373)
    checks["snapshot_values"] = snap_vals

    re_ratio = {y: round((MY2026[y]["nep"] - MY2026[y]["hme"]) / MY2026[y]["hme"], 6)
                for y in sorted(MY2026)}
    out = {
        "rows_before": n_before, "rows_after": len(df2),
        "rows_added": len(new_rows),
        "vintage_added": 2026, "years_added": sorted(MY2026),
        "re_to_benefits_2026vint": re_ratio,
        "cross_checks": checks,
        "h1_2025_substitute": ("2025 mid-year レポートは未取得 (URL 候補すべて 404、"
                               "Wayback capture なし、検索でも写しなし)。H1 2025 は "
                               "2026年版の 2Q 2025 列で代用 (後版ビンテージ)。"),
        "source": MY2026_URL, "creation_date": "2026-10-14",
        "snapshot_source": SNAP_URL,
        "snapshot_note": "Industry Snapshots (June 30, 2026)、filings as of 2026-08-18、"
                         "PDF CreationDate 2026-08-19。",
    }
    print("EXP2-0149:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


# ---------------------------------------------------------------- EXP2-0150
# 半期 RE 比率 R(H) = (NEP - HME) / HME。H2 = FY - H1。
# ビンテージ (事前固定): 各更新の origin 時点で公開済みの最新版を用いる。
#   FY2021/FY2022/FY2023 は 2024 annual 版で代用 (2022/2023 annual 版は未取得)。
#   H1 2025 は 2026 mid-year 版で代用 (2025 mid-year 版は未取得)。
#   それ以外は正規ビンテージ (2023 mid-year / 2024 mid-year / 2024 annual /
#   2025 annual)。
# (NEP, HME) in $m.
H1 = {
    # year: (nep, hme, vintage_report)
    2020: (406706, 326101, 2023),
    2021: (444109, 380438, 2023),
    2022: (502910, 429818, 2024),
    2023: (539571, 465662, 2023),   # 2024-04 更新用 (2023年版)
    2024: (577368, 508201, 2024),
    2025: (665668, 590373, 2026),   # ★2026年版で代用
}
H1_2023_V2024 = (548107, 473189, 2024)  # 2024-10 以降の更新用 (2024年版)
FY = {
    # year: (nep, hme, vintage_report)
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


# 更新: (更新月, データ期末 (年, 半期), H1-2023 のビンテージ)
UPDATES = [
    ("2023-10", (2022, 2), 2023),  # 移行措置。2024-04 の SMA_{u-1} の基準のみ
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


def exp0150():
    # SMA と REL
    sma = {}
    for upd, (ey, eh), v23 in UPDATES:
        halves = _halves_ending(ey, eh)
        rs = [half_r(y, h, h1_2023_vintage=v23) for (y, h) in halves]
        sma[upd] = {"halves": [f"{y}-H{h}" for (y, h) in halves],
                    "r_values": [round(r, 6) for r in rs],
                    "sma": float(np.mean(rs))}
    rel = {}
    ups = [u[0] for u in UPDATES]
    for i in range(1, len(ups)):
        u, prev = ups[i], ups[i - 1]
        rel[u] = sma[u]["sma"] / sma[prev]["sma"]
    # 月次再構成前月比
    recon = {}
    for u in ups[1:]:
        m = rel[u] ** (1 / 6) - 1
        start = pd.Timestamp(u + "-01")
        months = pd.date_range(start, periods=6, freq="MS")
        for mo in months:
            recon[mo] = {"update": u, "rel": rel[u], "m_pct": m * 100}

    # 正解: firstrel_items.csv の fr_health (CUUR0000SEME NSA、初回値代用)
    fr = pd.read_csv(os.path.join(HERE, "firstrel_items.csv"),
                     index_col=0, parse_dates=True)["fr_health"]
    fr = fr / 1.0  # %/月

    # 更新窓ごとの累積比較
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

    # 月次比較 (観測月のみ)
    rows = []
    for mo, info in sorted(recon.items()):
        if mo in fr.index and not pd.isna(fr.loc[mo]):
            rows.append({"month": str(mo.date())[:7], "update": info["update"],
                         "actual": float(fr.loc[mo]), "recon": info["m_pct"]})
    mdf = pd.DataFrame(rows)
    # ナイーブ (ii) 直前更新窓の実績月平均の持続
    prev_mean = {}
    for i, u in enumerate(ups[1:]):
        if i == 0:
            prev_mean[u] = 0.0
        else:
            prev_u = ups[i]  # ups[1:] の直前 (ups[i] は ups[1:] の i-1 番目)
            start = pd.Timestamp(prev_u + "-01")
            prev_mean[u] = float(
                fr.reindex(pd.date_range(start, periods=6, freq="MS")).mean())
    mdf["naive_persist"] = mdf["update"].map(prev_mean)

    def _stats(d, label):
        if len(d) == 0:
            return {"label": label, "n": 0}
        err = d["recon"] - d["actual"]
        err0 = 0.0 - d["actual"]
        errp = d["naive_persist"] - d["actual"]
        return {
            "label": label, "n": int(len(d)),
            "corr": round(float(np.corrcoef(d["recon"], d["actual"])[0, 1]), 4)
                    if len(d) > 2 else None,
            "rmse_recon": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "rmse_naive0": round(float(np.sqrt(np.mean(err0 ** 2))), 4),
            "rmse_naive_persist": round(float(np.sqrt(np.mean(errp ** 2))), 4),
            "bias_recon": round(float(np.mean(err)), 4),
            "mean_actual": round(float(np.mean(d["actual"])), 4),
            "mean_recon": round(float(np.mean(d["recon"])), 4),
        }

    dev_updates = ["2024-04", "2024-10", "2025-04"]
    oos_updates = ["2025-10", "2026-04", "2026-10"]
    stats = {
        "all": _stats(mdf, "all (2024-04〜2026-10, 観測月)"),
        "dev": _stats(mdf[mdf["update"].isin(dev_updates)], "DEV"),
        "oos": _stats(mdf[mdf["update"].isin(oos_updates)], "OOS"),
    }
    out = {
        "sma": {u: {"halves": sma[u]["halves"], "r_values": sma[u]["r_values"],
                    "sma": round(sma[u]["sma"], 6)} for u in ups},
        "rel": {u: round(rel[u], 6) for u in ups[1:]},
        "monthly_m_pct": {u: round((rel[u] ** (1 / 6) - 1) * 100, 4)
                          for u in ups[1:]},
        "windows": windows,
        "monthly_stats": stats,
        "monthly_rows": mdf.round(4).to_dict("records"),
        "notes": [
            "2023-10 は移行措置のため SMA の基準のみ (REL は計算しない)。",
            "H1 2025 は 2026 mid-year 版で代用 (2025 mid-year 未取得)。",
            "FY2021・FY2022・FY2023 は 2024 annual 版で代用 (2022/2023 annual 版は未取得)。",
            "医療給付インフレを掛ける BLS 式の完全形は本波では扱わない (CUSR0000SAM 未整備)。",
        ],
    }
    print("EXP2-0150:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    r149 = exp0149()
    r150 = exp0150()
    res = {"wave": 47, "date": "2026-11-15",
           "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                        "core": "EXP2-0027", "core_oos": 0.1497},
           "exp2_0149": r149, "exp2_0150": r150}
    with open(os.path.join(HERE, "results_p2_wave47.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave47.json", flush=True)


if __name__ == "__main__":
    main()
