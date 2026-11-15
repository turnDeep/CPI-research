"""50案 住居バッチ (No.1〜10) の診断テスト。
事前固定 (このファイル冒頭に明記し、結果を見て変更しない):
- 項目レベル診断のみ。対象 = fr_shelter (初回公表値)。
- ハーネスは第43/68/69弾と同一: ElasticNet(alpha=0.03, l1_ratio=0.2)、ew60、
  expanding・毎月再学習、最小訓練36か月 (run_p2_wave31.fit_pred_min)。
- B0 特徴量 = 住居自身のラグのみ [sh__lag1, sh__avg3, sh__avg12]。
- B1 = B0 + 各案の特徴量1つ。評価月 = monthly_error_table の in_oos78 かつ
  fr_shelter と B0/B1 予測が揃う月。指標 = 項目 RMSE と paired t (se_B0 - se_B1)。
- 案5・8 の ZORI は現在ビンテージ (zori_metro_us.csv、2026-11-14 取得) で、
  利用可能性は既存 ZORI 波と同じ M-1 構成。→ 診断専用。
- 案7 の空室率は FRED RRVRUSQ156N (現在ビンテージ) を、四半期末から4か月以上
  経過した四半期の値だけ使う保守的整列。→ 診断専用。
- 案9 の NYC ガイドラインは前年6月の決定で事前に知れる値 (先読みではない)。
  台帳: 1年リース、開始月 Oct Y〜Sep Y+1 → 2019:1.5, 2020:0, 2021:1.5
  (前半0%の段階導入あり), 2022:3.25, 2023:3.0, 2024:2.75, 2025:3.0, 2026:0。
  出典: NYC Rent Guidelines Board の order (複数資料で照合、2026-11-16 確認)。
- 被覆率: OOS78 の e27 二乗誤差合計に対する、各案の「区別する状態」の月の
  二乗誤差合計の割合。状態の定義は各案の compute 内に固定。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from run_p2_wave31 import fit_pred_min

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}
MIN_TRAIN = 36
OUT = {}


def lag_feats(s, prefix):
    lag1 = s.shift(1)
    return {f"{prefix}__lag1": lag1,
            f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
            f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean()}


def main():
    met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    met["month"] = pd.to_datetime(met["month"])
    oos = met[met["in_oos78"]].copy()
    sse_total = float((oos["e27"] ** 2).sum())
    oos_months = oos["month"].tolist()
    e27 = oos.set_index("month")["e27"]
    w43base = oos.set_index("month")["w43_shelter_base_pred"]
    fr_oos = oos.set_index("month")["fr_shelter"]
    surprise = fr_oos - w43base  # 住居サプライズ (W43 base 基準)

    fr = pd.read_csv(os.path.join(BASE, "firstrel_items.csv"), index_col=0, parse_dates=True)
    fr.index = pd.to_datetime(fr.index)
    idx = pd.date_range("2011-01-01", "2026-10-01", freq="MS")
    F = pd.DataFrame(index=idx)
    sh = fr["fr_shelter"].reindex(idx)
    F["fr_shelter"] = sh
    for k, v in lag_feats(sh, "sh").items():
        F[k] = v.reindex(idx)

    # --- ZORI levels (全国 + 都市別) ---
    zdf = pd.read_csv(os.path.join(BASE, "zori_metro_us.csv"))
    date_cols = [c for c in zdf.columns if c[0].isdigit()]
    def level_series(row):
        s = pd.Series(pd.to_numeric(row[date_cols].values, errors="coerce"), index=pd.to_datetime(date_cols))
        s.index = s.index.to_period("M").to_timestamp()
        return s
    us_level = level_series(zdf[zdf["RegionName"] == "United States"].iloc[0]).reindex(idx)
    top10 = zdf[zdf["RegionType"] == "msa"].nsmallest(10, "SizeRank")
    agg10 = pd.concat([level_series(r) for _, r in top10.iterrows()], axis=1).mean(axis=1).reindex(idx)
    # 案5: 上位10都市の前月比 (M-1 時点) − 全国の前月比 (M-1 時点)
    mom_agg = agg10.pct_change() * 100
    mom_us = us_level.pct_change() * 100
    F["feat5_spread"] = (mom_agg - mom_us).shift(1).reindex(idx)
    # 案8: M-1 までの6か月平均ペース (年率換算せず月率平均)
    F["feat8_acc6"] = ((us_level.shift(1) / us_level.shift(7) - 1) / 6 * 100).reindex(idx)
    F["zori_mom_l1ref"] = mom_us.shift(1).reindex(idx)  # 参考: 既存 zori__mom_l1 相当

    # --- 案7: Census 空室率 (FRED RRVRUSQ156N、四半期) ---
    vac = pd.read_csv(os.path.join(BASE, "ideas50", "data", "fred_RRVRUSQ156N.csv"))
    vac["observation_date"] = pd.to_datetime(vac["observation_date"])
    vac = pd.to_numeric(vac.set_index("observation_date")["RRVRUSQ156N"], errors="coerce")
    vac_m = pd.Series(index=idx, dtype=float)
    for m in idx:
        # 四半期末 (四半期開始+2か月) から4か月以上経過した最新四半期
        cand = [q for q in vac.index if q + pd.DateOffset(months=2) <= m - pd.DateOffset(months=4)]
        if cand:
            vac_m.loc[m] = vac.loc[max(cand)]
    F["feat7_vac"] = vac_m

    # --- 案9: NYC RGB ガイドライン (1年リース、開始年 Oct 起点) ---
    guide = {2019: 1.5, 2020: 0.0, 2021: 1.5, 2022: 3.25, 2023: 3.0, 2024: 2.75, 2025: 3.0, 2026: 0.0}
    def g(m):
        y = m.year if m.month >= 10 else m.year - 1
        return guide.get(y, np.nan)
    F["feat9_nyc"] = pd.Series([g(m) for m in idx], index=idx)

    B0 = ["sh__lag1", "sh__avg3", "sh__avg12"]
    arms = {"idea5": "feat5_spread", "idea7": "feat7_vac", "idea8": "feat8_acc6", "idea9": "feat9_nyc"}
    preds = {}
    for o in oos_months:
        row = {"b0": fit_pred_min(F, B0, "fr_shelter", o, PARAMS, MIN_TRAIN)}
        for k, f in arms.items():
            row[k] = fit_pred_min(F, B0 + [f], "fr_shelter", o, PARAMS, MIN_TRAIN)
        preds[o] = row
    P = pd.DataFrame(preds).T
    P["y"] = fr_oos.reindex(P.index)
    P["e27"] = e27.reindex(P.index)

    def arm_stats(col):
        sub = P.dropna(subset=["b0", col, "y"])
        se0 = (sub["y"] - sub["b0"]) ** 2
        se1 = (sub["y"] - sub[col]) ** 2
        return {"n": int(len(sub)),
                "rmse_b0": float(np.sqrt(se0.mean())), "rmse_b1": float(np.sqrt(se1.mean())),
                "paired_t": float(stats.ttest_1samp(se0 - se1, 0).statistic) if len(sub) > 2 else None}
    OUT["harness"] = {k: arm_stats(k) for k in arms}
    # B0 再現チェック (W43 base との相関のみ。仕様は同一系だが訓練開始が異なる場合がある)
    j = pd.concat([P["b0"].rename("mine"), w43base.rename("w43")], axis=1).dropna()
    OUT["b0_vs_w43"] = {"n": int(len(j)), "corr": float(j["mine"].corr(j["w43"])),
                        "rmse_mine": float(np.sqrt(((fr_oos.reindex(j.index) - j["mine"]) ** 2).mean())),
                        "rmse_w43": float(np.sqrt(((fr_oos.reindex(j.index) - j["w43"]) ** 2).mean()))}

    # --- 特徴量と残差の対応 (評価月、特徴量が定義できる月) ---
    corr_blk = {}
    for k, f in arms.items():
        fv = F[f].reindex(P.index)
        blk = {}
        for name, series in (("shelter_surprise", surprise.reindex(P.index)), ("e27", P["e27"])):
            jj = pd.concat([fv.rename("f"), series.rename("s")], axis=1).dropna()
            blk[name] = {"n": int(len(jj)), "corr": float(jj["f"].corr(jj["s"]))}
        corr_blk[k] = blk
    OUT["feature_corr"] = corr_blk

    # --- 被覆率 ---
    cov = {"sse_total_oos78": sse_total, "n_oos78": int(len(oos))}
    s_abs = surprise.abs()
    med_abs = float(s_abs.median())
    cov["ref_shelter_surprise_abs_ge_median"] = float(
        (e27.loc[surprise.index[s_abs >= med_abs]] ** 2).sum() / sse_total) if s_abs.notna().any() else None
    cov["ref_shelter_surprise_negative"] = float(
        (e27.loc[surprise.index[surprise < 0]] ** 2).sum() / sse_total)
    cov["ref_shelter_surprise_abs_topquartile"] = float(
        (e27.loc[surprise.index[s_abs >= s_abs.quantile(0.75)]] ** 2).sum() / sse_total)
    # 案5: |spread| が OOS 中央値超の月
    sp = F["feat5_spread"].reindex(oos_months)
    st5 = [m for m in oos_months if np.isfinite(sp.loc[m]) and abs(sp.loc[m]) > float(sp.abs().median())]
    cov["idea5_state_months"] = {"n": len(st5), "sse_share": float((e27.loc[st5] ** 2).sum() / sse_total)}
    # 案7: 空室率 7.0% 以上の月
    vv = F["feat7_vac"].reindex(oos_months)
    st7 = [m for m in oos_months if np.isfinite(vv.loc[m]) and vv.loc[m] >= 7.0]
    cov["idea7_state_months_vac_ge7"] = {"n": len(st7), "sse_share": float((e27.loc[st7] ** 2).sum() / sse_total),
                                         "vac_range_oos": [float(vv.min()), float(vv.max())]}
    # 案8: 6か月ペースが直近1か月 (M-1) を上回る月 (蓄積が先行している状態)
    d8 = (F["feat8_acc6"] - F["zori_mom_l1ref"]).reindex(oos_months)
    st8 = [m for m in oos_months if np.isfinite(d8.loc[m]) and d8.loc[m] > 0]
    cov["idea8_state_months_acc6_gt_mom"] = {"n": len(st8), "sse_share": float((e27.loc[st8] ** 2).sum() / sse_total)}
    # 案9: 新 order 適用開始後6か月 (Oct〜Mar)
    st9 = [m for m in oos_months if m.month >= 10 or m.month <= 3]
    cov["idea9_state_months_oct_mar"] = {"n": len(st9), "sse_share": float((e27.loc[st9] ** 2).sum() / sse_total)}
    # 案5/7/8/9 は特徴量が定義できる月自体は全 OOS 月 (定義被覆)
    cov["defined_months"] = {k: int(F[f].reindex(oos_months).notna().sum()) for k, f in arms.items()}
    OUT["coverage"] = cov
    OUT["surprise_corr_e27"] = {"n": int(surprise.notna().sum()),
                                "corr": float(surprise.corr(e27.reindex(surprise.index)))}
    with open(os.path.join(BASE, "ideas50", "batch_shelter_results.json"), "w") as fh:
        json.dump(OUT, fh, ensure_ascii=False, indent=1, default=str)
    print(json.dumps(OUT, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
