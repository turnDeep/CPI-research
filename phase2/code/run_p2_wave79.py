"""フェーズ2 第79弾 (PHASE2.md 改訂21・第79弾の事前固定どおり、診断)。
EXP2-0229: (A) 第78弾の集計を全6項目が揃う共通月で揃え直す (符号一致は
有限月のみ分母、項目別の有効月数と欠測理由)。(B) 2020-07 自動車保険の
初回実績と項目予測を分けて異常の所在を確認。(C) 2022-06 の寄与の正負
相殺を分解し、avg12 基準で組み直した q と比較する。
保存済み予測と item_error_table のみを使う。新規の学習はしない。
q は 0027 誤差の分解ではない (改訂21)。
"""
import json, os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ITEMS = ["shelter", "used", "air", "lodg", "auto", "health"]
SHARES = {"shelter": 0.446, "used": 0.02, "air": 0.006, "lodg": 0.013,
          "auto": 0.034, "health": 0.011}
FILES = {"shelter": "pred_W43_shelter_base_shelter.parquet",
         "used": "pred_W40_used_base_used.parquet",
         "air": "pred_W43_air_base_air.parquet",
         "lodg": "pred_W43_lodg_base_lodg.parquet",
         "auto": "pred_W45_auto_base_auto.parquet",
         "health": "pred_W43_health_base_health.parquet"}

def corr(a, b):
    j = pd.concat([a, b], axis=1).dropna()
    return float(j.iloc[:, 0].corr(j.iloc[:, 1])) if len(j) > 2 else None

def sign_agree(c, e):
    m = c.notna() & e.notna()
    return float((np.sign(c[m]) == np.sign(e[m])).mean()), int(m.sum())

def main():
    t = pd.read_parquet(os.path.join(BASE, "item_error_table.parquet"))
    pub78 = json.load(open(os.path.join(BASE, "results_p2_wave78.json")))
    contrib_cols = [f"{i}_contrib" for i in ITEMS]
    out = {}

    # ---------- (A) 共通月の再集計 ----------
    common = t.dropna(subset=contrib_cols)
    excluded = [str(i.date()) for i in t.index.difference(common.index)]
    big = common[common["both_big"]]; rest = common[~common["both_big"]]
    A = {"n_all78": int(len(t)), "n_common": int(len(common)),
         "excluded_months": excluded,
         "n_big9": int(len(big)), "n_rest_common": int(len(rest)),
         "items": {}}
    # 自動車保険の欠測理由の確認: 初回値系列の欠測 -> avg3 が作れない
    fa = pd.read_csv(os.path.join(BASE, "firstrel_auto.csv"),
                     index_col=0, parse_dates=True)["sa_mom_firstrel_series"]
    lag1 = fa.shift(1)
    avg3 = lag1.rolling(3, min_periods=2).mean()
    avg12 = lag1.rolling(12, min_periods=6).mean()
    A["auto_missing_check"] = {
        "fr_auto_nan_months_2025": [str(i.date()) for i in fa.loc["2025-01":"2025-12"].index[fa.loc["2025-01":"2025-12"].isna()]],
        "lag1_at_2026-02": float(lag1.loc["2026-02-01"]),
        "avg3_at_2026-02": None if pd.isna(avg3.loc["2026-02-01"]) else float(avg3.loc["2026-02-01"]),
        "avg12_at_2026-02": float(avg12.loc["2026-02-01"]),
        "avg3_at_2026-03": float(avg3.loc["2026-03-01"]),
    }
    assert pd.isna(avg3.loc["2026-02-01"]) and np.isfinite(avg3.loc["2026-03-01"])
    for item in ITEMS:
        c = f"{item}_contrib"
        miss = [str(i.date()) for i in t.index[t[c].isna()]]
        sa_all, n_sa = sign_agree(t[c], t["e27"])
        sa_big, _ = sign_agree(big[c], big["e27"])
        entry = {"share": SHARES[item], "n_finite": int(t[c].notna().sum()),
                 "missing_months": miss,
                 "corr_common_all": corr(common[c], common["e27"]),
                 "corr_common_big9": corr(big[c], big["e27"]),
                 "corr_common_rest": corr(rest[c], rest["e27"]),
                 "sign_agree_finite_all": sa_all, "sign_agree_n": n_sa,
                 "sign_agree_big9": sa_big,
                 "sign_agree_published78_all": pub78["items"][item]["sign_agree_e27_all"]}
        A["items"][item] = entry
    A["contrib_sum"] = {
        "corr_common_all": corr(common["contrib_sum"], common["e27"]),
        "corr_common_big9": corr(big["contrib_sum"], big["e27"]),
        "corr_common_rest": corr(rest["contrib_sum"], rest["e27"])}
    sa_cs, _ = sign_agree(common["contrib_sum"], common["e27"])
    A["contrib_sum"]["sign_agree_common_all"] = sa_cs
    A["concentration_common"] = {
        "top_share_mean_big9": float(big["top_share"].mean()),
        "top_share_mean_rest": float(rest["top_share"].mean()),
        "top_share_mean_all": float(common["top_share"].mean()),
        "top_share_std_rest": float(rest["top_share"].std()),
        "published78_big9": pub78["concentration"]["top_share_mean_big9"],
        "published78_rest69": pub78["concentration"]["top_share_mean_rest69"]}
    out["A_common"] = A

    # ---------- 項目詳細 (B・C 共通) ----------
    detail_rows = []
    def month_detail(month):
        rows = {}
        q_model = q_avg12 = 0.0
        for item in ITEMS:
            d = pd.read_parquet(os.path.join(BASE, FILES[item])).loc[month]
            y, pred, a12 = float(d["y"]), float(d["pred"]), float(d["naive_avg12"])
            em, ea = y - pred, y - a12
            rows[item] = {"y": y, "pred_model": pred, "err_model": em,
                          "contrib_model": SHARES[item] * em,
                          "pred_avg12": a12, "err_avg12": ea,
                          "contrib_avg12": SHARES[item] * ea}
            q_model += SHARES[item] * em; q_avg12 += SHARES[item] * ea
            detail_rows.append({"month": month, "item": item, **rows[item]})
        return rows, q_model, q_avg12

    # ---------- (B) 2020-07 自動車保険 ----------
    m = "2020-07-01"
    rows_b, q_b, q_b12 = month_detail(m)
    pa = pd.read_parquet(os.path.join(BASE, FILES["auto"]))
    oos = pa.loc["2020-01-01":"2026-10-01"]
    fa_finite = fa.dropna()
    B = {"month": m, "e27": float(t.loc[m, "e27"]),
         "auto": rows_b["auto"],
         "auto_y_full_series": {"n_finite": int(len(fa_finite)),
                                "max": float(fa_finite.max()),
                                "argmax": str(fa_finite.idxmax().date()),
                                "min": float(fa_finite.min()),
                                "is_series_max": bool(fa_finite.max() == rows_b["auto"]["y"])},
         "auto_pred_oos": {"max": float(oos["pred"].max()),
                           "argmax": str(oos["pred"].idxmax().date()),
                           "n_pred_above_realised_max": int((oos["pred"] > fa_finite.max()).sum())},
         "auto_y_neighbours": {str(i.date()): float(v) for i, v in fa.loc["2020-03-01":"2020-09-01"].items()},
         "auto_err_abs_rank_oos": int((oos["y"] - oos["pred"]).abs().rank(ascending=False).loc[m]),
         "auto_err_2020_04_09": {str(i.date()): float(v) for i, v in (oos["y"] - oos["pred"]).loc["2020-04-01":"2020-09-01"].items()},
         "q_model": q_b, "q_avg12_all_items": q_b12,
         "q_without_auto": q_b - rows_b["auto"]["contrib_model"],
         "items": rows_b}
    out["B_2020_07_auto"] = B

    # ---------- (C) 2022-06 正負相殺 ----------
    m2 = "2022-06-01"
    rows_c, q_c, q_c12 = month_detail(m2)
    contribs = np.array([rows_c[i]["contrib_model"] for i in ITEMS])
    C = {"month": m2, "e27": float(t.loc[m2, "e27"]),
         "pos_sum": float(contribs[contribs > 0].sum()),
         "neg_sum": float(contribs[contribs < 0].sum()),
         "gross": float(np.abs(contribs).sum()), "net": float(contribs.sum()),
         "cancellation_ratio": float(1 - abs(contribs.sum()) / np.abs(contribs).sum()),
         "q_model": q_c, "q_avg12_all_items": q_c12, "items": rows_c}
    out["C_2022_06"] = C

    pd.DataFrame(detail_rows).to_csv(os.path.join(BASE, "wave79_items_detail.csv"), index=False)
    with open(os.path.join(BASE, "results_p2_wave79.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
