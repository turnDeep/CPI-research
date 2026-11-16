"""フェーズ2 第78弾 (PHASE2.md の事前固定どおり、診断)。
EXP2-0228: 両コアに共通して残る誤差を項目へ戻す。OOS78か月×6項目の
初回値−項目予測に固定参照シェアを掛けてコア寄与に換算した月別表と集計。
項目モデルは対照であり、寄与合計は 0027 誤差の分解ではない。
"""
import json, os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
ITEMS = {  # item: (pred file, within-core share)
    "shelter": ("pred_W43_shelter_base_shelter.parquet", 0.446),
    "used":    ("pred_W40_used_base_used.parquet", 0.02),
    "air":     ("pred_W43_air_base_air.parquet", 0.006),
    "lodg":    ("pred_W43_lodg_base_lodg.parquet", 0.013),
    "auto":    ("pred_W45_auto_base_auto.parquet", 0.034),
    "health":  ("pred_W43_health_base_health.parquet", 0.011),
}

def corr(a, b):
    j = pd.concat([a, b], axis=1).dropna()
    return float(j.iloc[:, 0].corr(j.iloc[:, 1])) if len(j) > 2 else None

def main():
    p27 = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core.parquet"))
    p27["origin"] = pd.to_datetime(p27["origin"]); p27 = p27.set_index("origin")
    origins = p27.index
    t = pd.DataFrame(index=origins)
    t["y_core"] = p27["y"]; t["pred_0027"] = p27["pred"]
    t["e27"] = t["y_core"] - t["pred_0027"]
    assert abs(float(np.sqrt(np.mean(t["e27"] ** 2))) - 0.1497227502092502) < 1e-9
    w77 = pd.read_parquet(os.path.join(BASE, "wave77_decomp_monthly.parquet"))
    o77 = w77[w77["split"] == "oos"]
    t["e_bu"] = o77["e_bu"]
    t["both_big"] = (t["e_bu"].abs() >= 0.2) & (t["e27"].abs() >= 0.2)
    assert int(t["both_big"].sum()) == 9

    for item, (fn, share) in ITEMS.items():
        d = pd.read_parquet(os.path.join(BASE, fn))
        d.index = pd.to_datetime(d.index)
        t[f"{item}_y"] = d["y"]; t[f"{item}_pred"] = d["pred"]
        t[f"{item}_err"] = t[f"{item}_y"] - t[f"{item}_pred"]
        t[f"{item}_contrib"] = share * t[f"{item}_err"]
    contrib_cols = [f"{i}_contrib" for i in ITEMS]
    t["contrib_sum"] = t[contrib_cols].sum(axis=1, min_count=len(contrib_cols))
    t["abs_contrib_sum"] = t[contrib_cols].abs().sum(axis=1)
    t["top_item"] = t[contrib_cols].abs().idxmax(axis=1).str.replace("_contrib", "")
    t["top_share"] = t[contrib_cols].abs().max(axis=1) / t["abs_contrib_sum"]
    t.index.name = "origin"
    t.to_parquet(os.path.join(BASE, "item_error_table.parquet"))
    t.to_csv(os.path.join(BASE, "item_error_table.csv"))

    big = t[t["both_big"]]; rest = t[~t["both_big"]]
    out = {"n": int(len(t)), "both_big_months": [str(i.date()) for i in big.index], "items": {}}
    for item in ITEMS:
        c = f"{item}_contrib"
        s = {"share": ITEMS[item][1], "n_finite": int(t[c].notna().sum()),
             "item_rmse": float(np.sqrt(np.nanmean(t[f"{item}_err"] ** 2))),
             "corr_contrib_e27_all": corr(t[c], t["e27"]),
             "corr_contrib_e27_big9": corr(big[c], big["e27"]),
             "corr_contrib_e27_rest69": corr(rest[c], rest["e27"]),
             "mean_abs_contrib_big9": float(big[c].abs().mean()),
             "mean_abs_contrib_rest69": float(rest[c].abs().mean()),
             "sign_agree_e27_all": float((np.sign(t[c]) == np.sign(t["e27"])).mean()),
             "sign_agree_e27_big9": float((np.sign(big[c]) == np.sign(big["e27"])).mean())}
        out["items"][item] = s
    out["contrib_sum"] = {
        "corr_e27_all": corr(t["contrib_sum"], t["e27"]),
        "corr_e27_big9": corr(big["contrib_sum"], big["e27"]),
        "corr_e27_rest69": corr(rest["contrib_sum"], rest["e27"]),
        "mean_ratio_big9": float((big["contrib_sum"] / big["e27"]).mean()),
        "median_ratio_big9": float((big["contrib_sum"] / big["e27"]).median()),
        "mean_abs_big9": float(big["contrib_sum"].abs().mean()),
        "mean_abs_e27_big9": float(big["e27"].abs().mean()),
        "mean_abs_rest69": float(rest["contrib_sum"].abs().mean()),
        "mean_abs_e27_rest69": float(rest["e27"].abs().mean()),
    }
    out["concentration"] = {
        "top_share_mean_big9": float(big["top_share"].mean()),
        "top_share_mean_rest69": float(rest["top_share"].mean()),
        "top_item_counts_big9": {k: int(v) for k, v in big["top_item"].value_counts().items()},
        "top_item_counts_rest69": {k: int(v) for k, v in rest["top_item"].value_counts().items()},
        "top_item_counts_all": {k: int(v) for k, v in t["top_item"].value_counts().items()},
    }
    out["big9_detail"] = [
        {"month": str(i.date()), "e27": float(r["e27"]), "e_bu": float(r["e_bu"]),
         "contrib_sum": float(r["contrib_sum"]),
         **{item: float(r[f"{item}_contrib"]) for item in ITEMS},
         "top_item": r["top_item"], "top_share": float(r["top_share"])}
        for i, r in big.iterrows()]
    with open(os.path.join(BASE, "results_p2_wave78.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
