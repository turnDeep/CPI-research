"""フェーズ2 第76弾 (PHASE2.md の事前固定どおり)。
EXP2-0224: 厳密形 — EXP2-0020 の BU 集約 (cell_bu0020_headline) のコア部分だけを
EXP2-0027 のコア予測に置き換えて総合を再集約する。学習・パラメータ探索はなし。
EXP2-0225: 診断 — 同じ置換を実績コアで行う oracle (置換形式の上限)。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))

def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))

def paired_t(y, p_base, p_new):
    d = (np.asarray(p_base) - np.asarray(y)) ** 2 - (np.asarray(p_new) - np.asarray(y)) ** 2
    t = stats.ttest_1samp(d, 0.0)
    return {"n": int(len(d)), "mean_sqerr_diff_base_minus_new": float(np.mean(d)),
            "t": float(t.statistic), "p": float(t.pvalue)}

def build(origins_index, p27):
    h = pd.read_parquet(os.path.join(BASE, "cell_bu0020_headline.parquet"))
    c = pd.read_parquet(os.path.join(BASE, "cell_bu0020_core.parquet"))
    df = pd.DataFrame(index=origins_index)
    df["y"] = h["y"]
    df["y_prev"] = h["y_prev"]
    df["pred_0020"] = h["pred"]
    for col in ["pred_food", "pred_energy", "pred_goods", "pred_serv",
                "w_cm2_food", "w_cm2_energy", "w_cm2_goods", "w_cm2_serv"]:
        df[col] = h[col]
    df["y_core"] = c["y"]
    df["pred_0027_core"] = p27["pred"]
    df = df.dropna(subset=["y", "y_prev", "pred_0020", "pred_food", "pred_energy",
                           "pred_goods", "pred_serv", "y_core", "pred_0027_core"])
    df["core_share"] = df["w_cm2_goods"] + df["w_cm2_serv"]
    df["implied_core"] = (df["w_cm2_goods"] * df["pred_goods"] +
                          df["w_cm2_serv"] * df["pred_serv"]) / df["core_share"]
    df["pred_strict"] = (df["w_cm2_food"] * df["pred_food"] +
                         df["w_cm2_energy"] * df["pred_energy"] +
                         df["core_share"] * df["pred_0027_core"])
    df["pred_strict_diff"] = df["pred_0020"] + df["core_share"] * (df["pred_0027_core"] - df["implied_core"])
    df["pred_oracle"] = (df["w_cm2_food"] * df["pred_food"] +
                         df["w_cm2_energy"] * df["pred_energy"] +
                         df["core_share"] * df["y_core"])
    return df

def main():
    h = pd.read_parquet(os.path.join(BASE, "cell_bu0020_headline.parquet"))
    # ゲート1: セル再構築
    fin = h.dropna(subset=["pred", "pred_food", "pred_energy", "pred_goods", "pred_serv"])
    recon = (fin["w_cm2_food"] * fin["pred_food"] + fin["w_cm2_energy"] * fin["pred_energy"] +
             fin["w_cm2_goods"] * fin["pred_goods"] + fin["w_cm2_serv"] * fin["pred_serv"])
    gate1 = float((fin["pred"] - recon).abs().max())
    assert gate1 < 1e-12, gate1

    p27o = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core.parquet"))
    p27o["origin"] = pd.to_datetime(p27o["origin"]); p27o = p27o.set_index("origin")
    oos = build(p27o.index, p27o)
    # ゲート2・3: 再現
    g2 = rmse(oos["y"], oos["pred_0020"]); assert abs(g2 - 0.1731956847782269) < 1e-9, g2
    g3 = rmse(oos["y_core"], oos["pred_0027_core"]); assert abs(g3 - 0.1497227502092502) < 1e-9, g3
    # ゲート4: 2定義の一致
    gate4 = float((oos["pred_strict"] - oos["pred_strict_diff"]).abs().max())
    assert gate4 < 1e-12, gate4

    out = {"gates": {"cell_recon_max_abs_diff": gate1, "rmse_0020_headline_oos": g2,
                     "rmse_0027_core_oos": g3, "strict_two_forms_max_abs_diff": gate4}}
    onset = oos[np.abs(oos["y"] - oos["y_prev"]) >= 0.3]
    out["oos"] = {
        "n": int(len(oos)),
        "rmse_0020": g2,
        "rmse_strict": rmse(oos["y"], oos["pred_strict"]),
        "paired_strict_vs_0020": paired_t(oos["y"], oos["pred_0020"], oos["pred_strict"]),
        "rmse_oracle_diag": rmse(oos["y"], oos["pred_oracle"]),
        "paired_oracle_vs_0020_diag": paired_t(oos["y"], oos["pred_0020"], oos["pred_oracle"]),
        "onset_n": int(len(onset)),
        "onset_rmse_0020": rmse(onset["y"], onset["pred_0020"]),
        "onset_rmse_strict": rmse(onset["y"], onset["pred_strict"]),
        "core_share_mean": float(oos["core_share"].mean()),
        "core_share_min": float(oos["core_share"].min()),
        "core_share_max": float(oos["core_share"].max()),
        "implied_core_rmse_vs_core_y": rmse(oos["y_core"], oos["implied_core"]),
        "corr_implied_vs_0027_pred": float(oos["implied_core"].corr(oos["pred_0027_core"])),
        "corr_resid_implied_vs_0027": float((oos["y_core"] - oos["implied_core"]).corr(oos["y_core"] - oos["pred_0027_core"])),
        "corr_headline_resid_0020_vs_strict": float((oos["y"] - oos["pred_0020"]).corr(oos["y"] - oos["pred_strict"])),
        "mz_corr_strict": float(oos["y"].corr(oos["pred_strict"])),
        "mz_corr_0020": float(oos["y"].corr(oos["pred_0020"])),
    }
    # DEV (参考)
    p27d = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core_dev.parquet"))
    p27d["origin"] = pd.to_datetime(p27d["origin"]); p27d = p27d.set_index("origin")
    dev_idx = [o for o in p27d.index if pd.Timestamp("2016-01-01") <= o <= pd.Timestamp("2019-12-01")]
    dev = build(pd.DatetimeIndex(dev_idx), p27d.loc[dev_idx])
    out["dev_reference"] = {
        "n": int(len(dev)),
        "rmse_0020": rmse(dev["y"], dev["pred_0020"]),
        "rmse_strict": rmse(dev["y"], dev["pred_strict"]),
        "paired_strict_vs_0020": paired_t(dev["y"], dev["pred_0020"], dev["pred_strict"]),
        "rmse_0027_core": rmse(dev["y_core"], dev["pred_0027_core"]),
        "implied_core_rmse_vs_core_y": rmse(dev["y_core"], dev["implied_core"]),
    }
    save = oos[["y", "y_prev", "y_core", "pred_0020", "pred_0027_core", "implied_core",
                "core_share", "pred_strict", "pred_oracle"]].copy()
    save.index.name = "origin"
    save.to_parquet(os.path.join(BASE, "pred_W76_strict_headline.parquet"))
    with open(os.path.join(BASE, "results_p2_wave76.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
