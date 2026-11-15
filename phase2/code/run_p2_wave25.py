"""フェーズ2 第25弾 (PHASE2.md の事前固定どおり)。品目別波及フロンティア B1. 中古車の高速チャネル。
  EXP2-0077 W25_b1_fast    : 財セル = goods ラグ5本 + MH_LAG + mh0__mom (単月高速チャネル追加)
  EXP2-0078 W25_b1_fast2   : 財セル = goods ラグ5本 + MH_LAG + mh0__mom + mh0__mom_l1 (高速2か月)
  EXP2-0079 W25_b1_distlag : 財セル = goods ラグ5本 + [mh0__mom, gd_manheim__mom1, gd_manheim__mom2] (avg3 を外す)
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 / コア 0.174479、n=78)
  と 1e-9 以内で一致することを確認する。パラメータは 0020 の選定値を全腕で共用
  (総合 alpha 0.01 / l1_ratio 0.5、コア alpha 0.03 / l1_ratio 0.2、財セル alpha×0.3)。
評価は DEV2/OOS、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
財セル自体の OOS RMSE (pred_goods vs cm2_goods) も腕ごとに併記する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")


def run_arm_mh(F, params, origins, mh_feats, gscale=0.3):
    """run_arm_ga と同一だが、財セルの Manheim 特徴量だけ mh_feats に置き換える。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * gscale
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + mh_feats, "cm2_goods", o, gp)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe,
                     "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")


def goods_cell_rmse(F, preds, origins):
    """財セル自体の RMSE (pred_goods vs cm2_goods、初回公表値ベース)。"""
    j = preds.loc[origins].copy()
    j["y"] = F.loc[j.index, "cm2_goods"]
    ok = np.isfinite(j["pred_goods"]) & np.isfinite(j["y"])
    d = j[ok]
    if len(d) == 0:
        return {"rmse": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean((d["pred_goods"] - d["y"]) ** 2))), "n": int(len(d))}


def paired(a_df, b_df, key):
    a = a_df.set_index("origin") if "origin" in a_df.columns else a_df
    b = b_df.set_index("origin") if "origin" in b_df.columns else b_df
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)),
                  "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def onset_sse_share(df):
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    tot = float(np.sum((d["pred"] - d["y"]) ** 2))
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    on = float(np.sum((onset["pred"] - onset["y"]) ** 2)) if len(onset) else 0.0
    return on / tot if tot > 0 else None


def main():
    F = load_frame()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]

    # ---------- 対照: EXP2-0020 の再現 ----------
    control = {}
    for target in TARGETS:
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}"
        preds = run_arm_ga(F, p, dev_o + oos_o)
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        pub = w6[target]["oos"]["rmse"]
        print(f"control 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        control[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df,
                           "dev": dm, "oos": om}

    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}

    arms = {
        "W25_b1_fast": MH_LAG + ["mh0__mom"],
        "W25_b1_fast2": MH_LAG + ["mh0__mom", "mh0__mom_l1"],
        "W25_b1_distlag": ["mh0__mom", "gd_manheim__mom1", "gd_manheim__mom2"],
    }
    results, paired_all = {}, {}
    for cname, mh_feats in arms.items():
        results[cname] = {}
        for target in TARGETS:
            p = PARAMS_0020[target]
            preds = run_arm_mh(F, p, dev_o + oos_o, mh_feats)
            dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
            oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
            dm, om = metrics(dev_df), metrics(oos_df)
            assert om["n"] == 78, f"{cname} {target} OOS n={om['n']}, expected 78"
            assert dm["n"] == control[target]["dev"]["n"], \
                f"{cname} {target} DEV n={dm['n']} vs control {control[target]['dev']['n']}"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            g_dev = goods_cell_rmse(F, preds, dev_o)
            g_oos = goods_cell_rmse(F, preds, oos_o)
            results[cname][target] = {
                "params": dict(p, goods_alpha_scale=0.3, goods_mh_features=mh_feats, min_train=60),
                "dev": dm, "oos": om, "candidate": cand,
                "goods_cell_dev_rmse": g_dev, "goods_cell_oos_rmse": g_oos}
            print(cname, target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "goods_cell_OOS", round(g_oos["rmse"], 4) if g_oos["rmse"] else None,
                  "candidate", cand, flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            paired_all.update(paired(oos_df, ref_0020[target], f"{cname}_vs_0020_{target}"))
            paired_all.update(paired(oos_df, ref_s3[target], f"{cname}_vs_S3_{target}"))
            paired_all.update(paired(oos_df, ref_0027[target], f"{cname}_vs_0027_{target}"))
        # 腕間の paired t (同一対象)
    for target in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W25_b1_fast_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W25_b1_fast2_{target}.parquet"))
        c = pd.read_parquet(os.path.join(BASE, f"pred_W25_b1_distlag_{target}.parquet"))
        paired_all.update(paired(a, b, f"fast_vs_fast2_{target}"))
        paired_all.update(paired(a, c, f"fast_vs_distlag_{target}"))
        paired_all.update(paired(b, c, f"fast2_vs_distlag_{target}"))

    # 対照の財セル RMSE (比較用)
    control_goods = {}
    for target in TARGETS:
        control_goods[target] = {
            "dev": goods_cell_rmse(F, control[target]["preds"], dev_o),
            "oos": goods_cell_rmse(F, control[target]["preds"], oos_o)}

    json.dump({"results": results, "paired": paired_all,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "goods_cell_dev_rmse": control_goods[t]["dev"],
                       "goods_cell_oos_rmse": control_goods[t]["oos"]}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave25.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave25.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
