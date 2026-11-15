"""フェーズ2 第6弾 (PHASE2.md の事前固定どおり)。
EXP2-0019: 財分割 BU (第2弾構造) × 第3弾グリッド選定。
EXP2-0020: 財1セル BU (EXP2-0009) + 財セル alpha 倍率 0.3。
評価は DEV2/OOS、EXP2-0009 との paired t を併記する。
"""
import itertools, json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import fit_pred, run_arm, DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame
from run_p2_wave3 import aggregate2

BASE = os.path.dirname(os.path.abspath(__file__))
GRID = [dict(alpha=a, l1_ratio=l) for a, l in itertools.product([0.003, 0.01, 0.03], [0.2, 0.5, 0.8])]
YCOL = {"headline": "y_p2", "core": "y_p2_core"}

def run_arm_ga(F, params, origins, gscale=0.3):
    gp = dict(params); gp["alpha"] = params["alpha"] * gscale
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, gp)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe, "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")

def select_and_eval(F, arm_fn, name):
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    selected, dev_cache = {}, {}
    for params in GRID:
        preds = arm_fn(F, params, dev_o)
        dev_cache[(params["alpha"], params["l1_ratio"])] = preds
        for target in ("headline", "core"):
            rmse = metrics(aggregate2(F, preds, target, YCOL[target]))["rmse"]
            if target not in selected or rmse < selected[target][0]:
                selected[target] = (rmse, params)
    selected = {t: v[1] for t, v in selected.items()}
    print(name, "selected:", selected, flush=True)
    out = {}
    for target in ("headline", "core"):
        p = selected[target]
        dev_df = aggregate2(F, dev_cache[(p["alpha"], p["l1_ratio"])], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, arm_fn(F, p, oos_o), target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        out[target] = {"params": p, "dev": dm, "oos": om,
                       "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
        oos_df.to_parquet(os.path.join(BASE, f"pred_{name}_{target}.parquet"))
        print(name, target, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4), "n", om["n"], flush=True)
    return out

def paired_vs_0009(name, target):
    a = pd.read_parquet(os.path.join(BASE, f"pred_{name}_{target}.parquet")).set_index("origin")
    b = pd.read_parquet(os.path.join(BASE, f"pred_W3_fact_frfr_{target}.parquet")).set_index("origin")
    j = a.join(b, lsuffix="_new", rsuffix="_b").dropna(subset=["y_new", "y_b", "pred_new", "pred_b"])
    d2 = ((j["pred_new"] - j["y_new"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {"n": int(len(d2)), "mean_sqerr_diff_new_minus_0009": float(np.mean(d2)),
            "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}

def main():
    F = load_frame()
    results, paired_all = {}, {}
    r19 = select_and_eval(F, lambda F_, p, o: run_arm(F_, False, p, o)[0], "W6_bu_split_sel")
    results["W6_bu_split_sel"] = r19
    r20 = select_and_eval(F, run_arm_ga, "W6_bu_goodsalpha")
    results["W6_bu_goodsalpha"] = r20
    for name in ("W6_bu_split_sel", "W6_bu_goodsalpha"):
        for target in ("headline", "core"):
            paired_all[f"{name}_vs_0009_{target}"] = paired_vs_0009(name, target)
    json.dump({"results": results, "paired": paired_all},
              open(os.path.join(BASE, "results_p2_wave6.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave6.json")
    print(json.dumps(paired_all, indent=1, default=str))

if __name__ == "__main__":
    main()
