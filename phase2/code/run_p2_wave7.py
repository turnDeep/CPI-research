"""フェーズ2 第7弾 (PHASE2.md の事前固定どおり)。
Part 1 (EXP2-0021〜0024): 財 alpha × 他セル alpha の 2×2 切り分け (l1=0.5 固定、
  設計固定で DEV 選定なし)。セル別 OOS 誤差も記録する。
Part 2 (EXP2-0025 診断): EXP2-0017 コア急変月 (|Δy|>=0.3) の誤差分解 (再学習なし)。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import fit_pred, DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame
from run_p2_wave3 import aggregate2

BASE = os.path.dirname(os.path.abspath(__file__))
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
CELLS = [("food", "cm2_food", "pred_food"), ("energy", "cm2_energy", "pred_energy"),
         ("goods", "cm2_goods", "pred_goods"), ("serv", "cm2_serv", "pred_serv")]
ARMS = {"W7_ab_g003_o003": (0.003, 0.003), "W7_ab_g003_o010": (0.003, 0.01),
        "W7_ab_g010_o003": (0.01, 0.003), "W7_ab_g010_o010": (0.01, 0.01)}

def run_arm_ab(F, ag, ao, origins):
    po = {"alpha": ao, "l1_ratio": 0.5}
    pg_ = {"alpha": ag, "l1_ratio": 0.5}
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, po)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, po)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, pg_)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, po)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe, "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")

def cell_rmse(F, preds):
    out = {}
    for name, cm, pc in CELLS:
        d = pd.DataFrame({"a": F[cm].reindex(preds.index), "p": preds[pc]}).dropna()
        out[name] = {"rmse": float(np.sqrt(np.mean((d["p"] - d["a"]) ** 2))), "n": int(len(d))}
    return out

def part1(F):
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    results, pred_store = {}, {}
    for name, (ag, ao) in ARMS.items():
        results[name] = {}
        dev_preds = run_arm_ab(F, ag, ao, dev_o)
        oos_preds = run_arm_ab(F, ag, ao, oos_o)
        cr = cell_rmse(F, oos_preds)
        for target in ("headline", "core"):
            dev_df = aggregate2(F, dev_preds, target, YCOL[target])
            oos_df = add_intervals(aggregate2(F, oos_preds, target, YCOL[target]))
            dm, om = metrics(dev_df), metrics(oos_df)
            results[name][target] = {"params": {"alpha_goods": ag, "alpha_others": ao, "l1_ratio": 0.5},
                                     "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"]),
                                     "cell_rmse_oos": cr}
            oos_df.to_parquet(os.path.join(BASE, f"pred_{name}_{target}.parquet"))
            pred_store[(name, target)] = oos_df
            print(name, target, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4),
                  "cells", {k: round(v["rmse"], 3) for k, v in cr.items()}, flush=True)
    paired_all = {}
    for target in ("headline", "core"):
        a = pred_store[("W7_ab_g003_o010", target)].set_index("origin")
        b = pred_store[("W7_ab_g003_o003", target)].set_index("origin")
        j = a.join(b, lsuffix="_2", rsuffix="_1").dropna(subset=["y_2", "y_1", "pred_2", "pred_1"])
        d2 = ((j["pred_2"] - j["y_2"]) ** 2 - (j["pred_1"] - j["y_1"]) ** 2).dropna()
        paired_all[f"ab_o010_vs_o003_g003_{target}"] = {
            "n": int(len(d2)), "mean_sqerr_diff": float(np.mean(d2)),
            "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}
    return results, paired_all

def part2():
    cells = pd.read_parquet(os.path.join(BASE, "cells_p2.parquet"))
    e17 = pd.read_parquet(os.path.join(BASE, "pred_W5_ens_s3_c351_core.parquet")).set_index("origin")
    s3 = pd.read_parquet(os.path.join(BASE, "pred_S3_mh0_core.parquet")).set_index("origin")
    c351 = pd.read_parquet(os.path.join(BASE, "pred_W4_c351_core.parquet")).set_index("origin")
    d = e17[np.isfinite(e17["y"]) & np.isfinite(e17["pred"])].copy()
    d["se"] = (d["pred"] - d["y"]) ** 2
    total = float(d["se"].sum())
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    rows = []
    for o, r in onset.iterrows():
        rec = {"origin": str(o.date())[:7], "y": float(r["y"]), "pred": float(r["pred"]),
               "se": float(r["se"]), "share": float(r["se"] / total)}
        for cell, cm in (("goods", "cm2_goods"), ("serv", "cm2_serv")):
            s = cells[cm]
            cur = float(s.loc[o]) if o in s.index else np.nan
            trail = float(s[s.index < o].tail(12).mean())
            rec[f"{cell}_actual"] = cur
            rec[f"{cell}_trail12"] = trail
            rec[f"{cell}_dev"] = cur - trail
        for nm, src in (("s3", s3), ("c351", c351)):
            rec[f"err_{nm}"] = float(src.loc[o, "pred"] - src.loc[o, "y"]) if o in src.index else np.nan
        rows.append(rec)
    diag = {"n_oos": int(len(d)), "total_sse": total,
            "onset_n": int(len(onset)), "onset_sse_share": float(onset["se"].sum() / total),
            "rows": rows}
    print("ONSET months:", diag["onset_n"], "SSE share:", round(diag["onset_sse_share"], 3))
    for rec in rows:
        print(rec)
    return diag

def main():
    F = load_frame()
    results, paired_all = part1(F)
    diag = part2()
    json.dump({"results": results, "paired": paired_all, "onset_diag": diag},
              open(os.path.join(BASE, "results_p2_wave7.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave7.json")

if __name__ == "__main__":
    main()
