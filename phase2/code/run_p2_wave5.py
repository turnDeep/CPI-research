"""フェーズ2 第5弾 (PHASE2.md の事前固定どおり)。
EXP2-0017: S3 + W4_c351 の 50:50。EXP2-0018: S3 + W4_c351 + S2 の等重み。
構成要素は自身の DEV 選定パラメータで予測を再生成し、OOS 再現を確認してから平均する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, DEV, OOS, TARGETS, LAG
from run_p2_wave4 import ens_frame, paired, LABOR, DEMAND, HOUSING, EXPECT, CLAIMS, MH

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)

def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    p1panel = pd.read_parquet(os.path.join(P1, "data", "panel.parquet"))
    FP = panel.copy()
    for c in LABOR + DEMAND + HOUSING + EXPECT + CLAIMS:
        FP[c] = p1panel[c].reindex(FP.index)
    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    w4 = json.load(open(os.path.join(BASE, "results_p2_wave4.json")))["results"]
    comp_defs = {
        "S3": (panel, SETS["S3_mh0"], {t: w1["S3_mh0"][t]["params"] for t in TARGETS},
               {t: w1["S3_mh0"][t]["oos"]["rmse"] for t in TARGETS}),
        "S2": (panel, SETS["S2_mh1"], {t: w1["S2_mh1"][t]["params"] for t in TARGETS},
               {t: w1["S2_mh1"][t]["oos"]["rmse"] for t in TARGETS}),
        "C351": (FP, EXPECT + LAG + CLAIMS + MH, {t: w4["W4_c351"][t]["params"] for t in TARGETS},
                 {t: w4["W4_c351"][t]["oos"]["rmse"] for t in TARGETS}),
    }
    series = {}
    for cname, (F, feats, params_by_t, ref) in comp_defs.items():
        for tname, tcol in TARGETS.items():
            dev_df = backtest(F, feats, tcol, params_by_t[tname], *DEV)
            oos_df = backtest(F, feats, tcol, params_by_t[tname], *OOS)
            got = metrics(oos_df)["rmse"]
            print(cname, tname, "OOS", round(got, 6), "vs published", round(ref[tname], 6),
                  "OK" if abs(got - ref[tname]) < 1e-9 else "MISMATCH", flush=True)
            series[(cname, tname)] = (dev_df, oos_df)

    results, paired_all = {}, {}
    for ename, members in (("W5_ens_s3_c351", ["S3", "C351"]),
                           ("W5_ens_s3_c351_s2", ["S3", "C351", "S2"])):
        results[ename] = {}
        for tname in TARGETS:
            dev_e = ens_frame([series[(m, tname)][0] for m in members])
            oos_e = add_intervals(ens_frame([series[(m, tname)][1] for m in members]))
            dm, om = metrics(dev_e), metrics(oos_e)
            results[ename][tname] = {"params": {"ensemble": " + ".join(members),
                                                "weights": "50:50" if len(members) == 2 else "等重み"},
                                     "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_e.to_parquet(os.path.join(BASE, f"pred_{ename}_{tname}.parquet"))
            print(ename, tname, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4),
                  "onset", round(om.get("onset_rmse", float("nan")), 4), flush=True)
            paired_all.update(paired(oos_e, add_intervals(series[("S3", tname)][1]), f"{ename}_vs_S3_{tname}"))
            paired_all.update(paired(oos_e, add_intervals(series[("C351", tname)][1]), f"{ename}_vs_c351_{tname}"))
    json.dump({"results": results, "paired": paired_all},
              open(os.path.join(BASE, "results_p2_wave5.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave5.json")
    print(json.dumps(paired_all, indent=1, default=str))

if __name__ == "__main__":
    main()
