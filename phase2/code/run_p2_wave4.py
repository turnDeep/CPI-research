"""フェーズ2 第4弾 (PHASE2.md の事前固定どおり)。
冒頭の診断: 保存済み予測を固定し、初回値/改定値の両方で採点する (再学習なし)。
本体: フェーズ1の最良アンサンブル (EXP-0343/0379) の構成モデル移植。
  0239系 = EXP2-0002 (S2) と同一構成のため再生成して流用 (OOS 再現も確認)。
  EXP2-0013 W4_c340 (EXP-0340 移植)、EXP2-0014 W4_c351 (EXP-0351 移植)、
  EXP2-0015 W4_ens_239_340 (50:50)、EXP2-0016 W4_ens_239_340_351 (等重み)。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, LAG

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
LABOR = ["unrate__diff", "unrate__lvl", "payems__lvl", "payems__avg3",
         "ces0500000003__mom", "ces0500000003__mom3", "icsa__lvl", "icsa__diff"]
DEMAND = ["indpro__mom", "indpro__mom3", "rsxfs__mom", "rsxfs__mom3",
          "houst__mom", "houst__mom3", "permit__mom", "permit__mom3"]
HOUSING = ["csushpisa__mom", "csushpisa__mom3"]
EXPECT = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
MH = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]

def scoring_diag(p1panel):
    diag = {}
    for name, fr_scored in (("W3_fact_frfr", True), ("W3_fact_revrev", False), ("S3_mh0", True)):
        diag[name] = {}
        for tname, ycol in (("headline", "y"), ("core", "y_core")):
            d = pd.read_parquet(os.path.join(BASE, f"pred_{name}_{tname}.parquet")).set_index("origin")
            yrev = p1panel[ycol].reindex(d.index)
            both = pd.DataFrame({"pred": d["pred"], "y_stored": d["y"], "y_alt": yrev}).dropna()
            rmse_stored = float(np.sqrt(np.mean((both["pred"] - both["y_stored"]) ** 2)))
            rmse_alt = float(np.sqrt(np.mean((both["pred"] - both["y_alt"]) ** 2)))
            diag[name][tname] = {"n": int(len(both)),
                                 "rmse_vs_stored_target": rmse_stored,
                                 "rmse_vs_other_target": rmse_alt,
                                 "stored_target": "first-release" if fr_scored else "revised",
                                 "other_target": "revised" if fr_scored else "first-release"}
            print("DIAG", name, tname, diag[name][tname], flush=True)
    return diag

def sel_and_run(FP, feats, tcol):
    best = None
    for params in GRID:
        m = metrics(backtest(FP, feats, tcol, params, *DEV))
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    dev_df = backtest(FP, feats, tcol, best[1], *DEV)
    oos_df = backtest(FP, feats, tcol, best[1], *OOS)
    return best[1], dev_df, oos_df

def ens_frame(dfs):
    ps = [d.set_index("origin")["pred"] for d in dfs]
    y = dfs[0].set_index("origin")["y"]
    yp = dfs[0].set_index("origin")["y_prev"]
    P = pd.concat(ps, axis=1).dropna()
    out = pd.DataFrame({"origin": P.index, "y": y.reindex(P.index).values,
                        "pred": P.mean(axis=1).values, "y_prev": yp.reindex(P.index).values})
    return out

def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}

def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    p1panel = pd.read_parquet(os.path.join(P1, "data", "panel.parquet"))
    FP = panel.copy()
    for c in LABOR + DEMAND + HOUSING + EXPECT + CLAIMS:
        FP[c] = p1panel[c].reindex(FP.index)
    diag = scoring_diag(p1panel)

    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    comps = {"S2": SETS["S2_mh1"], "W4_c340": LABOR + DEMAND + HOUSING + LAG + CLAIMS + MH,
             "W4_c351": EXPECT + LAG + CLAIMS + MH}
    series = {}   # (comp, target) -> (params, dev_df, oos_df)
    results = {}
    for cname, feats in comps.items():
        for tname, tcol in TARGETS.items():
            params, dev_df, oos_df = sel_and_run(FP, feats, tcol)
            series[(cname, tname)] = (params, dev_df, oos_df)
            print(cname, tname, "params", params, "DEV", round(metrics(dev_df)["rmse"], 4),
                  "OOS", round(metrics(oos_df)["rmse"], 4), flush=True)
            if cname == "S2":
                ref = w1["S2_mh1"][tname]["oos"]["rmse"]
                got = metrics(oos_df)["rmse"]
                print("  S2 reproduction check:", round(got, 6), "vs wave1", round(ref, 6),
                      "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
    for cname in ("W4_c340", "W4_c351"):
        results[cname] = {}
        for tname in TARGETS:
            params, dev_df, oos_df = series[(cname, tname)]
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))

    paired_all = {}
    for ename, members, wtxt in (("W4_ens_239_340", ["S2", "W4_c340"], "50:50"),
                                 ("W4_ens_239_340_351", ["S2", "W4_c340", "W4_c351"], "等重み")):
        results[ename] = {}
        for tname in TARGETS:
            dev_e = ens_frame([series[(m, tname)][1] for m in members])
            oos_e = add_intervals(ens_frame([series[(m, tname)][2] for m in members]))
            dm, om = metrics(dev_e), metrics(oos_e)
            results[ename][tname] = {"params": {"ensemble": " + ".join(members), "weights": wtxt},
                                     "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_e.to_parquet(os.path.join(BASE, f"pred_{ename}_{tname}.parquet"))
            print(ename, tname, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4), flush=True)
        s3 = pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_core.parquet")) if tname else None
    # paired (コア中心): アンサンブル vs S2 / vs C340 / vs S3、2者 vs 3者
    def loadp(name, tname):
        return pd.read_parquet(os.path.join(BASE, f"pred_{name}_{tname}.parquet"))
    for tname in TARGETS:
        e2 = loadp("W4_ens_239_340", tname); e3 = loadp("W4_ens_239_340_351", tname)
        s2o = series[("S2", tname)][2]; c340o = add_intervals(series[("W4_c340", tname)][2])
        s3o = loadp("S3_mh0", tname)
        paired_all.update(paired(e2, s2o, f"ens2_vs_S2_{tname}"))
        paired_all.update(paired(e2, c340o, f"ens2_vs_c340_{tname}"))
        paired_all.update(paired(e2, s3o, f"ens2_vs_S3_{tname}"))
        paired_all.update(paired(e3, e2, f"ens3_vs_ens2_{tname}"))
    json.dump({"results": results, "paired": paired_all, "scoring_diag": diag},
              open(os.path.join(BASE, "results_p2_wave4.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave4.json")
    print(json.dumps(paired_all, indent=1, default=str))

if __name__ == "__main__":
    main()
