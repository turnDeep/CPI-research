"""フェーズ2 第14弾 (PHASE2.md の事前固定どおり)。
  EXP2-0045 W14_ppi_fill          : S3 + 埋め PPI ブロック (mom0_f / mom3_0_f)
  EXP2-0046 W14_ppi_fill_claims_v : S3 + claims 3再構築 + 埋め PPI ブロック
  EXP2-0047 W14_ppi_fill_mom0only: S3 + ppi__mom0_f のみ (mom3 なしの対照)
埋め列は panel_ppi_filled.parquet (ALFRED PPIACO ビンテージから構築)。
土台 S3 は再生成して第1弾の OOS 再現を確認してから使う。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, LAG

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
MH = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
EXPECT_CUR = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_CUR = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
PPI_F = ["ppi__mom0_f", "ppi__mom3_0_f"]
S3 = SETS["S3_mh0"]


def sel_and_run(FP, feats, tcol):
    best = None
    for params in GRID:
        m = metrics(backtest(FP, feats, tcol, params, *DEV))
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    dev_df = backtest(FP, feats, tcol, best[1], *DEV)
    oos_df = backtest(FP, feats, tcol, best[1], *OOS)
    return best[1], dev_df, oos_df


def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    p1panel = pd.read_parquet(os.path.join(P1, "data", "panel.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    ppif = pd.read_parquet(os.path.join(BASE, "panel_ppi_filled.parquet"))
    FP = panel.copy()
    for c in ("mich__diff_v", "mich__lvl_v", "icsa__lvl_v", "icsa__diff_v",
              "icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"):
        FP[c] = vint[c].reindex(FP.index)
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP[c] = p1panel[c].reindex(FP.index)
    mask_pre2003 = FP.index < pd.Timestamp("2003-01-01")
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP.loc[mask_pre2003, c] = np.nan
    for c in PPI_F:
        FP[c] = ppif[c].reindex(FP.index)

    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    comps = {"S3": S3,
             "W14_ppi_fill": S3 + PPI_F,
             "W14_ppi_fill_claims_v": S3 + CLAIMS_V + PPI_F,
             "W14_ppi_fill_mom0only": S3 + ["ppi__mom0_f"]}
    series = {}
    results = {}
    for cname, feats in comps.items():
        for tname, tcol in TARGETS.items():
            params, dev_df, oos_df = sel_and_run(FP, feats, tcol)
            series[(cname, tname)] = (params, dev_df, oos_df)
            print(cname, tname, "params", params, "DEV", round(metrics(dev_df)["rmse"], 4),
                  "OOS", round(metrics(oos_df)["rmse"], 4), "n_dev", metrics(dev_df)["n"],
                  "n_oos", metrics(oos_df)["n"], flush=True)
            if cname == "S3":
                ref = w1["S3_mh0"][tname]["oos"]["rmse"]
                got = metrics(oos_df)["rmse"]
                print("  S3 reproduction check:", round(got, 6), "vs wave1", round(ref, 6),
                      "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
    for cname in ("W14_ppi_fill", "W14_ppi_fill_claims_v", "W14_ppi_fill_mom0only"):
        results[cname] = {}
        for tname in TARGETS:
            params, dev_df, oos_df = series[(cname, tname)]
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))

    def loadp(name, tname):
        return pd.read_parquet(os.path.join(BASE, f"pred_{name}_{tname}.parquet"))
    paired_all = {}
    for tname in TARGETS:
        s3o = series[("S3", tname)][2]
        p45 = loadp("W14_ppi_fill", tname)
        p46 = loadp("W14_ppi_fill_claims_v", tname)
        p47 = loadp("W14_ppi_fill_mom0only", tname)
        b20 = loadp("W6_bu_goodsalpha", tname)
        e27 = loadp("W8_claims_v", tname)
        ppi1 = loadp("W9_ppi1_diag", tname)
        paired_all.update(paired(p45, s3o, f"ppi_fill_vs_S3_{tname}"))
        paired_all.update(paired(p45, b20, f"ppi_fill_vs_0020_{tname}"))
        paired_all.update(paired(p45, e27, f"ppi_fill_vs_0027_{tname}"))
        paired_all.update(paired(p45, ppi1, f"ppi_fill_vs_ppi1diag_{tname}"))
        paired_all.update(paired(p46, s3o, f"ppi_fill_claims_vs_S3_{tname}"))
        paired_all.update(paired(p46, e27, f"ppi_fill_claims_vs_0027_{tname}"))
        paired_all.update(paired(p46, p45, f"ppi_fill_claims_vs_ppi_fill_{tname}"))
        paired_all.update(paired(p47, s3o, f"ppi_fill_mom0only_vs_S3_{tname}"))
        paired_all.update(paired(p47, p45, f"ppi_fill_mom0only_vs_ppi_fill_{tname}"))
        paired_all.update(paired(p47, ppi1, f"ppi_fill_mom0only_vs_ppi1diag_{tname}"))

    fill = json.load(open(os.path.join(BASE, "ppi_fill_report.json")))
    json.dump({"results": results, "paired": paired_all, "fill_report": fill},
              open(os.path.join(BASE, "results_p2_wave14.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave14.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
