"""フェーズ2 第9弾 (PHASE2.md の事前固定どおり)。
  EXP2-0029 W9_ens_s3_c351claims_v : S3 + claims だけの再構築版 c351 の 50:50
                                     (EXP2-0017 の再評価・有効な情報だけ版)
  EXP2-0030 W9_ppi0                : S3 + 公表日ゲート付き PPI 当月ブロック
  EXP2-0031 W9_ppi0_claims_v       : S3 + claims 3再構築 + ゲート付き PPI 当月
  診断 (レジストリ外): W9_ppi1_diag = S3 + PPI lag1 (同一ビンテージ内 M-1 月値。旧ルール)
土台 S3 は再生成して第1弾の OOS 再現を確認してから使う。
PPI ゲート付き列は panel_ppi_gated.parquet (ALFRED PPIACO ビンテージから構築)。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, LAG

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)
MH = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]
EXPECT_V = ["mich__diff_v", "mich__lvl_v", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
EXPECT_CUR = ["mich__diff", "mich__lvl", "t10yie__diff", "t10yie__lvl", "t5yie__diff", "t5yie__lvl"]
CLAIMS_CUR = ["icsa__chg1", "icsa__peakdrop12", "icsa__dev36"]
PPI_G = ["ppi__mom0_g", "ppi__mom3_0_g"]
PPI_1 = ["ppi__mom1_v"]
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


def ens_frame(dfs):
    ps = [d.set_index("origin")["pred"] for d in dfs]
    y = dfs[0].set_index("origin")["y"]
    yp = dfs[0].set_index("origin")["y_prev"]
    P = pd.concat(ps, axis=1).dropna()
    return pd.DataFrame({"origin": P.index, "y": y.reindex(P.index).values,
                         "pred": P.mean(axis=1).values, "y_prev": yp.reindex(P.index).values})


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
    ppi = pd.read_parquet(os.path.join(BASE, "panel_ppi_gated.parquet"))
    FP = panel.copy()
    for c in ("mich__diff_v", "mich__lvl_v", "icsa__lvl_v", "icsa__diff_v",
              "icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"):
        FP[c] = vint[c].reindex(FP.index)
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP[c] = p1panel[c].reindex(FP.index)
    mask_pre2003 = FP.index < pd.Timestamp("2003-01-01")
    for c in EXPECT_CUR + CLAIMS_CUR:
        FP.loc[mask_pre2003, c] = np.nan
    for c in PPI_G + PPI_1:
        FP[c] = ppi[c].reindex(FP.index)

    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    comps = {"S3": S3,
             "W9_c351claims_v": LAG + CLAIMS_V + MH,
             "W9_ppi0": S3 + PPI_G,
             "W9_ppi0_claims_v": S3 + CLAIMS_V + PPI_G,
             "W9_ppi1_diag": S3 + PPI_1}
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
    for cname in ("W9_c351claims_v", "W9_ppi0", "W9_ppi0_claims_v"):
        results[cname] = {}
        for tname in TARGETS:
            params, dev_df, oos_df = series[(cname, tname)]
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
    diag = {}
    for cname in ("W9_ppi1_diag",):
        diag[cname] = {}
        for tname in TARGETS:
            params, dev_df, oos_df = series[(cname, tname)]
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            diag[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                  "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))

    # EXP2-0029: S3 + claims だけの再構築版 c351 の 50:50
    paired_all = {}
    results["W9_ens_s3_c351claims_v"] = {}
    for tname in TARGETS:
        dev_e = ens_frame([series[("S3", tname)][1], series[("W9_c351claims_v", tname)][1]])
        oos_e = add_intervals(ens_frame([series[("S3", tname)][2], series[("W9_c351claims_v", tname)][2]]))
        dm, om = metrics(dev_e), metrics(oos_e)
        results["W9_ens_s3_c351claims_v"][tname] = {"params": {"ensemble": "S3 + W9_c351claims_v", "weights": "50:50"},
                                                   "dev": dm, "oos": om,
                                                   "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
        oos_e.to_parquet(os.path.join(BASE, f"pred_W9_ens_s3_c351claims_v_{tname}.parquet"))
        print("W9_ens_s3_c351claims_v", tname, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4), flush=True)

    def loadp(name, tname):
        return pd.read_parquet(os.path.join(BASE, f"pred_{name}_{tname}.parquet"))
    for tname in TARGETS:
        s3o = series[("S3", tname)][2]
        c351c = loadp("W9_c351claims_v", tname)
        e29 = loadp("W9_ens_s3_c351claims_v", tname)
        p30 = loadp("W9_ppi0", tname)
        p31 = loadp("W9_ppi0_claims_v", tname)
        d1 = loadp("W9_ppi1_diag", tname)
        e27 = loadp("W8_claims_v", tname)
        old17 = loadp("W5_ens_s3_c351", tname)
        old28 = loadp("W8_ens_s3_c351v", tname)
        old14 = loadp("W4_c351", tname)
        paired_all.update(paired(e29, s3o, f"ens29_vs_S3_{tname}"))
        paired_all.update(paired(e29, old17, f"ens29_vs_old0017_{tname}"))
        paired_all.update(paired(e29, e27, f"ens29_vs_0027_{tname}"))
        paired_all.update(paired(e29, old28, f"ens29_vs_0028_{tname}"))
        paired_all.update(paired(c351c, old14, f"c351claims_v_vs_old0014_{tname}"))
        paired_all.update(paired(p30, s3o, f"ppi0_vs_S3_{tname}"))
        paired_all.update(paired(p30, d1, f"ppi0_vs_ppi1_{tname}"))
        paired_all.update(paired(p31, s3o, f"ppi0claims_vs_S3_{tname}"))
        paired_all.update(paired(p31, e27, f"ppi0claims_vs_0027_{tname}"))
        paired_all.update(paired(p31, p30, f"ppi0claims_vs_ppi0_{tname}"))
        paired_all.update(paired(d1, s3o, f"ppi1_vs_S3_{tname}"))

    gate = json.load(open(os.path.join(BASE, "ppi_gate_report.json")))
    oos_months = [t for t in FP.index if pd.Timestamp("2020-01-01") <= t <= pd.Timestamp("2026-10-01")]
    gate_oos = {"n_oos_months": len(oos_months),
                "n_gate_on_in_oos": int(sum(1 for t in oos_months if pd.notna(ppi.loc[t, "ppi__mom0_g"]) if t in ppi.index)),
                "n_gate_on_in_oos_common78": None}
    common78 = [t for t in oos_months if t.strftime("%Y-%m") not in ("2025-10", "2025-11", "2025-12", "2026-01")]
    gate_oos["n_gate_on_in_oos_common78"] = int(sum(1 for t in common78 if t in ppi.index and pd.notna(ppi.loc[t, "ppi__mom0_g"])))
    json.dump({"results": results, "diagnostics": diag, "paired": paired_all,
               "gate_report": gate, "gate_oos": gate_oos},
              open(os.path.join(BASE, "results_p2_wave9.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave9.json")
    print(json.dumps(paired_all, indent=1, default=str))
    print(json.dumps(gate_oos, indent=1, default=str))


if __name__ == "__main__":
    main()
