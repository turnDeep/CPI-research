"""フェーズ2 第13弾 (PHASE2.md の事前固定どおり)。
フロンティア項目5: 候補条件を満たした単体と S3・EXP2-0017 系の条件維持アンサンブル。
  EXP2-0042 W13_ens_s3_energy       : S3 + エネルギー (EXP2-0038) の 50:50
  EXP2-0043 W13_ens_0027_energy    : EXP2-0027 + エネルギーの 50:50
  EXP2-0044 W13_ens_s3_0027_energy : S3 + EXP2-0027 + エネルギーの等重み 3者
各構成モデルは自身の DEV 選定パラメータを固定して再生成し (再選定なし)、
OOS が公開値と完全一致することを確認してから平均する。混合比の探索なし。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import backtest, add_intervals, metrics, SETS, DEV, OOS, TARGETS, LAG

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)

ENERGY = ["dcoilbrenteu__mom", "dcoilbrenteu__mom3", "dcoilwtico__mom", "dcoilwtico__mom3",
          "dhhngsp__mom", "dhhngsp__mom3", "gasregw__mom", "gasregw__mom3"]
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
MH = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]

PARAMS = {
    "S3": {"headline": {"alpha": 0.03, "l1_ratio": 0.8}, "core": {"alpha": 0.01, "l1_ratio": 0.8}},
    "W8_claims_v": {"headline": {"alpha": 0.03, "l1_ratio": 0.8}, "core": {"alpha": 0.01, "l1_ratio": 0.5}},
    "W11_energy": {"headline": {"alpha": 0.03, "l1_ratio": 0.5}, "core": {"alpha": 0.03, "l1_ratio": 0.5}},
}
REF_FILES = {"S3": "results_p2_wave1.json", "W8_claims_v": "results_p2_wave8.json",
             "W11_energy": "results_p2_wave11.json"}
REF_KEYS = {"S3": "S3_mh0", "W8_claims_v": "W8_claims_v", "W11_energy": "W11_energy"}


def load_ref_oos():
    ref = {}
    for cname, fname in REF_FILES.items():
        d = json.load(open(os.path.join(BASE, fname)))["results"][REF_KEYS[cname]]
        ref[cname] = {t: d[t]["oos"]["rmse"] for t in TARGETS}
    return ref


def run_fixed(FP, feats, tcol, params):
    dev_df = backtest(FP, feats, tcol, params, *DEV)
    oos_df = backtest(FP, feats, tcol, params, *OOS)
    return dev_df, oos_df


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
    FP = panel.copy()
    for c in ENERGY:
        FP[c] = p1panel[c].reindex(FP.index)
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    missing = [c for c in ENERGY + CLAIMS_V + LAG + MH if c not in FP.columns]
    assert not missing, f"missing columns: {missing}"

    feats = {"S3": SETS["S3_mh0"],
             "W8_claims_v": SETS["S3_mh0"] + CLAIMS_V,
             "W11_energy": ENERGY + LAG + CLAIMS_V + MH}
    frames = {"S3": "panel", "W8_claims_v": "FP", "W11_energy": "FP"}
    REF_OOS = load_ref_oos()

    # ---- 構成モデルの再生成 + OOS 再現確認 ----
    comp = {}
    for cname in ("S3", "W8_claims_v", "W11_energy"):
        comp[cname] = {}
        src = panel if frames[cname] == "panel" else FP
        for tname, tcol in TARGETS.items():
            dev_df, oos_df = run_fixed(src, feats[cname], tcol, PARAMS[cname][tname])
            got = metrics(oos_df)["rmse"]
            ref = REF_OOS[cname][tname]
            print(cname, tname, "params", PARAMS[cname][tname], "DEV", round(metrics(dev_df)["rmse"], 4),
                  "OOS", round(got, 6), "vs published", ref,
                  "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
            assert abs(got - ref) < 1e-9, f"{cname} {tname} reproduction failed"
            comp[cname][tname] = (dev_df, oos_df)

    # ---- アンサンブル 3件 ----
    ens_defs = {
        "W13_ens_s3_energy": ["S3", "W11_energy"],
        "W13_ens_0027_energy": ["W8_claims_v", "W11_energy"],
        "W13_ens_s3_0027_energy": ["S3", "W8_claims_v", "W11_energy"],
    }
    results, paired_all = {}, {}
    ref0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    ref0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    for ename, members in ens_defs.items():
        results[ename] = {}
        for tname in TARGETS:
            dev_e = ens_frame([comp[m][tname][0] for m in members])
            oos_e = add_intervals(ens_frame([comp[m][tname][1] for m in members]))
            dm, om = metrics(dev_e), metrics(oos_e)
            results[ename][tname] = {"params": {"ensemble": " + ".join(members),
                                                "weights": "50:50" if len(members) == 2 else "equal 1/3"},
                                     "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_e.to_parquet(os.path.join(BASE, f"pred_{ename}_{tname}.parquet"))
            print(ename, tname, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4), "naive", round(om["naive_rmse"], 4),
                  "candidate", results[ename][tname]["candidate"], flush=True)
            paired_all.update(paired(oos_e, ref0020[tname], f"{ename}_vs_0020_{tname}"))
            paired_all.update(paired(oos_e, ref0027[tname], f"{ename}_vs_0027_{tname}"))
            paired_all.update(paired(oos_e, comp["S3"][tname][1], f"{ename}_vs_S3_{tname}"))
            paired_all.update(paired(oos_e, comp["W11_energy"][tname][1], f"{ename}_vs_energy_{tname}"))
            if "W8_claims_v" not in members:
                paired_all.update(paired(oos_e, comp["W8_claims_v"][tname][1], f"{ename}_vs_0027regen_{tname}"))

    out = {"results": results, "paired": paired_all,
           "note": "フロンティア項目5。構成モデルは自身の DEV 選定パラメータを固定して再生成し、OOS が公開値と完全一致することを確認してから平均 (混合比の探索なし)。"}
    with open(os.path.join(BASE, "results_p2_wave13.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave13.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
