"""フェーズ2 第23弾 (PHASE2.md の事前固定どおり)。
打開フロンティア項目2(d): 輸入物価指数 (FRED IR / IREXFUELS、ALFRED 締切時点ビンテージ)。
  EXP2-0071 W23_imp        : S3 + imp 3列 (M-1/mom_l1/avg3)、GRID 選定 (DEV、MIN_TRAIN=60)
  EXP2-0072 W23_imp_claims : EXP2-0027 (S3+claims) + imp 3列、GRID 選定 (DEV、MIN_TRAIN=60)
  EXP2-0073 W23_imp_xf     : S3 + imp_xf 3列 (燃料除き)、GRID 選定 (DEV、MIN_TRAIN=60)
特徴量は 2010-02 開始のため DEV n=59 (2015-02〜2019-12)。OOS は n=78。
対照として S3 を同一 backtest で再生成し、OOS RMSE が公表値と完全一致することを確認する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
IMP = ["imp__mom", "imp__mom_l1", "imp__avg3"]
IMP_XF = ["imp_xf__mom", "imp_xf__mom_l1", "imp_xf__avg3"]
S3 = SETS["S3_mh0"]
S3_PARAMS = {"headline": {"alpha": 0.03, "l1_ratio": 0.8},
             "core": {"alpha": 0.01, "l1_ratio": 0.8}}
REF_FILES = {"S3": ("results_p2_wave1.json", "S3_mh0"),
             "W8_claims_v": ("results_p2_wave8.json", "W8_claims_v"),
             "W6_bu_goodsalpha": ("results_p2_wave6.json", "W6_bu_goodsalpha")}


def load_ref_oos():
    ref = {}
    for cname, (fname, key) in REF_FILES.items():
        d = json.load(open(os.path.join(BASE, fname)))["results"][key]
        ref[cname] = {t: d[t]["oos"]["rmse"] for t in TARGETS}
    return ref


REF_OOS = load_ref_oos()


def backtest(panel, feats, tcol, params, start, end, min_train=60):
    usable = panel[feats + [tcol]].dropna()
    origins = [t for t in usable.index if pd.Timestamp(start) <= t <= pd.Timestamp(end)]
    y_all = panel[tcol]
    rows = []
    for o in origins:
        train = usable[usable.index < o]
        if len(train) < min_train:
            continue
        ages = (o - train.index).days / 30.4375
        w = 0.5 ** (ages / 60.0)
        model = Pipeline([("sc", StandardScaler()),
                          ("m", ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"],
                                           max_iter=8000))])
        model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
        pred = float(model.predict(usable.loc[[o], feats].values)[0])
        rows.append({"origin": o, "y": float(usable.loc[o, tcol]), "pred": pred,
                     "y_prev": float(y_all.shift(1).loc[o])})
    return pd.DataFrame(rows)


def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def onset_sse_share(df):
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    tot = float(np.sum((d["pred"] - d["y"]) ** 2))
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    on = float(np.sum((onset["pred"] - onset["y"]) ** 2)) if len(onset) else 0.0
    return on / tot if tot > 0 else None


def select_dev(panel, feats, tcol, min_train=60):
    best = None
    for params in GRID:
        df = backtest(panel, feats, tcol, params, *DEV, min_train=min_train)
        m = metrics(df)
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params, df)
    return best


def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    feats = pd.read_parquet(os.path.join(BASE, "imp_features.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in IMP + IMP_XF:
        FP[c] = feats[c].reindex(FP.index)
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)

    # ---- 対照: S3 を同一 backtest で再生成し公表値と一致することを確認 ----
    for tname, tcol in TARGETS.items():
        oos_df = backtest(FP, S3, tcol, S3_PARAMS[tname], *OOS)
        got = metrics(oos_df)["rmse"]
        ref = REF_OOS["S3"][tname]
        print("control S3", tname, "OOS", round(got, 6), "vs published", ref,
              "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
        assert abs(got - ref) < 1e-9, f"S3 {tname} reproduction failed"
        assert metrics(oos_df)["n"] == 78

    arms = {
        "W23_imp": (S3 + IMP, 59, 78),
        "W23_imp_claims": (S3 + CLAIMS_V + IMP, 59, 78),
        "W23_imp_xf": (S3 + IMP_XF, 59, 78),
    }
    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    results, paired_all = {}, {}

    for cname, (feats_, exp_dev_n, exp_oos_n) in arms.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            dev_m, bp, dev_df = select_dev(FP, feats_, tcol, min_train=60)
            assert metrics(dev_df)["n"] == exp_dev_n, \
                f"{cname} {tname} DEV n={metrics(dev_df)['n']}, expected {exp_dev_n}"
            oos_df = add_intervals(backtest(FP, feats_, tcol, bp, *OOS, min_train=60))
            om = metrics(oos_df)
            assert om["n"] == exp_oos_n, f"{cname} {tname} OOS n={om['n']}, expected {exp_oos_n}"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = bool(dev_m["rmse"] < dev_m["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            results[cname][tname] = {
                "params": dict(bp, features=feats_, min_train=60),
                "dev": dev_m, "oos": om, "candidate": cand}
            print(cname, tname, "params", bp, "DEV n", dev_m["n"],
                  "DEV", round(dev_m["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "candidate", cand, flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            paired_all.update(paired(oos_df, ref_s3[tname], f"{cname}_vs_S3_{tname}"))
            paired_all.update(paired(oos_df, ref_0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_df, ref_0020[tname], f"{cname}_vs_0020_{tname}"))
    # 腕間の paired t (同一対象)
    for tname in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W23_imp_{tname}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W23_imp_claims_{tname}.parquet"))
        c = pd.read_parquet(os.path.join(BASE, f"pred_W23_imp_xf_{tname}.parquet"))
        paired_all.update(paired(a, b, f"imp_vs_imp_claims_{tname}"))
        paired_all.update(paired(a, c, f"imp_vs_imp_xf_{tname}"))

    json.dump({"results": results, "paired": paired_all},
              open(os.path.join(BASE, "results_p2_wave23.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave23.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
