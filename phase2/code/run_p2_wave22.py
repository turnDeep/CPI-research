"""フェーズ2 第22弾 (PHASE2.md の事前固定どおり)。
打開フロンティア項目2(c): ADP 雇用と NFIB 価格計画。
  EXP2-0068 W22_adp        : S3 + ADP 3列、GRID 選定 (DEV、MIN_TRAIN=60)
  EXP2-0069 W22_adp_claims : EXP2-0027 (S3+claims) + ADP 3列、GRID 選定 (DEV、MIN_TRAIN=60)
  EXP2-0070 W22_nfib       : S3 + NFIB 計画 3列、S3 の DEV 選定パラメータを固定 (選定なし)、
                             MIN_TRAIN=36、探索的評価 (DEV 起源なし、candidate=false)
ADP は 2010-01 開始のため DEV n=57 (2015-04〜2019-12)。OOS は n=78。
NFIB 特徴量は 2020-04 開始のため DEV 起源は存在せず、OOS は 2023-04〜2026-10 で n=39。
対照として S3 を同一 backtest で再生成し、OOS RMSE が公表値と完全一致することを確認する。
診断 (候補外): nfib__lvl / nfib_actual__lvl と y との相関 (OOS 月のみ)。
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
ADP = ["adp__chg", "adp__chg_l1", "adp__avg3"]
NFIB = ["nfib__lvl", "nfib__chg", "nfib__chg_l1"]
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
    feats = pd.read_parquet(os.path.join(BASE, "adp_nfib_features.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in ADP + NFIB + ["nfib_actual__lvl"]:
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
        "W22_adp": (S3 + ADP, "grid", 60, 57, 78),
        "W22_adp_claims": (S3 + CLAIMS_V + ADP, "grid", 60, 57, 78),
        "W22_nfib": (S3 + NFIB, "fixed", 36, 0, 39),
    }
    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}
    results, paired_all = {}, {}

    for cname, (feats_, mode, min_train, exp_dev_n, exp_oos_n) in arms.items():
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            if mode == "grid":
                dev_m, bp, dev_df = select_dev(FP, feats_, tcol, min_train=min_train)
                assert metrics(dev_df)["n"] == exp_dev_n, \
                    f"{cname} {tname} DEV n={metrics(dev_df)['n']}, expected {exp_dev_n}"
            else:
                bp = S3_PARAMS[tname]
                dev_df = backtest(FP, feats_, tcol, bp, *DEV, min_train=min_train)
                dev_m = {"rmse": None, "mae": None, "bias": None, "n": 0, "naive_rmse": None,
                         "onset_rmse": None, "onset_n": 0, "tracking_big": None, "var_ratio": None,
                         "hit1": None, "pi80_cov": None, "pi80_width": None, "pi80_is": None,
                         "pi95_cov": None, "pi95_width": None, "pi95_is": None, "pi_n": 0} \
                    if len(dev_df) == 0 else metrics(dev_df)
                assert len(dev_df) == 0, f"{cname} {tname} DEV should be empty, got {len(dev_df)} rows"
            oos_df = add_intervals(backtest(FP, feats_, tcol, bp, *OOS, min_train=min_train))
            om = metrics(oos_df)
            assert om["n"] == exp_oos_n, f"{cname} {tname} OOS n={om['n']}, expected {exp_oos_n}"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = (dev_m.get("rmse") is not None and dev_m["rmse"] < dev_m["naive_rmse"]
                    and om["rmse"] < om["naive_rmse"]) if mode == "grid" else False
            results[cname][tname] = {
                "params": dict(bp, features=feats_, min_train=min_train),
                "dev": dev_m, "oos": om, "candidate": bool(cand)}
            print(cname, tname, "params", bp, "DEV n", dev_m["n"],
                  "DEV", None if dev_m["rmse"] is None else round(dev_m["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "candidate", results[cname][tname]["candidate"], flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            paired_all.update(paired(oos_df, ref_s3[tname], f"{cname}_vs_S3_{tname}"))
            paired_all.update(paired(oos_df, ref_0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_df, ref_0020[tname], f"{cname}_vs_0020_{tname}"))
    # 腕間の paired t (同一対象)
    for tname in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W22_adp_{tname}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W22_adp_claims_{tname}.parquet"))
        c = pd.read_parquet(os.path.join(BASE, f"pred_W22_nfib_{tname}.parquet"))
        paired_all.update(paired(a, b, f"adp_vs_adp_claims_{tname}"))
        paired_all.update(paired(a, c, f"adp_vs_nfib_{tname}"))

    # ---- 診断 (候補外): NFIB 水準と y との相関 (OOS 月のみ) ----
    try:
        oos_idx = pd.date_range("2020-01-01", "2026-10-01", freq="MS")
        dj = pd.DataFrame({"nfib_plans_lvl": feats["nfib__lvl"],
                           "nfib_actual_lvl": feats["nfib_actual__lvl"],
                           "y_core": panel["y_p2_core"], "y_head": panel["y_p2"]}).loc[oos_idx].dropna()
        print("diagnostic (OOS months, NOT a feature):")
        print("  n =", len(dj))
        print("  corr nfib_plans_lvl vs y_core:", round(float(dj["nfib_plans_lvl"].corr(dj["y_core"])), 3))
        print("  corr nfib_plans_lvl vs y_head:", round(float(dj["nfib_plans_lvl"].corr(dj["y_head"])), 3))
        print("  corr nfib_actual_lvl vs y_core:", round(float(dj["nfib_actual_lvl"].corr(dj["y_core"])), 3))
        print("  corr nfib_actual_lvl vs y_head:", round(float(dj["nfib_actual_lvl"].corr(dj["y_head"])), 3))
        print("  corr nfib_plans_lvl vs nfib_actual_lvl:",
              round(float(dj["nfib_plans_lvl"].corr(dj["nfib_actual_lvl"])), 3))
    except Exception as e:
        print("diagnostic NFIB correlation skipped:", e)

    json.dump({"results": results, "paired": paired_all},
              open(os.path.join(BASE, "results_p2_wave22.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave22.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
