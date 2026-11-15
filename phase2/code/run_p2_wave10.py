"""フェーズ2 第10弾 (PHASE2.md の事前固定どおり)。
  診断 EXP2-0032 W10_onset_class : 急変9か月の「情報あり/なし」分類
  EXP2-0033 W10_hl30     : EXP2-0027 土台で半減期 30 か月 (速い反応)
  EXP2-0034 W10_hl120    : EXP2-0027 土台で半減期 120 か月 (遅い反応・対照)
  EXP2-0035 W10_alpha003 : EXP2-0027 土台で alpha=0.003, l1=0.5 設計固定
土台 = S3 + claims 3再構築 (icsa__chg1_v / icsa__peakdrop12_v / icsa__dev36_v)。
半減期 60 の S3 を再生成し第1弾の OOS 再現を確認してから使う。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import backtest, add_intervals, metrics, SETS, GRID, DEV, OOS, TARGETS, LAG, MIN_TRAIN

BASE = os.path.dirname(os.path.abspath(__file__))
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
S3 = SETS["S3_mh0"]
BASE0027 = S3 + CLAIMS_V
FAST = {"mh0__mom": 1.0, "gasregw__mom": 1.0, "dcoilbrenteu__mom": 1.0, "icsa__chg1_v": 1.0}
SHOCK = ["2020-03", "2020-04", "2020-05", "2020-07", "2021-04",
         "2021-07", "2021-10", "2022-07", "2022-10"]


def backtest_hl(panel, feats, tcol, params, start, end, hl):
    usable = panel[feats + [tcol]].dropna()
    origins = [t for t in usable.index if pd.Timestamp(start) <= t <= pd.Timestamp(end)]
    y_all = panel[tcol]
    rows = []
    for o in origins:
        train = usable[usable.index < o]
        if len(train) < MIN_TRAIN:
            continue
        ages = (o - train.index).days / 30.4375
        w = 0.5 ** (ages / float(hl))
        model = Pipeline([("sc", StandardScaler()),
                          ("m", ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"], max_iter=8000))])
        model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
        pred = float(model.predict(usable.loc[[o], feats].values)[0])
        rows.append({"origin": o, "y": float(usable.loc[o, tcol]), "pred": pred,
                     "y_prev": float(y_all.shift(1).loc[o])})
    return pd.DataFrame(rows)


def sel_and_run(FP, feats, tcol, hl):
    best = None
    for params in GRID:
        m = metrics(backtest_hl(FP, feats, tcol, params, *DEV, hl))
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    dev_df = backtest_hl(FP, feats, tcol, best[1], *DEV, hl)
    oos_df = backtest_hl(FP, feats, tcol, best[1], *OOS, hl)
    return best[1], dev_df, oos_df


def paired(a_df, b_df, key):
    a = a_df.set_index("origin"); b = b_df.set_index("origin")
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def shock_share(oos_df):
    d = oos_df.copy()
    d["m"] = d["origin"].dt.strftime("%Y-%m")
    d["sq"] = (d["pred"] - d["y"]) ** 2
    tot = float(d["sq"].sum())
    sh = d[d["m"].isin(SHOCK)]
    return {"shock_sse_share": float(sh["sq"].sum() / tot) if tot else None,
            "shock_n": int(len(sh)),
            "shock_rmse": float(np.sqrt(np.mean(sh["sq"]))) if len(sh) else None}


def main():
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)

    # ---- 診断 EXP2-0032: 急変9か月の分類 ----
    sig = {c: float(FP[c].std()) for c in FAST}
    cls = {}
    for m in SHOCK:
        o = pd.Timestamp(m + "-01")
        row = FP.loc[o]
        dy = float(row["y_p2_core"] - FP["y_p2_core"].shift(1).loc[o])
        hits = {}
        for c in FAST:
            v = float(row[c])
            # claims は増加=悪化なので Δy と逆符号が「同方向」
            s = -np.sign(v) if c == "icsa__chg1_v" else np.sign(v)
            hits[c] = {"value": v, "sigma": v / sig[c],
                       "same_direction_1sigma": bool(s == np.sign(dy) and abs(v) >= sig[c])}
        info = any(h["same_direction_1sigma"] for h in hits.values())
        cls[m] = {"dy": dy, "features": hits,
                  "class": "反応不足 (情報はあった)" if info else "情報自体がなかった"}
    print("classification:", json.dumps({m: cls[m]["class"] for m in SHOCK}, ensure_ascii=False), flush=True)

    # ---- S3 再現確認 (半減期 60) ----
    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]
    s3_oos = {}
    for tname, tcol in TARGETS.items():
        params, dev_df, oos_df = sel_and_run(FP, S3, tcol, 60)
        ref = w1["S3_mh0"][tname]["oos"]["rmse"]
        got = metrics(oos_df)["rmse"]
        print("S3", tname, "params", params, "OOS", round(got, 6), "vs wave1", round(ref, 6),
              "OK" if abs(got - ref) < 1e-9 else "MISMATCH", flush=True)
        s3_oos[tname] = oos_df

    # ---- EXP2-0027 の保存済み予測 (paired t の比較相手) ----
    ref0027 = {}
    for tname in TARGETS:
        ref0027[tname] = pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{tname}.parquet"))

    results, paired_all = {}, {}
    arms = [("W10_hl30", 30, None), ("W10_hl120", 120, None),
            ("W10_alpha003", 60, {"alpha": 0.003, "l1_ratio": 0.5})]
    for cname, hl, fixed in arms:
        results[cname] = {}
        for tname, tcol in TARGETS.items():
            if fixed is None:
                params, dev_df, oos_df = sel_and_run(FP, BASE0027, tcol, hl)
            else:
                params = fixed
                dev_df = backtest_hl(FP, BASE0027, tcol, params, *DEV, hl)
                oos_df = backtest_hl(FP, BASE0027, tcol, params, *OOS, hl)
            oos_i = add_intervals(oos_df)
            dm, om = metrics(dev_df), metrics(oos_i)
            om.update(shock_share(oos_i))
            results[cname][tname] = {"params": params, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_i.to_parquet(os.path.join(BASE, f"pred_{cname}_{tname}.parquet"))
            print(cname, tname, "params", params, "DEV", round(dm["rmse"], 4),
                  "OOS", round(om["rmse"], 4), "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "shock_share", round(om["shock_sse_share"], 3), flush=True)
            paired_all.update(paired(oos_i, ref0027[tname], f"{cname}_vs_0027_{tname}"))
            paired_all.update(paired(oos_i, s3_oos[tname], f"{cname}_vs_S3_{tname}"))

    out = {"results": results, "diagnostics": {"W10_onset_class": cls},
           "paired": paired_all,
           "sigma": sig,
           "note": "半減期は run_p2.backtest の 60 か月固定を波スクリプト内の backtest_hl で置換。"}
    with open(os.path.join(BASE, "results_p2_wave10.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("SAVED results_p2_wave10.json")


if __name__ == "__main__":
    main()
