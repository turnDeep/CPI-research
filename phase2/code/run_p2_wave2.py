"""フェーズ2 第2弾: ボトムアップ移植の統制対照 (PHASE2.md の事前固定どおり)。
EXP2-0005 (W2_bu_base): 4セルBU (食料/エネルギー/コア財/サービス、初回公表値ベース)。
  コア財セルは中古車・新車・その他(残差) に分割し内部集約 (フェーズ1 BottomUpSplitEN 方式)。
  中古車サブモデル = 自系列ラグ + Manheimラグ (mom1/mom2/avg3)。
EXP2-0006 (W2_bu_mh0): 中古車サブモデルにだけ Manheim lag0 (mh0 3本) を追加。他は全て同一。
(alpha, l1) は対象ごとに EXP2-0005 の DEV2 RMSE で選定し両実験で共用。
選定窓は DEV2 = 2016-01..2019-12 (第1弾の DEV 2008..2019 とは異なる): コア財・サービス・
新車・中古車の初回公表値は ALFRED のビンテージ保存が 2011-04 開始のため 2011年分からしか
復元できず、学習60か月を確保できる最初の選定窓が 2016 年からになるため。OOS は第1弾と同じ
2020-01..2026-10。詳細は PHASE2.md 第2弾補足。
集約: 直近120か月の制約付きLS実効ウエイト (sum-to-1 ペナルティ W=50、フェーズ1と同形式)。
  総合は4セル、コアは財+サービスで対象別にフィットする。
診断: 中古車セル自体の OOS RMSE (両腕) と集約への波及を併記する。
"""
import itertools, json, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import add_intervals, metrics

BASE = os.path.dirname(os.path.abspath(__file__))
DEV = (pd.Timestamp("2016-01-01"), pd.Timestamp("2019-12-01"))  # DEV2: セル系列の復元可能範囲による
OOS = (pd.Timestamp("2020-01-01"), pd.Timestamp("2026-10-01"))
MIN_TRAIN = 60
GRID = [dict(alpha=a, l1_ratio=l) for a, l in itertools.product([0.003, 0.01, 0.03], [0.2, 0.5, 0.8])]
LAGS = ["lag1", "lag2", "avg3", "avg6", "avg12"]
MH_LAG = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]
MH0 = ["mh0__mom", "mh0__mom_l1", "mh0__avg3"]
GAS = ["gasregw__mom", "gasregw__mom3", "dcoilbrenteu__mom", "dcoilbrenteu__mom3"]

def load_frame():
    p2 = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    cells = pd.read_parquet(os.path.join(BASE, "cells_p2.parquet"))
    F = cells.join(p2[[c for c in GAS + MH_LAG + MH0 + ["y_p2", "y_p2_core"] if c in p2.columns]], how="left")
    return F

def enet(alpha, l1):
    return Pipeline([("sc", StandardScaler()),
                     ("m", ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=8000))])

def fit_pred(F, feats, target, o, params):
    """origin o の予測: 学習は < o の有限行のみ、ew60・毎月再学習。"""
    d = F[feats + [target]].loc[:o].iloc[:-1].dropna()
    if len(d) < MIN_TRAIN or not np.isfinite(F.loc[o, feats]).all():
        return np.nan
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = enet(params["alpha"], params["l1_ratio"])
    m.fit(d[feats].values, d[target].values, m__sample_weight=w)
    return float(m.predict(F.loc[[o], feats].values)[0])

def split_weights(F, o):
    hist = F.loc[:o].iloc[:-1].tail(120)
    d = hist[["cm2_goods", "cm2_used", "cm2_new"]].dropna()
    A = np.column_stack([d["cm2_used"].values, d["cm2_new"].values, np.ones(len(d))])
    res = lsq_linear(A, d["cm2_goods"].values, bounds=([0.0, 0.0, -np.inf], [0.8, 0.8, np.inf]))
    wu, wn, c = float(res.x[0]), float(res.x[1]), float(res.x[2])
    return wu, wn, 1.0 - wu - wn, c

def run_arm(F, used_mh0, params, origins):
    rows = []
    fallback = 0
    for o in origins:
        pu = fit_pred(F, [f"used__{l}" for l in LAGS] + MH_LAG + (MH0 if used_mh0 else []), "cm2_used", o, params)
        pn = fit_pred(F, [f"new__{l}" for l in LAGS], "cm2_new", o, params)
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, params)
        wu, wn, wo, c = split_weights(F, o)
        if wo < 0.05 or not np.isfinite(pu) or not np.isfinite(pn):
            pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, params)
            fallback += 1
        else:
            past = F.loc[:o].iloc[:-1]
            R = (past["cm2_goods"] - wu * past["cm2_used"] - wn * past["cm2_new"] - c) / wo
            RF = pd.DataFrame({f"oth__{l}": R.shift(k) for l, k in
                               [("lag1", 1), ("lag2", 2)]}, index=past.index)
            RF["oth__avg3"] = R.shift(1).rolling(3, min_periods=2).mean()
            RF["oth__avg6"] = R.shift(1).rolling(6, min_periods=3).mean()
            RF["oth__avg12"] = R.shift(1).rolling(12, min_periods=6).mean()
            RF["oth_tgt"] = R
            d = RF.dropna()
            if len(d) >= MIN_TRAIN:
                ages = (o - d.index).days / 30.4375
                w = 0.5 ** (ages / 60.0)
                m = enet(params["alpha"], params["l1_ratio"])
                feats = [f"oth__{l}" for l in LAGS]
                m.fit(d[feats].values, d["oth_tgt"].values, m__sample_weight=w)
                row = pd.DataFrame([{f"oth__{l}": v for l, v in zip(
                    LAGS, [R.iloc[-1], R.iloc[-2],
                           R.iloc[-3:].mean() if len(R) >= 2 else np.nan,
                           R.iloc[-6:].mean(), R.iloc[-12:].mean()])}])
                po = float(m.predict(row[feats].values)[0]) if np.isfinite(row[feats].values).all() else np.nan
            else:
                po = np.nan
            pg = wu * pu + wn * pn + wo * po + c if np.isfinite(po) else np.nan
        rows.append({"origin": o, "pred_used": pu, "pred_new": pn, "pred_goods": pg,
                     "pred_food": pf, "pred_energy": pe, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin"), fallback

def shares(F, o, target, cell_cols):
    hist = F.loc[:o].iloc[:-1].tail(120)
    d = hist[cell_cols + [target]].dropna()
    A, b = d[cell_cols].values, d[target].values
    W = 50.0
    res = lsq_linear(np.vstack([A, W * np.ones((1, len(cell_cols)))]),
                     np.concatenate([b, [W]]), bounds=(0.0, 1.0))
    s = res.x / res.x.sum()
    return dict(zip(cell_cols, s))

def aggregate(F, preds, target):
    cellmap = {"headline": (["cm2_food", "cm2_energy", "cm2_goods", "cm2_serv"],
                            ["pred_food", "pred_energy", "pred_goods", "pred_serv"], "y_p2"),
               "core": (["cm2_goods", "cm2_serv"], ["pred_goods", "pred_serv"], "y_p2_core")}[target]
    cols, pcols, ycol = cellmap
    out = []
    for o, r in preds.iterrows():
        s = shares(F, o, ycol, cols)
        pred = float(sum(s[c] * r[p] for c, p in zip(cols, pcols)))
        out.append({"origin": o, "y": F.loc[o, ycol], "pred": pred,
                    "y_prev": F[ycol].shift(1).loc[o]})
    return pd.DataFrame(out)

def evaluate(F, arm_preds, target):
    dev = aggregate(F, arm_preds[(arm_preds.index >= DEV[0]) & (arm_preds.index <= DEV[1])], target)
    oos = aggregate(F, arm_preds[(arm_preds.index >= OOS[0]) & (arm_preds.index <= OOS[1])], target)
    return dev, add_intervals(oos)

def main():
    F = load_frame()
    months = F.index
    dev_origins = [t for t in months if DEV[0] <= t <= DEV[1]]
    oos_origins = [t for t in months if OOS[0] <= t <= OOS[1]]
    all_origins = dev_origins + oos_origins

    # DEV 選定: 基準腕 (mh0 なし) の集約 DEV RMSE で対象ごとに選ぶ
    cache = {}
    selected = {}
    for params in GRID:
        preds, _ = run_arm(F, False, params, dev_origins)
        cache[(False, params["alpha"], params["l1_ratio"], "dev")] = preds
        for target in ("headline", "core"):
            dev_df = aggregate(F, preds, target)
            rmse = metrics(dev_df)["rmse"]
            key = (target, params["alpha"], params["l1_ratio"])
            cache[("devrmse",) + key] = rmse
    for target in ("headline", "core"):
        best = min(GRID, key=lambda p: cache[("devrmse", target, p["alpha"], p["l1_ratio"])])
        selected[target] = best
        print("selected", target, best, "DEV rmse", round(cache[("devrmse", target, best["alpha"], best["l1_ratio"])], 4), flush=True)

    results, diag = {}, {}
    arm_names = {False: "W2_bu_base", True: "W2_bu_mh0"}
    arm_preds_oos = {}
    for used_mh0 in (False, True):
        name = arm_names[used_mh0]
        results[name] = {}
        # 対象ごとに選定パラメータが異なる場合に備え、パラメータ別に全 origin を回す
        per_target = {}
        for target in ("headline", "core"):
            p = selected[target]
            preds, fb = run_arm(F, used_mh0, p, all_origins)
            dev_df, oos_df = evaluate(F, preds, target)
            per_target[target] = (dev_df, oos_df, preds)
            dm, om = metrics(dev_df), metrics(oos_df)
            results[name][target] = {"params": p, "dev": dm, "oos": om,
                                     "candidate": bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            oos_df.assign(set=name, target=target).to_parquet(os.path.join(BASE, f"pred_{name}_{target}.parquet"))
            print(name, target, "DEV", round(dm["rmse"], 4), "OOS", round(om["rmse"], 4),
                  "naive", round(om["naive_rmse"], 4), "candidate", results[name][target]["candidate"],
                  "fallback", fb, flush=True)
        arm_preds_oos[name] = per_target
        # 中古車セルの診断 (OOS): セル予測そのものの RMSE
        pr = per_target["core"][2]
        oos_pr = pr[(pr.index >= OOS[0]) & (pr.index <= OOS[1])].join(F["cm2_used"].rename("y_used")).dropna()
        diag[name] = {"used_cell_oos_rmse": float(np.sqrt(np.mean((oos_pr["pred_used"] - oos_pr["y_used"]) ** 2))),
                      "used_cell_n": int(len(oos_pr)),
                      "goods_oos_rmse": float(np.sqrt(np.mean((oos_pr["pred_goods"] - F["cm2_goods"].reindex(oos_pr.index)) ** 2)))}
    # 対照の paired t (共通月・二乗誤差差)
    for target in ("headline", "core"):
        a = arm_preds_oos["W2_bu_base"][target][1].set_index("origin")
        b = arm_preds_oos["W2_bu_mh0"][target][1].set_index("origin")
        j = a.join(b, suffixes=("_base", "_mh0")).dropna(subset=["y_base", "y_mh0"])
        d2 = ((j["pred_base"] - j["y_base"]) ** 2 - (j["pred_mh0"] - j["y_mh0"]) ** 2).dropna()
        # 予測が両腕とも存在する月に揃える (2025-12/2026-01 は実績欠測の影響で
        # 両腕とも予測が作れず、RMSE 評価と同じ n=78 の月集合になる)
        diag[f"paired_{target}"] = {"n": int(len(d2)), "mean_sqerr_diff_base_minus_mh0": float(np.mean(d2)),
                                    "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}
    json.dump({"results": results, "diagnostics": diag},
              open(os.path.join(BASE, "results_p2_wave2.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave2.json")
    print(json.dumps(diag, indent=1, default=str))

if __name__ == "__main__":
    main()
