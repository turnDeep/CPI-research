"""フェーズ2 第3弾 (PHASE2.md の事前固定どおり)。
Part A (比較2): S5_vint_lag / S6_vint_lag_mh0 — S1/S3 と同一構成で CPIラグだけ
  締切時点ビンテージ (panel_vint.parquet) に置換。paired t は S1/S3 と比較。
Part B (比較1): 2×2 分解 (正解ビンテージ × 入力ビンテージ)。構造は財1セルの BU
  (第2弾の土台、集約は直近120か月の制約付きLS)。(alpha, l1) は対象ごとに基準腕
  W3_fact_frfr の DEV2 RMSE で選定し全腕共用。評価は4腕共通月に揃える。
"""
import itertools, json, os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import lsq_linear
from run_p2 import backtest, add_intervals, metrics, SETS, GRID as GRID1, DEV as DEV1, OOS as OOS1, TARGETS
from run_p2_wave2 import fit_pred, DEV as DEV2, OOS as OOS2, MIN_TRAIN, LAGS, MH_LAG, GAS, load_frame

BASE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(BASE)

# ---------------- Part A ----------------
def part_a():
    panel = pd.read_parquet(os.path.join(BASE, "panel_vint.parquet"))
    arms = {"S5_vint_lag": ("S1_lag_gas", SETS["S1_lag_gas"]),
            "S6_vint_lag_mh0": ("S3_mh0", SETS["S3_mh0"])}
    results, paired = {}, {}
    for sname, (base_set, feats) in arms.items():
        results[sname] = {}
        for tname, tcol in TARGETS.items():
            best = None
            for params in GRID1:
                df = backtest(panel, feats, tcol, params, *DEV1)
                m = metrics(df)
                if best is None or m["rmse"] < best[0]["rmse"]:
                    best = (m, params, df)
            dev_m, bp, dev_df = best
            oos_df = add_intervals(backtest(panel, feats, tcol, bp, *OOS1))
            oos_m = metrics(oos_df)
            results[sname][tname] = {"params": bp, "dev": dev_m, "oos": oos_m,
                                     "candidate": bool(dev_m["rmse"] < dev_m["naive_rmse"] and oos_m["rmse"] < oos_m["naive_rmse"])}
            oos_df.to_parquet(os.path.join(BASE, f"pred_{sname}_{tname}.parquet"))
            b = pd.read_parquet(os.path.join(BASE, f"pred_{base_set}_{tname}.parquet")).set_index("origin")
            a = oos_df.set_index("origin")
            j = a.join(b, lsuffix="_new", rsuffix="_base").dropna(subset=["y_new", "y_base", "pred_new", "pred_base"])
            d2 = ((j["pred_base"] - j["y_base"]) ** 2 - (j["pred_new"] - j["y_new"]) ** 2).dropna()
            paired[f"{sname}_vs_{base_set}_{tname}"] = {
                "n": int(len(d2)), "mean_sqerr_diff_base_minus_new": float(np.mean(d2)),
                "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}
            print(sname, tname, "params", bp, "DEV", round(dev_m["rmse"], 4), "OOS", round(oos_m["rmse"], 4),
                  "naive", round(oos_m["naive_rmse"], 4), "paired vs", base_set, paired[f"{sname}_vs_{base_set}_{tname}"], flush=True)
    return results, paired

# ---------------- Part B ----------------
GRID = [dict(alpha=a, l1_ratio=l) for a, l in itertools.product([0.003, 0.01, 0.03], [0.2, 0.5, 0.8])]
CELLP = ["pred_food", "pred_energy", "pred_goods", "pred_serv"]
CELLC = ["cm2_food", "cm2_energy", "cm2_goods", "cm2_serv"]

def run_arm_single(F, params, origins):
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, params)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe, "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")

def shares2(F, o, ycol, cell_cols):
    hist = F.loc[:o].iloc[:-1].tail(120)
    d = hist[cell_cols + [ycol]].dropna()
    A, b = d[cell_cols].values, d[ycol].values
    W = 50.0
    res = lsq_linear(np.vstack([A, W * np.ones((1, len(cell_cols)))]),
                     np.concatenate([b, [W]]), bounds=(0.0, 1.0))
    s = res.x / res.x.sum()
    return dict(zip(cell_cols, s))

def aggregate2(F, preds, target, ycol):
    cols = CELLC if target == "headline" else ["cm2_goods", "cm2_serv"]
    pcols = CELLP if target == "headline" else ["pred_goods", "pred_serv"]
    out = []
    for o, r in preds.iterrows():
        s = shares2(F, o, ycol, cols)
        pred = float(sum(s[c] * r[p] for c, p in zip(cols, pcols)))
        out.append({"origin": o, "y": F.loc[o, ycol], "pred": pred, "y_prev": F[ycol].shift(1).loc[o]})
    return pd.DataFrame(out)

def part_b():
    F_fr = load_frame()
    p1panel = pd.read_parquet(os.path.join(P1, "data", "panel.parquet"))
    v3 = pd.read_parquet(os.path.join(P1, "data", "panel_v3.parquet"))
    months = F_fr.index
    rev_cells = pd.DataFrame(index=months)
    for name, cm in (("food", "cm_food"), ("energy", "cm_energy"), ("goods", "cm_goods"), ("serv", "cm_serv")):
        rev_cells[f"cm2_{name}"] = v3[cm].reindex(months)
        for l in LAGS:
            rev_cells[f"{name}__{l}"] = v3[f"{cm}__{l}"].reindex(months)
    extras = F_fr[[c for c in GAS + MH_LAG]].copy()
    F_rev = rev_cells.join(extras, how="left")
    for F in (F_fr, F_rev):
        F["y_rev"] = p1panel["y"].reindex(months)
        F["y_rev_core"] = p1panel["y_core"].reindex(months)
    F_fr2 = F_fr.copy()
    F_mix = F_rev.copy()
    F_mix["y_p2"] = F_fr["y_p2"]; F_mix["y_p2_core"] = F_fr["y_p2_core"]
    arms = {"W3_fact_frfr": (F_fr2, {"headline": "y_p2", "core": "y_p2_core"}),
            "W3_fact_frrev": (F_mix, {"headline": "y_p2", "core": "y_p2_core"}),
            "W3_fact_revfr": (F_fr2, {"headline": "y_rev", "core": "y_rev_core"}),
            "W3_fact_revrev": (F_rev, {"headline": "y_rev", "core": "y_rev_core"})}
    dev_origins = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_origins = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    all_origins = dev_origins + oos_origins

    # 選定: 基準腕 frfr の DEV2 RMSE (対象ごと)
    selected = {}
    for params in GRID:
        preds = run_arm_single(F_fr2, params, dev_origins)
        for target in ("headline", "core"):
            dev_df = aggregate2(F_fr2, preds, target, "y_p2" if target == "headline" else "y_p2_core")
            rmse = metrics(dev_df)["rmse"]
            key = (target, params["alpha"], params["l1_ratio"])
            if target not in selected or rmse < selected[target][0]:
                selected[target] = (rmse, params)
    selected = {t: v[1] for t, v in selected.items()}
    print("selected:", selected, flush=True)

    raw = {}
    for aname, (F, ycols) in arms.items():
        raw[aname] = {}
        for target in ("headline", "core"):
            preds = run_arm_single(F, selected[target], all_origins)
            dev_df = aggregate2(F, preds[(preds.index >= DEV2[0]) & (preds.index <= DEV2[1])], target, ycols[target])
            oos_df = aggregate2(F, preds[(preds.index >= OOS2[0]) & (preds.index <= OOS2[1])], target, ycols[target])
            raw[aname][target] = (dev_df.set_index("origin"), add_intervals(oos_df.assign(origin=oos_df["origin"])).set_index("origin") if "origin" in oos_df.columns else oos_df.set_index("origin"))
            print(aname, target, "raw dev n", len(dev_df), "oos n", len(oos_df), flush=True)

    results, paired, fact = {}, {}, {}
    for target in ("headline", "core"):
        common_oos = None
        for aname in arms:
            d = raw[aname][target][1]
            okidx = d[np.isfinite(d["y"]) & np.isfinite(d["pred"])].index
            common_oos = okidx if common_oos is None else common_oos.intersection(okidx)
        common_dev = None
        for aname in arms:
            d = raw[aname][target][0]
            okidx = d[np.isfinite(d["y"]) & np.isfinite(d["pred"])].index
            common_dev = okidx if common_dev is None else common_dev.intersection(okidx)
        fact[target] = {"n_oos_common": int(len(common_oos)), "n_dev_common": int(len(common_dev))}
        for aname in arms:
            dev_c = raw[aname][target][0].loc[common_dev].reset_index()
            oos_c = raw[aname][target][1].loc[common_oos].reset_index()
            dm, om = metrics(dev_c), metrics(oos_c)
            results.setdefault(aname, {})[target] = {
                "params": selected[target], "dev": dm, "oos": om,
                "candidate": bool(aname == "W3_fact_frfr" and dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])}
            fact[target][aname] = om["rmse"]
            oos_c.assign(set=aname, target=target).to_parquet(os.path.join(BASE, f"pred_{aname}_{target}.parquet"))
            print(aname, target, "DEV(common)", round(dm["rmse"], 4), "OOS(common)", round(om["rmse"], 4), flush=True)
        for pair, key in ((("W3_fact_frfr", "W3_fact_frrev"), "input_effect_on_fr"),
                          (("W3_fact_revfr", "W3_fact_revrev"), "input_effect_on_rev")):
            a = raw[pair[0]][target][1].loc[common_oos]
            b = raw[pair[1]][target][1].loc[common_oos]
            d2 = ((a["pred"] - a["y"]) ** 2 - (b["pred"] - b["y"]) ** 2).dropna()
            paired[f"{key}_{target}"] = {"n": int(len(d2)), "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                                         "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}
        fact[target]["input_effect_fr"] = fact[target]["W3_fact_frrev"] - fact[target]["W3_fact_frfr"]
        fact[target]["input_effect_rev"] = fact[target]["W3_fact_revrev"] - fact[target]["W3_fact_revfr"]
        fact[target]["target_effect_frinputs"] = fact[target]["W3_fact_revfr"] - fact[target]["W3_fact_frfr"]
        fact[target]["target_effect_revinputs"] = fact[target]["W3_fact_revrev"] - fact[target]["W3_fact_frrev"]
    return results, paired, fact

def main():
    ra, pa = part_a()
    rb, pb, fact = part_b()
    results = dict(ra); results.update(rb)
    paired = dict(pa); paired.update(pb)
    json.dump({"results": results, "paired": paired, "factorial": fact},
              open(os.path.join(BASE, "results_p2_wave3.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave3.json")
    print(json.dumps(fact, indent=1, default=str))
    print(json.dumps(paired, indent=1, default=str))

if __name__ == "__main__":
    main()
