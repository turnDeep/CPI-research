"""フェーズ2 第27弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R1.
  エネルギーの変換分離。
  EXP2-0083 W27_r1_diag      : 診断。(a) 小売価格からの NSA 推定誤差、
    (b) NSA→SA 変換誤差の分離。(i) ナイーブ変換 (ii) SF法 (推定NSA)
    (iii) SF法 (oracle NSA) (iv) 回帰+sin/cos (origin より前の月のみで OLS)。
  EXP2-0084 W27_r1_sf       : エネルギーセル = energy ラグ5本 +
    [gas_sa_sf__mom, gas_sa_sf__mom3, Brent mom/mom3] (gasregw を SF 変換済み
    SA 推定に置換)。
  EXP2-0085 W27_r1_nsa_sincos: エネルギーセル = energy ラグ5本 +
    [gas_nsa_est__mom (=gasregw__mom), gas_nsa_est__mom3, sin_m, cos_m,
    Brent mom/mom3]。対照との差は sin/cos 2列の追加だけ。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。パラメータは
  0020 の選定値を全腕で共用 (総合 alpha 0.01 / l1_ratio 0.5、コア alpha 0.03 /
  l1_ratio 0.2、財セル alpha×0.3)。
評価は DEV2/OOS、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
エネルギーセル自体の OOS RMSE (pred_energy vs cm2_energy) も腕ごとに併記する。
コアは BU でエネルギーセルを使わないため対照と同一になるはずで、確認して記録する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")


def run_arm_energy(F, params, origins, energy_feats, gscale=0.3):
    """run_arm_ga と同一だが、エネルギーセルの特徴量だけ energy_feats に置き換える。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * gscale
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + energy_feats, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, gp)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS], "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe,
                     "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")


def energy_cell_rmse(F, preds, origins):
    """エネルギーセル自体の RMSE (pred_energy vs cm2_energy、初回公表値ベース)。"""
    j = preds.loc[origins].copy()
    j["y"] = F.loc[j.index, "cm2_energy"]
    ok = np.isfinite(j["pred_energy"]) & np.isfinite(j["y"])
    d = j[ok]
    if len(d) == 0:
        return {"rmse": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean((d["pred_energy"] - d["y"]) ** 2))), "n": int(len(d))}


def paired(a_df, b_df, key):
    a = a_df.set_index("origin") if "origin" in a_df.columns else a_df
    b = b_df.set_index("origin") if "origin" in b_df.columns else b_df
    j = a.join(b, lsuffix="_a", rsuffix="_b").dropna(subset=["y_a", "y_b", "pred_a", "pred_b"])
    d2 = ((j["pred_a"] - j["y_a"]) ** 2 - (j["pred_b"] - j["y_b"]) ** 2).dropna()
    return {key: {"n": int(len(d2)),
                  "mean_sqerr_diff_first_minus_second": float(np.mean(d2)),
                  "t": float(stats.ttest_1samp(d2, 0.0).statistic) if len(d2) > 2 else None}}


def onset_sse_share(df):
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    tot = float(np.sum((d["pred"] - d["y"]) ** 2))
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3]
    on = float(np.sum((onset["pred"] - onset["y"]) ** 2)) if len(onset) else 0.0
    return on / tot if tot > 0 else None


def diag_metrics(pred, actual):
    """診断用の誤差指標 (pred/actual は同じ index の Series)。"""
    j = pd.concat([pred.rename("pred"), actual.rename("y")], axis=1).dropna()
    err = j["pred"] - j["y"]
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "n": int(len(j)),
            "corr": float(np.corrcoef(j["pred"], j["y"])[0, 1]) if len(j) > 2 else None}


def run_diagnostic(R):
    """EXP2-0083: (a) NSA 推定誤差と (b) 変換誤差の分離。"""
    dev_o = [t for t in R.index if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in R.index if OOS2[0] <= t <= OOS2[1]]
    # (a) NSA 推定誤差
    diag_a = {"dev": diag_metrics(R.loc[dev_o, "gas_nsa_est__mom"],
                                  R.loc[dev_o, "gas_nsa_actual__mom"]),
              "oos": diag_metrics(R.loc[oos_o, "gas_nsa_est__mom"],
                                  R.loc[oos_o, "gas_nsa_actual__mom"])}
    # (b) 変換: (i) ナイーブ (ii) SF法 (推定NSA) (iii) SF法 (oracle NSA)
    arms_b = {
        "naive": R["gas_nsa_est__mom"],
        "sf_est": R["gas_sa_sf__mom"],
        "sf_oracle": R["gas_sa_sf_oracle__mom"],
    }
    # (iv) 回帰+sin/cos: 各 origin について origin より前の月のみで OLS
    reg_pred = pd.Series(np.nan, index=R.index)
    for o in dev_o + oos_o:
        d = R.loc[:o].iloc[:-1][["gas_nsa_est__mom", "sin_m", "cos_m",
                                 "gas_sa_actual__mom"]].dropna()
        if len(d) < 60 or not np.isfinite(R.loc[o, ["gas_nsa_est__mom", "sin_m", "cos_m"]]).all():
            continue
        X = np.column_stack([np.ones(len(d)), d[["gas_nsa_est__mom", "sin_m", "cos_m"]].values])
        beta, *_ = np.linalg.lstsq(X, d["gas_sa_actual__mom"].values, rcond=None)
        x0 = np.array([1.0, R.loc[o, "gas_nsa_est__mom"], R.loc[o, "sin_m"], R.loc[o, "cos_m"]])
        reg_pred[o] = float(x0 @ beta)
    arms_b["reg_sincos"] = reg_pred
    diag_b = {}
    for name, s in arms_b.items():
        diag_b[name] = {"dev": diag_metrics(s.loc[dev_o], R.loc[dev_o, "gas_sa_actual__mom"]),
                        "oos": diag_metrics(s.loc[oos_o], R.loc[oos_o, "gas_sa_actual__mom"])}
    return {"a_nsa_estimation": diag_a, "b_conversion": diag_b}


def main():
    F = load_frame()
    R = pd.read_parquet(os.path.join(BASE, "r1_gas_setb01_features.parquet"))
    F = F.join(R, how="left")
    assert np.isfinite(F.loc["2026-10-01", ["gas_sa_sf__mom", "sin_m", "cos_m"]]).all()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]

    # ---------- 診断 EXP2-0083 ----------
    diag = run_diagnostic(R)
    print("DIAG (a) nsa_est vs BLS NSA:", json.dumps(diag["a_nsa_estimation"], ensure_ascii=False), flush=True)
    for k, v in diag["b_conversion"].items():
        print(f"DIAG (b) {k}:", json.dumps(v, ensure_ascii=False), flush=True)

    # ---------- 対照: EXP2-0020 の再現 ----------
    control = {}
    for target in TARGETS:
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}"
        preds = run_arm_ga(F, p, dev_o + oos_o)
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        pub = w6[target]["oos"]["rmse"]
        print(f"control 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        control[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df,
                           "dev": dm, "oos": om}

    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS}

    arms = {
        "W27_r1_sf": ["gas_sa_sf__mom", "gas_sa_sf__mom3",
                      "dcoilbrenteu__mom", "dcoilbrenteu__mom3"],
        "W27_r1_nsa_sincos": ["gas_nsa_est__mom", "gas_nsa_est__mom3", "sin_m", "cos_m",
                              "dcoilbrenteu__mom", "dcoilbrenteu__mom3"],
    }
    results, paired_all = {}, {}
    for cname, e_feats in arms.items():
        results[cname] = {}
        for target in TARGETS:
            p = PARAMS_0020[target]
            preds = run_arm_energy(F, p, dev_o + oos_o, e_feats)
            dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
            oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
            dm, om = metrics(dev_df), metrics(oos_df)
            assert om["n"] == 78, f"{cname} {target} OOS n={om['n']}, expected 78"
            assert dm["n"] == control[target]["dev"]["n"], \
                f"{cname} {target} DEV n={dm['n']} vs control {control[target]['dev']['n']}"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            e_dev = energy_cell_rmse(F, preds, dev_o)
            e_oos = energy_cell_rmse(F, preds, oos_o)
            results[cname][target] = {
                "params": dict(p, goods_alpha_scale=0.3, energy_features=e_feats, min_train=60),
                "dev": dm, "oos": om, "candidate": cand,
                "energy_cell_dev_rmse": e_dev, "energy_cell_oos_rmse": e_oos}
            print(cname, target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "energy_cell_OOS", round(e_oos["rmse"], 4) if e_oos["rmse"] else None,
                  "candidate", cand, flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            paired_all.update(paired(oos_df, ref_0020[target], f"{cname}_vs_0020_{target}"))
            paired_all.update(paired(oos_df, ref_s3[target], f"{cname}_vs_S3_{target}"))
            paired_all.update(paired(oos_df, ref_0027[target], f"{cname}_vs_0027_{target}"))
        # コアはエネルギーセルを使わないため対照と同一のはず
        for target in TARGETS:
            a = pd.read_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            b = ref_0020[target]
            j = a.join(b, lsuffix="_a", rsuffix="_b").dropna()
            maxdiff = float(np.max(np.abs(j["pred_a"] - j["pred_b"]))) if len(j) else None
            print(f"{cname} {target} vs 0020 pred max_abs_diff: {maxdiff}", flush=True)
    # 腕間の paired t (同一対象)
    for target in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W27_r1_sf_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W27_r1_nsa_sincos_{target}.parquet"))
        paired_all.update(paired(a, b, f"sf_vs_nsa_sincos_{target}"))

    # 対照のエネルギーセル RMSE (比較用)
    control_energy = {}
    for target in TARGETS:
        control_energy[target] = {
            "dev": energy_cell_rmse(F, control[target]["preds"], dev_o),
            "oos": energy_cell_rmse(F, control[target]["preds"], oos_o)}

    # 0085 は 0082 と同一設計のため同一結果になるはず。再現として確認する。
    repro_0082 = {}
    for target in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W27_r1_nsa_sincos_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W26_r1_nsa_sincos_{target}.parquet"))
        j = a.join(b, lsuffix="_a", rsuffix="_b").dropna()
        md = float(np.max(np.abs(j["pred_a"] - j["pred_b"]))) if len(j) else None
        repro_0082[target] = {"pred_max_abs_diff_vs_W26_nsa_sincos": md, "n": int(len(j)),
                              "identical": bool(md is not None and md == 0.0)}
        print(f"0085 {target} vs 0082 (W26) pred max_abs_diff: {md}", flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_r1": diag,
               "repro_0082_check": repro_0082,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "energy_cell_dev_rmse": control_energy[t]["dev"],
                       "energy_cell_oos_rmse": control_energy[t]["oos"]}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave27.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave27.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
