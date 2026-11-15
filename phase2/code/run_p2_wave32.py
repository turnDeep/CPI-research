"""フェーズ2 第32弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア最優先・R1移植。
  EXP2-0098 W32_sf_vint_add: エネルギーセル = energy ラグ5本 + GAS +
    [gas_sa_sf_vint__mom, gas_sa_sf_vint__mom3, gas_sf_avail]
    (既存ガソリン入力を残したまま追加。0084 の置換形の再試ではない)。
  EXP2-0099 W32_sf_vint_add_sincos: 0098 のエネルギーセル + [sin_m, cos_m] (併用腕)。
  EXP2-0100 W32_sf_vint_diag: 診断。(a) NSA 推定誤差、(b) 変換誤差の分離
    (正解 = 初回公表 SA 前月比 gas_sa_firstrel__mom)、MZ 回帰。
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
from run_p2_wave27 import run_arm_energy, energy_cell_rmse
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave31 import mz_diag

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")


def diag_metrics(pred, actual):
    j = pd.concat([pred.rename("pred"), actual.rename("y")], axis=1).dropna()
    err = j["pred"] - j["y"]
    return {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
            "bias": float(np.mean(err)), "n": int(len(j)),
            "corr": float(np.corrcoef(j["pred"], j["y"])[0, 1]) if len(j) > 2 else None}


def run_diagnostic(R):
    """EXP2-0100: (a) NSA 推定誤差と (b) 変換誤差の分離 (正解 = 初回公表 SA MoM)。"""
    dev_o = [t for t in R.index if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in R.index if OOS2[0] <= t <= OOS2[1]]
    diag_a = {"dev": diag_metrics(R.loc[dev_o, "gas_nsa_est__mom"],
                                  R.loc[dev_o, "gas_nsa_actual__mom"]),
              "oos": diag_metrics(R.loc[oos_o, "gas_nsa_est__mom"],
                                  R.loc[oos_o, "gas_nsa_actual__mom"])}
    arms_b = {
        "naive": R["gas_nsa_est__mom"],
        "sf_vint_est": R["gas_sa_sf_vint__mom"],
        "sf_vint_oracle": R["gas_sa_sf_vint_oracle__mom"],
    }
    reg_pred = pd.Series(np.nan, index=R.index)
    for o in dev_o + oos_o:
        d = R.loc[:o].iloc[:-1][["gas_nsa_est__mom", "sin_m", "cos_m",
                                 "gas_sa_firstrel__mom"]].dropna()
        if len(d) < 60 or not np.isfinite(R.loc[o, ["gas_nsa_est__mom", "sin_m", "cos_m"]]).all():
            continue
        X = np.column_stack([np.ones(len(d)), d[["gas_nsa_est__mom", "sin_m", "cos_m"]].values])
        beta, *_ = np.linalg.lstsq(X, d["gas_sa_firstrel__mom"].values, rcond=None)
        x0 = np.array([1.0, R.loc[o, "gas_nsa_est__mom"], R.loc[o, "sin_m"], R.loc[o, "cos_m"]])
        reg_pred[o] = float(x0 @ beta)
    arms_b["reg_sincos"] = reg_pred
    # 参考: 現在ビンテージ SF (第27弾の設計) を初回公表値正解でも測る
    R27 = pd.read_parquet(os.path.join(BASE, "r1_gas_setb01_features.parquet"))
    arms_b["sf_current_est"] = R27["gas_sa_sf__mom"]
    arms_b["sf_current_oracle"] = R27["gas_sa_sf_oracle__mom"]
    diag_b = {}
    for name, s in arms_b.items():
        diag_b[name] = {"dev": diag_metrics(s.loc[dev_o], R.loc[dev_o, "gas_sa_firstrel__mom"]),
                        "oos": diag_metrics(s.loc[oos_o], R.loc[oos_o, "gas_sa_firstrel__mom"])}
    return {"a_nsa_estimation": diag_a, "b_conversion_firstrel_target": diag_b}


def main():
    F = load_frame()
    R = pd.read_parquet(os.path.join(BASE, "r1_gas_vint_features.parquet"))
    F = F.join(R[["gas_sa_sf_vint__mom", "gas_sa_sf_vint__mom3", "gas_sf_avail",
                  "sin_m", "cos_m"]], how="left")
    assert np.isfinite(F.loc["2026-10-01", ["gas_sa_sf_vint__mom", "sin_m", "cos_m"]]).all()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]

    # ---------- 診断 EXP2-0100 ----------
    diag = run_diagnostic(R)
    print("DIAG (a) nsa_est vs BLS NSA:", json.dumps(diag["a_nsa_estimation"], ensure_ascii=False), flush=True)
    for k, v in diag["b_conversion_firstrel_target"].items():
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
        "W32_sf_vint_add": GAS + ["gas_sa_sf_vint__mom", "gas_sa_sf_vint__mom3", "gas_sf_avail"],
        "W32_sf_vint_add_sincos": GAS + ["gas_sa_sf_vint__mom", "gas_sa_sf_vint__mom3",
                                         "gas_sf_avail", "sin_m", "cos_m"],
    }
    results, paired_all = {}, {}
    arm_preds = {}
    for cname, e_feats in arms.items():
        results[cname] = {}
        arm_preds[cname] = {}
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
            arm_preds[cname][target] = (preds, dev_df, oos_df)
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
        a = pd.read_parquet(os.path.join(BASE, f"pred_W32_sf_vint_add_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W32_sf_vint_add_sincos_{target}.parquet"))
        paired_all.update(paired(a, b, f"add_vs_add_sincos_{target}"))

    # 対照のエネルギーセル RMSE (比較用)
    control_energy = {}
    for target in TARGETS:
        control_energy[target] = {
            "dev": energy_cell_rmse(F, control[target]["preds"], dev_o),
            "oos": energy_cell_rmse(F, control[target]["preds"], oos_o)}

    # ---------- MZ 診断 (EXP2-0100 の一部) ----------
    mz = {}
    for target in TARGETS:
        mz[target] = {}
        for label, (preds, dev_df, oos_df) in [
                ("control_0020", (control[target]["preds"], control[target]["dev_df"], control[target]["oos_df"])),
                ("W32_sf_vint_add", arm_preds["W32_sf_vint_add"][target]),
                ("W32_sf_vint_add_sincos", arm_preds["W32_sf_vint_add_sincos"][target])]:
            mz[target][label] = {
                "agg_dev": mz_diag(dev_df["y"], dev_df["pred"]),
                "agg_oos": mz_diag(oos_df["y"], oos_df["pred"]),
                "energy_cell_dev": mz_diag(F.loc[dev_o, "cm2_energy"], preds.loc[dev_o, "pred_energy"]),
                "energy_cell_oos": mz_diag(F.loc[oos_o, "cm2_energy"], preds.loc[oos_o, "pred_energy"]),
            }
    print("MZ:", json.dumps(mz, ensure_ascii=False, default=str), flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_vint": diag,
               "mz": mz,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "energy_cell_dev_rmse": control_energy[t]["dev"],
                       "energy_cell_oos_rmse": control_energy[t]["oos"]}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave32.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave32.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
