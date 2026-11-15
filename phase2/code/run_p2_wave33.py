"""フェーズ2 第33弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R2。
  観測可能性監査と項目別波の第5弾 (宿泊 PPI ホテル・モーテル)。
  EXP2-0101 W33_lodg_ragged: サービスセル = serv ラグ5本 +
    [ppi_lodg__re0, ppi_lodg__mom_l1, ppi_lodg__mom_l2] (ragged-edge 分布ラグ)。
  EXP2-0102 W33_lodg_lag2: サービスセル = serv ラグ5本 +
    [ppi_lodg__mom_l2, ppi_lodg__mom_l3] (lag2 以降のみ。lag1 は監査で無効
    のため切り分け腕は [lag1, lag2] ではなく [lag2, lag3] とする)。
  EXP2-0103 W33_lodg_mz: 診断。対照・0101・0102 の集約予測とサービスセル予測の
    MZ 回帰 (y = a + b・予測)、および ppi_lodg__re0/lag1/lag2/lag3 と
    lodging__mom の相関 (DEV/OOS、監査との符号・水準の変化の確認)。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。パラメータは
  0020 の選定値を全腕で共用 (総合 alpha 0.01 / l1_ratio 0.5、コア alpha 0.03 /
  l1_ratio 0.2、財セル alpha×0.3)。サービスセルの alpha は対照と同じ選定値の
  まま (スケールなし) とし、特徴量の追加だけが変化する。
評価は DEV2/OOS、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
サービスセル自体の OOS RMSE (pred_serv vs cm2_serv) も腕ごとに併記する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave28 import paired, onset_sse_share

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")


def build_ppi_lodg_ragged(A, gate):
    """PPI ホテル・モーテル (PCU721110721110, NSA) の ragged-edge 特徴量。
    ppi_lodg__re0[t] = 当月前月比 (ゲートONの月) / 前月前月比 (ゲートOFFの月)。
    ゲートは ALFRED ビンテージによる確認 (r2_audit_gate_report.json)。
    値は現在ビンテージ (2026-11-14 FRED 取得) のため後の改定を含む可能性が
    ある (特徴量としての利用であり正解のリークではない。第28〜32弾と同じ留保)。"""
    ppi = A["ppi_lodging__mom"].copy()
    avail = {pd.Timestamp(m) for m in gate["ppi_lodging"]["available_months"]}
    re0 = pd.Series(np.nan, index=ppi.index, dtype=float)
    for t in ppi.index:
        if t in avail:
            re0[t] = ppi.loc[t]
        else:
            re0[t] = ppi.shift(1).loc[t]
    out = pd.DataFrame({
        "ppi_lodg__re0": re0,
        "ppi_lodg__mom_l1": ppi.shift(1),
        "ppi_lodg__mom_l2": ppi.shift(2),
        "ppi_lodg__mom_l3": ppi.shift(3),
    })
    return out, ppi


def run_arm_serv(F, params, origins, serv_feats):
    """run_arm_ga と同一だが、サービスセルの特徴量だけ serv_feats に置き換える。
    財セルは対照と同じく alpha×0.3、サービスセルは選定値の alpha のまま。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * 0.3
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, gp)
        ps = fit_pred(F, [f"serv__{l}" for l in LAGS] + serv_feats, "cm2_serv", o, params)
        rows.append({"origin": o, "pred_food": pf, "pred_energy": pe,
                     "pred_goods": pg, "pred_serv": ps})
    return pd.DataFrame(rows).set_index("origin")


def serv_cell_rmse(F, preds, origins):
    j = preds.loc[origins].copy()
    j["y"] = F.loc[j.index, "cm2_serv"]
    ok = np.isfinite(j["pred_serv"]) & np.isfinite(j["y"])
    d = j[ok]
    if len(d) == 0:
        return {"rmse": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean((d["pred_serv"] - d["y"]) ** 2))), "n": int(len(d))}


def mz_diag(y, pred):
    """MZ 回帰 y = a + b・pred。b が 1 から離れていれば一律拡大/縮小の
    余地を示唆するが、単独では採用根拠にしない (事前固定の規律)。
    ddof は cov と var で揃える (第29弾の修正と同じ)。"""
    j = pd.concat([pd.Series(y).rename("y"), pd.Series(pred).rename("p")], axis=1).dropna()
    if len(j) < 10 or j["p"].std() == 0:
        return {"b": None, "a": None, "corr": None, "sd_ratio": None, "n": int(len(j))}
    b = float(np.cov(j["p"], j["y"], ddof=0)[0, 1] / np.var(j["p"], ddof=0))
    a = float(j["y"].mean() - b * j["p"].mean())
    return {"b": b, "a": a,
            "corr": float(np.corrcoef(j["p"], j["y"])[0, 1]),
            "sd_ratio": float(j["p"].std() / j["y"].std()),
            "n": int(len(j))}


def corr_rmse(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    if len(j) < 3:
        return {"corr": None, "rmse": None, "n": int(len(j))}
    err = j["a"] - j["b"]
    return {"corr": float(np.corrcoef(j["a"], j["b"])[0, 1]),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "bias": float(np.mean(err)), "n": int(len(j))}


def main():
    F = load_frame()
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    gate = json.load(open(os.path.join(BASE, "r2_audit_gate_report.json")))["gate"]
    feats, ppi = build_ppi_lodg_ragged(A, gate)
    for c in feats.columns:
        F[c] = feats[c]
    F["lodging__mom"] = A["lodging__mom"]
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    # ragged 特徴量の可用性チェック (DEV+OOS 全起源で有限であること)
    for c in feats.columns:
        n_dev = int(F.loc[dev_o, c].notna().sum())
        n_oos = int(F.loc[oos_o, c].notna().sum())
        print(f"feature {c}: DEV {n_dev}/{len(dev_o)} OOS {n_oos}/{len(oos_o)}", flush=True)
        assert n_dev == len(dev_o) and n_oos == len(oos_o), f"{c} missing in DEV/OOS"
    # ゲートONの月数 (DEV+OOS)
    n_gate_on = sum(1 for t in dev_o + oos_o if t in {pd.Timestamp(m) for m in gate["ppi_lodging"]["available_months"]})
    print(f"gate ON in DEV+OOS: {n_gate_on}/{len(dev_o) + len(oos_o)}", flush=True)

    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]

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
        "W33_lodg_ragged": ["ppi_lodg__re0", "ppi_lodg__mom_l1", "ppi_lodg__mom_l2"],
        "W33_lodg_lag2": ["ppi_lodg__mom_l2", "ppi_lodg__mom_l3"],
    }
    results, paired_all = {}, {}
    arm_frames = {}
    for cname, s_feats in arms.items():
        results[cname] = {}
        for target in TARGETS:
            p = PARAMS_0020[target]
            preds = run_arm_serv(F, p, dev_o + oos_o, s_feats)
            dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
            oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
            dm, om = metrics(dev_df), metrics(oos_df)
            assert om["n"] == 78, f"{cname} {target} OOS n={om['n']}, expected 78"
            assert dm["n"] == control[target]["dev"]["n"], \
                f"{cname} {target} DEV n={dm['n']} vs control {control[target]['dev']['n']}"
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            s_dev = serv_cell_rmse(F, preds, dev_o)
            s_oos = serv_cell_rmse(F, preds, oos_o)
            results[cname][target] = {
                "params": dict(p, serv_features=s_feats, min_train=60),
                "dev": dm, "oos": om, "candidate": cand,
                "serv_cell_dev_rmse": s_dev, "serv_cell_oos_rmse": s_oos}
            print(cname, target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "serv_cell_OOS", round(s_oos["rmse"], 4) if s_oos["rmse"] else None,
                  "candidate", cand, flush=True)
            oos_df.to_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            arm_frames[(cname, target)] = (preds, dev_df, oos_df)
            paired_all.update(paired(oos_df, ref_0020[target], f"{cname}_vs_0020_{target}"))
            paired_all.update(paired(oos_df, ref_s3[target], f"{cname}_vs_S3_{target}"))
            paired_all.update(paired(oos_df, ref_0027[target], f"{cname}_vs_0027_{target}"))
    # 腕間の paired t (同一対象): ragged+lag1 の表現 vs lag2 以降のみの表現
    for target in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W33_lodg_ragged_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W33_lodg_lag2_{target}.parquet"))
        paired_all.update(paired(a, b, f"ragged_vs_lag2_{target}"))

    # 対照のサービスセル RMSE (比較用)
    control_serv = {}
    for target in TARGETS:
        control_serv[target] = {
            "dev": serv_cell_rmse(F, control[target]["preds"], dev_o),
            "oos": serv_cell_rmse(F, control[target]["preds"], oos_o)}

    # ---------- 診断 EXP2-0103: MZ 回帰 ----------
    mz = {}
    sources = {"control_0020": control}
    for cname in arms:
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][1],
                              "oos_df": arm_frames[(cname, t)][2],
                              "preds": arm_frames[(cname, t)][0]} for t in TARGETS}
    for name, src in sources.items():
        mz[name] = {}
        for target in TARGETS:
            for seg in ("dev", "oos"):
                df = src[target][f"{seg}_df"]
                mz[name][f"{target}_{seg}"] = mz_diag(df["y"], df["pred"])
            # サービスセル MZ (集約前のサービスセル予測 vs cm2_serv)
            preds = src[target]["preds"]
            j = preds.copy()
            j["y_serv"] = F.loc[j.index, "cm2_serv"]
            mz[name][f"{target}_serv_cell_oos"] = mz_diag(
                j.loc[oos_o, "y_serv"], j.loc[oos_o, "pred_serv"])
            mz[name][f"{target}_serv_cell_dev"] = mz_diag(
                j.loc[dev_o, "y_serv"], j.loc[dev_o, "pred_serv"])
        print(f"MZ {name}: headline OOS b={mz[name]['headline_oos']['b']:.3f} "
              f"corr={mz[name]['headline_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['headline_oos']['sd_ratio']:.3f} | "
              f"core OOS b={mz[name]['core_oos']['b']:.3f} "
              f"corr={mz[name]['core_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['core_oos']['sd_ratio']:.3f}", flush=True)
    # PPI 宿泊特徴量と lodging__mom の相関 (DEV/OOS、監査との符号・水準の変化)
    lodg_corr = {}
    for feat in ("ppi_lodg__re0", "ppi_lodg__mom_l1", "ppi_lodg__mom_l2", "ppi_lodg__mom_l3"):
        lodg_corr[feat] = {
            label: corr_rmse(F.loc[months, feat], F.loc[months, "lodging__mom"])
            for label, months in (("dev", dev_o), ("oos", oos_o))}
        print(f"{feat} vs lodging__mom: DEV corr {lodg_corr[feat]['dev']['corr']:.3f} "
              f"(n={lodg_corr[feat]['dev']['n']}) "
              f"OOS corr {lodg_corr[feat]['oos']['corr']:.3f} "
              f"(n={lodg_corr[feat]['oos']['n']})", flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_mz": mz,
               "lodging_corr": lodg_corr,
               "gate_on_dev_oos": n_gate_on,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "serv_cell_dev_rmse": control_serv[t]["dev"],
                       "serv_cell_oos_rmse": control_serv[t]["oos"]}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave33.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave33.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
