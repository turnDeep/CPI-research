"""フェーズ2 第31弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R2。
  観測可能性監査と項目別波の第4弾 (住居 ZORI 分布ラグ)。
  EXP2-0095 W31_zori_distlag: サービスセル = serv ラグ5本 +
    [zori__mom, zori__mom_l1, zori__mom_l2] (ZORI 分布ラグ。mom は M-1 の
    前月比 = 入手可能な最新値。mom_l2 は mom を2か月シフトした M-3 の前月比)。
  EXP2-0096 W31_zori_lags: サービスセル = serv ラグ5本 +
    [zori__mom_l1, zori__mom_l2] (最新入手値なし。切り分け腕)。
  EXP2-0097 W31_zori_mz: 診断。対照・0095・0096 の集約予測とサービスセル予測の
    MZ 回帰 (y = a + b・予測)、および zori__mom / zori__avg3 と shelter__mom の
    相関 (DEV/OOS、符号反転の確認)。参照腕 control-36 (サービスセル
    MIN_TRAIN=36、ZORI なし) の集約後・サービスセル RMSE も記録し、変化の
    帰属 (特徴量 vs 訓練窓) を切り分ける。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。パラメータは
  0020 の選定値を全腕で共用 (総合 alpha 0.01 / l1_ratio 0.5、コア alpha 0.03 /
  l1_ratio 0.2、財セル alpha×0.3)。サービスセルの alpha は対照と同じ選定値の
  まま (スケールなし) とし、特徴量の追加とサービスセルの MIN_TRAIN 変更
  (60→36) だけが変化する。
訓練期間の制約: ZORI は 2015-01 開始で分布ラグ3本がすべて有限になるのは
  2015-05 から。MIN_TRAIN=60 ではサービスセルに DEV の学習可能起源が0件に
  なり、OOS も 2020-01〜04 の4起源が欠けるため、本波のみ候補腕のサービス
  セルに限り MIN_TRAIN=36 とする (第20弾と同じ扱い)。食料・エネルギー・
  財セルは MIN_TRAIN=60 のまま。期待される実効起源: DEV は 2018-05〜2019-12
  (n=20)、OOS は 78か月すべて (訓練月数 56〜129)。
評価は DEV2/OOS、aggregate2 + metrics + add_intervals、paired t vs 0020/S3/0027。
サービスセル自体の OOS RMSE (pred_serv vs cm2_serv) も腕ごとに併記する。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, LAGS, MH_LAG, GAS, load_frame, fit_pred, enet
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave28 import paired, onset_sse_share

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS = ("headline", "core")


def fit_pred_min(F, feats, target, o, params, min_train):
    """fit_pred と同一だが、最小訓練月数を min_train にする。
    学習は < o の有限行のみ、ew60・毎月再学習。"""
    d = F[feats + [target]].loc[:o].iloc[:-1].dropna()
    if len(d) < min_train or not np.isfinite(F.loc[o, feats]).all():
        return np.nan
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = enet(params["alpha"], params["l1_ratio"])
    m.fit(d[feats].values, d[target].values, m__sample_weight=w)
    return float(m.predict(F.loc[[o], feats].values)[0])


def run_arm_serv36(F, params, origins, serv_feats, serv_min_train=36):
    """run_arm_ga と同一だが、サービスセルの特徴量だけ serv_feats に置き換え、
    サービスセルの最小訓練月数だけ serv_min_train にする。財セルは対照と同じく
    alpha×0.3、サービスセルは選定値の alpha のまま。他セルは MIN_TRAIN=60。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * 0.3
    rows = []
    for o in origins:
        pf = fit_pred(F, [f"food__{l}" for l in LAGS], "cm2_food", o, params)
        pe = fit_pred(F, [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", o, params)
        pg = fit_pred(F, [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", o, gp)
        ps = fit_pred_min(F, [f"serv__{l}" for l in LAGS] + serv_feats, "cm2_serv",
                          o, params, serv_min_train)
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
    Z = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
    A = pd.read_parquet(os.path.join(BASE, "r2_audit_inputs.parquet"))
    # zori_features.parquet と r2_audit_inputs.parquet の zori__mom の一致確認
    j = pd.concat([Z["zori__mom"].rename("z"), A["zori__mom"].rename("a")], axis=1).dropna()
    assert np.allclose(j["z"], j["a"], equal_nan=True), "zori__mom mismatch between sources"
    print(f"zori source check OK: {len(j)} overlapping months", flush=True)
    feats = pd.DataFrame({
        "zori__mom": Z["zori__mom"],
        "zori__mom_l1": Z["zori__mom_l1"],
        "zori__mom_l2": Z["zori__mom"].shift(2),
        "zori__avg3": Z["zori__avg3"],
    })
    for c in feats.columns:
        F[c] = feats[c]
    F["shelter__mom"] = A["shelter__mom"]
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    # ZORI 分布ラグの可用性チェック (DEV+OOS 全起源で有限であること)
    for c in ["zori__mom", "zori__mom_l1", "zori__mom_l2"]:
        n_dev = int(F.loc[dev_o, c].notna().sum())
        n_oos = int(F.loc[oos_o, c].notna().sum())
        print(f"feature {c}: DEV {n_dev}/{len(dev_o)} OOS {n_oos}/{len(oos_o)}", flush=True)
        assert n_dev == len(dev_o) and n_oos == len(oos_o), f"{c} missing in DEV/OOS"
    # 分布ラグの最初の有限月 (訓練可能になる起源の目安)
    print(f"zori__mom_l2 first finite: {feats['zori__mom_l2'].first_valid_index()}", flush=True)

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
        "W31_zori_distlag": ["zori__mom", "zori__mom_l1", "zori__mom_l2"],
        "W31_zori_lags": ["zori__mom_l1", "zori__mom_l2"],
    }
    results, paired_all = {}, {}
    arm_frames = {}
    for cname, s_feats in arms.items():
        results[cname] = {}
        for target in TARGETS:
            p = PARAMS_0020[target]
            preds = run_arm_serv36(F, p, dev_o + oos_o, s_feats)
            dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
            oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
            dm, om = metrics(dev_df), metrics(oos_df)
            assert om["n"] == 78, f"{cname} {target} OOS n={om['n']}, expected 78"
            # DEV n は実効起源のみ (ZORI 開始 2015-01 のため MIN_TRAIN=36 でも
            # 2018-05 以降のみ)。対照の DEV n=41 とは月集合が異なることを記録する。
            om["onset_sse_share"] = onset_sse_share(oos_df)
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            s_dev = serv_cell_rmse(F, preds, dev_o)
            s_oos = serv_cell_rmse(F, preds, oos_o)
            results[cname][target] = {
                "params": dict(p, serv_features=s_feats, serv_min_train=36, min_train=60),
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
    # 腕間の paired t (同一対象): 最新入手値 zori__mom の上乗せ
    for target in TARGETS:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W31_zori_distlag_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W31_zori_lags_{target}.parquet"))
        paired_all.update(paired(a, b, f"distlag_vs_lags_{target}"))

    # 対照のサービスセル RMSE (比較用)
    control_serv = {}
    for target in TARGETS:
        control_serv[target] = {
            "dev": serv_cell_rmse(F, control[target]["preds"], dev_o),
            "oos": serv_cell_rmse(F, control[target]["preds"], oos_o)}

    # ---------- 参照腕 control-36: サービスセル MIN_TRAIN=36、ZORI なし ----------
    # 診断の参照であり候補ではない。訓練窓の変更だけの効果を測る。
    control36 = {}
    for target in TARGETS:
        p = PARAMS_0020[target]
        preds = run_arm_serv36(F, p, dev_o + oos_o, [])
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        om["onset_sse_share"] = onset_sse_share(oos_df)
        s_dev = serv_cell_rmse(F, preds, dev_o)
        s_oos = serv_cell_rmse(F, preds, oos_o)
        control36[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df,
                             "dev": dm, "oos": om,
                             "serv_cell_dev_rmse": s_dev, "serv_cell_oos_rmse": s_oos}
        print(f"control36 {target}: DEV n {dm['n']} DEV {dm['rmse']:.4f} "
              f"OOS n {om['n']} OOS {om['rmse']:.4f} "
              f"serv_cell_OOS {s_oos['rmse']:.4f} (n={s_oos['n']})", flush=True)
        oos_df.to_parquet(os.path.join(BASE, f"pred_W31_control36_{target}.parquet"))
        paired_all.update(paired(oos_df, ref_0020[target], f"control36_vs_0020_{target}"))
        for cname in arms:
            a = pd.read_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            paired_all.update(paired(a, oos_df, f"{cname}_vs_control36_{target}"))

    # ---------- 診断 EXP2-0097: MZ 回帰 ----------
    mz = {}
    sources = {"control_0020": control}
    for cname in arms:
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][1],
                              "oos_df": arm_frames[(cname, t)][2],
                              "preds": arm_frames[(cname, t)][0]} for t in TARGETS}
    sources["control36"] = {t: {"dev_df": control36[t]["dev_df"],
                                "oos_df": control36[t]["oos_df"],
                                "preds": control36[t]["preds"]} for t in TARGETS}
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
    # ZORI と shelter__mom の相関 (DEV/OOS、監査との対応付け)
    zori_corr = {}
    for col in ("zori__mom", "zori__avg3"):
        zori_corr[col] = {
            label: corr_rmse(F.loc[months, col], F.loc[months, "shelter__mom"])
            for label, months in (("dev", dev_o), ("oos", oos_o))}
        print(f"{col} vs shelter__mom: DEV corr {zori_corr[col]['dev']['corr']:.3f} "
              f"OOS corr {zori_corr[col]['oos']['corr']:.3f}", flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_mz": mz,
               "zori_corr": zori_corr,
               "control36_reference": {
                   t: {"dev_rmse": control36[t]["dev"]["rmse"], "dev_n": control36[t]["dev"]["n"],
                       "oos_rmse": control36[t]["oos"]["rmse"], "oos_n": control36[t]["oos"]["n"],
                       "serv_cell_dev_rmse": control36[t]["serv_cell_dev_rmse"],
                       "serv_cell_oos_rmse": control36[t]["serv_cell_oos_rmse"]}
                   for t in TARGETS},
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True,
                       "serv_cell_dev_rmse": control_serv[t]["dev"],
                       "serv_cell_oos_rmse": control_serv[t]["oos"]}
                   for t in TARGETS}},
              open(os.path.join(BASE, "results_p2_wave31.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave31.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
