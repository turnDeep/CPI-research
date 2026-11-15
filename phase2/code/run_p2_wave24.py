"""フェーズ2 第24弾 (PHASE2.md の事前固定どおり)。品目別波及フロンティア A. 診断波。
  EXP2-0074 D24_oracle_bu0020 : EXP2-0020 (BU) のセル oracle 置換診断 (診断専用)
  EXP2-0075 D24_onset_cells   : 急変月のセル別誤差分解・相殺チェック (診断専用)
  EXP2-0076 D24_coef_inventory: 現行最良の係数棚卸し (診断専用)
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (results_p2_wave6.json、
  総合 0.173196 / コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。
診断結果は results_p2_wave24.json の diagnostics キーに置く (第7・10弾の診断と同様、
  results キーには載せず publish のランキング対象外とする)。
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import add_intervals, metrics, SETS, TARGETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, MIN_TRAIN, LAGS, MH_LAG, GAS, load_frame, enet
from run_p2_wave3 import aggregate2, shares2
from run_p2_wave6 import run_arm_ga

BASE = os.path.dirname(os.path.abspath(__file__))
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
CELLP = {"headline": ["pred_food", "pred_energy", "pred_goods", "pred_serv"],
         "core": ["pred_goods", "pred_serv"]}
CELLC = {"headline": ["cm2_food", "cm2_energy", "cm2_goods", "cm2_serv"],
         "core": ["cm2_goods", "cm2_serv"]}
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]


def fit_pred_coef(F, feats, target, o, params):
    """run_p2_wave2.fit_pred と同一のフィットを行い、(予測, 標準化後係数dict) を返す。
    特徴量が origin で有限でない等でフィットしない場合は (nan, None)。"""
    d = F[feats + [target]].loc[:o].iloc[:-1].dropna()
    if len(d) < MIN_TRAIN or not np.isfinite(F.loc[o, feats]).all():
        return np.nan, None
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = enet(params["alpha"], params["l1_ratio"])
    m.fit(d[feats].values, d[target].values, m__sample_weight=w)
    pred = float(m.predict(F.loc[[o], feats].values)[0])
    coefs = {f: float(c) for f, c in zip(feats, m.named_steps["m"].coef_)}
    return pred, coefs


def run_arm_coef(F, params, origins, gscale=0.3):
    """run_p2_wave6.run_arm_ga と同一の腕。予測に加えセルごとの係数も回収する。"""
    gp = dict(params); gp["alpha"] = params["alpha"] * gscale
    rows, coef_rows = [], []
    cell_specs = [("food", [f"food__{l}" for l in LAGS], "cm2_food", params),
                  ("energy", [f"energy__{l}" for l in LAGS] + GAS, "cm2_energy", params),
                  ("goods", [f"goods__{l}" for l in LAGS] + MH_LAG, "cm2_goods", gp),
                  ("serv", [f"serv__{l}" for l in LAGS], "cm2_serv", params)]
    for o in origins:
        row = {"origin": o}
        for name, feats, tgt, p in cell_specs:
            pred, coefs = fit_pred_coef(F, feats, tgt, o, p)
            row[f"pred_{name}"] = pred
            if coefs is not None:
                coef_rows.append({"origin": o, "cell": name, **coefs})
        rows.append(row)
    return pd.DataFrame(rows).set_index("origin"), coef_rows


def rmse(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.sqrt(np.mean(a ** 2))) if len(a) else None


def main():
    F = load_frame()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    all_o = dev_o + oos_o
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]

    # ---------- 対照: EXP2-0020 の再現 + セル予測の保存 ----------
    reproduction, cell_frames = {}, {}
    for target in ("headline", "core"):
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}: {w6[target]['params']} vs {p}"
        preds = run_arm_ga(F, p, all_o)
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        pub = w6[target]["oos"]["rmse"]
        print(f"repro 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        reproduction[target] = {"dev_rmse": dm["rmse"], "oos_rmse": om["rmse"],
                                "published_oos_rmse": pub, "oos_n": om["n"], "match": True}
        # セル予測 + 集約重み + 実績のフレーム (全起源)
        rows = []
        for o in all_o:
            s = shares2(F, o, YCOL[target], CELLC[target])
            r = {"origin": o, "y": float(F.loc[o, YCOL[target]]) if pd.notna(F.loc[o, YCOL[target]]) else np.nan,
                 "y_prev": float(F[YCOL[target]].shift(1).loc[o]) if pd.notna(F[YCOL[target]].shift(1).loc[o]) else np.nan}
            for pc, cc in zip(CELLP[target], CELLC[target]):
                r[pc] = float(preds.loc[o, pc]) if pd.notna(preds.loc[o, pc]) else np.nan
                r[f"w_{cc}"] = float(s[cc])
                r[cc] = float(F.loc[o, cc]) if pd.notna(F.loc[o, cc]) else np.nan
            base = sum(s[c] * preds.loc[o, p] for c, p in zip(CELLC[target], CELLP[target]))
            r["pred"] = float(base) if np.isfinite(base) else np.nan
            rows.append(r)
        cf = pd.DataFrame(rows).set_index("origin")
        cf.to_parquet(os.path.join(BASE, f"cell_bu0020_{target}.parquet"))
        cell_frames[target] = (cf, oos_df)
        print(f"  saved cell_bu0020_{target}.parquet ({len(cf)} origins)", flush=True)

    # ---------- EXP2-0074: oracle 置換診断 ----------
    oracle = {}
    for target in ("headline", "core"):
        cf, oos_df = cell_frames[target]
        base = oos_df.set_index("origin")
        ok = base[np.isfinite(base["y"]) & np.isfinite(base["pred"]) & np.isfinite(base["y_prev"])]
        j = ok.join(cf, rsuffix="_cf").dropna(
            subset=[c for c in CELLP[target] + CELLC[target] + [f"w_{c}" for c in CELLC[target]]])
        assert len(j) == 78, f"oracle finite set n={len(j)} != 78 ({target})"
        out = {"n": int(len(j)), "base_rmse": float(np.sqrt(np.mean((j["pred"] - j["y"]) ** 2)))}
        # 検証: 寄与の合計が総予測と一致する
        recon = sum(j[f"w_{c}"] * j[p] for c, p in zip(CELLC[target], CELLP[target]))
        assert float(np.max(np.abs(recon - j["pred"]))) < 1e-9, "aggregation reconstruction failed"
        for pc, cc in zip(CELLP[target], CELLC[target]):
            orc = j["pred"] - j[f"w_{cc}"] * j[pc] + j[f"w_{cc}"] * j[cc]
            out[f"oracle_{cc}"] = float(np.sqrt(np.mean((orc - j["y"]) ** 2)))
            out[f"cell_rmse_{cc}"] = float(np.sqrt(np.mean((j[pc] - j[cc]) ** 2)))
            out[f"mean_weight_{cc}"] = float(np.mean(j[f"w_{cc}"]))
        orc_all = sum(j[f"w_{c}"] * j[c] for c in CELLC[target])
        out["oracle_all"] = float(np.sqrt(np.mean((orc_all - j["y"]) ** 2)))
        oracle[target] = out
        print("oracle", target, json.dumps(out, ensure_ascii=False), flush=True)

    # ---------- EXP2-0075: 急変月のセル別誤差分解・相殺チェック ----------
    onset = {}
    for target in ("headline", "core"):
        cf, oos_df = cell_frames[target]
        base = oos_df.set_index("origin")
        ok = base[np.isfinite(base["y"]) & np.isfinite(base["pred"]) & np.isfinite(base["y_prev"])]
        j = ok.join(cf, rsuffix="_cf").dropna(
            subset=[c for c in CELLP[target] + CELLC[target] + [f"w_{c}" for c in CELLC[target]]])
        # 符号付きセル誤差寄与。総誤差 (pred - y) = Σerr_c + 集約残差
        # (集約残差 = Σw_c×実績_c - y。oracle_all の RMSE がその大きさ)
        errs = pd.DataFrame(index=j.index)
        for pc, cc in zip(CELLP[target], CELLC[target]):
            errs[f"err_{cc}"] = j[f"w_{cc}"] * (j[pc] - j[cc])
        errs["err_model"] = errs[[f"err_{c}" for c in CELLC[target]]].sum(axis=1)
        errs["resid"] = (sum(j[f"w_{c}"] * j[c] for c in CELLC[target]) - j["y"])
        errs["err_total"] = j["pred"] - j["y"]
        assert float(np.max(np.abs(errs["err_model"] + errs["resid"] - errs["err_total"]))) < 1e-9
        tot2 = float(np.sum(errs["err_model"] ** 2))
        cell2 = float(np.sum((errs[[f"err_{c}" for c in CELLC[target]]] ** 2).to_numpy().sum()))
        cancel_ratio = 1.0 - tot2 / cell2 if cell2 > 0 else None
        resid_rmse = float(np.sqrt(np.mean(errs["resid"] ** 2)))
        opp = errs[(errs[[f"err_{c}" for c in CELLC[target]]].max(axis=1) > 0.05) &
                   (errs[[f"err_{c}" for c in CELLC[target]]].min(axis=1) < -0.05)]
        tab = {"n": int(len(j)), "cancellation_ratio": cancel_ratio,
               "resid_rmse": resid_rmse,
               "opposite_sign_months": int(len(opp)),
               "opposite_sign_share": float(len(opp) / len(j)) if len(j) else None,
               "cell_sse_share": {cc: float(np.sum(errs[f"err_{cc}"] ** 2)) / cell2 for cc in CELLC[target]},
               "cell_bias": {cc: float(np.mean(errs[f"err_{cc}"])) for cc in CELLC[target]},
               "onset_rows": []}
        on = j[np.abs(j["y"] - j["y_prev"]) >= 0.3]
        for o, r in on.iterrows():
            row = {"origin": str(o.date())[:7], "y": float(r["y"]), "pred": float(r["pred"]),
                   "err": float(r["pred"] - r["y"]),
                   "err_model": float(errs.loc[o, "err_model"]),
                   "resid": float(errs.loc[o, "resid"])}
            for cc in CELLC[target]:
                pc = {"cm2_food": "pred_food", "cm2_energy": "pred_energy",
                      "cm2_goods": "pred_goods", "cm2_serv": "pred_serv"}[cc]
                row[f"actual_{cc}"] = float(r[cc])
                row[f"pred_{cc}"] = float(r[pc])
                row[f"err_{cc}"] = float(errs.loc[o, f"err_{cc}"])
                row[f"w_{cc}"] = float(r[f"w_{cc}"])
            tab["onset_rows"].append(row)
        onset[f"bu0020_{target}"] = tab
        print(f"onset bu0020 {target}: n_onset={len(on)} cancel_ratio={cancel_ratio:.3f} "
              f"resid_rmse={resid_rmse:.4f} opp={len(opp)}/{len(j)}", flush=True)
        # 直接モデル (EXP2-0027 / S3): 保存済み予測 + 実績のセル寄与
        for model, fname in (("0027", "pred_W8_claims_v"), ("S3", "pred_S3_mh0")):
            md = pd.read_parquet(os.path.join(BASE, f"{fname}_{target}.parquet")).set_index("origin")
            md = md[np.isfinite(md["y"]) & np.isfinite(md["pred"]) & np.isfinite(md["y_prev"])]
            jj = md.join(cf, rsuffix="_cf").dropna(subset=CELLC[target] + [f"w_{c}" for c in CELLC[target]])
            onm = jj[np.abs(jj["y"] - jj["y_prev"]) >= 0.3]
            rows2 = []
            for o, r in onm.iterrows():
                row = {"origin": str(o.date())[:7], "y": float(r["y"]), "pred": float(r["pred"]),
                       "err": float(r["pred"] - r["y"])}
                for cc in CELLC[target]:
                    row[f"contrib_{cc}"] = float(r[f"w_{cc}"] * r[cc])
                    row[f"actual_{cc}"] = float(r[cc])
                    row[f"w_{cc}"] = float(r[f"w_{cc}"])
                row["contrib_sum"] = float(sum(r[f"w_{c}"] * r[c] for c in CELLC[target]))
                rows2.append(row)
            onset[f"{model}_{target}"] = {"n": int(len(jj)), "n_onset": int(len(onm)),
                                           "onset_rows": rows2}
            print(f"onset {model} {target}: n={len(jj)} n_onset={len(onm)}", flush=True)

    # ---------- EXP2-0076: 係数棚卸し ----------
    coef_inv = {}
    # (a) BU セルサブモデル (OOS 起源)
    for target in ("headline", "core"):
        _, coef_rows = run_arm_coef(F, PARAMS_0020[target], oos_o)
        by_cell = {}
        for cr in coef_rows:
            by_cell.setdefault(cr["cell"], []).append(cr)
        for cell, rows in by_cell.items():
            feats = [k for k in rows[0] if k not in ("origin", "cell")]
            agg = {}
            for f in feats:
                vals = np.array([r[f] for r in rows], dtype=float)
                last = [r for r in rows if r["origin"] == pd.Timestamp("2026-10-01")]
                agg[f] = {"n_fits": int(len(vals)),
                          "frac_zero": float(np.mean(np.abs(vals) < 1e-10)),
                          "median_abs": float(np.median(np.abs(vals))),
                          "last_coef_2026_10": float(last[0][f]) if last else None}
            coef_inv[f"bu0020_{target}_{cell}"] = agg
        print(f"coef bu0020 {target}: cells {sorted(by_cell)} fits per cell "
              f"{ {c: len(v) for c, v in by_cell.items()} }", flush=True)
    # (b) 直接モデル S3 / EXP2-0027 (OOS 起源に再フィット)
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]["S3_mh0"]
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]
    direct = {"S3": (SETS["S3_mh0"], w1), "0027": (SETS["S3_mh0"] + CLAIMS_V, w8)}
    for mname, (feats, wres) in direct.items():
        for tname, tcol in TARGETS.items():
            bp = wres[tname]["params"]
            usable = FP[feats + [tcol]].dropna()
            origins = [t for t in usable.index if pd.Timestamp("2020-01-01") <= t <= pd.Timestamp("2026-10-01")]
            saved = pd.read_parquet(os.path.join(BASE,
                        f"pred_{'S3_mh0' if mname == 'S3' else 'W8_claims_v'}_{tname}.parquet")).set_index("origin")
            coef_rows, preds = [], {}
            for o in origins:
                train = usable[usable.index < o]
                if len(train) < MIN_TRAIN:
                    continue
                ages = (o - train.index).days / 30.4375
                w = 0.5 ** (ages / 60.0)
                model = Pipeline([("sc", StandardScaler()),
                                  ("m", ElasticNet(alpha=bp["alpha"], l1_ratio=bp["l1_ratio"], max_iter=8000))])
                model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
                preds[o] = float(model.predict(usable.loc[[o], feats].values)[0])
                coef_rows.append({"origin": o, **{f: float(c) for f, c in
                                                  zip(feats, model.named_steps["m"].coef_)}})
            # 再フィット予測が保存済みと一致することを確認
            common = [o for o in preds if o in saved.index and np.isfinite(saved.loc[o, "pred"])]
            maxdiff = float(np.max([abs(preds[o] - float(saved.loc[o, "pred"])) for o in common])) if common else None
            print(f"coef {mname} {tname}: fits={len(coef_rows)} pred_repro_maxdiff={maxdiff}", flush=True)
            assert maxdiff is not None and maxdiff < 1e-9, f"direct {mname} {tname} reproduction failed"
            agg = {}
            for f in feats:
                vals = np.array([r[f] for r in coef_rows], dtype=float)
                last = [r for r in coef_rows if r["origin"] == pd.Timestamp("2026-10-01")]
                agg[f] = {"n_fits": int(len(vals)),
                          "frac_zero": float(np.mean(np.abs(vals) < 1e-10)),
                          "median_abs": float(np.median(np.abs(vals))),
                          "last_coef_2026_10": float(last[0][f]) if last else None}
            coef_inv[f"direct_{mname}_{tname}"] = agg

    # フラグ: lag0 単独列のゼロ化 / 平滑化経由のみ
    def flag_summary(agg, feats):
        lag0 = [f for f in feats if f in ("mh0__mom", "gasregw__mom", "dcoilbrenteu__mom")]
        zero_lag0 = [f for f in lag0 if agg[f]["frac_zero"] >= 0.9]
        groups = {"mh0": ["mh0__mom", "mh0__mom_l1", "mh0__avg3"],
                  "gasregw": ["gasregw__mom", "gasregw__mom3"],
                  "dcoilbrenteu": ["dcoilbrenteu__mom", "dcoilbrenteu__mom3"],
                  "gd_manheim": ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]}
        smooth_only = []
        for g, cols in groups.items():
            cols = [c for c in cols if c in agg]
            if not cols:
                continue
            singles = [c for c in cols if "avg" not in c and "mom3" not in c]
            avgs = [c for c in cols if "avg" in c or "mom3" in c]
            if singles and avgs and all(agg[c]["frac_zero"] >= 0.9 for c in singles) \
                    and any(agg[c]["frac_zero"] < 0.5 for c in avgs):
                smooth_only.append(g)
        return {"zero_lag0_cols": zero_lag0, "smoothing_only_inputs": smooth_only}
    flags = {}
    for key, agg in coef_inv.items():
        flags[key] = flag_summary(agg, list(agg.keys()))
    json.dump(coef_inv, open(os.path.join(BASE, "coef_inventory_wave24.json"), "w"),
              ensure_ascii=False, indent=1, default=str)

    out = {"reproduction": reproduction,
           "diagnostics": {"D24_oracle_bu0020": oracle,
                           "D24_onset_cells": onset,
                           "D24_coef_inventory": {"inventory": coef_inv, "flags": flags}}}
    json.dump(out, open(os.path.join(BASE, "results_p2_wave24.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    print("SAVED results_p2_wave24.json")
    print(json.dumps({"oracle": oracle, "flags": flags}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
