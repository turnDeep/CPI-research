"""フェーズ2 第34弾 (PHASE2.md の事前固定どおり)。残差分離フロンティア R3。
  同じ入力での比較の第1弾。新規の外部指標・新規の特徴量は使わない。
  EXP2-0104 W34_errcorr: 過去誤差補正 (直近6起源の残差平均、min 3) を
    現行最良の集約予測 (総合 0020 BU / コア 0027 直接) に追加。
  EXP2-0105 W34_mzcal: MZ 再キャリブレーション (過去起源の MZ 回帰、
    min 24 起源) を同じ基底予測に適用。セル単位ではなく集約単位。
  EXP2-0106 W34_mz_diag: 診断。対照・0104・0105 の MZ 回帰、残差の lag-1
    自己相関と急変月の符号の持続、0027・S3 の係数棚卸しの更新
    (第24弾の棚卸しとの比較)。
対照: EXP2-0020 を同一条件で再生成し、OOS RMSE が公表値 (総合 0.173196 /
  コア 0.174479、n=78) と 1e-9 以内で一致することを確認する。コアの基底予測
  EXP2-0027 は第24弾と同一方法で DEV2+OOS2 起源に再フィットし、OOS 部分が
  保存済み pred_W8_claims_v_core.parquet と 1e-9 以内で一致し、OOS RMSE が
  公表値 0.149723 (n=78) と一致することを確認する。
補正は過去起源のみから計算し、未来の情報は使わない。履歴が不足する起源
  (errcorr: 有限な過去残差が3起源未満、mzcal: 過去起源が24未満) では補正なし。
評価は DEV2/OOS、metrics + add_intervals、paired t vs 0020/S3/0027。
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from run_p2 import add_intervals, metrics, SETS, TARGETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, MIN_TRAIN, load_frame
from run_p2_wave3 import aggregate2
from run_p2_wave6 import run_arm_ga
from run_p2_wave24 import CLAIMS_V
from run_p2_wave28 import paired, onset_sse_share

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS_0020 = {"headline": {"alpha": 0.01, "l1_ratio": 0.5},
               "core": {"alpha": 0.03, "l1_ratio": 0.2}}
YCOL = {"headline": "y_p2", "core": "y_p2_core"}
TARGETS2 = ("headline", "core")
ERRCORR_K = 6
ERRCORR_MIN = 3
MZCAL_MIN = 24


def mz_diag(y, pred):
    """MZ 回帰 y = a + b・pred。ddof は cov と var で揃える (第29弾の修正と同じ)。"""
    j = pd.concat([pd.Series(y).rename("y"), pd.Series(pred).rename("p")], axis=1).dropna()
    if len(j) < 10 or j["p"].std() == 0:
        return {"b": None, "a": None, "corr": None, "sd_ratio": None, "n": int(len(j))}
    b = float(np.cov(j["p"], j["y"], ddof=0)[0, 1] / np.var(j["p"], ddof=0))
    a = float(j["y"].mean() - b * j["p"].mean())
    return {"b": b, "a": a,
            "corr": float(np.corrcoef(j["p"], j["y"])[0, 1]),
            "sd_ratio": float(j["p"].std() / j["y"].std()),
            "n": int(len(j))}


def refit_direct(FP, feats, tcol, params, origins):
    """第24弾と同一方法で直接モデルを再フィットする。起源ごとに (予測, 係数dict)
    を返す。train は usable[usable.index < o]、ew60、MIN_TRAIN=60。"""
    usable = FP[feats + [tcol]].dropna()
    y_all = FP[tcol]
    preds, coefs = {}, {}
    for o in origins:
        if o not in usable.index:
            continue
        train = usable[usable.index < o]
        if len(train) < MIN_TRAIN:
            continue
        ages = (o - train.index).days / 30.4375
        w = 0.5 ** (ages / 60.0)
        model = Pipeline([("sc", StandardScaler()),
                          ("m", ElasticNet(alpha=params["alpha"], l1_ratio=params["l1_ratio"],
                                           max_iter=8000))])
        model.fit(train[feats].values, train[tcol].values, m__sample_weight=w)
        preds[o] = float(model.predict(usable.loc[[o], feats].values)[0])
        coefs[o] = {f: float(c) for f, c in zip(feats, model.named_steps["m"].coef_)}
    rows = []
    for o in origins:
        if o in preds:
            rows.append({"origin": o, "y": float(y_all.loc[o]),
                         "pred": preds[o],
                         "y_prev": float(y_all.shift(1).loc[o])
                         if pd.notna(y_all.shift(1).loc[o]) else np.nan})
    return pd.DataFrame(rows), coefs


def apply_errcorr(df, k=ERRCORR_K, min_n=ERRCORR_MIN):
    """過去誤差補正。起源 o ごとに、直近 k 起源の残差 (y - pred、基底予測のもの)
    のうち有限なものの平均を pred に加える。有限な過去残差が min_n 未満なら補正なし。
    残差は基底予測に対するもので、補正後予測の残差ではない (事前固定どおり)。"""
    d = df.sort_values("origin").reset_index(drop=True).copy()
    resid = (d["y"] - d["pred"]).where(np.isfinite(d["y"]) & np.isfinite(d["pred"]))
    corr = np.full(len(d), np.nan)
    n_used = np.zeros(len(d), dtype=int)
    for i in range(len(d)):
        past = resid.iloc[max(0, i - k):i].dropna()
        n_used[i] = len(past)
        if len(past) >= min_n:
            corr[i] = float(np.mean(past))
    d["corr_err"] = corr
    d["n_past_resid"] = n_used
    d["pred_corr"] = np.where(np.isfinite(corr) & np.isfinite(d["pred"]),
                              d["pred"] + np.where(np.isfinite(corr), corr, 0.0), d["pred"])
    return d


def apply_mzcal(df, min_n=MZCAL_MIN):
    """MZ 再キャリブレーション。起源 o ごとに過去起源 (o' < o) の (y, pred) で
    MZ 回帰 y = a + b・pred (ddof=0) を当てはめ、pred'(o) = a + b・pred(o) とする。
    過去起源が min_n 未満、または pred の分散が 0 なら補正なし。"""
    d = df.sort_values("origin").reset_index(drop=True).copy()
    ok = np.isfinite(d["y"]) & np.isfinite(d["pred"])
    a_arr = np.full(len(d), np.nan)
    b_arr = np.full(len(d), np.nan)
    n_arr = np.zeros(len(d), dtype=int)
    for i in range(len(d)):
        past = d.iloc[:i][ok.iloc[:i]]
        n_arr[i] = len(past)
        if len(past) >= min_n and past["pred"].std() != 0:
            b = float(np.cov(past["pred"], past["y"], ddof=0)[0, 1] / np.var(past["pred"], ddof=0))
            a = float(past["y"].mean() - b * past["pred"].mean())
            a_arr[i], b_arr[i] = a, b
    d["mz_a"] = a_arr
    d["mz_b"] = b_arr
    d["n_past"] = n_arr
    d["pred_corr"] = np.where(np.isfinite(b_arr) & np.isfinite(d["pred"]),
                              a_arr + b_arr * d["pred"], d["pred"])
    return d


def eval_arm(base_df, corrected_df, dev_o, oos_o):
    """補正後予測の DEV/OOS 評価。metrics + add_intervals (OOS) + onset SSE 寄与。"""
    sub = corrected_df[["origin", "y", "y_prev", "pred_corr"]].rename(
        columns={"pred_corr": "pred"})
    d = sub.set_index("origin")
    dev_df = d.loc[[o for o in dev_o if o in d.index]].reset_index()
    oos_df = add_intervals(d.loc[[o for o in oos_o if o in d.index]].reset_index())
    dm, om = metrics(dev_df), metrics(oos_df)
    om["onset_sse_share"] = onset_sse_share(oos_df)
    return {"dev": dm, "oos": om, "dev_df": dev_df, "oos_df": oos_df}


def resid_persistence(df, months):
    """残差の lag-1 自己相関と、急変月の残差の符号の持続。months は起源のリスト。"""
    d = df.set_index("origin").loc[[o for o in months if o in df.set_index("origin").index]]
    d = d[np.isfinite(d["y"]) & np.isfinite(d["pred"])].copy()
    d["resid"] = d["y"] - d["pred"]
    r = d["resid"]
    pairs = pd.concat([r.rename("r"), r.shift(1).rename("r_prev")], axis=1).dropna()
    ac1 = float(np.corrcoef(pairs["r"], pairs["r_prev"])[0, 1]) if len(pairs) >= 10 else None
    onset = d[np.abs(d["y"] - d["y_prev"]) >= 0.3] if "y_prev" in d else d.iloc[0:0]
    signs = pd.concat([onset["resid"].rename("r"),
                       onset["resid"].shift(1).rename("r_prev")], axis=1).dropna()
    sign_same = (float(np.mean(np.sign(signs["r"]) == np.sign(signs["r_prev"])))
                 if len(signs) else None)
    return {"lag1_autocorr": ac1, "n_pairs": int(len(pairs)),
            "onset_sign_same_rate": sign_same, "onset_sign_n": int(len(signs)),
            "resid_mean": float(np.mean(r)) if len(r) else None,
            "resid_sd": float(np.std(r)) if len(r) else None, "n": int(len(r))}


def main():
    F = load_frame()
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    all_o = dev_o + oos_o
    w6 = json.load(open(os.path.join(BASE, "results_p2_wave6.json")))["results"]["W6_bu_goodsalpha"]
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]
    w1 = json.load(open(os.path.join(BASE, "results_p2_wave1.json")))["results"]["S3_mh0"]

    # ---------- 対照: EXP2-0020 の再現 ----------
    control = {}
    for target in TARGETS2:
        p = PARAMS_0020[target]
        assert w6[target]["params"] == p, f"params mismatch {target}"
        preds = run_arm_ga(F, p, all_o)
        dev_df = aggregate2(F, preds.loc[dev_o], target, YCOL[target])
        oos_df = add_intervals(aggregate2(F, preds.loc[oos_o], target, YCOL[target]))
        dm, om = metrics(dev_df), metrics(oos_df)
        pub = w6[target]["oos"]["rmse"]
        print(f"control 0020 {target}: DEV {dm['rmse']:.6f} OOS {om['rmse']:.6f} "
              f"(published {pub:.6f}) n={om['n']} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and om['n'] == 78 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and om["n"] == 78, f"EXP2-0020 {target} reproduction failed"
        base = pd.concat([dev_df, oos_df], ignore_index=True).sort_values("origin")
        control[target] = {"preds": preds, "dev_df": dev_df, "oos_df": oos_df,
                           "dev": dm, "oos": om, "base": base[["origin", "y", "pred", "y_prev"]]}

    # ---------- コアの基底予測: EXP2-0027 の再フィット (DEV2+OOS2) ----------
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    direct_fits = {}
    for mname, (feats, wres) in (("0027", (SETS["S3_mh0"] + CLAIMS_V, w8)),
                                 ("S3", (SETS["S3_mh0"], w1))):
        direct_fits[mname] = {}
        for tname, tcol in TARGETS.items():
            bp = wres[tname]["params"]
            df, coefs = refit_direct(FP, feats, tcol, bp, all_o)
            direct_fits[mname][tname] = {"df": df, "coefs": coefs, "feats": feats}
            print(f"refit {mname} {tname}: origins={len(df)}", flush=True)
    # 0027 コアの OOS 再現確認 (保存済み pred_W8_claims_v_core.parquet との一致)
    saved_0027_core = pd.read_parquet(os.path.join(BASE, "pred_W8_claims_v_core.parquet")).set_index("origin")
    df27c = direct_fits["0027"]["core"]["df"].set_index("origin")
    common = [o for o in df27c.index if o in saved_0027_core.index
              and np.isfinite(saved_0027_core.loc[o, "pred"])]
    maxdiff = float(np.max([abs(df27c.loc[o, "pred"] - float(saved_0027_core.loc[o, "pred"]))
                            for o in common])) if common else None
    oos27 = df27c.loc[[o for o in oos_o if o in df27c.index]]
    ok27 = oos27[np.isfinite(oos27["y"]) & np.isfinite(oos27["pred"]) & np.isfinite(oos27["y_prev"])]
    rmse27 = float(np.sqrt(np.mean((ok27["pred"] - ok27["y"]) ** 2)))
    pub27 = w8["core"]["oos"]["rmse"]
    print(f"repro 0027 core: maxdiff vs saved={maxdiff} OOS {rmse27:.6f} "
          f"(published {pub27:.6f}) n={len(ok27)}", flush=True)
    assert maxdiff is not None and maxdiff < 1e-9, "EXP2-0027 core reproduction failed"
    assert abs(rmse27 - pub27) < 1e-9 and len(ok27) == 78, "EXP2-0027 core OOS mismatch"
    # S3 の OOS 再現確認 (診断の棚卸し用。保存済みとの一致)
    for mname, fname in (("S3", "pred_S3_mh0"), ("0027", "pred_W8_claims_v")):
        for tname in TARGETS2:
            saved = pd.read_parquet(os.path.join(BASE, f"{fname}_{tname}.parquet")).set_index("origin")
            dfm = direct_fits[mname][tname]["df"].set_index("origin")
            common = [o for o in dfm.index if o in saved.index and np.isfinite(saved.loc[o, "pred"])]
            md = float(np.max([abs(dfm.loc[o, "pred"] - float(saved.loc[o, "pred"])) for o in common])) if common else None
            print(f"repro check {mname} {tname}: maxdiff vs saved={md} (n_common={len(common)})", flush=True)
            assert md is not None and md < 1e-9, f"{mname} {tname} reproduction failed"

    # ---------- 基底予測フレーム ----------
    base = {"headline": control["headline"]["base"],
            "core": direct_fits["0027"]["core"]["df"][["origin", "y", "pred", "y_prev"]]}
    for target in TARGETS2:
        b = base[target]
        print(f"base {target}: rows={len(b)} DEV/OOS finite check", flush=True)

    ref_s3 = {t: pd.read_parquet(os.path.join(BASE, f"pred_S3_mh0_{t}.parquet")) for t in TARGETS2}
    ref_0027 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{t}.parquet")) for t in TARGETS2}
    ref_0020 = {t: pd.read_parquet(os.path.join(BASE, f"pred_W6_bu_goodsalpha_{t}.parquet")) for t in TARGETS2}

    # ---------- 実験1・2: 補正腕 ----------
    results, paired_all = {}, {}
    arm_frames = {}
    for cname, fn in (("W34_errcorr", apply_errcorr), ("W34_mzcal", apply_mzcal)):
        results[cname] = {}
        for target in TARGETS2:
            corrected = fn(base[target])
            ev = eval_arm(base[target], corrected, dev_o, oos_o)
            dm, om = ev["dev"], ev["oos"]
            assert om["n"] == 78, f"{cname} {target} OOS n={om['n']}, expected 78"
            # DEV の有限月数は基底予測ごとに違う (0020 BU は DEV で 41 か月のみ有限、
            # 0027 直接は 48 か月すべて有限)。腕の DEV n は基底フレーム自身の有限数と
            # 一致することを確認する (対照との DEV 比較は同一月集合ではないことに注意)。
            _b = base[target].set_index("origin").loc[
                [o for o in dev_o if o in base[target].set_index("origin").index]]
            _n_base_dev = int((np.isfinite(_b["y"]) & np.isfinite(_b["pred"])
                               & np.isfinite(_b["y_prev"])).sum())
            assert dm["n"] == _n_base_dev, \
                f"{cname} {target} DEV n={dm['n']} vs base {_n_base_dev}"
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            results[cname][target] = {
                "params": {"method": cname,
                           "errcorr_k": ERRCORR_K, "errcorr_min": ERRCORR_MIN,
                           "mzcal_min": MZCAL_MIN} if cname == "W34_errcorr" else
                          {"method": cname, "mzcal_min": MZCAL_MIN},
                "dev": dm, "oos": om, "candidate": cand,
                "n_corrected_oos": int(np.isfinite(corrected.set_index("origin").loc[
                    [o for o in oos_o if o in corrected.set_index("origin").index],
                    "corr_err" if cname == "W34_errcorr" else "mz_b"]).sum()),
                "n_corrected_dev": int(np.isfinite(corrected.set_index("origin").loc[
                    [o for o in dev_o if o in corrected.set_index("origin").index],
                    "corr_err" if cname == "W34_errcorr" else "mz_b"]).sum())}
            print(cname, target, "DEV n", dm["n"], "DEV", round(dm["rmse"], 4),
                  "OOS n", om["n"], "OOS", round(om["rmse"], 4),
                  "(naive", round(om["naive_rmse"], 4), ")",
                  "onset", round(om.get("onset_rmse", float("nan")), 4),
                  "corrected OOS", results[cname][target]["n_corrected_oos"],
                  "candidate", cand, flush=True)
            ev["oos_df"].to_parquet(os.path.join(BASE, f"pred_{cname}_{target}.parquet"))
            arm_frames[(cname, target)] = (corrected, ev["dev_df"], ev["oos_df"])
            paired_all.update(paired(ev["oos_df"], ref_0020[target], f"{cname}_vs_0020_{target}"))
            paired_all.update(paired(ev["oos_df"], ref_s3[target], f"{cname}_vs_S3_{target}"))
            paired_all.update(paired(ev["oos_df"], ref_0027[target], f"{cname}_vs_0027_{target}"))
    # 腕間の paired t (同一対象): errcorr vs mzcal
    for target in TARGETS2:
        a = pd.read_parquet(os.path.join(BASE, f"pred_W34_errcorr_{target}.parquet"))
        b = pd.read_parquet(os.path.join(BASE, f"pred_W34_mzcal_{target}.parquet"))
        paired_all.update(paired(a, b, f"errcorr_vs_mzcal_{target}"))

    # ---------- 診断 EXP2-0106: MZ 回帰・残差の持続性・係数棚卸しの更新 ----------
    mz = {}
    sources = {"control": {t: {"dev_df": control[t]["dev_df"], "oos_df": control[t]["oos_df"]}
                           for t in TARGETS2}}
    # コアの対照は 0027 (基底予測)。総合の対照は 0020。
    sources["control"]["core"] = {"dev_df": direct_fits["0027"]["core"]["df"][
        direct_fits["0027"]["core"]["df"]["origin"].isin(dev_o)].reset_index(drop=True),
        "oos_df": direct_fits["0027"]["core"]["df"][
        direct_fits["0027"]["core"]["df"]["origin"].isin(oos_o)].reset_index(drop=True)}
    for cname in ("W34_errcorr", "W34_mzcal"):
        sources[cname] = {t: {"dev_df": arm_frames[(cname, t)][1],
                              "oos_df": arm_frames[(cname, t)][2]} for t in TARGETS2}
    for name, src in sources.items():
        mz[name] = {}
        for target in TARGETS2:
            for seg in ("dev", "oos"):
                df = src[target][f"{seg}_df"]
                mz[name][f"{target}_{seg}"] = mz_diag(df["y"], df["pred"])
        print(f"MZ {name}: headline OOS b={mz[name]['headline_oos']['b']:.3f} "
              f"corr={mz[name]['headline_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['headline_oos']['sd_ratio']:.3f} | "
              f"core OOS b={mz[name]['core_oos']['b']:.3f} "
              f"corr={mz[name]['core_oos']['corr']:.3f} "
              f"sd_ratio={mz[name]['core_oos']['sd_ratio']:.3f}", flush=True)

    persistence = {}
    for target in TARGETS2:
        persistence[target] = {
            "dev": resid_persistence(base[target], dev_o),
            "oos": resid_persistence(base[target], oos_o)}
        print(f"persistence {target}: DEV lag1={persistence[target]['dev']['lag1_autocorr']} "
              f"OOS lag1={persistence[target]['oos']['lag1_autocorr']} "
              f"OOS onset sign same={persistence[target]['oos']['onset_sign_same_rate']} "
              f"(n={persistence[target]['oos']['onset_sign_n']})", flush=True)

    # 係数棚卸しの更新: OOS 起源の係数集計を第24弾の棚卸しと比較する
    inv24 = json.load(open(os.path.join(BASE, "coef_inventory_wave24.json")))
    coef_update = {}
    for mname in ("0027", "S3"):
        for tname in TARGETS2:
            key = f"direct_{mname}_{tname}"
            coefs = direct_fits[mname][tname]["coefs"]
            feats = direct_fits[mname][tname]["feats"]
            oos_coefs = [coefs[o] for o in sorted(coefs) if o in oos_o]
            agg = {}
            for f in feats:
                vals = np.array([r[f] for r in oos_coefs], dtype=float)
                last = [r for r in oos_coefs if True]
                last_oct = [coefs[o][f] for o in sorted(coefs)
                            if o == pd.Timestamp("2026-10-01")]
                agg[f] = {"n_fits": int(len(vals)),
                          "frac_zero": float(np.mean(np.abs(vals) < 1e-10)),
                          "median_abs": float(np.median(np.abs(vals))),
                          "last_coef_2026_10": float(last_oct[0]) if last_oct else None}
            # 第24弾との比較 (同一方法・同一 OOS 起源のため一致するはず。差分を記録)
            diffs = {}
            if key in inv24:
                for f in feats:
                    old = inv24[key].get(f, {})
                    diffs[f] = {"frac_zero_w24": old.get("frac_zero"),
                                "frac_zero_w34": agg[f]["frac_zero"],
                                "median_abs_w24": old.get("median_abs"),
                                "median_abs_w34": agg[f]["median_abs"],
                                "last_w24": old.get("last_coef_2026_10"),
                                "last_w34": agg[f]["last_coef_2026_10"]}
            coef_update[key] = {"inventory": agg, "vs_wave24": diffs}
            print(f"coef update {key}: OOS fits={len(oos_coefs)}", flush=True)

    json.dump({"results": results, "paired": paired_all,
               "diagnostic_mz": mz,
               "residual_persistence": persistence,
               "coef_inventory_update": coef_update,
               "control_0020_reproduction": {
                   t: {"dev_rmse": control[t]["dev"]["rmse"], "oos_rmse": control[t]["oos"]["rmse"],
                       "oos_n": control[t]["oos"]["n"],
                       "published_oos_rmse": w6[t]["oos"]["rmse"], "match": True}
                   for t in TARGETS2},
               "control_0027_reproduction": {
                   "core": {"oos_rmse": rmse27, "oos_n": len(ok27),
                            "published_oos_rmse": pub27, "maxdiff_vs_saved": maxdiff,
                            "match": True}}},
              open(os.path.join(BASE, "results_p2_wave34.json"), "w"), indent=1, default=str)
    print("SAVED results_p2_wave34.json")
    print(json.dumps(paired_all, indent=1, default=str))


if __name__ == "__main__":
    main()
