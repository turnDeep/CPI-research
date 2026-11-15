"""フェーズ2 第42弾 (PHASE2.md の事前固定どおり)。
  項目別サプライズ・フロンティア S3 (航空・宿泊・保険) 第2波: 段階1 (項目レベル)。
  EXP2-0131 W42_auto_ppi: 自動車保険項目モデル + PPI 損害保険ラグ
    (ppi_cas__mom_l1, ppi_cas__mom_l2)。当月 PPI は使わない。
  EXP2-0132 W42_health_ppi: 医療保険項目モデル + 更新月ダミー・PPI 健康保険業者ラグ
    (upd__dummy, ppi_health__mom_l1, ppi_health__mom_l2)。当月 PPI は使わない。
  正解は auto__mom / health__mom (CUSR0000SETE SA / CUUR0000SEME NSA、
  現在ビンテージ、2026-11-15 取得の BLS API v1 応答の水準から前月比を計算)。
  ベースライン: 項目自身のラグ [lag1, avg3, avg12]。
  医療保険は NSA しかないため正解は NSA 前月比。SA 化はしない。
  EXP2-0133 W42_surprise: 段階2、条件付き (段階1のゲート通過項目のみ)。
    新コア予測 = 0027 予測 + Σ w_item × surprise_item。
    surprise = 項目モデル予測 − implicit。implicit = a + b × ベースライン予測で、
    (a, b) は起源 o より前の OOS 月での OLS。重なり24か月未満の起源は調整なし。
    w_auto = 0.034、w_health = 0.011 (事前固定、BLS 相対重要度の概算)。
    DEV 起源は調整なし (0027 の DEV 予測そのまま)。
  EXP2-0134 W42_diag: 診断。項目モデルの MZ 回帰、候補特徴量と項目正解の
    相関、PPI 水準、(段階2実施時は) 項目ごとの implicit 回帰の R2 と b、
    医療保険の更新月・非更新月の分割評価、第41弾の診断 (v) の訂正確認
    (SEMF01 は処方薬であり医療保険ではない。2024-01〜2026-10 の前月比が
    第41弾の記録と一致することを照合)。
モデル: ElasticNet (alpha 0.03 / l1_ratio 0.2、0027 のコア選定値を共用)、
  拡大起源・毎月再学習・ew60、MIN_TRAIN=36、DEV2/OOS2。
公開上の注意: 段階1の結果は項目レベル (自動車保険・医療保険) のため、
  results_p2_wave42.json では "results" (総合/コア) には入れず "item_level"
  に置く。publish_phase2.py は "results" のみを集計するため、項目 RMSE が
  コアのランキングに混ざらない。段階2 (0133) のみ "results" に総合/コアで
  入れる (総合は 0027 と同一)。
訂正の記録: 第41弾で「CUSR0000SETD01 (自動車保険)」と書いた系列は存在せず、
  正しい自動車保険は CUSR0000SETE である。CUSR0000SETD は自動車の整備・修理。
  第41弾で「CUSR0000SEMF01 (医療保険)」と書いた系列は処方薬であり、正しい
  医療保険は CUUR0000SEME (NSA のみ) である。BLS API v1 は startyear/endyear
  の窓付きクエリで 10年分の履歴を返す (窓なしの場合のみ直近3年)。
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy import stats
from run_p2 import add_intervals, metrics, backtest, SETS
from run_p2_wave2 import DEV as DEV2, OOS as OOS2, load_frame, enet
from run_p2_wave28 import paired, onset_sse_share
from run_p2_wave31 import fit_pred_min, mz_diag, corr_rmse

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}   # 0027 のコア選定値 (項目モデル用に共用)
MIN_TRAIN = 36
W_SURPRISE = {"auto": 0.034, "health": 0.011}  # 事前固定: コア内の項目割合 (BLS 相対重要度の概算)
CLAIMS_V = ["icsa__chg1_v", "icsa__peakdrop12_v", "icsa__dev36_v"]
DEV1 = ("2008-01-01", "2019-12-01")  # 0027 の DEV (第1弾・第8弾と同じ)

ITEMS = {
    "auto": {"target": "auto__mom",
             "base_feats": ["auto__lag1", "auto__avg3", "auto__avg12"],
             "cand_feats": ["ppi_cas__mom_l1", "ppi_cas__mom_l2"],
             "arm": "W42_auto_ppi", "exp": "EXP2-0131"},
    "health": {"target": "health__mom",
               "base_feats": ["health__lag1", "health__avg3", "health__avg12"],
               "cand_feats": ["upd__dummy", "ppi_health__mom_l1", "ppi_health__mom_l2"],
               "arm": "W42_health_ppi", "exp": "EXP2-0132"},
}
LAG1_COL = {"auto__mom": "auto__lag1", "health__mom": "health__lag1"}
AVG12_COL = {"auto__mom": "auto__avg12", "health__mom": "health__avg12"}


def read_bls_level(pat):
    """BLS API v1 応答 JSON (窓付きクエリ) から月次水準 Series を読む。
    欠測月は行がないか value='-' のため、月次に reindex して NaN にする。"""
    rows = []
    for f in sorted(glob.glob(os.path.join(BASE, "alt_data", pat))):
        d = json.load(open(f))
        for s in d["Results"]["series"]:
            for r in s["data"]:
                if not r["period"].startswith("M"):
                    continue
                v = r["value"]
                rows.append((pd.Timestamp(f"{r['year']}-{r['period'][1:]}-01"),
                             float(v) if v not in ("-", "") else np.nan))
    s = pd.Series(dict(rows)).sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    return s.reindex(full)


def read_fred_level(path, col):
    """FRED CSV (水準) を月次 Series で読む。欠測は NaN になる。"""
    df = pd.read_csv(path)
    dcol = "date" if "date" in df.columns else "observation_date"
    df[dcol] = pd.to_datetime(df[dcol])
    s = df.set_index(dcol)[col].astype(float).sort_index()
    return s


def mom_pct(s):
    return s.pct_change() * 100.0


def lag_avg(m, prefix):
    """項目の前月比 m から lag1 / avg3 / avg12 を作る (第39・40・41弾と同じ定義)。"""
    lag1 = m.shift(1)
    return {
        f"{prefix}__lag1": lag1,
        f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
        f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean(),
    }


def build_item_frame(F):
    auto_lv = read_bls_level("blsapi_v1_CUSR0000SETE_*.json")
    health_lv = read_bls_level("blsapi_v1_CUUR0000SEME_*.json")
    pcas_lv = read_fred_level(os.path.join(BASE, "alt_data", "PCU524126524126.csv"), "PCU524126524126")
    phealth_lv = read_bls_level("blsapi_v1_PCU524114524114_*.json")
    for name, s, last in (("auto level", auto_lv, "2026-10-01"),
                          ("health level", health_lv, "2026-10-01"),
                          ("ppi casualty level", pcas_lv, "2026-10-01"),
                          ("ppi health level", phealth_lv, "2026-10-01")):
        assert str(s.last_valid_index().date()) == last, f"{name} last {s.last_valid_index()}"
    auto = mom_pct(auto_lv)
    health = mom_pct(health_lv)
    pcas = mom_pct(pcas_lv)
    phealth = mom_pct(phealth_lv)
    # 2025-10 の水準欠測 (歳出法失効) と 2025-11 の行欠測 (自動車保険) の波及を照合
    assert np.isnan(auto.loc["2025-10-01"]) and np.isnan(auto.loc["2025-11-01"]) and np.isnan(auto.loc["2025-12-01"]), "auto mom 2025-10/11/12 should be NaN"
    assert np.isnan(health.loc["2025-10-01"]) and np.isnan(health.loc["2025-11-01"]), "health mom 2025-10/11 should be NaN"
    assert np.isfinite(auto.loc["2026-01-01"]) and np.isfinite(health.loc["2025-12-01"]) and np.isfinite(health.loc["2026-01-01"]), "mom around 2025-12/2026-01 should be finite"
    F["auto__mom"] = auto.reindex(F.index)
    F["health__mom"] = health.reindex(F.index)
    for prefix, m in (("auto", auto), ("health", health)):
        for k, v in lag_avg(m, prefix).items():
            F[k] = v.reindex(F.index)
    F["ppi_cas__mom_l1"] = pcas.shift(1).reindex(F.index)
    F["ppi_cas__mom_l2"] = pcas.shift(2).reindex(F.index)
    F["ppi_health__mom_l1"] = phealth.shift(1).reindex(F.index)
    F["ppi_health__mom_l2"] = phealth.shift(2).reindex(F.index)
    F["upd__dummy"] = pd.Series([1.0 if t.month in (4, 10) else 0.0 for t in F.index], index=F.index)
    return F


def item_backtest(F, feats, target, origins):
    """項目モデルの拡大起源バックテスト。"""
    rows = []
    lag1_col = LAG1_COL[target]
    avg12_col = AVG12_COL[target]
    for o in origins:
        p = fit_pred_min(F, feats, target, o, PARAMS, MIN_TRAIN)
        rows.append({"origin": o, "y": float(F.loc[o, target]),
                     "pred": p,
                     "y_prev": float(F.loc[o, lag1_col]),
                     "naive_avg12": float(F.loc[o, avg12_col])})
    return pd.DataFrame(rows).set_index("origin")


def item_metrics(df):
    """run_p2.metrics と同じ形だが、ナイーブ参照として avg12 も併記する。"""
    m = metrics(df)
    ok12 = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["naive_avg12"])
    d12 = df[ok12]
    m["naive_avg12_rmse"] = float(np.sqrt(np.mean((d12["naive_avg12"] - d12["y"]) ** 2))) if len(d12) else None
    m["naive_avg12_n"] = int(len(d12))
    m["onset_sse_share"] = onset_sse_share(df)
    return m


def common_paired(a_df, b_df, key):
    """同一月集合での paired t (a=候補、b=ベースライン)。"""
    return paired(a_df.reset_index(), b_df.reset_index(), key)


def split_rmse(df, months):
    """origin 月で分割した RMSE (更新月 / 非更新月)。"""
    out = {}
    for label, mask in (("update", [t.month in (4, 10) for t in months]),
                        ("non_update", [t.month not in (4, 10) for t in months])):
        d = df.loc[[t for t, m in zip(months, mask) if m]]
        ok = np.isfinite(d["y"]) & np.isfinite(d["pred"])
        dd = d[ok]
        out[label] = {"rmse": float(np.sqrt(np.mean((dd["pred"] - dd["y"]) ** 2))) if len(dd) else None,
                      "n": int(len(dd))}
    return out


def recompute_0027():
    """0027 (W8_claims_v、S3 + claims_v 3本) を DEV1/OOS で再計算し、
    保存済み OOS 予測と一致することを確認する。"""
    w8 = json.load(open(os.path.join(BASE, "results_p2_wave8.json")))["results"]["W8_claims_v"]
    panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
    vint = pd.read_parquet(os.path.join(BASE, "panel_vint_mich_icsa.parquet"))
    FP = panel.copy()
    for c in CLAIMS_V:
        FP[c] = vint[c].reindex(FP.index)
    feats = SETS["S3_mh0"] + CLAIMS_V
    out = {}
    for tname, tcol in (("headline", "y_p2"), ("core", "y_p2_core")):
        params = w8[tname]["params"]
        dev_df = backtest(FP, feats, tcol, params, *DEV1)
        oos_df = backtest(FP, feats, tcol, params, *OOS2)
        saved = pd.read_parquet(os.path.join(BASE, f"pred_W8_claims_v_{tname}.parquet"))
        j = oos_df.set_index("origin").join(saved.set_index("origin"), lsuffix="_new", rsuffix="_saved")
        maxdiff = float(np.max(np.abs(j["pred_new"] - j["pred_saved"]))) if len(j) else float("nan")
        om = metrics(add_intervals(oos_df))
        pub = w8[tname]["oos"]["rmse"]
        print(f"0027 reproduction {tname}: DEV {metrics(dev_df)['rmse']:.6f} "
              f"OOS {om['rmse']:.6f} (published {pub:.6f}) maxdiff vs saved {maxdiff:.2e} "
              f"{'OK' if abs(om['rmse'] - pub) < 1e-9 and maxdiff < 1e-9 else 'MISMATCH'}", flush=True)
        assert abs(om["rmse"] - pub) < 1e-9 and maxdiff < 1e-9, f"EXP2-0027 {tname} reproduction failed"
        out[tname] = {"params": params, "dev_df": dev_df, "oos_df": oos_df}
    return out


def prescription_drugs_correction_check():
    """診断 (vi): 第41弾の診断 (v) の訂正確認。SEMF01 は処方薬であり医療保険では
    ない。保存済み BLS API v1 応答 (2024-01〜2026-10) から前月比を再計算し、
    第41弾で記録した更新月パターン (更新月 平均|前月比| 0.237、非更新月 0.550、
    n=32) と一致することを照合する。処方薬の記述として残し、医療保険の証拠
    にはしない。"""
    d = json.load(open(os.path.join(BASE, "alt_data", "CUSR0000SEMF01_blsapi_v1_2024-2026.json")))
    rows = d["Results"]["series"][0]["data"]
    recs = []
    for r in rows:
        if not r["period"].startswith("M"):
            continue
        try:
            v = float(r["value"])
        except (TypeError, ValueError):
            continue  # BLS API は未公表月を '-' で返す
        recs.append((pd.Timestamp(f"{r['year']}-{r['period'][1:]}-01"), v))
    s = pd.Series(dict(recs)).sort_index()
    m = s.pct_change() * 100.0
    by_month = {}
    for t, v in m.dropna().items():
        by_month.setdefault(int(t.month), []).append(round(float(v), 3))
    upd = [v for mo in (4, 10) for v in by_month.get(mo, [])]
    non = [v for mo, vs in by_month.items() if mo not in (4, 10) for v in vs]
    out = {
        "n_months": int(m.notna().sum()),
        "range": [str(m.first_valid_index().date()), str(m.last_valid_index().date())],
        "mom_by_month": {str(k): v for k, v in sorted(by_month.items())},
        "update_months_Apr_Oct": upd,
        "update_mean_abs": float(np.mean(np.abs(upd))) if upd else None,
        "non_update_mean_abs": float(np.mean(np.abs(non))) if non else None,
        "wave41_recorded_update_mean_abs": 0.237,
        "wave41_recorded_non_update_mean_abs": 0.550,
        "note": "SEMF01 は処方薬 (BLS 公式ページの Series Title・Item で確認)。第41弾の診断 (v) は医療保険ではなく処方薬のパターンだったため、その解釈を撤回する。数値の照合のみ。",
    }
    print("prescription drugs correction check:", json.dumps(out, ensure_ascii=False), flush=True)
    return out


def main():
    F = load_frame()
    F = build_item_frame(F)
    months = F.index
    dev_o = [t for t in months if DEV2[0] <= t <= DEV2[1]]
    oos_o = [t for t in months if OOS2[0] <= t <= OOS2[1]]
    for c in ("auto__lag1", "auto__avg3", "auto__avg12", "ppi_cas__mom_l1", "ppi_cas__mom_l2",
              "health__lag1", "health__avg3", "health__avg12", "upd__dummy",
              "ppi_health__mom_l1", "ppi_health__mom_l2"):
        print(f"feature {c}: first finite {F[c].first_valid_index().date() if F[c].first_valid_index() is not None else None}, "
              f"DEV {int(F.loc[dev_o, c].notna().sum())}/{len(dev_o)} "
              f"OOS {int(F.loc[oos_o, c].notna().sum())}/{len(oos_o)}", flush=True)
    for t in ("auto__mom", "health__mom"):
        print(f"{t} NaN months: {[str(d.date())[:7] for d in F.index[F[t].isna()] if d >= pd.Timestamp('2016-01-01')]}", flush=True)

    item_res, arm_dfs = {}, {}
    for item, spec in ITEMS.items():
        target = spec["target"]
        arms = {
            f"W42_{item}_base": spec["base_feats"],
            spec["arm"]: spec["base_feats"] + spec["cand_feats"],
        }
        for cname, feats in arms.items():
            df = item_backtest(F, feats, target, dev_o + oos_o)
            dev_df, oos_df = df.loc[dev_o], df.loc[oos_o]
            dm, om = item_metrics(dev_df), item_metrics(oos_df)
            cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
            item_res[cname] = {"params": dict(PARAMS, features=feats, min_train=MIN_TRAIN),
                               "dev": dm, "oos": om, "candidate": cand}
            arm_dfs[cname] = df
            print(f"{cname}: DEV n {dm['n']} RMSE {dm['rmse']:.4f} (naive {dm['naive_rmse']:.4f}, "
                  f"avg12 {dm['naive_avg12_rmse']:.4f}) | OOS n {om['n']} RMSE {om['rmse']:.4f} "
                  f"(naive {om['naive_rmse']:.4f}, avg12 {om['naive_avg12_rmse']:.4f}) "
                  f"onset {om.get('onset_rmse')} (n={om.get('onset_n')}) candidate {cand}", flush=True)
            df.to_parquet(os.path.join(BASE, f"pred_{cname}_{item}.parquet"))

    paired_all = {}
    for item, spec in ITEMS.items():
        cname = spec["arm"]
        for seg, df_a, df_b in (("dev", arm_dfs[cname].loc[dev_o], arm_dfs[f"W42_{item}_base"].loc[dev_o]),
                                ("oos", arm_dfs[cname].loc[oos_o], arm_dfs[f"W42_{item}_base"].loc[oos_o])):
            paired_all.update(common_paired(df_a, df_b, f"{cname}_vs_base_{seg}"))
    print(json.dumps(paired_all, indent=1, default=str), flush=True)

    # ---------- 段階1のゲート判定 ----------
    gate = {}
    for item, spec in ITEMS.items():
        cname = spec["arm"]
        oos_t = paired_all[f"{cname}_vs_base_oos"]["t"]
        dev_t = paired_all[f"{cname}_vs_base_dev"]["t"]
        oos_better = item_res[cname]["oos"]["rmse"] < item_res[f"W42_{item}_base"]["oos"]["rmse"]
        dev_better = item_res[cname]["dev"]["rmse"] < item_res[f"W42_{item}_base"]["dev"]["rmse"]
        passed = bool(oos_better and oos_t is not None and oos_t < -1.96 and dev_better)
        gate[cname] = {"passed": passed, "oos_t": oos_t, "dev_t": dev_t,
                       "oos_better": oos_better, "dev_better": dev_better}
        print(f"GATE {cname}: passed={passed} (oos_t={oos_t}, dev_t={dev_t}, "
              f"oos_better={oos_better}, dev_better={dev_better})", flush=True)
    passing = [item for item, spec in ITEMS.items() if gate[spec["arm"]]["passed"]]

    # ---------- 診断 EXP2-0134 ----------
    mz = {}
    for cname, df in arm_dfs.items():
        mz[cname] = {"dev": mz_diag(df.loc[dev_o, "y"], df.loc[dev_o, "pred"]),
                     "oos": mz_diag(df.loc[oos_o, "y"], df.loc[oos_o, "pred"])}
    feat_corr = {}
    for col, target in (("ppi_cas__mom_l1", "auto__mom"), ("ppi_cas__mom_l2", "auto__mom"),
                        ("upd__dummy", "health__mom"),
                        ("ppi_health__mom_l1", "health__mom"), ("ppi_health__mom_l2", "health__mom")):
        feat_corr[col] = {
            label: corr_rmse(F.loc[ms, col], F.loc[ms, target])
            for label, ms in (("dev", dev_o), ("oos", oos_o))}
    levels = {}
    for m in ("2021-04-01", "2021-06-01", "2022-06-01", "2026-10-01"):
        t = pd.Timestamp(m)
        levels[m] = {c: (float(F.loc[t, c]) if np.isfinite(F.loc[t, c]) else None)
                     for c in ("auto__mom", "health__mom", "ppi_cas__mom_l1", "ppi_cas__mom_l2",
                               "upd__dummy", "ppi_health__mom_l1", "ppi_health__mom_l2",
                               "auto__avg12", "health__avg12")}
    health_split = {}
    for cname in (f"W42_health_base", "W42_health_ppi"):
        health_split[cname] = split_rmse(arm_dfs[cname].loc[oos_o], oos_o)
    semf_check = prescription_drugs_correction_check()
    diag = {"mz": mz, "feature_corr_vs_item": feat_corr, "levels": levels,
            "gate": gate, "health_update_split_oos": health_split,
            "semf01_correction_check": semf_check}

    # ---------- 段階2 (条件付き) ----------
    stage2 = None
    if passing:
        reg = json.load(open(os.path.join(BASE, "exp2_registry.json")))
        ids = {e["id"] for e in reg["experiments"]}
        assert "EXP2-0133" in ids  # 事前登録済み (実行中)
        ref0027 = recompute_0027()
        ref_oos = ref0027["core"]["oos_df"].set_index("origin")
        rows, n_noadj, implicit_fits = [], 0, {}
        for o in oos_o:
            y27 = float(ref_oos.loc[o, "y"]) if o in ref_oos.index else np.nan
            p27 = float(ref_oos.loc[o, "pred"]) if o in ref_oos.index else np.nan
            yp = float(ref_oos.loc[o, "y_prev"]) if o in ref_oos.index else np.nan
            row = {"origin": o, "y": y27, "pred": p27, "y_prev": yp, "pred_0027": p27}
            new_pred = p27
            for item in passing:
                spec = ITEMS[item]
                base_oos = arm_dfs[f"W42_{item}_base"].loc[oos_o]
                item_oos = arm_dfs[spec["arm"]].loc[oos_o]
                prior = pd.DataFrame({"p27": ref_oos.loc[ref_oos.index < o, "pred"],
                                      "base": base_oos.loc[base_oos.index < o, "pred"]}).dropna()
                p_item = float(item_oos.loc[o, "pred"]) if np.isfinite(item_oos.loc[o, "pred"]) else np.nan
                p_base = float(base_oos.loc[o, "pred"]) if np.isfinite(base_oos.loc[o, "pred"]) else np.nan
                row[f"pred_item_{item}"] = p_item
                row[f"pred_base_{item}"] = p_base
                if len(prior) >= 24 and np.isfinite(p_item) and np.isfinite(p_base):
                    X = np.column_stack([np.ones(len(prior)), prior["base"].values])
                    coef, *_ = np.linalg.lstsq(X, prior["p27"].values, rcond=None)
                    a, b = float(coef[0]), float(coef[1])
                    pred_fit = X @ coef
                    ss_res = float(np.sum((prior["p27"].values - pred_fit) ** 2))
                    ss_tot = float(np.sum((prior["p27"].values - prior["p27"].mean()) ** 2))
                    implicit_fits.setdefault(item, []).append(
                        {"origin": str(o.date()), "a": a, "b": b,
                         "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else None,
                         "n_prior": int(len(prior))})
                    implicit = a + b * p_base
                    surprise = p_item - implicit
                    row[f"surprise_{item}"] = surprise
                    row[f"implicit_{item}"] = implicit
                    new_pred = new_pred + W_SURPRISE[item] * surprise
                else:
                    n_noadj += 1
                    row[f"surprise_{item}"] = None
                    row[f"implicit_{item}"] = None
            row["pred"] = new_pred
            rows.append(row)
        s2_oos = pd.DataFrame(rows).set_index("origin")
        s2_oos_i = add_intervals(s2_oos[["y", "pred", "y_prev"]].reset_index())
        s2_dev = ref0027["core"]["dev_df"].copy()  # DEV は調整なし (0027 の DEV 予測そのまま)
        dm, om = metrics(s2_dev), metrics(s2_oos_i)
        om["onset_sse_share"] = onset_sse_share(s2_oos_i)
        cand = bool(dm["rmse"] < dm["naive_rmse"] and om["rmse"] < om["naive_rmse"])
        ref_h = ref0027["headline"]
        hm_dev, hm_oos = metrics(ref_h["dev_df"]), metrics(add_intervals(ref_h["oos_df"]))
        s2_oos.to_parquet(os.path.join(BASE, "pred_W42_surprise_core.parquet"))
        ref_h["oos_df"].to_parquet(os.path.join(BASE, "pred_W42_surprise_headline.parquet"))
        paired_all.update(paired(s2_oos_i, ref0027["core"]["oos_df"], "surprise_vs_0027_core_oos"))
        m202104 = s2_oos.loc[pd.Timestamp("2021-04-01")] if pd.Timestamp("2021-04-01") in s2_oos.index else None
        stage2 = {
            "items": passing,
            "results": {"W42_surprise": {
                "headline": {"params": ref_h["params"], "dev": hm_dev, "oos": hm_oos, "candidate": False},
                "core": {"params": dict(ref0027["core"]["params"],
                                        surprise_weights={i: W_SURPRISE[i] for i in passing},
                                        stage1_arms=[ITEMS[i]["arm"] for i in passing]),
                         "dev": dm, "oos": om, "candidate": cand}}},
            "n_no_adjustment_origins": n_noadj,
            "implicit_fits_tail": {i: (implicit_fits[i][-3:] if i in implicit_fits else []) for i in passing},
            "implicit_r2_oos_mean": {i: float(np.mean([f["r2"] for f in implicit_fits[i] if f["r2"] is not None])) if i in implicit_fits and implicit_fits[i] else None for i in passing},
            "implicit_b_last": {i: (implicit_fits[i][-1]["b"] if i in implicit_fits and implicit_fits[i] else None) for i in passing},
            "2021-04": ({k: (float(v) if v is not None and np.isfinite(v) else None)
                         for k, v in m202104.items()} if m202104 is not None else None),
        }
        print(f"stage2 {passing}: core DEV {dm['rmse']:.4f} OOS {om['rmse']:.4f} "
              f"(0027: DEV {metrics(ref0027['core']['dev_df'])['rmse']:.4f} "
              f"OOS {metrics(add_intervals(ref0027['core']['oos_df']))['rmse']:.4f}) "
              f"no-adjustment origins {n_noadj} candidate {cand}", flush=True)
        print(f"2021-04: {stage2['2021-04']}", flush=True)

    out = {"item_level": item_res, "paired": paired_all, "diagnostic": diag,
           "gate": gate, "stage2": stage2}
    if stage2 is not None:
        out["results"] = stage2["results"]
    json.dump(out, open(os.path.join(BASE, "results_p2_wave42.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("SAVED results_p2_wave42.json")


if __name__ == "__main__":
    main()
