"""フェーズ2 第69弾 (PHASE2.md 改訂14・第69弾の事前固定どおり)。
  EXP2-0203 (診断): 段階1補遺。ppi_current_asof へ取得元・ファイル名・ハッシュを付記。
  EXP2-0204 (診断): 航空 B0-common (B1 と同一学習行、当月 PPI 列のみ除外) の追加。
  EXP2-0205 (診断): 差分評価のやり直し (d' = B1 − B0-common)。
係数・変換の再探索はしない。比較条件の修正のみ。
"""
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

from run_p2_wave2 import enet
from run_p2_wave31 import fit_pred_min

BASE = os.path.dirname(os.path.abspath(__file__))
PARAMS = {"alpha": 0.03, "l1_ratio": 0.2}
MIN_TRAIN = 36
MIN_PAST_ON = 6
ON15 = ["2020-03", "2020-06", "2020-07", "2020-08", "2021-03", "2021-08",
        "2021-10", "2022-09", "2022-11", "2023-09", "2024-04", "2024-07",
        "2024-12", "2025-08", "2026-08"]
SERIES = {"air": "PCU481111481111", "hotel": "PCU721110721110"}
ALFRED = "https://alfred.stlouisfed.org/graph/alfredgraph.csv"
out = {"wave": 69, "provenance": {}, "b0common": {}, "core_diff": {}}


def provenance():
    old = pd.read_parquet(os.path.join(BASE, "ppi_current_asof.parquet"))
    rd = pd.read_csv(os.path.join(BASE, "release_dates2.csv"))
    rd["month"] = pd.to_datetime(rd["month"])
    rd["origin_date"] = pd.to_datetime(rd["origin_date"])
    rd = rd.set_index("month")
    snaps = {}
    hashes = {}
    for name, sid in SERIES.items():
        snaps[sid] = {}
        for f in sorted(glob.glob(os.path.join(BASE, "vintages", sid, "*.csv"))):
            vd = pd.Timestamp(os.path.basename(f)[:-4])
            hashes[(sid, vd)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
            df = pd.read_csv(f)
            col = [c for c in df.columns if c != "observation_date"][0]
            s = df.set_index("observation_date")[col].astype(float)
            s.index = pd.to_datetime(s.index)
            snaps[sid][vd] = s.sort_index()
    rows = []
    for M in old.index:
        o = rd.loc[M, "origin_date"]
        row = {"month": M}
        if pd.isna(o):
            for name, sid in SERIES.items():
                row[f"{name}_source_series"] = sid
                row[f"{name}_source_file"] = None
                row[f"{name}_source_sha256"] = None
                row[f"{name}_source_url"] = None
            rows.append(row)
            continue
        for name, sid in SERIES.items():
            vd = max(vd for vd in snaps[sid] if vd <= o)
            assert vd == old.loc[M, f"{name}_vintage_date"], (M, name, vd)
            row[f"{name}_source_series"] = sid
            row[f"{name}_source_file"] = f"vintages/{sid}/{vd.date().isoformat()}.csv"
            row[f"{name}_source_sha256"] = hashes[(sid, vd)]
            row[f"{name}_source_url"] = f"{ALFRED}?id={sid}&vintage_date={vd.date().isoformat()}"
        rows.append(row)
    prov = pd.DataFrame(rows).set_index("month")
    new = old.join(prov)
    # 値の不変を assert (数値列は第68弾と完全一致)
    num_cols = [c for c in old.columns if c not in ("origin_date",)
                and old[c].dtype != object and "vintage" not in c]
    for c in num_cols:
        a, b = old[c], new[c]
        assert np.allclose(a.fillna(-9e9), b.fillna(-9e9)), c
    new.to_parquet(os.path.join(BASE, "ppi_current_asof.parquet"))
    new.to_csv(os.path.join(BASE, "ppi_current_asof.csv"))
    back = pd.read_parquet(os.path.join(BASE, "ppi_current_asof.parquet"))
    assert len(back) == len(new) == 130
    out["provenance"] = {"rows": int(len(new)),
                         "value_columns_unchanged": True,
                         "distinct_snapshot_files_air": int(new["air_source_file"].nunique()),
                         "distinct_snapshot_files_hotel": int(new["hotel_source_file"].nunique())}
    return new


def lag_avg(m, prefix):
    lag1 = m.shift(1)
    return {f"{prefix}__lag1": lag1,
            f"{prefix}__avg3": lag1.rolling(3, min_periods=2).mean(),
            f"{prefix}__avg12": lag1.rolling(12, min_periods=6).mean()}


def fit_pred_common(F, feats, common_feats, target, o, params, min_train):
    """fit_pred_min と同一の学習・重み付けだが、学習行の選択は common_feats で行い、
    学習日付集合を返す。B1 と B0-common で common_feats を揃えれば学習行は同一になる。"""
    d = F[common_feats + [target]].loc[:o].iloc[:-1].dropna()
    train_idx = frozenset(d.index)
    if len(d) < min_train or not np.isfinite(F.loc[o, feats]).all():
        return np.nan, train_idx
    ages = (o - d.index).days / 30.4375
    w = 0.5 ** (ages / 60.0)
    m = enet(params["alpha"], params["l1_ratio"])
    m.fit(d[feats].values, d[target].values, m__sample_weight=w)
    return float(m.predict(F.loc[[o], feats].values)[0]), train_idx


def b0common(df_asof):
    fr = pd.read_csv(os.path.join(BASE, "firstrel_items.csv"), index_col=0, parse_dates=True)
    fr.index = pd.to_datetime(fr.index)
    ppi = pd.read_parquet(os.path.join(BASE, "ppi_deadline_vint.parquet"))
    idx = pd.date_range("2013-01-01", "2026-10-01", freq="MS")
    F = pd.DataFrame(index=idx)
    m = fr["fr_air"].reindex(idx)
    F["fr_air"] = m
    for k, v in lag_avg(m, "air").items():
        F[k] = v.reindex(idx)
    for c in ("ppi_air__mom_l1", "ppi_air__mom_l2"):
        F[c] = ppi[c].reindex(idx)
    F["ppi_air__mom0_asof"] = df_asof["air_mom0_asof"].reindex(idx)
    gate = df_asof["air_gate_on"].reindex(idx).fillna(False)
    met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    met["month"] = pd.to_datetime(met["month"])
    oos78 = met.loc[met["in_oos78"], "month"].tolist()
    saved68 = pd.read_parquet(os.path.join(BASE, "pred_W68_air_b0b1.parquet"))
    B0 = ["air__lag1", "air__avg3", "air__avg12", "ppi_air__mom_l1", "ppi_air__mom_l2"]
    B1 = B0 + ["ppi_air__mom0_asof"]
    rows = []
    for o in oos78:
        p0 = fit_pred_min(F, B0, "fr_air", o, PARAMS, MIN_TRAIN)
        p1, tr1 = fit_pred_common(F, B1, B1, "fr_air", o, PARAMS, MIN_TRAIN)
        pc, trc = fit_pred_common(F, B0, B1, "fr_air", o, PARAMS, MIN_TRAIN)
        assert tr1 == trc, f"training set mismatch at {o}"
        rows.append({"month": o, "y": float(F.loc[o, "fr_air"]), "pred_b0": p0,
                     "pred_b1_model": p1, "pred_b0common": pc,
                     "gate_on": bool(gate.loc[o]), "n_train_common": len(tr1)})
    P = pd.DataFrame(rows).set_index("month")
    # 第68弾の再現 assert
    j = pd.concat([P["pred_b0"].rename("new"), saved68["pred_b0"].rename("saved")], axis=1).dropna()
    repro_b0 = float(np.max(np.abs(j["new"] - j["saved"])))
    on = P[P["gate_on"]]
    j1 = pd.concat([on["pred_b1_model"].rename("new"), saved68.loc[on.index, "pred_b1"].rename("saved")], axis=1).dropna()
    repro_b1_on = float(np.max(np.abs(j1["new"] - j1["saved"])))
    assert repro_b0 == 0.0 and repro_b1_on == 0.0, (repro_b0, repro_b1_on)
    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))
    def paired(ref, ch, sub):
        d = (sub["y"] - sub[ref]) ** 2 - (sub["y"] - sub[ch]) ** 2
        return float(stats.ttest_1samp(d, 0).statistic) if len(d) > 2 else None
    Pv = P.dropna(subset=["pred_b0", "pred_b0common", "y"])
    onv = Pv[Pv["gate_on"]]
    res = {"repro_b0_maxdiff": repro_b0, "repro_b1_on_maxdiff": repro_b1_on,
           "train_sets_identical_all_origins": True,
           "n_eval": int(len(Pv)), "n_on": int(len(onv)),
           "b0common_missing_on": int(on["pred_b0common"].isna().sum()),
           "restrict_effect_bc_vs_b0": {
               "rmse_all": {"b0": rmse(Pv["y"], Pv["pred_b0"]), "b0common": rmse(Pv["y"], Pv["pred_b0common"])},
               "rmse_on15": {"b0": rmse(onv["y"], onv["pred_b0"]), "b0common": rmse(onv["y"], onv["pred_b0common"])},
               "paired_t_all": paired("pred_b0", "pred_b0common", Pv),
               "paired_t_on15": paired("pred_b0", "pred_b0common", onv)},
           "added_effect_b1_vs_bc": {
               "rmse_on15": {"b0common": rmse(onv["y"], onv["pred_b0common"]), "b1": rmse(onv["y"], onv["pred_b1_model"])},
               "paired_t_on15": paired("pred_b0common", "pred_b1_model", onv)}}
    out["b0common"] = res
    return P, met


def core_diff(P, met):
    mm = met.set_index("month").loc[P.index]
    e = mm["e27"]
    d = pd.Series(0.0, index=P.index)
    n_zero_forced = 0
    for t in P.index:
        if P.loc[t, "gate_on"]:
            if np.isfinite(P.loc[t, "pred_b1_model"]) and np.isfinite(P.loc[t, "pred_b0common"]):
                d.loc[t] = P.loc[t, "pred_b1_model"] - P.loc[t, "pred_b0common"]
            else:
                n_zero_forced += 1
    months = [t for t in P.index if np.isfinite(e.loc[t])]
    d, e = d.loc[months], e.loc[months]
    beta, z = {}, {}
    past = []
    for t in months:
        if len(past) >= MIN_PAST_ON:
            num = sum(d.loc[s] * e.loc[s] for s in past)
            den = sum(d.loc[s] ** 2 for s in past)
            beta[t] = float(num / den) if den > 0 else 0.0
        else:
            beta[t] = 0.0
        z[t] = beta[t] * d.loc[t]
        if abs(d.loc[t]) > 1e-12:
            past.append(t)
    z = pd.Series(z).reindex(months)
    beta = pd.Series(beta).reindex(months)
    def block(mask):
        ee, zz = e[mask], z[mask]
        dd = ee ** 2 - (ee - zz) ** 2
        return {"n": int(mask.sum()), "base_rmse": float(np.sqrt(np.mean(ee ** 2))),
                "corrected_rmse": float(np.sqrt(np.mean((ee - zz) ** 2))),
                "delta_mse": float(np.mean(zz ** 2) - 2 * np.mean(ee * zz)),
                "paired_t": float(stats.ttest_1samp(dd, 0).statistic) if len(dd) > 2 else None}
    on_mask = pd.Series([t.strftime("%Y-%m") in ON15 for t in months], index=months)
    out["core_diff"] = {"n_months": int(len(months)), "d_forced_zero_on_months": int(n_zero_forced),
                        "on15": block(on_mask), "all": block(pd.Series(True, index=months)),
                        "z_nonzero_months": int((np.abs(z) > 1e-12).sum()),
                        "beta_last": float(beta.iloc[-1]) if len(beta) else None}
    P["d_prime"] = d.reindex(P.index)
    P["beta"] = beta.reindex(P.index)
    P["z"] = z.reindex(P.index)
    P.to_parquet(os.path.join(BASE, "pred_W69_air_b0common.parquet"))
    back = pd.read_parquet(os.path.join(BASE, "pred_W69_air_b0common.parquet"))
    assert len(back) == len(P)


def main():
    df = provenance()
    print(json.dumps(out["provenance"], ensure_ascii=False, indent=1, default=str), flush=True)
    P, met = b0common(df)
    print(json.dumps(out["b0common"], ensure_ascii=False, indent=1, default=str), flush=True)
    core_diff(P, met)
    print(json.dumps(out["core_diff"], ensure_ascii=False, indent=1, default=str), flush=True)
    with open(os.path.join(BASE, "results_p2_wave69.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=str)
    print("WAVE69 DONE", flush=True)


if __name__ == "__main__":
    main()
