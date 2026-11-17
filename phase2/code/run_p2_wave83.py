"""第83弾 (EXP2-0233、診断): ミシガン景況感・当時版前月差による 0027 残差補正の正式再実行。
仕様は PHASE2.md 第83弾事前固定と GitHub 登録 protocol_p2_wave83.json (commit c5170f8) のとおり。
先行検証 (commit be5bde3) とは独立に、公式確報スナップショット (release_snapshots.json) と
固定保存済みの targets_snapshot.csv から再計算し、先行の月別保存と全行照合する。
結果既知の再計算であり、未見 OOS の確認ではない。DEV は登録どおり実施しない。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
PHASE2 = os.path.dirname(BASE)
EXT = os.path.join(PHASE2, "extensions", "michigan_asof_20261117")

# --- 入力1: 公式確報スナップショット (82本) ---
snap = json.load(open(os.path.join(EXT, "release_snapshots.json")))
recs = {}
for r in snap["release_records"]:
    m = pd.Timestamp(r["observation_date"])
    x = float(r["value"]) - float(r["previous_value_same_report"])
    assert abs(x - float(r["x"])) < 1e-9, (m, x, r["x"])
    avail = pd.Timestamp(r["report_date"]) + pd.Timedelta(days=28)
    assert avail == pd.Timestamp(r["conservative_available_date"]), (m, avail)
    recs[m] = dict(x=x, report_date=pd.Timestamp(r["report_date"]), avail=avail,
                   value=float(r["value"]), prev=float(r["previous_value_same_report"]))
assert len(recs) == 82, len(recs)

# --- 入力2: 固定保存済みの月別誤差表 (正解・0027予測・origin・公表日) ---
met = pd.read_csv(os.path.join(EXT, "targets_snapshot.csv"), parse_dates=["month", "origin_date", "cpi_release_date"])
oos = met[met["in_oos78"] == True].copy().sort_values("month").reset_index(drop=True)  # noqa: E712
assert len(oos) == 78, len(oos)

# --- 補正の逐次計算 ---
rows = []
pairs = []  # (x_s, e_s, cpi_release_s)
for _, row in oos.iterrows():
    t = row["month"]
    origin = row["origin_date"]
    rep = recs.get(t - pd.DateOffset(months=1))
    x = rep["x"] if rep else np.nan
    gate_ok = bool(rep) and rep["avail"] < origin
    train = [(xs, es) for (xs, es, rel) in pairs if rel < origin]
    beta = np.nan
    z = 0.0
    active = False
    if gate_ok and len(train) >= 24:
        sx = np.array([p[0] for p in train]); se = np.array([p[1] for p in train])
        beta = float((sx * se).sum() / (sx * sx).sum())
        z = beta * x
        active = True
    pred = float(row["pred_0027_core"]); y = float(row["y_core_first"]); e = float(row["e27"])
    rows.append(dict(month=t.strftime("%Y-%m"), origin_date=origin.strftime("%Y-%m-%d"),
                     report_month=(t - pd.DateOffset(months=1)).strftime("%Y-%m"),
                     report_date=rep["report_date"].strftime("%Y-%m-%d") if rep else "",
                     available_date=rep["avail"].strftime("%Y-%m-%d") if rep else "",
                     margin_days=int((origin - rep["avail"]).days) if rep else None,
                     gate_ok=gate_ok, x=x, train_n=len(train),
                     beta=beta, active=active, z=z, pred27=pred, y=y, e27=e,
                     pred_corrected=pred + z, e_corrected=e - z,
                     naive=float(row["naive_prev_core"])))
    if gate_ok:
        pairs.append((x, e, row["cpi_release_date"]))
df = pd.DataFrame(rows)

def agg(d, label):
    e = d["e27"].to_numpy(); ec = d["e_corrected"].to_numpy(); z = d["z"].to_numpy()
    dloss = ec**2 - e**2
    if len(d) > 1 and dloss.std(ddof=1) > 0:
        tt = stats.ttest_1samp(dloss, 0.0); t_stat, t_p = float(tt.statistic), float(tt.pvalue)
    else:
        t_stat, t_p = 0.0, 1.0
    return dict(label=label, n=int(len(d)), active_n=int(d["active"].sum()),
                baseline_rmse=float(np.sqrt((e**2).mean())), corrected_rmse=float(np.sqrt((ec**2).mean())),
                naive_rmse=float(np.sqrt(((d["y"] - d["naive"])**2).mean())),
                delta_mse=float(dloss.mean()), mean_z2=float((z**2).mean()),
                minus2_mean_ez=float(-2 * (e * z).mean()),
                identity_resid=float(dloss.mean() - ((z**2).mean() - 2 * (e * z).mean())),
                paired_t=t_stat, paired_p=t_p,
                improved_months=int((dloss < 0).sum()), worsened_months=int((dloss > 0).sum()))

res = {"experiment": "EXP2-0233", "wave": 83, "diagnostic": True,
       "set": "W83_umcsent_asof_delta",
       "prior_commit": "be5bde30b67c2af2573276b1ccec16cc7ebff4ff",
       "registration_commit": "c5170f8914683611340caa01670f64df4fa47df2",
       "gate": {"rule": "report_date + 28 days < origin", "all_pass": bool(df["gate_ok"].all()),
                "min_margin_days": int(df["margin_days"].min())},
       "corr_x_e27": float(np.corrcoef(df["x"], df["e27"])[0, 1]),
       "all": agg(df, "all78"),
       "active": agg(df[df["active"]], "active54"),
       "late2023_on": agg(df[df["month"] >= "2023-01"], "late2023_on"),
       "early2020_2022": agg(df[df["month"] < "2023-01"], "early2020_2022"),
       "yearly": {y: agg(g, y) for y, g in df.groupby(df["month"].str[:4])}}

# --- 先行検証 (be5bde3) の月別保存と全行照合 ---
prior = pd.read_csv(os.path.join(EXT, "monthly_predictions.csv"))
prior = prior[prior["month"].isin(df["month"])].copy()
m = df.set_index("month").join(prior.set_index("month")[["x", "beta", "z", "pred_corrected"]],
                                rsuffix="_prior", how="inner")
assert len(m) == 78, len(m)
def maxdiff(a, b):
    return float(np.nanmax(np.abs(m[a].to_numpy(float) - m[b].to_numpy(float))))
res["prior_row_check"] = {
    "n_rows": int(len(m)),
    "max_abs_diff_x": maxdiff("x", "x_prior"),
    "max_abs_diff_beta_active": float(np.nanmax(np.abs(
        m.loc[m["active"], "beta"].to_numpy(float) - m.loc[m["active"], "beta_prior"].to_numpy(float)))),
    "max_abs_diff_z": maxdiff("z", "z_prior"),
    "max_abs_diff_pred_corrected": maxdiff("pred_corrected", "pred_corrected_prior")}
pr = json.load(open(os.path.join(EXT, "results.json")))
res["prior_agg_check"] = {
    k: {"baseline_rmse_diff": abs(res[k]["baseline_rmse"] - pr[k]["baseline_rmse"]),
        "corrected_rmse_diff": abs(res[k]["corrected_rmse"] - pr[k]["corrected_rmse"]),
        "paired_p_diff": abs(res[k]["paired_p"] - pr[k]["paired_p_two_sided"])}
    for k in ["all", "active", "late2023_on", "early2020_2022"]}

assert all(v < 1e-12 for k, v in res["prior_row_check"].items() if k != "n_rows")
assert all(v < 1e-12 for checks in res["prior_agg_check"].values() for v in checks.values())
assert np.allclose(df["y"] - df["pred27"], df["e27"], atol=1e-12, rtol=0)
assert (df.loc[df["train_n"] < 24, "z"] == 0).all()

df.to_csv(os.path.join(PHASE2, "wave83_monthly.csv"), index=False)
json.dump(res, open(os.path.join(BASE, "results_p2_wave83.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["gate", "corr_x_e27", "all", "active", "late2023_on",
                                      "prior_row_check", "prior_agg_check"]}, ensure_ascii=False, indent=1))
print({y: (round(v["baseline_rmse"], 4), round(v["corrected_rmse"], 4)) for y, v in res["yearly"].items()})
