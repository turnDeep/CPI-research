"""第87弾 (EXP2-0237、診断): ミシガン補正のサプライズ成分のみを使う。
仕様は PHASE2.md 第87弾事前固定のとおり。
0233 と同一の x (t−1月確報の当月値−同報告内前月値)・ゲート (確報日+28日<origin)・
最低24ペア・等重みのまま、補正に使う特徴量を x からサプライズ s(t)=x(t)−x̂(t) に変える。
x̂(t)=a+b・ŷ(t) はその時点で判明している過去のゲート通過ペアだけの拡大型OLS (切片あり)。
ŷ は 0027 の予測 (既存情報の集約)。過去ペアの s はその月時点で判明していた過去ペア
だけから計算した x̂ で逐次計算する。x̂ 適合に使える過去ペアが 12 件未満の月は s=x とする
(序盤の定義。β_s の学習には 24 ペア以上が必要なため、活性化時点の学習集合には
序盤の s=x の月が含まれる。結果セクションに明記する)。
同一スクリプト内の x 版 (0233 再現) が wave83_monthly.csv と全行一致することを assert。
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.expanduser("~/workspace/cpi-research/phase2/extensions/michigan_asof_20261117")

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

# --- 入力2: ローカルの月別誤差表 (正解・0027予測・origin・公表日) ---
met = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"), parse_dates=["month", "origin_date", "cpi_release_date"])
oos = met[met["in_oos78"] == True].copy().sort_values("month").reset_index(drop=True)  # noqa: E712
assert len(oos) == 78, len(oos)

MIN_XHAT_PAIRS = 12  # x̂ 適合に必要な過去ペア数。未満の月は s=x とする (事前固定)。
MIN_BETA_PAIRS = 24  # β_s の学習に必要な過去ペア数 (0233 と同一)。

def fit_xhat(train):
    """train: list of dicts with x, pred27. Returns (a, b) or None if < MIN_XHAT_PAIRS."""
    if len(train) < MIN_XHAT_PAIRS:
        return None
    xs = np.array([p["x"] for p in train], dtype=float)
    ys = np.array([p["pred27"] for p in train], dtype=float)
    A = np.column_stack([np.ones_like(ys), ys])
    coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
    if not np.all(np.isfinite(coef)):
        return (float(xs.mean()), 0.0)
    return (float(coef[0]), float(coef[1]))

rows = []
pairs = []  # dicts: x, s, e, release, pred27 (ゲート通過月のみ追加)
final_xhat_r2 = None
for _, row in oos.iterrows():
    t = row["month"]
    origin = row["origin_date"]
    rep = recs.get(t - pd.DateOffset(months=1))
    x = rep["x"] if rep else np.nan
    gate_ok = bool(rep) and rep["avail"] < origin
    train = [p for p in pairs if p["release"] < origin]
    # --- サプライズ s(t) ---
    xhat = np.nan
    s = np.nan
    ab = fit_xhat(train) if gate_ok else None
    if gate_ok:
        if ab is None:
            s = float(x)  # 序盤: x̂ を適合できない月は s=x
        else:
            xhat = ab[0] + ab[1] * float(row["pred_0027_core"])
            s = float(x) - xhat
    # --- β_s (サプライズ版) と β_x (0233 再現・対照) ---
    beta_s = np.nan
    z = 0.0
    active = False
    beta_x = np.nan
    z_x = 0.0
    if gate_ok and len(train) >= MIN_BETA_PAIRS:
        ss = np.array([p["s"] for p in train]); se = np.array([p["e"] for p in train])
        beta_s = float((ss * se).sum() / (ss * ss).sum())
        z = beta_s * s
        active = True
        xs = np.array([p["x"] for p in train])
        beta_x = float((xs * se).sum() / (xs * xs).sum())
        z_x = beta_x * float(x)
    pred = float(row["pred_0027_core"]); y = float(row["y_core_first"]); e = float(row["e27"])
    rows.append(dict(month=t.strftime("%Y-%m"), origin_date=origin.strftime("%Y-%m-%d"),
                     report_month=(t - pd.DateOffset(months=1)).strftime("%Y-%m"),
                     report_date=rep["report_date"].strftime("%Y-%m-%d") if rep else "",
                     available_date=rep["avail"].strftime("%Y-%m-%d") if rep else "",
                     margin_days=int((origin - rep["avail"]).days) if rep else None,
                     gate_ok=gate_ok, x=x, xhat=xhat, s=s, train_n=len(train),
                     beta_s=beta_s, active=active, z=z, pred27=pred, y=y, e27=e,
                     pred_corrected=pred + z, e_corrected=e - z,
                     naive=float(row["naive_prev_core"]),
                     beta_x=beta_x, z_x=z_x, pred_corrected_x=pred + z_x))
    if gate_ok:
        pairs.append(dict(x=float(x), s=float(s), e=e, release=row["cpi_release_date"],
                          pred27=pred))
    # 最終月の train に対する x̂ 適合の R² (記述統計)
    if t == oos["month"].iloc[-1] and len(train) >= MIN_XHAT_PAIRS:
        xs = np.array([p["x"] for p in train]); ys = np.array([p["pred27"] for p in train])
        A = np.column_stack([np.ones_like(ys), ys])
        coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
        pred_x = A @ coef
        ss_tot = float(((xs - xs.mean()) ** 2).sum())
        final_xhat_r2 = float(1.0 - ((xs - pred_x) ** 2).sum() / ss_tot) if ss_tot > 0 else 0.0

df = pd.DataFrame(rows)

def agg(d, label, pred_col="pred_corrected", e_col="e_corrected"):
    e = d["e27"].to_numpy(); ec = d[e_col].to_numpy(); z = d["z"].to_numpy()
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

# --- 0233 再現 (x 版) と wave83_monthly.csv の全行照合 ---
prior = pd.read_csv(os.path.join(BASE, "wave83_monthly.csv"))
m = df.set_index("month").join(prior.set_index("month")[["x", "beta", "z", "pred_corrected"]],
                               rsuffix="_prior", how="inner")
assert len(m) == 78, len(m)
def maxdiff(a, b, mask=None):
    mm = m if mask is None else m.loc[mask]
    return float(np.nanmax(np.abs(mm[a].to_numpy(float) - mm[b].to_numpy(float))))
control_check = {
    "n_rows": int(len(m)),
    "max_abs_diff_x": maxdiff("x", "x_prior"),
    "max_abs_diff_beta_active": maxdiff("beta_x", "beta", m["active"]),
    "max_abs_diff_z": maxdiff("z_x", "z_prior"),
    "max_abs_diff_pred_corrected": maxdiff("pred_corrected_x", "pred_corrected_prior")}
assert control_check["max_abs_diff_x"] < 1e-12
assert control_check["max_abs_diff_beta_active"] < 1e-12
assert control_check["max_abs_diff_z"] < 1e-12
assert control_check["max_abs_diff_pred_corrected"] < 1e-12

# --- 0233 との記述比較 (判定には使わない) ---
e27 = df["e27"].to_numpy()
ec_s = df["e_corrected"].to_numpy()
ec_x = (df["e27"] - df["z_x"]).to_numpy()
dloss_vs_0233 = ec_s**2 - ec_x**2
if dloss_vs_0233.std(ddof=1) > 0:
    tt = stats.ttest_1samp(dloss_vs_0233, 0.0); vs_t, vs_p = float(tt.statistic), float(tt.pvalue)
else:
    vs_t, vs_p = 0.0, 1.0

res = {"experiment": "EXP2-0237", "wave": 87, "diagnostic": True,
       "set": "W87_umcsent_asof_delta_surprise",
       "control_check_vs_0233": control_check,
       "gate": {"rule": "report_date + 28 days < origin", "all_pass": bool(df["gate_ok"].all()),
                "min_margin_days": int(df["margin_days"].min())},
       "min_xhat_pairs": MIN_XHAT_PAIRS, "min_beta_pairs": MIN_BETA_PAIRS,
       "corr_x_pred27": float(np.corrcoef(df["x"], df["pred27"])[0, 1]),
       "corr_s_e27": float(np.corrcoef(df["s"], df["e27"])[0, 1]),
       "corr_x_e27": float(np.corrcoef(df["x"], df["e27"])[0, 1]),
       "mean_abs_s": float(np.abs(df["s"]).mean()),
       "mean_abs_x": float(np.abs(df["x"]).mean()),
       "final_xhat_r2": final_xhat_r2,
       "beta_s_first_active": float(df.loc[df["active"], "beta_s"].iloc[0]),
       "beta_s_last": float(df.loc[df["active"], "beta_s"].iloc[-1]),
       "all": agg(df, "all78"),
       "active": agg(df[df["active"]], "active54"),
       "late2023_on": agg(df[df["month"] >= "2023-01"], "late2023_on"),
       "early2020_2022": agg(df[df["month"] < "2023-01"], "early2020_2022"),
       "yearly": {y: agg(g, y) for y, g in df.groupby(df["month"].str[:4])},
       "vs_0233_descriptive": {
           "rmse_0237": float(np.sqrt((ec_s**2).mean())),
           "rmse_0233": float(np.sqrt((ec_x**2).mean())),
           "mean_sq_loss_diff_0237_minus_0233": float(dloss_vs_0233.mean()),
           "paired_t": vs_t, "paired_p": vs_p}}

df.to_csv(os.path.join(BASE, "wave87_monthly.csv"), index=False)
json.dump(res, open(os.path.join(BASE, "results_p2_wave87.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: res[k] for k in ["control_check_vs_0233", "gate", "corr_x_pred27", "corr_s_e27",
                                      "mean_abs_s", "mean_abs_x", "final_xhat_r2",
                                      "beta_s_first_active", "beta_s_last", "all", "active",
                                      "late2023_on", "vs_0233_descriptive"]}, ensure_ascii=False, indent=1))
print({y: (round(v["baseline_rmse"], 4), round(v["corrected_rmse"], 4)) for y, v in res["yearly"].items()})
