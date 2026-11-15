"""第67弾 (改訂12) EXP2-0199: ユーザー提出の締切時点観測可能性の月別監査に
基づく全波の見直しと再計算 (診断)。保存済みファイルだけから機械照合する。
- (i) PPI ゲート3系統 (ユーザー台帳 / 第9弾 panel_ppi_gated / 第28弾 R2ゲート)
- (ii) 比較基準 0020 / 0027 の再現
- (iii) 第9弾 EXP2-0030 / 0031 の共通15か月 RMSE・paired t
- (iv) 第60弾 旅行PPIラグ1サプライズ相関の再計算
- (v) 第65弾 住居再集計の再現
- (vi) Manheim ルールマージン・実公表日・違反件数
- (vii) ZORI 特徴量の M-1 構成の全月検証
- (viii) ユーザー監査台帳の phase2 コピーが ZIP 原本と一致すること
"""
import io, json, os, zipfile
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = {}

def rmse(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    return float(np.sqrt(np.mean((y - p) ** 2)))

def paired_t(y, p_first, p_second):
    """t of mean sqerr(first) - sqerr(second); positive = first is worse."""
    d = (np.asarray(y, float) - np.asarray(p_first, float)) ** 2 - \
        (np.asarray(y, float) - np.asarray(p_second, float)) ** 2
    n = len(d)
    return float(d.mean() / (d.std(ddof=1) / np.sqrt(n))), n

def load_pred(fn):
    d = pd.read_parquet(os.path.join(BASE, fn))
    d["origin"] = pd.to_datetime(d["origin"])
    return d.set_index("origin").sort_index()

# ---------- 共通: OOS78 の月集合 ----------
me = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
me["month"] = pd.to_datetime(me["month"])
oos78 = sorted(me.loc[me["in_oos78"] == True, "month"])
assert len(oos78) == 78, len(oos78)
oos78_str = [m.strftime("%Y-%m") for m in oos78]
cal82 = pd.date_range("2020-01-01", "2026-10-01", freq="MS")

# ---------- (i) PPI ゲート3系統 ----------
ua = pd.read_csv(os.path.join(BASE, "availability_monthly_82.csv"), encoding="utf-8-sig")
ua_oos = ua[ua["in_oos78"] == True]
user_rel = sorted(ua_oos.loc[ua_oos["PPI_air"] == "RELEASED", "month"].astype(str))
g9 = pd.read_parquet(os.path.join(BASE, "panel_ppi_gated.parquet"))
g9_months = [m.strftime("%Y-%m") for m in g9.index[g9["ppi__mom0_g"].notna()] if m in oos78]
r2 = json.load(open(os.path.join(BASE, "r2_audit_gate_report.json")))["gate"]
r2_sets = {k: sorted(m for m in r2[k]["available_months"] if m in oos78_str)
           for k in ("ppi_air", "ppi_lodging", "ppi_coregoods")}
triple_ok = (user_rel == sorted(g9_months) == r2_sets["ppi_air"] == r2_sets["ppi_lodging"] == r2_sets["ppi_coregoods"])
OUT["ppi_gate_triple"] = {"user_audit_released_oos": user_rel, "wave9_gated_oos": sorted(g9_months),
                          "r2_gate_oos": r2_sets, "all_equal": bool(triple_ok), "n": len(user_rel)}
assert triple_ok, "PPI gate triple mismatch"
print("(i) PPI gate triple agreement OK:", len(user_rel), "months")

# ---------- (ii) 比較基準の再現 ----------
e27 = me.loc[me["in_oos78"] == True, "e27"].dropna()
rmse27 = float(np.sqrt(np.mean(e27 ** 2)))
OUT["benchmark_0027_core_rmse"] = {"recomputed": rmse27, "published": 0.1497227502092502,
                                   "match": bool(abs(rmse27 - 0.1497227502092502) < 1e-9)}
assert OUT["benchmark_0027_core_rmse"]["match"]
d20h = load_pred("pred_W6_bu_goodsalpha_headline.parquet").loc[oos78].dropna(subset=["y", "pred"])
d20c = load_pred("pred_W6_bu_goodsalpha_core.parquet").loc[oos78].dropna(subset=["y", "pred"])
assert len(d20h) == 78 and len(d20c) == 78, (len(d20h), len(d20c))
found = {"arm": "W6_bu_goodsalpha (EXP2-0020)", "headline_rmse": rmse(d20h["y"], d20h["pred"]),
         "core_rmse": rmse(d20c["y"], d20c["pred"])}
OUT["benchmark_0020"] = found
assert abs(found["headline_rmse"] - 0.1731956847782269) < 1e-9, found
assert abs(found["core_rmse"] - 0.1744794896742375) < 1e-9, found
print("(ii) benchmarks reproduced: 0027 core", round(rmse27, 6), "/ 0020 =", found["arm"],
      round(found["headline_rmse"], 6))

# ---------- (iii) 第9弾 EXP2-0030 / 0031 ----------
w9 = {}
for tgt in ("headline", "core"):
    p30 = load_pred(f"pred_W9_ppi0_{tgt}.parquet")
    s3 = load_pred(f"pred_S3_mh0_{tgt}.parquet").loc[p30.index]
    assert np.allclose(p30["y"], s3["y"])
    t30, n30 = paired_t(p30["y"], p30["pred"], s3["pred"])
    p31 = load_pred(f"pred_W9_ppi0_claims_v_{tgt}.parquet")
    b27 = load_pred(f"pred_W8_claims_v_{tgt}.parquet").loc[p31.index]
    assert np.allclose(p31["y"], b27["y"])
    t31, n31 = paired_t(p31["y"], p31["pred"], b27["pred"])
    w9[tgt] = {"exp2_0030_rmse": rmse(p30["y"], p30["pred"]), "exp2_0030_n": int(n30),
               "exp2_0030_paired_t_vs_s3": t30,
               "exp2_0031_rmse": rmse(p31["y"], p31["pred"]), "exp2_0031_n": int(n31),
               "exp2_0031_paired_t_vs_0027": t31}
OUT["wave9_recalc"] = w9
pub9 = {"headline": (0.2174, 1.76, 0.2208, 1.86), "core": (0.2148, 1.77, 0.2078, 1.54)}
for tgt, (r30, t30p, r31, t31p) in pub9.items():
    w = w9[tgt]
    assert abs(w["exp2_0030_rmse"] - r30) < 1e-3 and abs(w["exp2_0030_paired_t_vs_s3"] - t30p) < 0.03, (tgt, w)
    assert abs(w["exp2_0031_rmse"] - r31) < 1e-3 and abs(w["exp2_0031_paired_t_vs_0027"] - t31p) < 0.03, (tgt, w)
print("(iii) wave9 EXP2-0030/0031 reproduced:", {k: (round(v['exp2_0030_rmse'], 4), round(v['exp2_0031_rmse'], 4)) for k, v in w9.items()})

# ---------- (iv) 第60弾 PPIラグ1サプライズ相関 ----------
pv = pd.read_parquet(os.path.join(BASE, "ppi_deadline_vint.parquet"))
e27s = me.set_index("month")["e27"]
def surprise_corr(col):
    v = pv[col].astype(float)
    s = v - v.shift(1).rolling(12, min_periods=6).mean()  # 第60弾と同一の定義
    j = pd.concat([s.rename("s"), e27s.rename("e")], axis=1).loc[oos78].dropna()
    return float(j["s"].corr(j["e"])), int(len(j))
ca, na = surprise_corr("ppi_air__mom_l1")
ch, nh = surprise_corr("ppi_hot__mom_l1")
OUT["wave60_ppi_lag1_corr"] = {"air": ca, "air_n": na, "hotel": ch, "hotel_n": nh,
                               "published": {"air": 0.194, "hotel": -0.072}}
assert abs(ca - 0.194) < 0.01 and abs(ch - (-0.072)) < 0.01, (ca, ch)
print(f"(iv) wave60 PPI lag1 surprise corr reproduced: air {ca:.3f} (n={na}), hotel {ch:.3f} (n={nh})")

# ---------- (v) 第65弾 住居再集計 ----------
sh = {}
for arm, fn in (("base", "pred_W43_shelter_base_shelter.parquet"),
                ("gap", "pred_W43_shelter_gap_shelter.parquet"),
                ("dist6", "pred_W43_shelter_dist6_shelter.parquet")):
    d = pd.read_parquet(os.path.join(BASE, fn))
    d.index = pd.to_datetime(d.index)
    m69 = [m for m in oos78 if m <= pd.Timestamp("2025-09-01")]
    d69 = d.loc[m69].dropna(subset=["y", "pred"])
    d78 = d.loc[oos78].dropna(subset=["y", "pred"])
    sh[arm] = {"rmse69": rmse(d69["y"], d69["pred"]), "n69": int(len(d69)),
               "rmse78": rmse(d78["y"], d78["pred"]), "n78": int(len(d78))}
OUT["wave65_shelter_recalc"] = sh
assert abs(sh["base"]["rmse69"] - 0.1325) < 1e-3 and abs(sh["gap"]["rmse69"] - 0.1340) < 1e-3 and abs(sh["dist6"]["rmse69"] - 0.1346) < 1e-3
assert abs(sh["base"]["rmse78"] - 0.1370) < 1e-3 and abs(sh["gap"]["rmse78"] - 0.1371) < 1e-3 and abs(sh["dist6"]["rmse78"] - 0.1387) < 1e-3
print("(v) wave65 shelter reproduced:", {k: (round(v['rmse69'], 4), round(v['rmse78'], 4)) for k, v in sh.items()})

# ---------- (vi) Manheim ----------
at = pd.read_csv(os.path.join(BASE, "audit_release_table.csv"), index_col=0)
at.index = pd.to_datetime(at.index)
sub = at.loc["2020-01-01":"2026-10-01"]
act = sub[sub["manheim_actual"].notna()]
panel = pd.read_parquet(os.path.join(BASE, "panel_p2.parquet"))
mh_avail82 = int(panel.loc[cal82, "mh0__mom"].notna().sum())
OUT["manheim"] = {
    "rule_margin_min_days": float(sub["mh_margin"].min()),
    "rule_margin_eq2_months": [m.strftime("%Y-%m") for m in sub.index[sub["mh_margin"] == 2]],
    "actual_date_months": [m.strftime("%Y-%m") for m in act.index],
    "actual_dates": {m.strftime("%Y-%m"): str(v)[:10] for m, v in act["manheim_actual"].items()},
    "actual_margins": {m.strftime("%Y-%m"): float(v) for m, v in act["mh_margin_actual"].items()},
    "violations_all_history": int(at["mh_violation"].fillna(False).astype(bool).sum()),
    "panel_mh0_nonnull_cal82": mh_avail82}
assert OUT["manheim"]["violations_all_history"] == 0 and mh_avail82 == 82
print("(vi) Manheim: rule margin min", OUT["manheim"]["rule_margin_min_days"],
      "days; actual dates:", OUT["manheim"]["actual_date_months"], "; violations 0")

# ---------- (vii) ZORI 構成 ----------
zdf = pd.read_csv(os.path.join(BASE, "zori_metro_us.csv"))
us = zdf[zdf["RegionName"] == "United States"].iloc[0]
mcols = [c for c in zdf.columns if len(c) == 10 and c[:4].isdigit()]
zs = pd.Series({pd.Timestamp(c).to_period("M").to_timestamp(): float(us[c]) for c in mcols}).sort_index()
zmom = zs.pct_change(1, fill_method=None) * 100
zf = pd.read_parquet(os.path.join(BASE, "zori_features.parquet"))
checked = 0; max_ref_ok = True
for m, row in zf.iterrows():
    v = row["zori__mom"]
    if pd.isna(v):
        continue
    prev = m - pd.offsets.MonthBegin(1)
    if prev not in zmom.index or pd.isna(zmom[prev]):
        continue
    assert abs(v - zmom[prev]) < 1e-9, (m, v, zmom[prev])
    checked += 1
OUT["zori_construction"] = {"months_checked": int(checked),
                            "definition": "zori__mom[M] == ZORI MoM[M-1] for all checked months; current-month MoM[M] is never used"}
assert checked > 100
print(f"(vii) ZORI construction verified on {checked} months (M-1 only)")

# ---------- (viii) ユーザー監査台帳のコピー一致 ----------
zip_path = os.path.expanduser("~/workspace/user/files/core_cpi_monthly_availability_20261116.zip")
zc = {}
with zipfile.ZipFile(zip_path) as z:
    for name, local in (("output/monthly_availability_82.csv", "availability_monthly_82.csv"),
                        ("output/monthly_evidence_1148.csv", "availability_evidence_1148.csv")):
        orig = z.read(name)
        mine = open(os.path.join(BASE, local), "rb").read()
        zc[local] = bool(orig == mine)
OUT["user_audit_copies_match_zip"] = zc
assert all(zc.values())
# 監査台帳の状態集計 (記録用)
cnt = {}
for col in ("PPI_air", "ZORI", "Manheim", "JDP", "TSA", "NAIC"):
    cnt[col] = ua[col].value_counts().to_dict()
OUT["user_audit_status_counts"] = cnt
print("(viii) user audit copies match ZIP originals; status counts recorded")

OUT["conclusion"] = ("再計算した全項目が公表値と一致した。数値の誤りは見つからなかった。"
                     "訂正は文言と対応表に限る (改訂12)。比較基準は据え置き。")
json.dump({"wave": 67, "experiment": "EXP2-0199", "diagnostic": True, "checks": OUT},
          open(os.path.join(BASE, "results_p2_wave67.json"), "w"), indent=1, ensure_ascii=False, default=str)
print("SAVED results_p2_wave67.json")
