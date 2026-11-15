# -*- coding: utf-8 -*-
"""第65弾 (改訂11 §7 成果物3件、すべて診断・再集計。新規モデルなし)
EXP2-0195 月別誤差表 / EXP2-0196 指標とBLSの対応表 / EXP2-0197 住居の既存対照比較 (第43弾保存予測の再集計)
"""
import json, os
import numpy as np
import pandas as pd
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__))
def P(f): return os.path.join(BASE, f)

def rmse(e):
    e = np.asarray(e, float); e = e[~np.isnan(e)]
    return float(np.sqrt(np.mean(e**2))) if len(e) else None

def paired_t(e_base, e_arm):
    """二乗誤差差 (base - arm) の paired t。正なら arm が良い。"""
    d = pd.DataFrame({"b": e_base, "a": e_arm}).dropna()
    diff = d["b"]**2 - d["a"]**2
    n = len(diff)
    if n < 3 or diff.std(ddof=1) == 0:
        return {"n": int(n), "t": None, "p": None, "dmse_base_minus_arm": float(diff.mean()) if n else None}
    t = diff.mean() / (diff.std(ddof=1) / np.sqrt(n))
    return {"n": int(n), "t": float(t), "p": float(2 * stats.t.sf(abs(t), n - 1)),
            "dmse_base_minus_arm": float(diff.mean())}

res = {"wave": 65, "date": "2026-11-15",
       "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732, "core": "EXP2-0027", "core_oos": 0.1497},
       "note": "Revision 11 deliverables 1-3. All diagnostic / re-aggregation. No new model, no candidate, no adoption."}

# ---------- 共通データ ----------
oos27 = pd.read_parquet(P("pred_W8_claims_v_core.parquet"))
oos27["origin"] = pd.to_datetime(oos27["origin"])
oos27 = oos27.set_index("origin")
assert len(oos27) == 78 and abs(rmse(oos27["y"] - oos27["pred"]) - 0.1497227502092502) < 1e-9

unified = pd.read_csv(P("firstrel_unified.csv"), index_col=0, parse_dates=True)
items = pd.read_csv(P("firstrel_items.csv"), index_col=0, parse_dates=True)
auto = pd.read_csv(P("firstrel_auto.csv"), index_col=0, parse_dates=True)
rd = pd.read_csv(P("release_dates2.csv"))
rd["month"] = pd.to_datetime(rd["month"]); rd = rd.set_index("month")
panel = pd.read_parquet(P("panel_p2.parquet")); panel.index = pd.to_datetime(panel.index)

# gap12 (第64弾定義) の再現: 定義できる月のフラグ用
shelter = items["fr_shelter"]
zori_f = pd.read_parquet(P("zori_features.parquet")); zori_f.index = pd.to_datetime(zori_f.index)
ref_mom = zori_f["zori__mom"].copy(); ref_mom.index = ref_mom.index - pd.DateOffset(months=1)
ref_mom = ref_mom.sort_index()
gap12_w64 = (ref_mom - shelter).sort_index().rolling(12).sum().shift(1)

bu = pd.read_parquet(P("cell_bu0020_core.parquet"))
def item_pred(fname):
    d = pd.read_parquet(P(fname)); d.index = pd.to_datetime(d.index); return d["pred"]
w43 = {
    "w43_shelter_base_pred": item_pred("pred_W43_shelter_base_shelter.parquet"),
    "w43_shelter_gap_pred": item_pred("pred_W43_shelter_gap_shelter.parquet"),
    "w43_shelter_dist6_pred": item_pred("pred_W43_shelter_dist6_shelter.parquet"),
    "w43_air_base_pred": item_pred("pred_W43_air_base_air.parquet"),
    "w43_air_ppi_pred": item_pred("pred_W43_air_ppi_air.parquet"),
    "w43_lodg_base_pred": item_pred("pred_W43_lodg_base_lodg.parquet"),
    "w43_lodg_ppi_pred": item_pred("pred_W43_lodg_ppi_lodg.parquet"),
    "w43_health_base_pred": item_pred("pred_W43_health_base_health.parquet"),
    "w43_health_ppi_pred": item_pred("pred_W43_health_ppi_health.parquet"),
}
surp = pd.read_parquet(P("pred_W43_surprise_core.parquet"))

# ---------- EXP2-0195 月別誤差表 ----------
months = pd.date_range("2020-01-01", "2026-10-01", freq="MS")
rows = []
for m in months:
    r = {"month": m.strftime("%Y-%m")}
    r["origin_date"] = rd["origin_date"].get(m, np.nan) if m in rd.index else np.nan
    r["cpi_release_date"] = rd["cpi_bls"].get(m, np.nan) if m in rd.index else np.nan
    in_oos = m in oos27.index
    r["in_oos78"] = bool(in_oos)
    y_core = unified["mom_core"].get(m, np.nan)
    r["y_core_first"] = y_core
    r["y_headline_first"] = unified["mom_headline"].get(m, np.nan)
    if in_oos:
        r["pred_0027_core"] = float(oos27.loc[m, "pred"]); r["e27"] = float(oos27.loc[m, "y"] - oos27.loc[m, "pred"])
        r["naive_prev_core"] = float(oos27.loc[m, "y_prev"]); r["missing_reason"] = ""
    else:
        r["pred_0027_core"] = np.nan; r["e27"] = np.nan
        r["naive_prev_core"] = np.nan
        if pd.isna(y_core) and m == pd.Timestamp("2025-10-01"):
            r["missing_reason"] = "CPI未公表 (政府閉鎖で指数なし) のため初回値 y が欠測"
        elif pd.isna(y_core):
            r["missing_reason"] = "前月 (2025-10) の指数欠測のため前月比が作れず y が欠測"
        else:
            r["missing_reason"] = "y は存在するが CPIラグ特徴量 (lag1/lag2/avg3) に 2025-10・11 欠測の影響が残り、0027 の保存予測が生成されなかった"
    for c in ["fr_shelter", "fr_air", "fr_lodg", "fr_health"]:
        r[c] = items[c].get(m, np.nan) if m in items.index else np.nan
    r["fr_auto"] = auto["sa_mom_firstrel_series"].get(m, np.nan) if m in auto.index else np.nan
    if m in bu.index:
        r["bu_pred_goods"] = bu.loc[m, "pred_goods"]; r["bu_actual_goods"] = bu.loc[m, "cm2_goods"]
        r["bu_pred_serv"] = bu.loc[m, "pred_serv"]; r["bu_actual_serv"] = bu.loc[m, "cm2_serv"]
    else:
        r["bu_pred_goods"] = r["bu_actual_goods"] = r["bu_pred_serv"] = r["bu_actual_serv"] = np.nan
    for k, s in w43.items():
        r[k] = s.get(m, np.nan)
    r["mh0_mom_available"] = bool(m in panel.index and pd.notna(panel.loc[m, "mh0__mom"]))
    r["mh0_mom_l1_available"] = bool(m in panel.index and pd.notna(panel.loc[m, "mh0__mom_l1"]))
    r["gap12_w64_defined"] = bool(m in gap12_w64.index and pd.notna(gap12_w64.get(m, np.nan)))
    if m in surp.index:
        r["surprise0139_any_defined"] = bool(surp.loc[m, ["surprise_air", "surprise_lodg", "surprise_health"]].notna().any())
    else:
        r["surprise0139_any_defined"] = False
    rows.append(r)
met = pd.DataFrame(rows)
met.to_csv(P("monthly_error_table.csv"), index=False)
res["EXP2-0195"] = {"file": "monthly_error_table.csv", "months_total": int(len(met)),
                    "in_oos78": int(met["in_oos78"].sum()),
                    "excluded_months": met.loc[~met["in_oos78"], "month"].tolist(),
                    "check_rmse_0027_from_table": rmse(met.loc[met["in_oos78"], "e27"])}

# ---------- EXP2-0196 指標とBLSの対応表 ----------
mapping = [
 ["ZORI (Zillow Observed Rent Index)", "募集・新規契約寄りの家賃水準 (Zillow掲載物件の中位募集家賃)。CPIが観測する既存契約の家賃そのものではない",
  "参照月 (月次)", "直接計上されない。CPI住居は同じ住戸を6か月ごとに観測する6パネル調査で既存契約を捉え、募集家賃の変化は契約更新を経て遅れて反映されると考えられるが、その速度は未分離",
  "対象月 t の origin で使えるのは参照月 t-1 まで (zori_features のゲートで実装済み)", "現在版のみ (ビンテージアーカイブなし) のため過去検証は診断",
  "zori_features.parquet に保存。出典は Zillow 公開データ (第20弾で構築)", "取得済み・診断専用"],
 ["Manheim MUVVI (中古車卸売価格指数)", "中古車の卸売オークション価格。消費者向け小売価格ではない",
  "対象月の月次指数 (月内取引の集計)", "直接計上されない。BLS の中古車項目は J.D. Power の評価額を使う。卸売から小売への波及と測定方法の差が混在する",
  "対象月 M の値は M+1 第5営業日に公表 (実公表日で照合済み。CPIとの最小マージン2日)", "現在版 (2023年再計算後の系列。Cox の明記では2015年以降の変化率は再計算前後で同一。2015年より前の前月比は当時公表値と異なる可能性が留保)",
  "manheim_index.csv に保存 (1997-01〜2026-10)", "取得済み・公表日ゲート済みの現在ビンテージ診断"],
 ["J.D. Power 中古車評価額", "BLS が CPI 中古車項目に使う評価価格そのもの",
  "毎月1日時点の評価額。前月1日の評価額との比較が CPI の前月比になる", "中古車項目の基礎データ (減価・品質調整が入る)",
  "未確認 (一般公開されていない)", "未取得",
  "未取得のため再現不可", "未取得 (無料の取得経路なし)。月初観測への整合の効果は未検証 (改訂10 §3)"],
 ["PPI 定期航空 (PCU481111481111)", "定期航空旅客輸送の生産者 (事業者側) 価格",
  "対象月の価格", "直接計上されない。CPI航空運賃は予約から出発までの期間や曜日を固定した消費者価格を観測し、測定対象が異なる",
  "対象月分は CPI 発表後に公表されるため締切では使えない。締切時点ビンテージのラグ1 (M-1) を使用 (第43弾)",
  "締切時点ビンテージを ALFRED スナップショットで保存済み", "ppi_deadline_vint.parquet と vintages/ スナップショットに保存", "取得済み"],
 ["PPI ホテル (PCU721110721110)", "ホテル・モーテルの生産者 (事業者側) 価格",
  "対象月の価格", "直接計上されない。CPI宿泊は消費者が支払う宿泊価格を観測し、測定対象が異なる",
  "対象月分は CPI 発表後に公表されるため締切では使えない。締切時点ビンテージのラグ1 (M-1) を使用 (第43弾)",
  "締切時点ビンテージを ALFRED スナップショットで保存済み", "ppi_deadline_vint.parquet と vintages/ スナップショットに保存", "取得済み"],
 ["PPI 健康保険業者 (PCU524114524114)", "健康保険業者の生産者価格",
  "対象月の価格", "直接計上されない。CPI医療保険は留保利益 (財務データ) と医療価格の組合せで、測定対象の対応は部分的",
  "対象月分は CPI 発表後に公表されるため締切では使えない。締切時点ビンテージのラグ1 (M-1) を使用 (第43弾)",
  "締切時点ビンテージを ALFRED スナップショットで保存済み", "ppi_deadline_vint.parquet と vintages/ スナップショットに保存", "取得済み"],
 ["TSA 空港検問所スループット", "価格ではなく旅客数 (需要量)",
  "日次カウント。月次平均にして使用", "計上されない。需要量から価格への符号は供給状態に依存し一意に決まらない (改訂9 §4)",
  "日次値は翌営業日午前9時までに公表され、対象月の月次平均は CPI 締切前に揃う",
  "現在版のみ (各日のカウントは一度だけ公表され改定履歴は公開されていない) のため診断",
  "tsa_daily.csv / tsa_monthly.parquet に保存 (出典 tsa.gov 公式、取得 2026-11-15)", "取得済み・診断"],
 ["NAIC 財務集計 (Table 1 等)", "損害保険業界の財務集計 (収入保険料・留保利益の再構成用)。価格そのものではない",
  "四半期・年次の財務期間", "BLS 医療保険の留保利益部分は保険会社の財務データに基づくが、NAIC 集計が BLS の対象範囲・第三者支払いの扱い・カリフォルニア分・集計方法と一致するかは未確認 (改訂5 §2)",
  "締切前取得可能性のゲートは第46弾で通過 (詳細は同弾の記録)", "版 (ビンテージ) の違いは第55弾で検証し、影響は限定的だった (焦点窓は不変)",
  "p2_naic/naic_health_aggregates.csv 等に保存", "取得済み・範囲対応は未確認項目あり"],
]
mapdf = pd.DataFrame(mapping, columns=["indicator", "target_what_price", "observation_period", "mapping_to_cpi",
                                       "available_timing", "vintage", "reproducibility", "status"])
mapdf.to_csv(P("indicator_bls_mapping.csv"), index=False)
res["EXP2-0196"] = {"file": "indicator_bls_mapping.csv", "rows": int(len(mapdf)),
                    "indicators": mapdf["indicator"].tolist()}

# ---------- EXP2-0197 住居の既存対照比較 (再集計) ----------
base = pd.read_parquet(P("pred_W43_shelter_base_shelter.parquet")); base.index = pd.to_datetime(base.index)
gap = pd.read_parquet(P("pred_W43_shelter_gap_shelter.parquet")); gap.index = pd.to_datetime(gap.index)
dist6 = pd.read_parquet(P("pred_W43_shelter_dist6_shelter.parquet")); dist6.index = pd.to_datetime(dist6.index)
oos_months = oos27.index
set69 = oos_months[oos_months <= "2025-09-01"]
# 第64弾の69か月 = gap12 (第64弾定義) が定義でき、かつ OOS に含まれる月と一致することを確認
set69_check = oos_months[[(m in gap12_w64.index and pd.notna(gap12_w64.get(m, np.nan))) for m in oos_months]]
assert list(set69) == list(set69_check), "69-month set mismatch vs wave64 gap12 definition"
def block(months, label):
    out = {"label": label, "n_months": int(len(months))}
    eb = base["y"].reindex(months) - base["pred"].reindex(months)
    eg = gap["y"].reindex(months) - gap["pred"].reindex(months)
    ed = dist6["y"].reindex(months) - dist6["pred"].reindex(months)
    out["rmse_base"] = rmse(eb); out["rmse_gap"] = rmse(eg); out["rmse_dist6"] = rmse(ed)
    out["rmse_naive_prev"] = rmse(base["y"].reindex(months) - base["y_prev"].reindex(months))
    out["paired_base_vs_gap"] = paired_t(eb, eg)
    out["paired_base_vs_dist6"] = paired_t(eb, ed)
    # y の同一性確認 (3ファイルで同じ fr_shelter か)
    out["y_maxdiff_gap_vs_base"] = float((gap["y"].reindex(months) - base["y"].reindex(months)).abs().max())
    return out
b69 = block(set69, "wave64_69m (2020-01..2025-09)")
b78 = block(oos_months, "oos_78m")
# 公開値の再現確認 (OOS 78: base 0.1370 / gap 0.1371 / dist6 0.1387)
repro = {"base": b78["rmse_base"], "gap": b78["rmse_gap"], "dist6": b78["rmse_dist6"],
         "published": {"base": 0.1370, "gap": 0.1371, "dist6": 0.1387}}
# DEV 参考 (共通月のみ。gap腕は17か月)
dev_months = pd.date_range("2016-01-01", "2019-12-01", freq="MS")
eb_dev = base["y"].reindex(dev_months) - base["pred"].reindex(dev_months)
eg_dev = gap["y"].reindex(dev_months) - gap["pred"].reindex(dev_months)
ed_dev = dist6["y"].reindex(dev_months) - dist6["pred"].reindex(dev_months)
dev_block = {"rmse_base_common17": rmse(eb_dev.loc[eg_dev.notna().index.intersection(eb_dev.dropna().index)] if False else (base["y"] - base["pred"]).reindex(eg_dev.dropna().index)),
             "rmse_gap_common": rmse(eg_dev), "paired_base_vs_gap_dev": paired_t(eb_dev, eg_dev),
             "rmse_base_dev_all": rmse(eb_dev), "n_base_dev": int(eb_dev.notna().sum()), "n_gap_dev": int(eg_dev.notna().sum()),
             "rmse_dist6_common": rmse(ed_dev), "paired_base_vs_dist6_dev": paired_t(eb_dev, ed_dev), "n_dist6_dev": int(ed_dev.notna().sum())}
res["EXP2-0197"] = {"set69": b69, "set78_ref": b78, "reproduction_check": repro, "dev_ref": dev_block,
                    "spec_differences": "Wave43 gap12 = rolling12 sum (min_periods=6) of (zori__mom_t - fr_shelter_{t-1}), one feature in an ElasticNet item model (base lags + gap12, alpha 0.03, l1 0.2, expanding origin, ew60, MIN_TRAIN=36). Wave64 gap12 = reference-month aligned diff, rolling12 full sum, shifted so target t uses t-12..t-1, used directly vs surprise / as a core correction, not via an item model. Wave43 DEV eval months differ by arm (gap 17, dist6 20, base 48). Target y is fr_shelter (first release) in both."}

json.dump(res, open(P("results_p2_wave65.json"), "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
