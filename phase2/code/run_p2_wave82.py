"""第82弾 (EXP2-0232、診断): 月別実績寄与表 (改訂24 §6、事前固定どおり)。
0027 とは独立した実績の会計。予測の評価ではない。事後分類を発表前の判定に使わない。
区分 (重複なし、コア内): 家賃 SEHA / OER SEHC / 中古車 SETA02 / 新車 SETA01 /
自動車保険 (第44弾系列) / 宿泊 SEHB / その他コア (= コア初回値 − 合計、集約残差を含む)。
その他自動車 (部品・整備) は ALFRED にビンテージがなく初回値を構築できないため
その他コアへ畳む (事前固定のフォールバック)。
初回値: ALFRED 年次スナップショット法 (第43・58弾と同一規則)。2025-10/11 は NaN。
重み: BLS 相対重要度 (各年12月、CPI-U) の前年12月値を当年に適用し、コア内で正規化。
  出典: bls.gov/cpi/tables/relative-importance/<年>.htm (2019年分は Hawaii Data Book の
  BLS 表複製 + 2020年1月分ニュースリリース Table 1 で照合)。
月の型 (機械的定義、結果を見て変えない):
  groups = 家賃・OER / 自動車計 (中古車+新車+保険) / 宿泊 / その他コア。
  pos = 正の寄与の合計、neg = 負の寄与の絶対値合計、gross = pos + neg。
  (1) min(pos,neg)/gross >= 0.35 → 相殺
  (2) コアと同方向の寄与の中で最大の区分と2番目の比が 0.5 以上 → 複数同方向
  (3) それ以外は最大区分で命名: 住居主導 / 自動車加速 / 宿泊主導 / その他主導
"""
import json
import os
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from build_p1_firstrel import first_release_mom_from  # noqa: E402

SHUTDOWN_NAN = [pd.Timestamp("2025-10-01"), pd.Timestamp("2025-11-01")]
MONTHS = pd.date_range("2020-01-01", "2026-10-01", freq="MS")

# BLS 相対重要度 (12月、CPI-U、% of all items)
RI = {
    2019: dict(core=79.524, shelter=33.158, rent=7.792, oer=24.071, lodg=0.924,
               new=3.734, used=2.533, ins=1.701),
    2020: dict(core=79.726, shelter=33.316, rent=7.862, oer=24.263, lodg=0.825,
               new=3.756, used=2.750, ins=1.598),
    2021: dict(core=79.282, shelter=32.946, rent=7.398, oer=24.251, lodg=0.914,
               new=4.105, used=4.143, ins=2.383),
    2022: dict(core=79.548, shelter=34.413, rent=7.528, oer=25.424, lodg=1.085,
               new=4.313, used=2.668, ins=2.511),
    2023: dict(core=79.790, shelter=36.191, rent=7.671, oer=26.769, lodg=1.338,
               new=3.684, used=2.012, ins=2.794),
    2024: dict(core=80.094, shelter=35.483, rent=7.499, oer=26.282, lodg=1.292,
               new=4.393, used=2.391, ins=2.796),
    2025: dict(core=79.919, shelter=35.625, rent=7.840, oer=26.204, lodg=1.289,
               new=3.838, used=2.759, ins=2.754),
}


def weights_for(year):
    r = RI[year - 1]
    return {k: r[k] / r["core"] for k in ("shelter", "rent", "oer", "lodg", "new", "used", "ins")}


def main():
    fetch_log = []
    moms = {}
    for name, sid in [("rent", "CUSR0000SEHA"), ("oer", "CUSR0000SEHC"),
                      ("new", "CUSR0000SETA01"), ("used", "CUSR0000SETA02")]:
        m = first_release_mom_from(sid, 2019, fetch_log).reindex(MONTHS)
        m.loc[SHUTDOWN_NAN] = np.nan
        moms[name] = m
        print(f"{name} ({sid}): valid {m.notna().sum()}/82", flush=True)

    items = pd.read_csv(os.path.join(BASE, "firstrel_items.csv"), index_col=0, parse_dates=True)
    moms["lodg"] = items["fr_lodg"].reindex(MONTHS)
    shelter_mom = items["fr_shelter"].reindex(MONTHS)
    auto = pd.read_csv(os.path.join(BASE, "firstrel_auto.csv"), index_col=0, parse_dates=True)
    moms["ins"] = auto["sa_mom_firstrel_series"].reindex(MONTHS)
    uni = pd.read_csv(os.path.join(BASE, "firstrel_unified.csv"), index_col=0, parse_dates=True)
    y_core = uni["mom_core"].reindex(MONTHS)

    rows = []
    for t in MONTHS:
        w = weights_for(t.year)
        need = [y_core.get(t)] + [moms[k].get(t) for k in ("rent", "oer", "used", "new", "ins", "lodg")]
        if any(pd.isna(v) for v in need):
            rows.append(dict(month=t, included=False))
            continue
        c = {k: w[k] * moms[k].loc[t] for k in ("rent", "oer", "used", "new", "ins", "lodg")}
        c_housing = c["rent"] + c["oer"]
        c_autos = c["used"] + c["new"] + c["ins"]
        named = c_housing + c_autos + c["lodg"]
        c_other = y_core.loc[t] - named
        resid = w["shelter"] * shelter_mom.loc[t] - (c_housing + c["lodg"]) \
            if pd.notna(shelter_mom.get(t)) else np.nan
        groups = {"住居": c_housing, "自動車": c_autos, "宿泊": c["lodg"], "その他": c_other}
        pos = sum(v for v in groups.values() if v > 0)
        neg = sum(-v for v in groups.values() if v < 0)
        gross = pos + neg
        if gross == 0:
            typ = "分類不能"
        elif min(pos, neg) / gross >= 0.35:
            typ = "相殺"
        else:
            direction = np.sign(y_core.loc[t]) or 1.0
            same = sorted(((k, v) for k, v in groups.items() if np.sign(v) == direction),
                          key=lambda kv: -abs(kv[1]))
            if len(same) >= 2 and abs(same[1][1]) >= 0.5 * abs(same[0][1]):
                typ = "複数同方向"
            else:
                top = max(groups.items(), key=lambda kv: abs(kv[1]))[0]
                typ = {"住居": "住居主導", "自動車": "自動車加速",
                       "宿泊": "宿泊主導", "その他": "その他主導"}[top]
        rows.append(dict(month=t, included=True, y_core=y_core.loc[t],
                         mom_rent=moms["rent"].loc[t], mom_oer=moms["oer"].loc[t],
                         mom_used=moms["used"].loc[t], mom_new=moms["new"].loc[t],
                         mom_ins=moms["ins"].loc[t], mom_lodg=moms["lodg"].loc[t],
                         c_rent=c["rent"], c_oer=c["oer"], c_housing=c_housing,
                         c_used=c["used"], c_new=c["new"], c_ins=c["ins"],
                         c_autos=c_autos, c_lodging=c["lodg"], c_other=c_other,
                         shelter_resid=resid, type=typ))
    df = pd.DataFrame(rows).set_index("month")
    inc = df[df["included"]].copy()
    for col in ("c_housing", "c_autos", "c_lodging", "c_other"):
        inc[f"d_{col}"] = inc[col].diff()
    out_cols = ["y_core", "mom_rent", "mom_oer", "mom_used", "mom_new", "mom_ins", "mom_lodg",
                "c_rent", "c_oer", "c_housing", "c_used", "c_new", "c_ins", "c_autos",
                "c_lodging", "c_other", "d_c_housing", "d_c_autos", "d_c_lodging", "d_c_other",
                "shelter_resid", "type"]
    inc[out_cols].to_csv(os.path.join(BASE, "contribution_table.csv"))

    excluded = [str(d.date())[:7] for d in df.index[~df["included"]]]
    type_counts = inc["type"].value_counts().to_dict()
    top_autos = inc.reindex(inc["c_autos"].abs().sort_values(ascending=False).index)
    top_housing = inc.reindex(inc["c_housing"].abs().sort_values(ascending=False).index)
    # 照合: 第78弾の項目表の中古車実績と一致するか
    iet = pd.read_parquet(os.path.join(BASE, "item_error_table.parquet"))
    both = pd.DataFrame({"w82": moms["used"], "w78": iet["used_y"]}).dropna()
    used_check = dict(n=int(len(both)), max_abs_diff=float((both["w82"] - both["w78"]).abs().max()))
    res = {
        "experiment": "EXP2-0232", "wave": 82, "diagnostic": True,
        "months_total": 82, "months_included": int(len(inc)), "months_excluded": excluded,
        "ri_december": {str(k): v for k, v in RI.items()},
        "other_auto_note": "部品・整備は ALFRED にビンテージがなく初回値を構築できないため、その他コアに含めた (事前固定のフォールバック)。",
        "shelter_resid_note": "住居恒等式の残差にはテナント保険の寄与 (住居内・本表では その他コア 側) も含まれる。",
        "shelter_resid_mean_abs": float(inc["shelter_resid"].abs().mean()),
        "shelter_resid_max_abs": float(inc["shelter_resid"].abs().max()),
        "type_counts": type_counts,
        "mean_contrib": {c: float(inc[c].mean()) for c in ("c_housing", "c_autos", "c_lodging", "c_other")},
        "may2021": dict(used_mom=float(moms["used"].loc["2021-05-01"]),
                        c_used=float(inc.loc["2021-05-01", "c_used"]),
                        c_housing=float(inc.loc["2021-05-01", "c_housing"]),
                        y_core=float(inc.loc["2021-05-01", "y_core"]),
                        type=str(inc.loc["2021-05-01", "type"])),
        "apr2021": dict(c_used=float(inc.loc["2021-04-01", "c_used"]),
                        c_housing=float(inc.loc["2021-04-01", "c_housing"]),
                        y_core=float(inc.loc["2021-04-01", "y_core"]),
                        type=str(inc.loc["2021-04-01", "type"])),
        "top5_autos_months": [dict(month=str(d.date())[:7], c_autos=float(r["c_autos"]),
                                   c_used=float(r["c_used"]), y_core=float(r["y_core"]),
                                   type=str(r["type"]))
                              for d, r in top_autos.head(5).iterrows()],
        "top5_housing_months": [dict(month=str(d.date())[:7], c_housing=float(r["c_housing"]),
                                     y_core=float(r["y_core"]), type=str(r["type"]))
                                for d, r in top_housing.head(5).iterrows()],
        "used_series_check_vs_wave78": used_check,
        "fetch_status_counts": {s: sum(1 for f in fetch_log if f["status"] == s)
                                for s in ("ok", "cached", "empty")},
    }
    with open(os.path.join(BASE, "results_p2_wave82.json"), "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
