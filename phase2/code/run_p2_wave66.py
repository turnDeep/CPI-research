"""第66弾 (2026-11-16): 改訂11「次の作業」(a) 航空・宿泊の当月価格データの取得可能性調査。

診断のみ。新しいモデルは作らない。
- monthly_error_table.csv (OOS 78か月) から e27 と項目初回値・第43弾項目モデル誤差の
  相関と RMSE、最大 |e27| 月の項目値を出す (対照モデルの診断。0027 の誤差を項目へ
  分配したものではない。改訂11 §2)。
- Web 調査の結論 (事前固定どおりの判定規則で評価) を results_p2_wave66.json に記録し、
  調査した5指標を indicator_bls_mapping.csv に追加する。
- 宿泊の改善上限の概算: コア内ウェイト約1.7% × 第43弾宿泊項目モデル誤差 RMSE 2.856pp
  を直交分解で換算した上限 (0027 の項目分配ではなく、項目モデル誤差の換算)。
"""
import csv
import json
import math
import os

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
CORE_OOS = 0.1497  # EXP2-0027
W_LODG_CORE = 0.017  # 宿泊 (lodging away from home) のコア内ウェイト概算

NEW_MAPPING_ROWS = [
    {
        "indicator": "ARC 平均チケット価格 (ARC monthly air ticket sales)",
        "target_what_price": "代理店経由で決済された国内往復航空券の平均価格 (エコノミー/プレミアム別も公表)。税・手数料込み。直接購入分を含まない",
        "observation_period": "対象月の決済月次平均 (旅行日基準ではない。購入・決済日基準)",
        "mapping_to_cpi": "直接計上されない。BLS 航空運賃は出発日・事前購入期間・曜日を固定した消費者価格で、測定対象が異なる。平均価格は路線・ cabin・事前購入のミックス影響を受ける",
        "available_timing": "対象月分は CPI の origin より後に公表 (2026年9月分は10月15日公表で、9月分 CPI の origin 10月13日より後。2024年6月分は7月18日、2023年11月分は12月19日公表)。締切ゲートを満たさない",
        "vintage": "月次プレスリリースが当時版のスナップショット (arccorp.com ニュースルーム)。過去値の再掲はあるが系列としての取得は未実施",
        "reproducibility": "プレスリリースからの再構築は可能と思われるが未実施。締切に間に合わないため過去検証の対象外",
        "status": "調査済み・候補外 (締切ゲート不通過)",
    },
    {
        "indicator": "Hopper Consumer Travel Index (旧 Consumer Airfare Index)",
        "target_what_price": "検索データに基づく購入可能運賃の推計 (購入日基準。旅行日基準ではない)。BTS 月次旅客数で路線ウェイト付け",
        "observation_period": "購入月の価格 (その月に購入できるチケットの価格)",
        "mapping_to_cpi": "直接計上されない。BLS 航空運賃は出発日基準の条件固定価格で、観測の時間軸が異なる",
        "available_timing": "月次レポートの定期公表は 2022 年頃までで確認できず。2025 年は四半期の Consumer Travel Index (Q1 2025 Outlook、6か月先予測)、2026 年は年1回の Holiday Travel Index (9月公表)。月次の実績系列の公表日は確認できない",
        "vintage": "当時版の月次系列なし",
        "reproducibility": "月次実績系列が存在しないため再現不可",
        "status": "調査済み・候補外 (月次系列の定期公表なし)",
    },
    {
        "indicator": "Adobe DPI フライト/ホテル",
        "target_what_price": "オンライン取引に基づくフライト・ホテル価格 (2016年の DPI リリースでは対象カテゴリ)",
        "observation_period": "対象月のオンライン取引価格",
        "mapping_to_cpi": "直接計上されない。オンライン取引のみが対象で、BLS の測定範囲 (対面購入を含む) と異なる",
        "available_timing": "2022年の現行ポータルの18カテゴリにフライト・ホテルは含まれず、2025〜2026年の月次公表は確認できない。公表日は確認できない",
        "vintage": "未確認",
        "reproducibility": "現在の情報源として確認できず再現不可",
        "status": "調査済み・候補外 (現行ポータルに対象カテゴリなし)",
    },
    {
        "indicator": "BTS/DOT 平均運賃 (Domestic Airfare Consumer Report)",
        "target_what_price": "実際に支払われた国内平均運賃 (四半期)",
        "observation_period": "四半期の実績平均運賃",
        "mapping_to_cpi": "直接計上されない。BLS 航空運賃とは集計期間・対象が異なる",
        "available_timing": "四半期で約6か月遅れ (2026年Q3分は2027年1月8日ごろ公表予定)。締切ゲートを満たさない",
        "vintage": "四半期レポートが当時版",
        "reproducibility": "レポート自体は公開されているが遅すぎて候補外",
        "status": "調査済み・候補外 (公表遅延)",
    },
    {
        "indicator": "CoStar/STR 週次全米 ADR",
        "target_what_price": "全米ホテルの実現平均室料 (総室料÷販売室数)。予約条件をそろえた価格ではなく、市場・クラス・曜日・団体/個人のミックス影響を含む",
        "observation_period": "週 (日〜土) の実現平均室料。月集計には週が月をまたぐ問題あり",
        "mapping_to_cpi": "直接計上されない。BLS 宿泊は部屋タイプ・条件を固定した消費者価格で、測定対象が異なる",
        "available_timing": "週次リリースは週末の約5日後に公表 (2026年11月7日週分は11月12日、10月31日週分は11月5日)。対象月 M の各週分は origin までに揃う (2026年10月分は11月5日 < origin 11月9日。2026年11月分は12月3日まで < origin 12月9日)。締切ゲートは満たす。月次 STR 値は遅く (2025年10月分は11月20日公表)、origin に間に合わない",
        "vintage": "週次プレスリリースが当時版のスナップショット (公表日つき)。ただし costar.com・hospitalitynet.org はプログラム取得に 403 を返す (2026-11-16 確認) ため、過去の当時版の再構築は未確認",
        "reproducibility": "過去の週次系列の再構築は未実施・未確認。フォワード収集 (毎週の保存) は可能だが未着手",
        "status": "調査済み・候補として立てない (締切のみ満たすが、対応がミックス平均で予約条件をそろえた価格ではなく、過去の当時版の再現性が未確認。フォワード専用設計もこの波では行わない)",
    },
]


def main():
    m = pd.read_csv(os.path.join(BASE, "monthly_error_table.csv"))
    d = m[m["in_oos78"] == True].copy()  # noqa: E712
    assert len(d) == 78, len(d)

    corr_fr = {}
    for c in ["fr_shelter", "fr_air", "fr_lodg", "fr_health", "fr_auto"]:
        sub = d[["e27", c]].dropna()
        corr_fr[c] = {"corr": float(sub["e27"].corr(sub[c])), "n": int(len(sub))}

    item_err = {}
    for pred, act in [
        ("w43_air_base_pred", "fr_air"),
        ("w43_air_ppi_pred", "fr_air"),
        ("w43_lodg_base_pred", "fr_lodg"),
        ("w43_lodg_ppi_pred", "fr_lodg"),
        ("w43_shelter_base_pred", "fr_shelter"),
        ("w43_health_base_pred", "fr_health"),
        ("bu_pred_goods", "bu_actual_goods"),
        ("bu_pred_serv", "bu_actual_serv"),
    ]:
        sub = d[["e27", pred, act]].dropna()
        err = sub[pred] - sub[act]
        item_err[pred] = {
            "corr_with_e27": float(np.corrcoef(err, sub["e27"])[0, 1]),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "n": int(len(sub)),
        }

    d2 = d.assign(abs_e=d["e27"].abs())
    top = d2.nlargest(5, "abs_e")[
        ["month", "e27", "fr_air", "fr_lodg", "fr_shelter", "fr_health"]
    ]
    top_months = [
        {
            "month": str(r.month),
            "e27": float(r.e27),
            "fr_air": float(r.fr_air),
            "fr_lodg": float(r.fr_lodg),
            "fr_shelter": float(r.fr_shelter),
            "fr_health": float(r.fr_health),
        }
        for r in top.itertuples(index=False)
    ]

    # 宿泊の改善上限の概算 (直交分解・上限): 0027 の項目分配ではない。
    lodg_item_rmse = item_err["w43_lodg_base_pred"]["rmse"]
    contrib = W_LODG_CORE * lodg_item_rmse
    bound_rmse = math.sqrt(max(CORE_OOS ** 2 - contrib ** 2, 0.0))

    # 対応表へ調査した5指標を追加 (重複は追加しない)。
    map_path = os.path.join(BASE, "indicator_bls_mapping.csv")
    with open(map_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    have = {r["indicator"] for r in rows}
    added = [r for r in NEW_MAPPING_ROWS if r["indicator"] not in have]
    if added:
        with open(map_path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            for r in added:
                w.writerow(r)
    with open(map_path, newline="", encoding="utf-8") as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) == len(rows) + len(added), (len(rows), len(rows2))

    out = {
        "wave": 66,
        "date": "2026-11-16",
        "baseline": {
            "headline": "EXP2-0020",
            "headline_oos": 0.1732,
            "core": "EXP2-0027",
            "core_oos": 0.1497,
        },
        "note": "Revision 11 next work (a): survey of current-month price data availability for airfare and lodging. Diagnostic only. No new model, no candidate, no adoption. Return to waiting.",
        "EXP2-0198": {
            "kind": "survey",
            "error_table_diag": {
                "n_oos78": 78,
                "corr_e27_vs_firstrel": corr_fr,
                "item_model_err_vs_e27": item_err,
                "top_abs_e27_months": top_months,
            },
            "lodging_upper_bound_note": {
                "w_lodg_in_core": W_LODG_CORE,
                "lodg_item_model_rmse_w43_base": lodg_item_rmse,
                "orthogonal_bound_core_rmse_if_lodging_perfect": bound_rmse,
                "note": "概算の上限 (直交分解)。第43弾宿泊項目モデル誤差をコア内ウェイトで換算したもの。0027 の誤差を項目へ分配したものではない。",
            },
            "survey_verdict": {
                "airfare": "no candidate",
                "lodging": "no candidate",
                "str_weekly_adr": "passes timing gate only; not adopted as candidate (mix-affected realized average, not matched-condition price; no archived history; programmatic fetch returns 403 on costar.com and hospitalitynet.org as of 2026-11-16; forward-only design not started in this wave)",
                "mapping_rows_added": len(added),
                "mapping_rows_total": len(rows2),
            },
        },
    }
    out_path = os.path.join(BASE, "results_p2_wave66.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # 書き出し直後に読み直して破損がないか確認する。
    re = json.load(open(out_path, encoding="utf-8"))
    assert re["wave"] == 66 and re["EXP2-0198"]["survey_verdict"]["mapping_rows_total"] == 13
    with open(map_path, newline="", encoding="utf-8") as f:
        assert len(list(csv.DictReader(f))) == 13
    print("wave66 done: mapping rows total 13, added", len(added))
    print("corr e27 vs fr_air %.3f, fr_lodg %.3f" % (corr_fr["fr_air"]["corr"], corr_fr["fr_lodg"]["corr"]))
    print("lodging orthogonal bound: %.4f -> %.4f" % (CORE_OOS, bound_rmse))


if __name__ == "__main__":
    main()
