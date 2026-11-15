# -*- coding: utf-8 -*-
"""第46弾 (P2 第1波): 医療保険の再構成 — 財務データの締切前取得可能性の確認.
診断のみ (EXP2-0146/0147/0148)。候補モデルは作らない。
比較基準は据え置き: 総合 EXP2-0020 (0.1732)、コア EXP2-0027 (0.1497)。

事前固定 (PHASE2.md 第46弾の事前固定) に従う。
- EXP2-0146: BLS 方法論の確認 (出典・更新時期・計算式・価格の定義)。
- EXP2-0147: 財務データ源の締切前取得可能性の判定。ゲート: 更新月の CPI
  締切 (origin = 公表日の前営業日) 時点で、更新に使う当該期の財務データが
  無料公開で取得可能であること。
- EXP2-0148: 取得試行。NAIC レポート Table 1 から集計値を抽出し
  p2_naic/naic_health_aggregates.csv を構築し、留保利益率を計算する。
"""
import csv
import json
import os
from datetime import date

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"

# ---------------------------------------------------------------- EXP2-0146
# BLS 方法論 (出典: BLS "Improvements to the CPI Health Insurance Index",
# 2023年発表・最終更新 2024-10-18; BLS Medical care ファクトシート;
# BLS methodology notices 2018-11-23 / 2021-04-28。取得日 2026-11-15)
METHODOLOGY = {
    "source_bls_improvements": "https://www.bls.gov/cpi/additional-resources/improvements-cpi-health-insurance-index.htm",
    "source_bls_medical_care": "https://www.bls.gov/cpi/factsheets/medical-care.htm",
    "source_bls_notice_2018": "https://www.bls.gov/cpi/notices/2018/methodology-changes-2018.htm",
    "source_bls_notice_2021": "https://www.bls.gov/cpi/notices/2021/methodology-changes-2021.htm",
    "retrieved": "2026-11-15",
    "main_re_sources": [
        "NAIC U.S. Health Insurance Industry Analysis Report (annual + mid-year)",
        "California Department of Managed Health Care (DMHC) data",
    ],
    "second_re_sources": [
        "NAIC Accident and Health Policy Experience Report (LTC + Medicare Part D)",
    ],
    "update_months": "April and October from April 2024 (semiannual). October only before (annual).",
    "formula": (
        "Retained earnings = premiums - benefits. Price = ratio of retained "
        "earnings to (real) benefits. Monthly relative = 6th root of the "
        "sequential trailing-12-month relative of the retained-earnings-to-benefits "
        "ratio, smoothed with a 2-year simple moving average, spread over 6 months. "
        "April 2024 update incorporated 2023 first-half data; October 2024 update "
        "incorporated full-year 2023 data (2nd half = full year - 1st half). "
        "California H1 contribution imputed from NAIC changes. LTC/Part D still "
        "updates annually in October."
    ),
    "transition": "October 2023 update incorporated 2022 annual data as an adjusted smoothed relative spread over 6 months.",
}

# ---------------------------------------------------------------- EXP2-0147
# 公表日の証拠 (PDF CreationDate / Wayback 初回 capture / 検索エンジン Last Updated)。
# "pattern" は同種レポートの実績パターンからの推定であり、厳密な公開日の証明ではない。
PUB_EVIDENCE = {
    # mid-year レポート (データは当年 6/30 まで)
    "midyear_2023": {"date": "2023-10-17", "evidence": "PDF CreationDate (Wayback 初回 capture 2023-11-14)"},
    "midyear_2024": {"date": "2024-10-23", "evidence": "検索エンジン Last Updated (2026-11-15 の 753日前)。Wayback 初回 capture 2024-12-08"},
    "midyear_2025": {"date": "2025-10-17", "evidence": "pattern (同種レポートの10月公表パターン。直接の証拠なし)"},
    "midyear_2026": {"date": "2026-10-15", "evidence": "検索エンジン Last Updated (2026-11-15 の 31日前)"},
    # annual レポート (データは前年 12/31 まで)
    "annual_2022": {"date": "2023-05-28", "evidence": "pattern (2024・2025年次版の5月下旬公表パターン。直接の証拠なし)"},
    "annual_2023": {"date": "2024-05-28", "evidence": "pattern (2024・2025年次版の5月下旬公表パターン。直接の証拠なし)"},
    "annual_2024": {"date": "2025-05-28", "evidence": "PDF CreationDate (Wayback 初回 capture 2025-06-07)"},
    "annual_2025": {"date": "2026-05-21", "evidence": "PDF CreationDate (Wayback 初回 capture 2026-06-12)"},
    # 四半期スナップショット (Health Entities)
    "snapshot_q1_2024": {"date": "2024-05-16", "evidence": "スナップショット内の 'data filed with the NAIC as of May 16, 2024' (公表はこの日以降)"},
    "snapshot_q3_2024": {"date": "2024-11-18", "evidence": "スナップショット内の 'data filed with the NAIC as of November 18, 2024' (公表はこの日以降)"},
}

# 更新月に必要な NAIC レポートと、その公表証拠キー
UPDATE_NEEDS = {
    "2024-04": {"need": "midyear_2023", "label": "2023年上半期データ (mid-year レポート)"},
    "2024-10": {"need": "annual_2023", "label": "2023年通年データ (annual レポート)"},
    "2025-04": {"need": "midyear_2024", "label": "2024年上半期データ (mid-year レポート)"},
    "2025-10": {"need": "annual_2024", "label": "2024年通年データ (annual レポート)"},
    "2026-04": {"need": "midyear_2025", "label": "2025年上半期データ (mid-year レポート)"},
    "2026-10": {"need": "annual_2025", "label": "2025年通年データ (annual レポート)"},
}

# その他の源の判定 (事前固定のゲートで判定)
OTHER_SOURCES = {
    "naic_snapshots": {
        "verdict": "通過 (補助的)",
        "note": ("四半期 Industry Snapshots (Health Entities) は Table 1 と同じ集計値 "
                 "(net earned premium, total hospital & medical expenses) を含む。Q1 2024 版は "
                 "2024-05-16 時点、Q3 2024 版は 2024-11-18 時点のデータから作成され、四半期末から"
                 "約7週間で公開されるパターン。Q2 版 (上半期データ) の公開日は未確認だが、"
                 "mid-year レポート単独でゲートを通過するため補助的な位置づけ。"),
    },
    "dmhc": {
        "verdict": "未確認",
        "note": ("カリフォルニア DMHC の年次報告は会計年度末 (12/31) から120日以内に提出 "
                 "(28 CCR 1300.84.1) され、提出された財務情報は DMHC ウェブサイトに掲載される。"
                 "10月更新の締切 (11月中旬) には提出期限 (~4/30) から半年以上の余裕があるが、"
                 "集計値として公開取得できるかは未試行 (計画単位の届出を集計する必要がある)。"
                 "4月更新は BLS がカリフォルニア上半期分を NAIC の変化から代入するため DMHC は不要。"
                 "10月更新ではカリフォルニア年次集計の構築が次波の課題 (または NAIC 変化からの代入を"
                 "事前固定で選ぶ)。"),
    },
    "ah_policy_experience": {
        "verdict": "未確認",
        "note": ("NAIC Accident and Health Policy Experience Report は ISBN 付きの有料出版物 "
                 "(2024年版 ©2025、ISBN 978-1-64179-517-3) で、無料公開は未確認。副計算 "
                 "(LTC・Part D) 用であり主計算より重みは小さい。年次健康保険レポート自体の "
                 "'Accident and Health' セクションに A&H earned premium の集計値が含まれる "
                 "(2024年版: +7.4% ($96bn)、2025年版: +8.7% ($121bn)) ため部分的な代替はある。"),
    },
    "cms_nhea": {
        "verdict": "不通過",
        "note": ("CMS NHEA は年次データのみで半年更新の入力にならず、かつ 12月公表のパターン "
                 "(2024年分は 2026年1月半ばまでに公開済みと確認) のため、10月更新の締切 "
                 "(11月中旬) には当該年分が間に合わない。BLS の使用データでもない。"),
    },
    "kff": {
        "verdict": "未使用 (二次情報)",
        "note": ("KFF の健康保険財務実績分析は NAIC データ (Mark Farrah Associates 経由) の"
                 "二次分析であり、NAIC への直接取得が確認できたため本波では候補にしない。"),
    },
}

# ---------------------------------------------------------------- EXP2-0148
# NAIC Table 1 の転記値 ($ millions)。出典 URL と取得日は下の PROVENANCE を参照。
# H1: mid-year レポート (2023年版: H1 2019-2023 / 2024年版: H1 2020-2024)。
H1_ROWS = [
    # (year, vintage_report, dwp, nep, nii, uw, ni, hme, lr, admin, adminr, cr, pm, enroll, prem_pmpm, claims_pmpm, cfo, ncos, cs)
    (2019, 2023, 379925, 374079, 3145, 15237, 16876, 318456, 84.7, 42431, 11.3, 95.9, 4.5, 233, 273, 233, 18808, 1048, 155944),
    (2020, 2023, 410736, 406706, 2712, 23717, 21543, 326101, 80.2, 57558, 14.1, 94.2, 5.3, 238, 283, 229, 38343, 1096, 176334),
    (2021, 2023, 448705, 444109, 2735, 16268, 16805, 380438, 85.3, 49391, 11.1, 96.4, 3.7, 251, 296, 254, 12175, 1131, 191312),
    (2022, 2023, 509645, 502910, 2966, 18625, 17210, 429818, 85.0, 57168, 11.3, 96.3, 3.4, 262, 321, 275, 26334, 1163, 201488),
    (2023, 2023, 543812, 539571, 5853, 17517, 18244, 465662, 85.6, 61054, 11.2, 96.8, 3.3, 274, 332, 286, 66155, 1157, 213360),
    (2020, 2024, 410736, 406706, 2712, 23717, 21543, 326101, 80.2, 57558, 14.1, 94.2, 5.3, 238, 283, 229, 38343, 1096, 186797),
    (2021, 2024, 448705, 444109, 2735, 16268, 16805, 380438, 85.3, 49391, 11.1, 96.4, 3.7, 251, 296, 254, 12175, 1131, 203141),
    (2022, 2024, 509645, 502910, 2966, 18625, 17210, 429818, 85.0, 57168, 11.3, 96.3, 3.4, 262, 321, 275, 26334, 1163, 213949),
    (2023, 2024, 557138, 548107, 5916, 17649, 18425, 473189, 85.6, 61921, 11.2, 96.8, 3.3, 278, 333, 287, 66974, 1179, 214784),
    (2024, 2024, 590021, 577368, 6914, 12123, 15821, 508201, 87.1, 63434, 10.9, 97.9, 2.7, 269, 364, 318, 9082, 1147, 224220),
]
# FY: annual レポート (2024年版: FY 2014-2024 / 2025年版: FY 2015-2025)。
FY_ROWS = [
    # (year, vintage_report, dwp, nep, nii, uw, ni, hme, lr, admin, adminr, cr, pm, enroll, prem_pmpm, claims_pmpm, cfo, ncos, cs, roe, nia, naa, niirg, iy)
    (2014, 2024, 533083, 526852, 3229, 6618, 5661, 450823, 85.3, 71538, 13.5, 98.8, 1.1, 204, 221, 189, 6273, 943, 103169, 5.7, 169948, 238870, 4832, 1.9),
    (2015, 2024, 593403, 587374, 3250, 6438, 3672, 505506, 85.6, 78712, 13.3, 98.9, 0.6, 213, 232, 199, 6600, 958, 106075, 3.7, 177180, 253277, 4165, 1.9),
    (2016, 2024, 638259, 631656, 3331, 9918, 7194, 541886, 85.4, 82633, 13.0, 98.4, 1.1, 218, 241, 207, 12266, 967, 112568, 6.1, 189241, 268386, 4320, 1.9),
    (2017, 2024, 668521, 664107, 4798, 18835, 16060, 558576, 85.4, 78499, 11.8, 97.2, 2.4, 221, 248, 213, 25435, 981, 127797, 11.9, 210825, 289601, 5438, 2.4),
    (2018, 2024, 716190, 708473, 5146, 21423, 23142, 598130, 84.0, 92628, 13.0, 97.0, 3.2, 225, 261, 220, 17046, 1010, 142261, 15.8, 217901, 305210, 5175, 2.4),
    (2019, 2024, 761738, 734993, 6083, 17656, 22168, 632412, 85.8, 87596, 11.9, 97.6, 3.0, 231, 268, 231, 24674, 1031, 155944, 14.0, 238105, 331767, 7718, 2.7),
    (2020, 2024, 834702, 826190, 5026, 33094, 31465, 683646, 82.7, 110770, 13.4, 96.0, 3.8, 242, 286, 238, 55830, 1118, 176329, 17.4, 290808, 388228, 6617, 1.9),
    (2021, 2024, 908225, 898044, 5282, 15480, 18526, 782708, 86.8, 103572, 11.5, 98.3, 2.0, 256, 296, 259, 18538, 1143, 192032, 9.6, 310703, 425329, 7915, 1.8),
    (2022, 2024, 1024375, 1007592, 7319, 25398, 24071, 869054, 85.8, 119020, 11.8, 97.5, 2.4, 272, 317, 274, 38852, 1165, 201727, 11.6, 331248, 456623, 5127, 2.3),
    (2023, 2024, 1113492, 1096140, 12828, 19763, 24942, 954616, 86.7, 127389, 11.5, 98.2, 2.2, 271, 337, 294, 26457, 1176, 211178, 11.4, 342754, 481677, 12091, 3.8),
    (2024, 2024, 1190572, 1160417, 13901, -1294, 9263, 1039844, 89.0, 130722, 11.2, 100.1, 0.8, 270, 364, 326, -1415, 1155, 213411, 4.4, 343931, 526563, 14781, 4.0),
    (2015, 2025, 593403, 587374, 3250, 6438, 3672, 505506, 85.6, 78712, 13.3, 98.9, 0.6, 213, 232, 199, 6600, 958, 106075, 3.7, 177180, 253277, 4165, 1.9),
    (2016, 2025, 638259, 631656, 3331, 9918, 7194, 541886, 85.4, 82633, 13.0, 98.4, 1.1, 218, 241, 207, 12266, 967, 112568, 6.1, 189241, 268386, 4320, 1.9),
    (2017, 2025, 668521, 664107, 4798, 18835, 16060, 558576, 85.4, 78499, 11.8, 97.2, 2.4, 221, 248, 213, 25435, 981, 127797, 11.9, 210825, 289601, 5438, 2.4),
    (2018, 2025, 716190, 708473, 5146, 21423, 23142, 598130, 84.0, 92628, 13.0, 97.0, 3.2, 225, 261, 220, 17046, 1010, 142261, 15.8, 217901, 305210, 5175, 2.4),
    (2019, 2025, 761738, 734993, 6083, 17656, 22168, 632412, 85.8, 87596, 11.9, 97.6, 3.0, 231, 268, 231, 24674, 1031, 155944, 14.0, 238105, 331767, 7718, 2.7),
    (2020, 2025, 834702, 826190, 5026, 33094, 31465, 683646, 82.7, 110770, 13.4, 96.0, 3.8, 242, 286, 238, 55830, 1118, 176329, 17.4, 290808, 388228, 6617, 1.9),
    (2021, 2025, 908225, 898044, 5282, 15480, 18526, 782708, 86.8, 103572, 11.5, 98.3, 2.0, 256, 296, 259, 18538, 1143, 192032, 9.6, 310703, 425329, 7915, 1.8),
    (2022, 2025, 1024375, 1007592, 7319, 25398, 24071, 869054, 85.8, 119020, 11.8, 97.5, 2.4, 272, 317, 274, 38852, 1165, 201727, 11.6, 331248, 456623, 5127, 2.3),
    (2023, 2025, 1113492, 1096140, 12828, 19763, 24942, 954616, 86.7, 127389, 11.5, 98.2, 2.2, 271, 337, 294, 26457, 1176, 211178, 11.4, 342754, 481677, 12091, 3.8),
    (2024, 2025, 1190572, 1160417, 13901, -1294, 9263, 1039844, 89.0, 130722, 11.2, 100.1, 0.8, 270, 364, 326, -2134, 1155, 213411, 4.4, 343931, 526563, 14781, 4.0),
    (2025, 2025, 1371260, 1313367, 14819, -8108, 5950, 1194003, 90.3, 136466, 10.3, 100.6, 0.4, 296, 372, 337, -3363, 1156, 223946, 3.0, 348430, 569449, 16140, 4.3),
]

PROVENANCE = {
    "midyear_2023": {
        "url": "https://content.naic.org/sites/default/files/inline-files/Health%202023%20Mid-Year%20Industry%20Report.pdf",
        "file": "p2_naic/naic_2023_midyear.pdf (Wayback 2023-11-14 capture)",
        "table": "Table 1 (テキスト層から pdftotext で抽出)",
    },
    "midyear_2024": {
        "url": "https://content.naic.org/sites/default/files/health-2024mid-year-industry-report.pdf",
        "file": "ブラウザ抽出 (2026-11-15)。Wayback capture 2024-12-08 あり",
        "table": "Table 1",
    },
    "annual_2024": {
        "url": "https://content.naic.org/sites/default/files/2024-annual-health-industry-commentary.pdf",
        "file": "p2_naic/naic_2024_annual.pdf (Wayback 2025-06-07 capture)",
        "table": "Table 1 (画像表のため第1ページを描画して読み取り)",
    },
    "annual_2025": {
        "url": "https://content.naic.org/sites/default/files/2025-annual-health-industry-commentary.pdf",
        "file": "p2_naic/naic_2025_annual.pdf (Wayback 2026-06-12 capture)",
        "table": "Table 1 (画像表のため第1ページを描画して読み取り)",
    },
}

# 2026 mid-year レポートの本文の増加率 (水準は未抽出。次波の取得対象)
MIDYEAR_2026_TEXT = {
    "source": "https://content.naic.org/sites/default/files/health-2026-mid-year-industry-report.pdf",
    "note": ("H1 2026 vs H1 2025: net earned premium +0.9% (+$6.2bn)、"
             "total hospital & medical expenses -1.6% (-$9.7bn)、underwriting gain +181.8% "
             "($16.2bn) to $25.1bn、net income +127.6% to $27.7bn。Table 1 の水準は本波では未抽出。"),
}


def build_aggregates():
    cols = ["period", "year", "half", "vintage_report", "direct_written_premium_m",
            "net_earned_premium_m", "net_investment_income_m", "underwriting_gain_m",
            "net_income_m", "total_hosp_med_exp_m", "loss_ratio_reported_pct",
            "admin_expenses_m", "admin_expense_ratio_pct", "combined_ratio_pct",
            "profit_margin_pct", "enrollment_m", "premium_pmpm", "claims_pmpm",
            "cash_flow_ops_m", "n_companies", "capital_surplus_m", "roe_pct",
            "net_invested_assets_m", "net_admitted_assets_m", "net_inv_inc_realized_m",
            "investment_yield_pct", "retained_earnings_m", "re_to_benefits",
            "re_to_premium", "source_url", "retrieved"]
    rows = []
    for r in H1_ROWS:
        (y, v, dwp, nep, nii, uw, ni, hme, lr, adm, admr, cr, pm, enr,
         ppmpm, cpmpm, cfo, nco, cs) = r
        re_ = nep - hme
        rows.append(["H1", y, 1, v, dwp, nep, nii, uw, ni, hme, lr, adm, admr, cr,
                     pm, enr, ppmpm, cpmpm, cfo, nco, cs, None, None, None, None,
                     None, re_, re_ / hme, re_ / nep,
                     PROVENANCE["midyear_2023" if v == 2023 else "midyear_2024"]["url"],
                     "2026-11-15"])
    for r in FY_ROWS:
        (y, v, dwp, nep, nii, uw, ni, hme, lr, adm, admr, cr, pm, enr,
         ppmpm, cpmpm, cfo, nco, cs, roe, nia, naa, niirg, iy) = r
        re_ = nep - hme
        rows.append(["FY", y, None, v, dwp, nep, nii, uw, ni, hme, lr, adm, admr, cr,
                     pm, enr, ppmpm, cpmpm, cfo, nco, cs, roe, nia, naa, niirg, iy,
                     re_, re_ / hme, re_ / nep,
                     PROVENANCE["annual_2024" if v == 2024 else "annual_2025"]["url"],
                     "2026-11-15"])
    df = pd.DataFrame(rows, columns=cols)
    out = os.path.join(HERE, "p2_naic", "naic_health_aggregates.csv")
    df.to_csv(out, index=False)
    return df


def cross_checks(df):
    out = {}
    # (a) H1 2023 の版間改定 (2023年版 vs 2024年版)
    h1_23 = df[(df.period == "H1") & (df.year == 2023)].set_index("vintage_report")
    rev = {}
    for c in ["net_earned_premium_m", "total_hosp_med_exp_m", "direct_written_premium_m",
              "retained_earnings_m", "re_to_benefits"]:
        rev[c] = {"v2023": float(h1_23.loc[2023, c]), "v2024": float(h1_23.loc[2024, c]),
                  "diff": float(h1_23.loc[2024, c] - h1_23.loc[2023, c])}
    out["h1_2023_revision_2023v_vs_2024v"] = rev
    # (b) FY 2024 の版間一致 (2024年版 vs 2025年版)。CFO のみ改定。
    fy24 = df[(df.period == "FY") & (df.year == 2024)].set_index("vintage_report")
    diffs = {}
    for c in ["net_earned_premium_m", "total_hosp_med_exp_m", "retained_earnings_m",
              "cash_flow_ops_m", "net_income_m"]:
        diffs[c] = float(fy24.loc[2025, c] - fy24.loc[2024, c])
    out["fy_2024_revision_2024v_vs_2025v"] = diffs
    # (c) 表中の Loss Ratio と (給付/正味既経過保険料) の比較
    lr = []
    for _, r in df.iterrows():
        computed = r["total_hosp_med_exp_m"] / r["net_earned_premium_m"] * 100
        lr.append({"period": r["period"], "year": int(r["year"]), "vintage": int(r["vintage_report"]),
                   "loss_ratio_reported": float(r["loss_ratio_reported_pct"]),
                   "benefits_over_premium": round(computed, 2),
                   "gap_pp": round(float(r["loss_ratio_reported_pct"]) - computed, 2)})
    out["loss_ratio_vs_benefits_over_premium"] = lr
    # (d) RE/給付比率の要約 (最新版のみ)
    latest = df.sort_values(["period", "year", "vintage_report"]).drop_duplicates(
        ["period", "year"], keep="last")
    out["re_to_benefits_latest_vintage"] = [
        {"period": r["period"], "year": int(r["year"]),
         "re_to_benefits": round(float(r["re_to_benefits"]), 4)}
        for _, r in latest.iterrows()]
    return out


def gate_checks():
    rd = pd.read_csv(os.path.join(HERE, "release_dates2.csv"))
    rd = rd.set_index("month")
    # 2025-10 は政府閉鎖により CPI 公表自体が取消されたため release_dates2.csv に
    # origin がない。当初予定の公表日 2025-11-13 (BLS 2025-11-21 発表で取消) の
    # 前営業日 2025-11-12 を締切の代用とし、その旨を注記する。
    fallback_origin = {"2025-10": ("2025-11-12", "当初予定公表日 2025-11-13 の前営業日 (公表は取消)")}
    checks = []
    for upd_month, spec in UPDATE_NEEDS.items():
        origin_raw = rd.loc[upd_month, "origin_date"]
        if isinstance(origin_raw, float) or pd.isna(origin_raw):
            origin, origin_note = fallback_origin[upd_month]
        else:
            origin, origin_note = str(origin_raw), ""
        pub = PUB_EVIDENCE[spec["need"]]
        pub_date = date.fromisoformat(pub["date"])
        org_date = date.fromisoformat(origin)
        margin = (org_date - pub_date).days
        checks.append({
            "update_month": upd_month,
            "need": spec["label"],
            "report_key": spec["need"],
            "publication_date_evidence": pub["date"],
            "publication_evidence": pub["evidence"],
            "cpi_origin": origin,
            "cpi_origin_note": origin_note,
            "margin_days": margin,
            "pass": margin > 0,
        })
    return checks


def main():
    df = build_aggregates()
    checks = cross_checks(df)
    gates = gate_checks()
    results = {
        "wave": 46,
        "date": "2026-11-15",
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "exp2_0146_methodology": METHODOLOGY,
        "exp2_0147_gate": {
            "gate_rule": ("更新月の CPI 締切 (origin = 公表日の前営業日) 時点で、更新に使う当該期の"
                          "財務データが無料公開で取得可能であること"),
            "naic_update_gate": gates,
            "naic_verdict": "通過 (全6更新月で公表日が締切より前)",
            "other_sources": OTHER_SOURCES,
            "decision": ("主計算の主源 (NAIC) が通過したため P2 は保留せず次波へ進む。"
                         "DMHC・A&H Policy Experience Report は未確認のまま次波の課題として残す。"),
        },
        "exp2_0148_acquisition": {
            "file": "p2_naic/naic_health_aggregates.csv",
            "n_rows": int(len(df)),
            "h1_years": "2019-2024 (版別に重複あり)",
            "fy_years": "2014-2025 (版別に重複あり)",
            "provenance": PROVENANCE,
            "pending": ("H1 2025・H1 2026 の水準は未取得 (2025・2026 mid-year レポートから次波で取得)。"
                        "2026 mid-year の本文増加率のみ記録: " + MIDYEAR_2026_TEXT["note"]),
            "cross_checks": checks,
        },
        "forward_prediction": ("11月分 CPI (12/10 公表予定、origin 12/9) のフォワード予測は本波では"
                               "計算しない (panel は 2026-10 までのため。第45弾と同じ)。"),
    }
    with open(os.path.join(HERE, "results_p2_wave46.json"), "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("rows:", len(df))
    print("--- gate ---")
    for g in gates:
        print(g["update_month"], g["need"][:22], "pub", g["publication_date_evidence"],
              "origin", g["cpi_origin"], g.get("cpi_origin_note", ""), "margin", g["margin_days"], "pass", g["pass"])
    print("--- H1 2023 revision ---")
    print(json.dumps(checks["h1_2023_revision_2023v_vs_2024v"], indent=1))
    print("--- FY 2024 revision ---")
    print(json.dumps(checks["fy_2024_revision_2024v_vs_2025v"], indent=1))
    print("--- RE/benefits (latest vintage) ---")
    for r in checks["re_to_benefits_latest_vintage"]:
        print(r["period"], r["year"], r["re_to_benefits"])
    print("--- loss ratio gap (reported - benefits/premium, pp) ---")
    for r in checks["loss_ratio_vs_benefits_over_premium"]:
        print(r["period"], r["year"], "v" + str(r["vintage"]), r["loss_ratio_reported"],
              r["benefits_over_premium"], r["gap_pp"])


if __name__ == "__main__":
    main()
