#!/usr/bin/env python3
"""第52弾 (2026-11-15): P2 の (iii)/(iv) 定量化の可否判断。
事前固定は PHASE2.md「第52弾の事前固定」セクションに従う。診断のみ。
- EXP2-0161: A&H Policy Experience Report の PDF 取得試行と LTC・Part D 集計表の内容確認。
- EXP2-0162: DMHC 集計の構築可能性の確認 (一括ファイルの取得試行)。
- EXP2-0163: (iii) LTC・Part D の寄与測定 (条件付き。0161 で集計値が確認できた場合のみ)。
ブラウザでの確認結果は本スクリプトの実行前に取得済みのものを埋め込む
(第51弾と同一の運用。browser.open の結果をスクリプト内で再取得しない)。
curl プローブ (DMHC の2 URL) は本スクリプトが実行して記録する。
NAIC の PDF URL への curl は行わない: browser.open の取得失敗後に
fetch 失敗の再試行は別ツール経由でも行わない旨の指示があったため。
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

PY = "/home/hatch/workspace/sp500-daily/venv/bin/python"
DATE = "2026-11-15"

# ---------------------------------------------------------------- 共通ユーティリティ
def curl_probe(url):
    """curl で1回だけ試行し、HTTP 状態とサイズ・最終 URL を返す。"""
    try:
        r = subprocess.run(
            ["curl", "-sL", "-A",
             "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
             url, "-o", os.devnull, "-w", "%{http_code} %{size_download} %{url_effective}",
             "--max-time", "60"],
            capture_output=True, text=True, timeout=70)
        parts = r.stdout.strip().split(" ")
        return {"url": url, "http_code": parts[0] if parts else "",
                "size": parts[1] if len(parts) > 1 else "",
                "final_url": parts[2] if len(parts) > 2 else url,
                "returncode": r.returncode}
    except Exception as e:  # noqa: BLE001
        return {"url": url, "http_code": "", "size": "", "final_url": url,
                "error": str(e)}


# ---------------------------------------------------------------- EXP2-0161
def exp0161():
    # browser.open で取得済みの証拠 (2026-11-15 実行)。
    # - Publications ページ (content.naic.org/publications?name=health):
    #   "Accident and Health Policy Experience Report" の説明文は
    #   "Derived from the NAIC Accident and Health Policy Experience Exhibit,
    #   the report includes aggregated data from the exhibit in the P&C, health,
    #   life and fraternal blanks; extensive breakouts of market share data;
    #   company index; and important statistics - such as loss ratios, number
    #   of policies and certificates, and number of covered lives.
    #   Recently updated as of September 2025." で "Free Download" の表示あり。
    # - Free Download のリンク先 (browser.open の outlink 0):
    #   https://content.naic.org/sites/default/files/publication-ahp-lr-accident-health-report.pdf
    #   browser.open は "server returned an empty response body, http_status=200"
    #   で取得失敗 (第51弾の browser.open 失敗と同一の失敗様式)。
    # - 同 URL への curl による再試行は行っていない (browser.open 失敗後の
    #   fetch 失敗の再試行は別ツール経由でも行わない旨の指示に従う)。
    return {
        "label": "EXP2-0161 (a) A&H Policy Experience Report の PDF 取得試行",
        "publications_page": {
            "url": "https://content.naic.org/publications?name=health",
            "checked": DATE,
            "report_entry": "Accident and Health Policy Experience Report (AHP-ER)",
            "description": ("Derived from the NAIC Accident and Health Policy "
                            "Experience Exhibit; aggregated data from the exhibit "
                            "in the P&C, health, life and fraternal blanks; "
                            "market share breakouts; company index; loss ratios, "
                            "number of policies and certificates, number of "
                            "covered lives. Recently updated as of September 2025."),
            "free_download_shown": True,
        },
        "pdf_url": ("https://content.naic.org/sites/default/files/"
                    "publication-ahp-lr-accident-health-report.pdf"),
        "fetch_attempt": {
            "method": "browser.open (outlink 0 of publications page)",
            "date": DATE,
            "result": "failed",
            "detail": ("server returned an empty response body, "
                       "http_status=200 (第51弾の失敗と同一の失敗様式)"),
        },
        "curl_retry": ("not attempted: after the browser.open fetch failure, "
                       "repeating the same request through another tool was "
                       "not done per the fetch-failure instruction"),
        "ltc_partd_table": "not confirmed (PDF not obtained)",
        "deadline_gate_evidence": ("レポートは 2025年9月更新 (Publications "
                                   "ページの記載)。10月の年次更新の締切 "
                                   "(11月中旬) より前に公表されている証拠に"
                                   "なるが、PDF の内容確認が未了のため、"
                                   "LTC・Part D 集計表の締切前取得の確認は"
                                   "未了。"),
        "verdict": "未確認 (取得失敗)",
        "note": ("PDF の実 URL は特定できたため、次波以降の取得試行で再利用"
                 "できる。内容確認 (LTC・Part D の保険料・給付の集計表の"
                 "有無) は未了。"),
    }


# ---------------------------------------------------------------- EXP2-0162
def exp0162():
    flash_url = "https://wpso.dmhc.ca.gov/flash/"
    search_url = "https://wpso.dmhc.ca.gov/fe/search/"
    flash_probe = curl_probe(flash_url)
    search_probe = curl_probe(search_url)
    return {
        "label": "EXP2-0162 (b) DMHC 集計の構築可能性の確認",
        "curl_probes": {
            "financial_summary_report": flash_probe,
            "financial_statement_search": search_probe,
        },
        "curl_detail": ("両 URL とも curl では HTTP 403 Access Denied "
                        "(Akamai)。直接ダウンロードは本環境からは不可。"),
        "browser_open_flash": {
            "url": flash_url,
            "checked": DATE,
            "page": "Health Plan Financial Summary Report",
            "content": ("フォーム型の生成ツール。項目は Health Plan / "
                        "Health Plan Type / Report Type。説明文: 'Use any "
                        "combination of the fields shown below to generate the "
                        "Health Plan Financial Summary Report.' 一括ファイルの"
                        "ダウンロードリンクはページ本文にない。"),
            "crawled": "2026-10-29 (browser.open のクロール日時)",
        },
        "browser_search_fe_search": {
            "url": search_url,
            "content": ("HMO/Health Plan's Financial Statement Search: "
                        "2002年1月以降の財務諸表フィリングを計画名・種別・"
                        "報告種別・期末日で指定してダウンロードできる。計画"
                        "単位の個別取得。"),
        },
        "bulk_file": "not found (一括ファイルのダウンロード可否は未確認。フォーム型の生成ツールのみ確認)",
        "aggregate_construction": ("CA 集計値 (Total Revenue・Total Medical "
                                   "Expenses の合計) を作るには、計画単位の"
                                   "抽出と合算の作業が必要。フォームで全計画"
                                   "を一括選択できるかは本波では未確認。"),
        "scope_note": ("DMHC の対象は Knox-Keene 免許プランであり、BLS の "
                       "CA 成分が使う範囲と一致するかの確認は本波の対象外"
                       "(次波以降の課題)。"),
        "verdict": "定量化可否は作業量次第 (個別取得のみ)",
    }


# ---------------------------------------------------------------- EXP2-0163
def exp0163(exp161):
    # 条件付き。EXP2-0161 で LTC・Part D の集計値が確認できなかったため未実施。
    return {
        "label": "EXP2-0163 (iii) LTC・Part D の寄与測定 (条件付き)",
        "condition": "EXP2-0161 で LTC・Part D の保険料・給付の集計値が確認できた場合のみ実行",
        "executed": False,
        "reason": ("EXP2-0161 の判定が「未確認 (取得失敗)」で、LTC・Part D "
                   "の集計値が確認できなかったため、事前固定どおり未実施。"
                   "波の失敗とはしない。"),
        "bounding_reference": {
            "w": 0.20,
            "required_rest_6m_pct": {"2024-04": 11.22, "2025-04": 39.11},
            "source": "EXP2-0159 (第51弾)",
        },
        "verdict": "未実施 (条件不成立)",
    }


# ---------------------------------------------------------------- main
def main():
    e161 = exp0161()
    e162 = exp0162()
    e163 = exp0163(e161)
    out = {
        "wave": 52,
        "date": DATE,
        "baseline": {"headline": "EXP2-0020", "headline_oos": 0.1732,
                     "core": "EXP2-0027", "core_oos": 0.1497},
        "exp2_0161": e161,
        "exp2_0162": e162,
        "exp2_0163": e163,
        "judgment": {
            "rule": "第52弾の事前固定の判定と次波",
            "result": ("(c) に該当: EXP2-0161 は「未確認 (取得失敗)」、"
                       "EXP2-0162 は「定量化可否は作業量次第 (個別取得のみ)」"
                       "にとどまり、両源とも「定量化可」にはならなかった。"
                       "一方で両源とも定量化不可・未確認で道筋が立たない状態"
                       "でもないため、P2 の保留にはしない。取得の再試行を"
                       "次波の事前固定で判断する。"),
            "p2_status": "継続 (保留せず)。次波の事前固定で取得の再試行を判断する。",
        },
    }
    path = os.path.join(HERE, "results_p2_wave52.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("wrote", path)
    print("EXP2-0161:", e161["verdict"])
    print("EXP2-0162:", e162["verdict"])
    print("EXP2-0163:", e163["verdict"])
    print("judgment:", out["judgment"]["result"])


if __name__ == "__main__":
    main()
