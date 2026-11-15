"""第44弾 (W44): 自動車保険の初回値 SA 系列の再構成経路の検討 (EXP2-0141、診断)。
事前固定 (PHASE2.md 第44弾) どおり。
- 経路 (b) 主経路: BLS 月次 CPI ニュースリリースのアーカイブ (Table 1) から
  対象月 2015-01〜2026-10 の自動車保険 SA 前月比を抽出。Wayback Machine
  (web.archive.org) 経由で取得する (BLS 直は Akamai で curl をブロック)。
  各リリースの Table 1 の Motor vehicle insurance 行の最終列 = 公表当月の
  SA 1か月変化。キャッシュは newsrel/cpi_MMDDYYYY.htm。
- 経路 (a) 照合経路: NSA CUUR0000SETE 現在ビンテージ (FRED CSV) と BLS
  季節要因ファイル (Y年版の Y年分要因、Wayback 経由) から
  SA_first(M) = NSA(M) / (SF(M)/100) を 2024-01〜2026-10 で試算し (b) と比較。
- ALFRED の再確認: CUSR0000SETE / CUUR0000SETE の 2016-02-01・2024-02-01
  ビンテージが空応答であることを再確認 (build_p1_firstrel.fetch_alfred と同一方法)。
- 2025-10・2025-11 は政府閉鎖で未公表のため系列は NaN (第43弾と同じ扱い)。
  2025-11 分のリリースが存在すれば抽出値は記録するが系列には入れない。
出力: firstrel_auto.csv, auto_firstrel_report.json, results_p2_wave44.json
"""
import glob
import json
import os
import re
import subprocess
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
NEWS = os.path.join(BASE, "newsrel")
VINT = os.path.join(BASE, "vintages")
os.makedirs(NEWS, exist_ok=True)

TARGET0, TARGET1 = "2015-01", "2026-10"
SHUTDOWN_NAN = [pd.Timestamp("2025-10-01"), pd.Timestamp("2025-11-01")]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- ALFRED 再確認
def fetch_alfred(sid, vd, retries=3):
    d = os.path.join(VINT, sid)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, vd + ".csv")
    if os.path.exists(path) and os.path.getsize(path) > 100:
        return path, "cached"
    url = (f"https://alfred.stlouisfed.org/graph/alfredgraph.csv"
           f"?id={sid}&vintage_date={vd}")
    for attempt in range(retries):
        tmp = path + ".tmp"
        r = subprocess.run(["curl", "-s", "--max-time", "60", url, "-o", tmp],
                           capture_output=True)
        if r.returncode != 0:
            if attempt < retries - 1:
                time.sleep(5)
                continue
            raise RuntimeError(f"curl failed {sid} {vd}: {r.stderr!r}")
        if not os.path.exists(tmp) or os.path.getsize(tmp) == 0:
            if os.path.exists(tmp):
                os.remove(tmp)
            return None, "empty"
        with open(tmp) as f:
            head = f.read(60)
        if "observation_date" not in head:
            os.remove(tmp)
            return None, "empty"
        os.rename(tmp, path)
        return path, "ok"
    raise RuntimeError(f"unreachable {sid} {vd}")


# ---------------------------------------------------------------- ニュースリリース
def release_dates():
    d = pd.read_csv(os.path.join(BASE, "release_dates2.csv"), dtype=str)
    d = d[(d["month"] >= TARGET0) & (d["month"] <= TARGET1)].copy()
    d["month"] = pd.to_datetime(d["month"])
    d["cpi_bls"] = pd.to_datetime(d["cpi_bls"])
    return d.sort_values("month")


# Wayback の明示スナップショット指定 (CDX で確認済み、status 200)。
# 2024-11 分 (公表 2024-12-11) は既定の ts=20241212 へのリダイレクトが
# 403 キャプチャに当たって too_small になったため、明示タイムスタンプで再試行する。
WAYBACK_TS = {
    pd.Timestamp("2024-12-11"): ["20241212023152", "20241217093557", "20241211142059"],
}


def _wayback_get(url, path):
    tmp = path + ".tmp"
    r = subprocess.run(["curl", "-sL", "--max-time", "90", url, "-o", tmp],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp):
        return False
    if os.path.getsize(tmp) < 10000:
        os.remove(tmp)
        return False
    with open(tmp, encoding="utf-8", errors="ignore") as f:
        head = f.read(200000)
    if "Motor vehicle insurance" not in head:
        os.remove(tmp)
        return False
    os.rename(tmp, path)
    return True


def fetch_newsrel(rel_date, retries=3):
    """Wayback 経由でアーカイブページを取得しキャッシュする。"""
    mmddyyyy = rel_date.strftime("%m%d%Y")
    path = os.path.join(NEWS, f"cpi_{mmddyyyy}.htm")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path, "cached"
    ts_list = list(WAYBACK_TS.get(rel_date, []))
    ts_list.append((rel_date + pd.Timedelta(days=1)).strftime("%Y%m%d"))
    for ts in ts_list:
        url = (f"https://web.archive.org/web/{ts}/"
               f"https://www.bls.gov/news.release/archives/cpi_{mmddyyyy}.htm")
        for attempt in range(retries):
            if _wayback_get(url, path):
                return path, "ok"
            time.sleep(5)
    return None, "too_small"


CELL_RE = re.compile(r"<t[dh][^>]*>(.*?)</t[dh]>", re.S | re.I)
TAG_RE = re.compile(r"<[^>]+>")
TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)


def clean_cell(s):
    s = TAG_RE.sub("", s)
    s = s.replace("&nbsp;", " ").replace("&#160;", " ").strip()
    return s


def parse_table1_row(html):
    """Table 1 の Motor vehicle insurance 行を探し、セル列を返す。
    期待する列: [品目, RI, 指数(12か月前), 指数(前月), 指数(当月),
    12か月変化, 非調整1か月変化, SA(3か月前→2か月前), SA(2か月前→前月),
    SA(前月→当月)]。最後の列が公表当月の SA 前月比。"""
    rows = []
    for m in TR_RE.finditer(html):
        body = m.group(1)
        if "Motor vehicle insurance" not in body:
            continue
        cells = [clean_cell(c) for c in CELL_RE.findall(body)]
        cells = [c for c in cells if c != ""]
        rows.append(cells)
    if not rows:
        return None, "row_not_found"
    # 最初に現れる行が Table 1 (Table 2 より前)。列数が 10 のものを優先する。
    for cells in rows:
        if len(cells) == 10:
            return cells, "ok"
    return rows[0], f"unexpected_ncells_{len(rows[0])}"


def to_float(s):
    try:
        return float(str(s).replace(",", "").replace("–", "-").replace("—", "-"))
    except (TypeError, ValueError):
        return np.nan


# ---------------------------------------------------------------- FRED NSA
def fetch_fred_nsa():
    """NSA CUUR0000SETE の現在ビンテージ水準を返す。
    2026-11-15 の第44弾実行で FRED CSV (fredgraph.csv) がエラーページ HTML を
    返して取得不能だったため、BLS API v1 の現在ビンテージ
    (alt_data/blsapi_v1_CUUR0000SETE_*.json、出典は FRED と同一の BLS) から
    nsa_auto_fred.csv を再生成する。生成物は書き出し直後に読み直して検証する
    (第43弾の parquet 破損の教訓)。なお alt_data の 2015-2023 分は本修復で
    BLS API v1 から新規取得した。2024-2026 分は第44弾開始時に取得済み。
    旧ファイル群 (2006-2008〜2021-2023 の同名ファイル) は全て同一内容
    (2024-2026 分) の誤ラベルだったため削除し、2015-2023 と 2024-2026 の
    2ファイルに整理した。"""
    path = os.path.join(BASE, "nsa_auto_fred.csv")
    s = read_bls_level("blsapi_v1_CUUR0000SETE_*.json")
    out = pd.DataFrame({"DATE": s.index, "CUUR0000SETE": s.values})
    out.to_csv(path, index=False)
    # 読み直し確認
    chk = pd.read_csv(path)
    assert list(chk.columns) == ["DATE", "CUUR0000SETE"], chk.columns
    assert len(chk) > 100, len(chk)
    assert pd.Timestamp("2023-12-01") in pd.to_datetime(chk["DATE"]).values
    log(f"NSA (BLS API v1): {len(chk)} rows "
        f"{chk['DATE'].iloc[0]}..{chk['DATE'].iloc[-1]}")
    return s


# ---------------------------------------------------------------- 現在ビンテージ SA
def read_bls_level(pat):
    rows = []
    for f in sorted(glob.glob(os.path.join(BASE, "alt_data", pat))):
        d = json.load(open(f))
        for s in d["Results"]["series"]:
            for r in s["data"]:
                if not r["period"].startswith("M"):
                    continue
                if r["period"] == "M13":
                    continue  # 年平均行は月次系列から除外
                v = r["value"]
                rows.append((pd.Timestamp(f"{r['year']}-{r['period'][1:]}-01"),
                             float(v) if v not in ("-", "") else np.nan))
    s = pd.Series(dict(rows)).sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="MS")
    return s.reindex(full)


# ---------------------------------------------------------------- 季節要因
def fetch_sf(year):
    """季節要因ファイル (Y年版) を Wayback 経由で取得。"""
    path = os.path.join(BASE, f"sf_factors_{year}.xlsx")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path, "cached"
    ts = f"{year}0301"
    url = (f"https://web.archive.org/web/{ts}/"
           f"https://www.bls.gov/cpi/tables/seasonal-adjustment/"
           f"seasonal-factors-{year}.xlsx")
    tmp = path + ".tmp"
    r = subprocess.run(["curl", "-sL", "--max-time", "90", url, "-o", tmp],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(tmp) or os.path.getsize(tmp) < 10000:
        if os.path.exists(tmp):
            os.remove(tmp)
        return None, "fetch_failed"
    os.rename(tmp, path)
    return path, "ok"


def read_sf_mvi(path):
    """季節要因ファイルから Motor vehicle insurance の 12か月分要因を返す。
    戻り値: (要因 Series (index=1..12, 値は 100 分率表示のまま), ヘッダ行)。"""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    ws = wb["CPI-U"]
    title = None
    for row in ws.iter_rows(values_only=True):
        if row and row[1] and isinstance(row[1], str):
            if row[0] == "" and "Seasonal adjustment factors" in row[1]:
                title = row[1]
            if row[1].strip() == "Motor vehicle insurance":
                vals = [float(v) for v in row[2:14]]
                wb.close()
                return pd.Series(vals, index=range(1, 13)), title
    wb.close()
    return None, title


def main():
    report = {"wave": 44, "exp": "EXP2-0141"}

    # (0) ALFRED 再確認
    alfred = {}
    for sid in ("CUSR0000SETE", "CUUR0000SETE"):
        for vd in ("2016-02-01", "2024-02-01"):
            _, st = fetch_alfred(sid, vd)
            alfred[f"{sid}@{vd}"] = st
            log(f"ALFRED {sid} {vd}: {st}")
    report["alfred_recheck"] = alfred
    assert all(v in ("empty",) for v in alfred.values()), alfred

    # (1) ニュースリリースからの抽出
    rd = release_dates()
    log(f"target months: {len(rd)} ({rd['month'].min().date()}..{rd['month'].max().date()})")
    recs = []
    for _, r in rd.iterrows():
        m = r["month"]
        rel = r["cpi_bls"]
        if pd.isna(rel):
            recs.append({"month": m, "status": "no_release", "sa_mom_firstrel": np.nan})
            log(f"{m.date()}: no release (shutdown)")
            continue
        path, st = fetch_newsrel(rel)
        if path is None:
            recs.append({"month": m, "status": st, "sa_mom_firstrel": np.nan})
            log(f"{m.date()}: fetch {st}")
            continue
        html = open(path, encoding="utf-8", errors="ignore").read()
        cells, pst = parse_table1_row(html)
        if cells is None:
            recs.append({"month": m, "status": pst, "sa_mom_firstrel": np.nan,
                         "source_file": os.path.basename(path)})
            log(f"{m.date()}: parse {pst}")
            continue
        if len(cells) != 10:
            recs.append({"month": m, "status": pst, "sa_mom_firstrel": np.nan,
                         "cells": cells, "source_file": os.path.basename(path)})
            log(f"{m.date()}: {pst} cells={cells}")
            continue
        vals = [to_float(c) for c in cells[1:]]
        recs.append({"month": m, "status": "ok",
                     "rel_importance": vals[0],
                     "idx_12mo_ago": vals[1], "idx_prev": vals[2], "idx_curr": vals[3],
                     "pct_12mo": vals[4], "unadj_mom": vals[5],
                     "sa_mom_m3_m2": vals[6], "sa_mom_m2_m1": vals[7],
                     "sa_mom_firstrel": vals[8],
                     "source_file": os.path.basename(path),
                     "release_date": str(rel.date())})
        log(f"{m.date()}: SA firstrel={vals[8]} unadj={vals[5]}")
        time.sleep(0.4)

    df = pd.DataFrame(recs).set_index("month").sort_index()
    df.to_csv(os.path.join(BASE, "firstrel_auto_raw.csv"))
    n_ok = int((df["status"] == "ok").sum())
    log(f"extracted ok: {n_ok}/{len(df)}")

    # (2) FRED NSA との照合 (非調整1か月変化)
    nsa = fetch_fred_nsa()
    nsa_mom = nsa.pct_change() * 100.0
    df["nsa_mom_fred"] = nsa_mom.reindex(df.index)
    df["unadj_diff"] = df["unadj_mom"] - df["nsa_mom_fred"]
    # 水準の照合: Table 1 の当月指数 vs FRED NSA 水準
    df["nsa_level_fred"] = nsa.reindex(df.index)
    df["level_diff"] = df["idx_curr"] - df["nsa_level_fred"]

    # (3) 現在ビンテージ SA との比較
    sa_lv = read_bls_level("blsapi_v1_CUSR0000SETE_*.json")
    sa_cur = sa_lv.pct_change() * 100.0
    df["sa_mom_current"] = sa_cur.reindex(df.index)

    # 2025-10・11 は系列から外す (第43弾と同じ扱い。抽出値があっても記録のみ)
    series = df["sa_mom_firstrel"].copy()
    shutdown_vals = {str(k.date()): (None if pd.isna(v) else float(v))
                     for k, v in series.loc[series.index.isin(SHUTDOWN_NAN)].items()}
    series.loc[series.index.isin(SHUTDOWN_NAN)] = np.nan
    df["sa_mom_firstrel_series"] = series
    df.to_csv(os.path.join(BASE, "firstrel_auto.csv"))

    def cov(mask):
        sub = df.loc[mask, "sa_mom_firstrel_series"]
        return {"n_total": int(mask.sum()), "n_ok": int(sub.notna().sum()),
                "coverage": float(sub.notna().mean())}

    dev2 = (df.index >= "2016-01-01") & (df.index <= "2019-12-01")
    oos = (df.index >= "2020-01-01") & (df.index <= "2026-10-01")
    report["coverage"] = {"all": cov(np.ones(len(df), dtype=bool)),
                          "dev2": cov(dev2), "oos": cov(oos)}
    both = df.dropna(subset=["sa_mom_firstrel_series", "sa_mom_current"])
    report["vs_current_vintage"] = {
        "n": int(len(both)),
        "mean_abs_diff": float((both["sa_mom_firstrel_series"] - both["sa_mom_current"]).abs().mean()),
        "corr": float(both["sa_mom_firstrel_series"].corr(both["sa_mom_current"])),
        "max_abs_diff": float((both["sa_mom_firstrel_series"] - both["sa_mom_current"]).abs().max()),
        "max_abs_diff_month": str((both["sa_mom_firstrel_series"] - both["sa_mom_current"]).abs().idxmax().date()),
    }
    ok_u = df.dropna(subset=["unadj_mom", "nsa_mom_fred"])
    report["unadj_crosscheck"] = {
        "n": int(len(ok_u)),
        "mean_abs_diff_vs_fred_nsa_mom": float(ok_u["unadj_diff"].abs().mean()),
        "max_abs_diff": float(ok_u["unadj_diff"].abs().max()),
        "level_max_abs_diff": float(df.dropna(subset=["level_diff"])["level_diff"].abs().max()),
    }
    report["shutdown_extracted"] = shutdown_vals
    report["missing_months"] = [str(m.date()) for m in df.index[df["sa_mom_firstrel_series"].isna() & ~df.index.isin(SHUTDOWN_NAN)]]
    report["gate_oos_coverage_ge_90pct"] = bool(report["coverage"]["oos"]["coverage"] >= 0.90)

    # (4) 経路 (a): 季節要因からの試算 (2024-01〜2026-10)
    sf_trial = {}
    for year in (2024, 2025, 2026):
        path, st = fetch_sf(year)
        if path is None:
            sf_trial[str(year)] = {"status": st}
            log(f"SF {year}: {st}")
            continue
        fac, title = read_sf_mvi(path)
        if fac is None:
            sf_trial[str(year)] = {"status": "row_not_found", "title": title}
            log(f"SF {year}: row not found")
            continue
        # SA_first(M) = NSA(M) / (SF(M)/100)
        months = pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS")
        months = months[months <= "2026-10-01"]
        sf_vals = pd.Series({m: fac[m.month] / 100.0 for m in months})
        sa_first = nsa.reindex(months) / sf_vals
        mom_a = sa_first.pct_change() * 100.0
        # 前年12月の SA も同式で作る (1月の前月比のため、前年版ファイルの12月要因が必要)。
        # 簡易化: 1月の前月比は前年12月の NSA/要因で作る。2024-01 の前月は 2023-12。
        prev = pd.Timestamp(f"{year-1}-12-01")
        if year == 2024:
            # 2023年版ファイルも取得して 2023-12 の SA を作る
            p23, st23 = fetch_sf(2023)
            if p23 is not None:
                fac23, _ = read_sf_mvi(p23)
                sa_prev = nsa.loc[prev] / (fac23[12] / 100.0)
                mom_a.loc[pd.Timestamp(f"{year}-01-01")] = (
                    sa_first.loc[pd.Timestamp(f"{year}-01-01")] / sa_prev - 1) * 100.0
            else:
                mom_a.loc[pd.Timestamp(f"{year}-01-01")] = np.nan
        else:
            fac_prev = sf_trial.get(str(year - 1), {}).get("factors")
            # 前年版の要因は sf_trial に保存されていないため、ここでは前月の SA を
            # 同年ファイルの前月要因では作れない。2024年版と同様に前年ファイルを直読みする。
            py, _ = fetch_sf(year - 1)
            fac_py, _ = read_sf_mvi(py)
            sa_prev = nsa.loc[prev] / (fac_py[12] / 100.0)
            mom_a.loc[pd.Timestamp(f"{year}-01-01")] = (
                sa_first.loc[pd.Timestamp(f"{year}-01-01")] / sa_prev - 1) * 100.0
        comp = pd.DataFrame({"mom_a": mom_a, "mom_b": df["sa_mom_firstrel_series"].reindex(mom_a.index)})
        comp = comp.dropna()
        sf_trial[str(year)] = {
            "status": "ok", "title": title,
            "factors": {str(k): float(v) for k, v in fac.items()},
            "n_compare": int(len(comp)),
            "mean_abs_diff_a_vs_b": float((comp["mom_a"] - comp["mom_b"]).abs().mean()) if len(comp) else None,
            "max_abs_diff_a_vs_b": float((comp["mom_a"] - comp["mom_b"]).abs().max()) if len(comp) else None,
        }
        log(f"SF {year}: n={len(comp)} mean|a-b|={sf_trial[str(year)]['mean_abs_diff_a_vs_b']}")
    report["seasonal_factor_trial"] = sf_trial

    json.dump(report, open(os.path.join(BASE, "auto_firstrel_report.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    res = {"wave": 44, "exp2": "EXP2-0141", "report": report}
    json.dump(res, open(os.path.join(BASE, "results_p2_wave44.json"), "w"),
              ensure_ascii=False, indent=1, default=str)
    log("DONE")
    log(json.dumps({k: report[k] for k in ("coverage", "vs_current_vintage", "gate_oos_coverage_ge_90pct")},
                   ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
