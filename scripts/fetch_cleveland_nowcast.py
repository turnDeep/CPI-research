"""クリーブランド連銀 Inflation Nowcasting の月次パネルJSONを取得し、
対象月ごとの「発表直前 nowcast」（系列の最終値）と「月末時点 nowcast」を抽出する。
出典: Federal Reserve Bank of Cleveland, Inflation Nowcasting
URL: https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json
注: 素の取得は403になるためブラウザUAで取得する。パネルは 2013-07 以降の各対象月に
ついて、日次の nowcast 推移と発表値（Actual）を含む（当時の公表値ベース）。
出力: data/external/nowcast_month.json（原データ）, data/external/cleveland_nowcast.csv
"""
import json, os, re
import pandas as pd
from curl_cffi import requests

BASE = os.path.dirname(os.path.abspath(__file__))
URL = "https://www.clevelandfed.org/-/media/files/webcharts/inflationnowcasting/nowcast_month.json?sc_lang=en"
EXT = os.path.join(BASE, "data", "external")

def main():
    r = requests.get(URL, impersonate="chrome", timeout=120)
    r.raise_for_status()
    raw = r.content
    panels = json.loads(raw)
    os.makedirs(EXT, exist_ok=True)
    with open(os.path.join(EXT, "nowcast_month.json"), "wb") as f:
        f.write(raw)
    rows = []
    for p in panels:
        sub = p["chart"].get("subcaption", "")
        try:
            y, m = (int(x) for x in sub.split("-"))
        except Exception:
            continue
        cats = [c["label"] for c in p["categories"][0]["category"]]
        ds = {s["seriesname"]: s["data"] for s in p["dataset"]}
        def series(name):
            out = []
            for i, cell in enumerate(ds.get(name, [])):
                v = cell.get("value")
                lab = cats[i] if i < len(cats) else ""
                if v not in ("", None) and re.fullmatch(r"\d{2}/\d{2}", lab or ""):
                    out.append((int(lab.split("/")[0]), float(v)))
            return out
        def final(name):
            s = series(name)
            return s[-1][1] if s else None
        def monthend(name, m):
            s = [v for mm, v in series(name) if mm == m]
            return s[-1] if s else None
        def actual(name):
            s = series(name)
            return s[-1][1] if s else None
        rows.append({
            "month": f"{y:04d}-{m:02d}",
            "cpi_nowcast_final": final("CPI Inflation"),
            "core_nowcast_final": final("Core CPI Inflation"),
            "cpi_nowcast_monthend": monthend("CPI Inflation", m),
            "core_nowcast_monthend": monthend("Core CPI Inflation", m),
            "cpi_actual_released": actual("Actual CPI Inflation"),
            "core_actual_released": actual("Actual Core CPI Inflation"),
        })
    df = pd.DataFrame(rows).sort_values("month")
    df.to_csv(os.path.join(EXT, "cleveland_nowcast.csv"), index=False)
    print(f"panels={len(df)} range={df['month'].iloc[0]}..{df['month'].iloc[-1]}")
    print(df[df["month"].isin(["2021-04", "2022-06", "2022-07", "2026-09"])].to_string(index=False))

if __name__ == "__main__":
    main()
