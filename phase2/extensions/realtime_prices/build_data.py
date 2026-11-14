"""component_bridge.py 用の入力2ファイルを当方フェーズ2資産から構築する。

panel_auto.csv の列の出典:
- headline / core: firstrel_unified.csv (初回公表値に統一した前月比、%)
- release_date: release_dates.csv の cpi_release (BLS公表日)
- origin_date: release_date の前営業日 (フェーズ2の origin 定義に合わせた近似)
- gas_mom: panel_p2.parquet の gasregw__mom (origin時点の週次ガソリン前月比)
- brent_mom: panel_p2.parquet の dcoilbrenteu__mom (同、Brent)
- mh_mom: panel_p2.parquet の mh0__mom (実公表日ゲート済み Manheim 当月)
- WPSFD49207_lag1 / _lag3: FRED WPSFD49207 (現在ビンテージ) の前月比を
  1か月ずらしたもの / その3か月平均を1か月ずらしたもの
- WPSFD4131_lag1: FRED WPSFD4131 (現在ビンテージ) の前月比を1か月ずらしたもの
  ※ PPI 2列は現在ビンテージであり、「origin時点で利用可能だった値だけ」
  という前提を完全には満たさない (公表タイミングは lag1 化で締切前に収まる)。

cells_first_release.csv: cells_p2.parquet の cm2_food / cm2_energy /
cm2_goods / cm2_serv (初回公表値のセル別前月比、%)。
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).parent
P2 = HERE.parent.parent  # phase2/

panel = pd.read_parquet(P2 / "panel_p2.parquet")
cells = pd.read_parquet(P2 / "cells_p2.parquet")
first = pd.read_csv(P2 / "firstrel_unified.csv", index_col=0, parse_dates=True)
rel = pd.read_csv(P2 / "release_dates.csv")
rel["month"] = pd.to_datetime(rel["month"])
rel = rel.set_index("month")
rel["release_date"] = pd.to_datetime(rel["cpi_release"])
rel["origin_date"] = rel["release_date"] - pd.offsets.BDay(1)

def fred_mom(name):
    d = pd.read_csv(HERE / f"fred_{name}.csv", parse_dates=["observation_date"])
    d = d.set_index("observation_date")[name]
    d.index = d.index.to_period("M").to_timestamp()
    return d.pct_change() * 100.0

foods = fred_mom("WPSFD49207")
goods_ppi = fred_mom("WPSFD4131")

out = pd.DataFrame(index=panel.index)
out["origin_date"] = rel["origin_date"]
out["release_date"] = rel["release_date"]
out["headline"] = first["mom_headline"]
out["core"] = first["mom_core"]
out["gas_mom"] = panel["gasregw__mom"]
out["brent_mom"] = panel["dcoilbrenteu__mom"]
out["mh_mom"] = panel["mh0__mom"]
out["WPSFD49207_lag1"] = foods.shift(1)
out["WPSFD49207_lag3"] = foods.rolling(3).mean().shift(1)
out["WPSFD4131_lag1"] = goods_ppi.shift(1)
out = out.loc["2003-01-01":"2026-10-01"]
out.index.name = "month"
out.to_csv(HERE / "data" / "panel_auto.csv")

c = pd.DataFrame({
    "food": cells["cm2_food"],
    "energy": cells["cm2_energy"],
    "goods": cells["cm2_goods"],
    "serv": cells["cm2_serv"],
}).loc["2003-01-01":"2026-10-01"]
c.index.name = "month"
c.to_csv(HERE / "data" / "cells_first_release.csv")
print("panel_auto:", out.shape, "cells:", c.shape)
print(out.notna().sum().to_string())
