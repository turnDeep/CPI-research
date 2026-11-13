"""コア財セルのドライバー候補を panel_v3 へ gd_* 列として追加する（2026-11-13 調査の成果物）。
取得可能性を実地確認した系列だけを使う。タイミングは panel v2 の slow 規約（参照月 t-1 の値を
月 t の行に置く）。Manheim は翌月第5営業日公表のため lag1 は実時間でも整合する。
取得できなかったもの: GSCPI（FRED経由不可）・ISM（FREDから削除）・中国PPI（無料系列を特定できず）。
"""
import json, os
import numpy as np
import pandas as pd
import data_fetch

BASE = os.path.dirname(os.path.abspath(__file__))
MONTHS = pd.date_range("1995-01-01", "2026-10-01", freq="MS")

FRED_MOM = {  # sid -> 出力プレフィックス（月次化→前月比→lag1。avg3 も作る）
    "IR41000": "gd_impfurn",     # 輸入物価: 家具・家庭用品
    "IR40000": "gd_impapp",      # 輸入物価: アパレル（綿）
    "DEXCHUS": "gd_cny",         # 人民元/ドル（日次→月平均）
    "PCOPPUSDM": "gd_copper",    # 銅（IMF）
    "PALUMUSDM": "gd_alum",      # アルミ（IMF）
    "PRUBBUSDM": "gd_rubber",    # ゴム（IMF）
    "WPU141105": "gd_ppicars",   # PPI乗用車
    "WPU1412": "gd_ppiparts",    # PPI自動車部品
    "WPU1176": "gd_ppielec",     # PPI電子部品系
    "WPU066": "gd_ppiplastic",   # PPIプラスチック系
    "TSIFRGHT": "gd_freight",    # 貨物輸送サービス指数
    "CPIAPPSL": "gd_apparel",    # CPIアパレル
    "CUSR0000SAM1": "gd_medgoods",  # CPI医療財
    "CUSR0000SETA": "gd_autos",  # CPI自動車全体
}


def main():
    v3 = pd.read_parquet(os.path.join(BASE, "data", "panel_v3.parquet"))
    added = {}
    for sid, prefix in FRED_MOM.items():
        s = data_fetch.fetch(sid)
        m = s.resample("MS").mean().reindex(MONTHS)
        momv = m.pct_change(1, fill_method=None) * 100
        v3[f"{prefix}__mom1"] = momv.shift(1).reindex(MONTHS)
        v3[f"{prefix}__avg3"] = momv.shift(1).rolling(3, min_periods=2).mean().reindex(MONTHS)
        added[f"{prefix}__mom1"] = sid
        added[f"{prefix}__avg3"] = sid
    # 在庫販売比率（水準と変化）
    isr = data_fetch.fetch("ISRATIO").resample("MS").mean().reindex(MONTHS)
    v3["gd_isratio__lvl1"] = isr.shift(1)
    v3["gd_isratio__diff1"] = isr.diff(1).shift(1)
    added["gd_isratio__lvl1"] = "ISRATIO"; added["gd_isratio__diff1"] = "ISRATIO"
    # 自動車販売（変化）
    tot = data_fetch.fetch("TOTALSA").resample("MS").mean().reindex(MONTHS)
    v3["gd_autosales__diff1"] = tot.diff(1).shift(1)
    added["gd_autosales__diff1"] = "TOTALSA"
    # Manheim 中古車卸売指数（SA、Cox Automotive の公開 xlsx から構築した CSV）
    mh = pd.read_csv(os.path.join(BASE, "data", "external", "manheim_index.csv"), parse_dates=["date"]).set_index("date")["index_sa"].sort_index()
    mh = mh.resample("MS").mean().reindex(MONTHS)
    mmom = mh.pct_change(1, fill_method=None) * 100
    v3["gd_manheim__mom1"] = mmom.shift(1)
    v3["gd_manheim__mom2"] = mmom.shift(2)
    v3["gd_manheim__avg3"] = mmom.shift(1).rolling(3, min_periods=2).mean()
    for c in ("gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"):
        added[c] = "MANHEIM_MUVVI"
    v3.to_parquet(os.path.join(BASE, "data", "panel_v3.parquet"))
    summ_path = os.path.join(BASE, "data", "panel_v3_summary.json")
    summ = json.load(open(summ_path))
    summ["goods_drivers"] = added
    summ["columns"] = list(v3.columns)
    json.dump(summ, open(summ_path, "w"), ensure_ascii=False, indent=1)
    print("added", len(added), "columns; panel_v3 now", v3.shape)


if __name__ == "__main__":
    main()
