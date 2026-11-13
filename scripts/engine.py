"""CPI予測エンジン: 特徴量セット × モデルの実験を実行する。
対象は2つ: 総合CPI (y) と コアCPI (y_core, 食料・エネルギーを除く)。
選定は対象ごとにDEVバックテストのみ。OOSは選定後に一度だけ評価し、対象ごとに参照回数を記録する。
CPI自体（ラグ・構成項目）は特徴量に含めない（config.yaml / data_fetch.py で担保）。
"""
import itertools, json, os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import evaluator

BASE = os.path.dirname(os.path.abspath(__file__))
PANEL = None
FEATURE_GROUPS = None

TARGETS = {"headline": "y", "core": "y_core"}

FEATURE_SETS = {
    "all": ["energy", "food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices"],
    "all_lag": ["energy", "food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag"],
    "lag": ["cpi_lag"],
    "lag_gas": ["cpi_lag", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gas_mh": ["cpi_lag", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gasreg": ["cpi_lag", "col:gasregw__mom", "col:gasregw__mom3"],
    "lag_brent": ["cpi_lag", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_comp": ["cpi_lag", "components"],
    "all_lag_comp": ["energy", "food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag", "components"],
    "goods": ["energy", "food", "ppi"],
    "market": ["energy", "expectations", "money"],
    "real": ["labor", "demand", "housing"],
    "slow": ["ppi", "food", "labor", "demand", "housing", "alt_prices"],
    "ppi": ["ppi"],
    "energy": ["energy"],
    "expectations": ["expectations"],
    "noenergy": ["food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices"],
    # 第80弾（2026-11-13 ユーザー指示）: ラグなし初期実験のラグあり版のための対応セット
    "goods_lag": ["energy", "food", "ppi", "cpi_lag"],
    "market_lag": ["energy", "expectations", "money", "cpi_lag"],
    "real_lag": ["labor", "demand", "housing", "cpi_lag"],
    "slow_lag": ["ppi", "food", "labor", "demand", "housing", "alt_prices", "cpi_lag"],
    "ppi_lag": ["ppi", "cpi_lag"],
    "energy_lag": ["energy", "cpi_lag"],
    "expectations_lag": ["expectations", "cpi_lag"],
    "noenergy_lag": ["food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag"],
    # 第93弾（2026-11-13 監査第6弾）: 手順3 claims 派生列つき lag_gas / 手順2 アンサンブル用の和集合
    "lag_gas_claims": ["cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gas_real": ["cpi_lag", "labor", "demand", "housing", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第96弾（2026-11-13 監査第6弾の続き）: claims 派生列つき real_lag（0322系の回復遅れの切り分け用）
    "real_lag_claims": ["labor", "demand", "housing", "cpi_lag", "claims"],
    # 第97弾（2026-11-13）: claims 派生列つき slow_lag / 0239+0340 アンサンブル用の和集合
    "slow_lag_claims": ["ppi", "food", "labor", "demand", "housing", "alt_prices", "cpi_lag", "claims"],
    "lag_gas_real_claims": ["cpi_lag", "labor", "demand", "housing", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第98弾（2026-11-13）: 0239+0342 アンサンブル用の和集合（lag_gas ∪ slow_lag_claims）
    "lag_gas_slow_claims": ["ppi", "food", "labor", "demand", "housing", "alt_prices", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第100弾（2026-11-13）: claims 派生列つき noenergy_lag / expectations_lag（0340・0342 の転移の続き）
    "noenergy_lag_claims": ["food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag", "claims"],
    "expectations_lag_claims": ["expectations", "cpi_lag", "claims"],
    # 第101弾（2026-11-13）: claims 派生列つき goods_lag / market_lag / 0239+0351 アンサンブル用の和集合
    "goods_lag_claims": ["energy", "food", "ppi", "cpi_lag", "claims"],
    "market_lag_claims": ["energy", "expectations", "money", "cpi_lag", "claims"],
    "lag_gas_expectations_claims": ["cpi_lag", "expectations", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第102弾（2026-11-13）: claims 派生列つき ppi_lag / energy_lag / 0239+0355 アンサンブル用の和集合
    "ppi_lag_claims": ["ppi", "cpi_lag", "claims"],
    "energy_lag_claims": ["energy", "cpi_lag", "claims"],
    "lag_gas_market_claims": ["cpi_lag", "energy", "expectations", "money", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第103弾（2026-11-13）: 0239+0350 / 0239+0354 / 0239+0357 アンサンブル用の和集合（lag_gas ∪ 各 claims 付きラグセット）
    "lag_gas_noenergy_claims": ["food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gas_goods_claims": ["energy", "food", "ppi", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gas_energy_claims": ["energy", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第104弾（2026-11-13）: claims 派生列つき all_lag / 0239+0356 アンサンブル用の和集合（lag_gas ∪ ppi_lag_claims）
    "all_lag_claims": ["energy", "food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag", "claims"],
    "lag_gas_ppi_claims": ["ppi", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第105弾（2026-11-13）: 0239+0362 アンサンブル用の和集合（lag_gas ∪ all_lag_claims）
    "lag_gas_all_claims": ["energy", "food", "ppi", "labor", "demand", "housing", "money", "expectations", "alt_prices", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第109弾（2026-11-13）: 0239+0340+0351 アンサンブル用の和集合（lag_gas ∪ real_lag_claims ∪ expectations_lag_claims）
    "lag_gas_real_expectations_claims": ["cpi_lag", "labor", "demand", "housing", "expectations", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第110弾（2026-11-13）: 0239+0340+0355 アンサンブル用の和集合（lag_gas ∪ real_lag_claims ∪ market_lag_claims）
    "lag_gas_real_market_claims": ["cpi_lag", "labor", "demand", "housing", "energy", "expectations", "money", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第111弾（2026-11-13）: 0239+0340+0357 アンサンブル用の和集合（lag_gas ∪ real_lag_claims ∪ energy_lag_claims）
    "lag_gas_real_energy_claims": ["cpi_lag", "labor", "demand", "housing", "energy", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第112弾（2026-11-13）: 0239+0340+0354 アンサンブル用の和集合（lag_gas ∪ real_lag_claims ∪ goods_lag_claims）
    "lag_gas_real_goods_claims": ["cpi_lag", "labor", "demand", "housing", "energy", "food", "ppi", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第113弾（2026-11-13）: 0356系を共通の第3構成要素とする 3者アンサンブル用の和集合
    "lag_gas_real_ppi_claims": ["cpi_lag", "labor", "demand", "housing", "ppi", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gas_expectations_ppi_claims": ["cpi_lag", "expectations", "ppi", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    "lag_gas_market_ppi_claims": ["cpi_lag", "energy", "expectations", "money", "ppi", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
    # 第114弾（2026-11-13）: 0356系を共通の第3構成要素とする 3者アンサンブル用の和集合（続き）
    # 0392 の和集合は lag_gas_noenergy_claims（ppi_lag_claims ⊂ 同セットのため）と同一、
    # 0393 の和集合は lag_gas_goods_claims と同一で新規セットは不要。0394 のみ新規。
    "lag_gas_energy_ppi_claims": ["energy", "ppi", "cpi_lag", "claims", "col:gasregw__mom", "col:gasregw__mom3", "col:dcoilbrenteu__mom", "col:dcoilbrenteu__mom3"],
}

DEV_START, DEV_END = "2008-01-01", "2019-12-01"
OOS_START = "2020-01-01"
MIN_TRAIN = 60
REFIT_EVERY = 12
SEED = 42


def load_panel():
    global PANEL, FEATURE_GROUPS
    if PANEL is None:
        PANEL = pd.read_parquet(os.path.join(BASE, "data", "panel.parquet"))
        with open(os.path.join(BASE, "data", "panel_summary.json")) as f:
            FEATURE_GROUPS = json.load(f)["feature_groups"]
    return PANEL, FEATURE_GROUPS


def features_for(set_name):
    _, groups = load_panel()
    if FEATURE_SETS[set_name] is None:
        return sorted(groups.keys())
    wanted, explicit = set(), []
    for e in FEATURE_SETS[set_name]:
        if e.startswith("col:"):
            explicit.append(e[4:])
        else:
            wanted.add(e)
    return sorted(set([c for c, g in groups.items() if g in wanted] + explicit))


def _grid(param_grid):
    keys = sorted(param_grid.keys())
    return [dict(zip(keys, v)) for v in itertools.product(*[param_grid[k] for k in keys])]


def _enet_pipe(alpha, l1_ratio):
    return Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=8000))])


class LocalLevel:
    """局所水準モデル（水準=ランダムウォーク、観測ノイズ付き）をカルマンフィルタで推定し、
    フィルタ後の最終水準を次月の予測とする単変量モデル。Xは使わない（監査候補 No.8）。"""

    def __init__(self, q=0.1):
        self.q = q

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        r = max(float(np.var(y)), 1e-6)  # 観測ノイズ分散は標本分散に固定し、q が水準ノイズの相対的大きさを決める
        mu, P = float(y[0]), r
        for t in range(1, len(y)):
            P = P + self.q * r
            K = P / (P + r)
            mu = mu + K * (y[t] - mu)
            P = (1.0 - K) * P
        self.level_ = mu
        return self

    def predict(self, X):
        return np.full(len(X), self.level_)


class KalmanTVP:
    """時変係数ARX（係数がランダムウォークするカルマン回帰、切片あり。監査候補 No.4）。
    q は係数ノイズの大きさ。観測ノイズ分散 R は学習 y の分散の半分に固定する。"""

    def __init__(self, q=1e-4):
        self.q = q

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xd = np.column_stack([np.ones(len(X)), X])
        d = Xd.shape[1]
        beta = np.zeros(d)
        P = np.eye(d) * 10.0
        R = max(float(np.var(y)) * 0.5, 1e-4)
        Q = np.eye(d) * self.q
        for t in range(len(y)):
            P = P + Q
            x = Xd[t]
            S = float(x @ P @ x) + R
            K = (P @ x) / S
            beta = beta + K * (y[t] - float(x @ beta))
            P = P - np.outer(K, x @ P)
        self.beta_ = beta
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        Xd = np.column_stack([np.ones(len(X)), X])
        return Xd @ self.beta_


class BiasCorrectedEN:
    """ElasticNet の予測に、学習期間内ウォークフォワード残差の指数減衰平均（半減期6か月）を
    バイアスとして加える逐次バイアス補正（監査候補 No.49）。残差は直近36か月・3か月ごとに再学習して作る。"""

    def __init__(self, alpha=0.01, l1_ratio=0.2, bias_halflife=6, wf_months=36, wf_refit=3):
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.bias_halflife, self.wf_months, self.wf_refit = bias_halflife, wf_months, wf_refit

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)
        start = max(24, n - self.wf_months)
        res = []
        inner = None
        for t in range(start, n):
            if inner is None or (t - start) % self.wf_refit == 0:
                inner = _enet_pipe(self.alpha, self.l1_ratio).fit(X[:t], y[:t])
            res.append(float(y[t] - inner.predict(X[t:t + 1])[0]))
        if res:
            ages = np.arange(len(res) - 1, -1, -1, dtype=float)
            w = 0.5 ** (ages / self.bias_halflife)
            self.bias_ = float(np.average(res, weights=w))
        else:
            self.bias_ = 0.0
        self.base_ = _enet_pipe(self.alpha, self.l1_ratio).fit(X, y)
        return self

    def predict(self, X):
        return self.base_.predict(X) + self.bias_


class EnsembleAvg:
    """事前固定の単純平均アンサンブル（監査候補 No.46）: ナイーブ（前月値）・ElasticNet・局所水準（q=0.1）の等重み平均。"""

    def __init__(self, alpha=0.01, l1_ratio=0.2):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.en_ = _enet_pipe(self.alpha, self.l1_ratio).fit(X, y)
        self.ll_ = LocalLevel(0.1).fit(X, y)
        self.last_ = float(y[-1])
        return self

    def predict(self, X):
        return (self.en_.predict(X) + self.ll_.level_ + self.last_) / 3.0

    def predict_ctx(self, X, ctx):
        # 監査第3弾・指摘2の修正: ナイーブ成分は学習時の最終値（self.last_）ではなく、
        # 予測時点の実際の前月値 ctx["y_prev"] を使う。engine.backtest が毎月渡す。
        return (self.en_.predict(X) + self.ll_.level_ + ctx["y_prev"]) / 3.0


class DeltaEN:
    """前月値からの変化分だけを学習する回帰（監査第3弾 No.01★）。
    目的変数を Δ_t = y_t − y_{t−1}（暦月ベース、前暦月の実績が学習行に含まれる場合のみ）に
    変えて ElasticNet で推定し、予測は y_prev + Δ̂ とする。前月値からの補正だけを学習するため、
    補正は ElasticNet の縮小で小さく保たれる。fit_indexed で学習行の暦月を受け取る。"""

    def __init__(self, alpha=0.01, l1_ratio=0.2):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        index = pd.DatetimeIndex(index)
        months = (index.year * 12 + index.month)
        keep = np.zeros(len(y), dtype=bool)
        keep[1:] = np.diff(months) == 1  # 前暦月が学習行にある行だけ Δ を作れる
        Xd, yd = X[keep], y[keep] - y[np.where(keep)[0] - 1]
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=float)[keep]
        self.en_ = _enet_pipe(self.alpha, self.l1_ratio)
        if w is None:
            self.en_.fit(Xd, yd)
        else:
            self.en_.fit(Xd, yd, m__sample_weight=w)
        self.last_ = float(y[-1])
        return self

    def fit(self, X, y, sample_weight=None):
        # 暦月情報がない場合のフォールバック: 行順の差分（学習行が月次で連続する前提）
        idx = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        return self.fit_indexed(X, y, idx, sample_weight=sample_weight)

    def predict(self, X):
        return self.last_ + self.en_.predict(X)

    def predict_ctx(self, X, ctx):
        return ctx["y_prev"] + self.en_.predict(X)


class ShrinkLongEN:
    """長期係数への縮小付き短期回帰（監査第3弾 No.02★）。
    同一スケーラ上で、長期 ElasticNet（全学習期間・重みなし）と短期 ElasticNet
    （時間減衰・半減期 short_halflife か月）を推定し、係数と切片を
    β = lam・β_long + (1−lam)・β_short とブレンドする。lam は DEV で選定する。"""

    def __init__(self, alpha=0.01, l1_ratio=0.2, lam=0.5, short_halflife=60):
        self.alpha, self.l1_ratio, self.lam = alpha, l1_ratio, lam
        self.short_halflife = short_halflife

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)
        self.sc_ = StandardScaler().fit(X)
        Xs = self.sc_.transform(X)
        en_long = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=8000).fit(Xs, y)
        ages = np.arange(n - 1, -1, -1, dtype=float)  # 学習行は月次: 行位置から月齢を近似
        w_short = 0.5 ** (ages / self.short_halflife)
        en_short = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=8000).fit(Xs, y, sample_weight=w_short)
        self.coef_ = self.lam * en_long.coef_ + (1.0 - self.lam) * en_short.coef_
        self.intercept_ = self.lam * en_long.intercept_ + (1.0 - self.lam) * en_short.intercept_
        return self

    def predict(self, X):
        return self.sc_.transform(np.asarray(X, dtype=float)) @ self.coef_ + self.intercept_


class SeasonalGasEN:
    """ガソリン感応度の季節変調つき ElasticNet（監査第3弾 No.46★）。
    lag_gas のエネルギー4列（ガソリン前月比・3か月平均、Brent前月比・3か月平均）に
    年周期の sin/cos との交互作用列を追加して推定する。感応度が季節で滑らかに変わる形。
    fit_indexed で学習行の暦月と列名を受け取り、predict_ctx で予測月の交互作用を作る。"""

    ENERGY_COLS = ("gasregw__mom", "gasregw__mom3", "dcoilbrenteu__mom", "dcoilbrenteu__mom3")

    def __init__(self, alpha=0.01, l1_ratio=0.2):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def _augment(self, X, s, c):
        X = np.asarray(X, dtype=float)
        if not self.eidx_:
            return X
        E = X[:, self.eidx_]
        return np.column_stack([X, E * s[:, None], E * c[:, None]])

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        names = list(feature_names or [])
        self.eidx_ = [names.index(col) for col in self.ENERGY_COLS if col in names]
        months = np.array([t.month for t in pd.DatetimeIndex(index)], dtype=float)
        s = np.sin(2 * np.pi * months / 12.0)
        c = np.cos(2 * np.pi * months / 12.0)
        Xa = self._augment(X, s, c)
        self.en_ = _enet_pipe(self.alpha, self.l1_ratio)
        if sample_weight is None:
            self.en_.fit(Xa, np.asarray(y, dtype=float))
        else:
            self.en_.fit(Xa, np.asarray(y, dtype=float), m__sample_weight=np.asarray(sample_weight, dtype=float))
        return self

    def fit(self, X, y, sample_weight=None):
        idx = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        return self.fit_indexed(X, y, idx, sample_weight=sample_weight, feature_names=None)

    def predict(self, X):
        # 月が不明な経路では交互作用を切る（engine は predict_ctx を使う）
        n = len(X)
        return self.en_.predict(self._augment(X, np.zeros(n), np.zeros(n)))

    def predict_ctx(self, X, ctx):
        m = float(ctx["month"])
        s = np.full(len(X), np.sin(2 * np.pi * m / 12.0))
        c = np.full(len(X), np.cos(2 * np.pi * m / 12.0))
        return self.en_.predict(self._augment(X, s, c))


# ---------- 第59弾: ボトムアップ型エンジン（2026-11-13、ユーザーの根本入れ替え指示） ----------
# CPIを4セル（食料・エネルギー・コア財・エネルギー除くサービス）に分け、セルごとに
# ElasticNet（時間減衰60か月・毎月再フィット）で前月比を予測し、実効ウエイトで集約する。
# ウエイトは origin 直前120か月の実績（セル前月比→総合）への sum-to-1・非負フィットで推定し、
# origin より前の月しか使わない（因果）。事前検証: 集約の再構成RMSEは、ウエイト漸化式で
# DEV期 0.069・2020年代 0.105 だったものが、直近120か月フィットでは 0.048・0.037。
# セル特徴量は data/panel_v3.parquet（cm_*・drv_*・path_*）と panel v2 のドライバー列を使う。
# path_* はエネルギーセルのみ: 週次ガソリン・日次Brentの対象月内の経路（CPI発表前に判明）。
_BU_CACHE = {}


def _bu_frames():
    if "panel" not in _BU_CACHE:
        panel, _ = load_panel()
        _BU_CACHE["panel"] = panel
        _BU_CACHE["v3"] = pd.read_parquet(os.path.join(BASE, "data", "panel_v3.parquet"))
    return _BU_CACHE["panel"], _BU_CACHE["v3"]


BU_CELLS = ("food", "energy", "goods", "serv")
BU_FEATURES_V3 = {
    "food": ["cm_food__lag1", "cm_food__lag2", "cm_food__avg3", "cm_food__avg6", "cm_food__avg12"],
    "energy": ["cm_energy__lag1", "cm_energy__lag2", "cm_energy__avg3", "cm_energy__avg6", "cm_energy__avg12"],
    "goods": ["cm_goods__lag1", "cm_goods__lag2", "cm_goods__avg3", "cm_goods__avg6", "cm_goods__avg12",
              "drv_usedcar__lag1", "drv_usedcar__avg3", "drv_usedcar__avg12",
              "drv_newcar__lag1", "drv_newcar__avg3", "drv_newcar__avg12"],
    "serv": ["cm_serv__lag1", "cm_serv__lag2", "cm_serv__avg3", "cm_serv__avg6", "cm_serv__avg12",
             "drv_shelter__lag1", "drv_shelter__avg3", "drv_shelter__avg12",
             "drv_rent__lag1", "drv_rent__avg3", "drv_rent__avg12",
             "drv_oer__lag1", "drv_oer__avg3", "drv_oer__avg12"],
}
BU_FEATURES_V2 = {
    "food": ["pwheamtusdm__mom", "pwheamtusdm__mom3", "pmaizmtusdm__mom", "pmaizmtusdm__mom3",
             "psoybusdm__mom", "psoybusdm__mom3"],
    "energy": ["gasregw__mom", "gasregw__mom3", "dcoilbrenteu__mom", "dcoilbrenteu__mom3",
               "dcoilwtico__mom", "dcoilwtico__mom3", "dhhngsp__mom", "dhhngsp__mom3"],
    "goods": ["ppiaco__mom", "ppiaco__mom3", "wpsfd49207__mom", "wpsfd49207__mom3"],
    "serv": ["csushpisa__mom", "csushpisa__mom3", "ces0500000003__mom", "ces0500000003__mom3"],
}
BU_PATH_FEATURES = ["path_gas_lw_mom", "path_gas_intra", "path_brent_eom_mom", "path_brent_intra"]


class BottomUpEN:
    """セル別ElasticNet(ew60)＋直近 share_window か月の実効ウエイトで集約するボトムアップ型。
    mode="persist" はセル予測を前月値そのままにする対照版（集約だけの効果を分離するため）。"""

    def __init__(self, alpha=0.01, l1_ratio=0.5, use_path=True, mode="en", share_window=120,
                 goods_manheim=False, halflife=60, goods_alpha_mult=1.0, serv_alpha_mult=1.0,
                 energy_alpha_mult=1.0):
        self.alpha, self.l1_ratio, self.use_path = alpha, l1_ratio, use_path
        self.mode, self.share_window = mode, share_window
        self.goods_manheim = goods_manheim
        self.halflife = halflife
        self.goods_alpha_mult = goods_alpha_mult
        self.serv_alpha_mult = serv_alpha_mult
        self.energy_alpha_mult = energy_alpha_mult

    def set_target(self, target_col):
        self.target_col_ = target_col

    def _cell_frame(self, cell):
        panel, v3 = _bu_frames()
        cols3 = list(BU_FEATURES_V3[cell]) + (BU_PATH_FEATURES if (cell == "energy" and self.use_path) else [])
        if cell == "goods" and self.goods_manheim:
            # 第60弾: Manheim中古車卸売指数（セル診断で paired t +3.22 の有意な改善を確認済み）
            cols3 = cols3 + ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]
        f = pd.DataFrame(index=v3.index)
        for c in cols3:
            f[c] = v3[c]
        for c in BU_FEATURES_V2[cell]:
            f[c] = panel[c]
        return f

    def _fit_shares(self, origin):
        from scipy.optimize import lsq_linear
        panel, v3 = _bu_frames()
        M = v3[[f"cm_{c}" for c in BU_CELLS]]
        hist = M.index[M.index < origin][-self.share_window:]
        A = M.loc[hist].values
        b = panel["y"].loc[hist].values
        ok = np.isfinite(A).all(axis=1) & np.isfinite(b)
        A, b = A[ok], b[ok]
        W = 50.0  # sum-to-1 を強く課すペナルティ行（パネルv3構築時と同じ）
        res = lsq_linear(np.vstack([A, W * np.ones((1, len(BU_CELLS)))]),
                         np.concatenate([b, [W]]), bounds=(0.0, 1.0))
        s = res.x / res.x.sum()
        return dict(zip(BU_CELLS, s))

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        panel, v3 = _bu_frames()
        origin = index.max() + pd.DateOffset(months=1)
        self.shares_ = self._fit_shares(origin)
        self.models_, self.means_ = {}, {}
        if self.mode == "persist":
            return self
        last = index.max()
        for cell in BU_CELLS:
            f = self._cell_frame(cell)
            d = f.loc[[t for t in index if t in f.index]].copy()
            d["tgt"] = v3[f"cm_{cell}"].loc[d.index]
            d = d[np.isfinite(d).all(axis=1)]
            age = np.array([(last.year - t.year) * 12 + (last.month - t.month) for t in d.index], dtype=float)
            w = 0.5 ** (age / float(self.halflife))
            mult = self.goods_alpha_mult if cell == "goods" else (self.serv_alpha_mult if cell == "serv" else (self.energy_alpha_mult if cell == "energy" else 1.0))
            pipe = _enet_pipe(self.alpha * mult, self.l1_ratio)
            pipe.fit(d.drop(columns=["tgt"]).values, d["tgt"].values, m__sample_weight=w)
            self.models_[cell] = pipe
            self.means_[cell] = d.drop(columns=["tgt"]).mean()
        return self

    def predict_ctx(self, X, ctx):
        panel, v3 = _bu_frames()
        o = ctx["origin"]
        mhat = {}
        for cell in BU_CELLS:
            if self.mode == "persist":
                mhat[cell] = float(v3[f"cm_{cell}"].shift(1).loc[o])
            else:
                row = self._cell_frame(cell).loc[[o]].fillna(self.means_[cell])
                mhat[cell] = float(self.models_[cell].predict(row.values)[0])
        s = self.shares_
        if getattr(self, "target_col_", "y") == "y_core":
            den = s["goods"] + s["serv"]
            return np.array([(s["goods"] * mhat["goods"] + s["serv"] * mhat["serv"]) / den])
        return np.array([sum(s[c] * mhat[c] for c in BU_CELLS)])


# ---------- 第72弾（2026-11-13 外部監査の推奨: 先行情報の追加と項目別の反応速度） ----------
# 推奨1: コア首位（変化分回帰）へ Manheim を直接追加。推奨2: コア財を中古車/新車/その他に分割。
# 推奨3: サービスを住居/住居以外に分け半減期を変える。推奨4: 先行指標が大きく動いた月だけ反応を強めるゲート。
# 特徴量セット lag_gas_mh は panel v2 の列としては lag_gas と同一で、Manheim 3列は
# BottomUpEN と同様にモデル内部で panel_v3 から origin 時点の行を引いて追加する。
MH_COLS = ["gd_manheim__mom1", "gd_manheim__mom2", "gd_manheim__avg3"]


def _mh_values(index):
    _, v3 = _bu_frames()
    return v3[MH_COLS].reindex(pd.DatetimeIndex(index))


class _MHAug:
    """Manheim 3列（gd_manheim__mom1/mom2/avg3、参照月 t-1 基準で origin に間に合う）を
    X に内部追加する共通処理。学習時は train_index で引き当て、欠測は学習行の平均で埋める。"""

    def _aug_fit(self, X, index):
        M = _mh_values(index)
        self.mh_means_ = M.mean()
        return np.column_stack([np.asarray(X, dtype=float), M.fillna(self.mh_means_).values])

    def _aug_pred(self, X, origin):
        X = np.asarray(X, dtype=float)
        row = _mh_values([origin]).iloc[0].values.astype(float)
        vals = np.where(np.isfinite(row), row, self.mh_means_.values.astype(float))
        return np.column_stack([X, np.tile(vals, (len(X), 1))])

    def _aug_means(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([X, np.tile(self.mh_means_.values.astype(float), (len(X), 1))])


class DeltaENMH(_MHAug, DeltaEN):
    """推奨1の本命: 変化分回帰（EXP-0194 と同じ学習方式）に Manheim を直接追加した版。"""

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        return DeltaEN.fit_indexed(self, self._aug_fit(X, index), y, index,
                                   sample_weight=sample_weight, feature_names=feature_names)

    def predict_ctx(self, X, ctx):
        return DeltaEN.predict_ctx(self, self._aug_pred(X, ctx["origin"]), ctx)

    def predict(self, X):
        return DeltaEN.predict(self, self._aug_means(X))


class EnetMH(_MHAug):
    """推奨1の対照: 水準型 ElasticNet（EXP-0180 系）に Manheim を追加した版。"""

    def __init__(self, alpha=0.01, l1_ratio=0.5):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        Xa = self._aug_fit(X, index)
        self.en_ = _enet_pipe(self.alpha, self.l1_ratio)
        yv = np.asarray(y, dtype=float)
        if sample_weight is None:
            self.en_.fit(Xa, yv)
        else:
            self.en_.fit(Xa, yv, m__sample_weight=np.asarray(sample_weight, dtype=float))
        return self

    def fit(self, X, y, sample_weight=None):
        idx = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        return self.fit_indexed(X, y, idx, sample_weight=sample_weight)

    def predict_ctx(self, X, ctx):
        return self.en_.predict(self._aug_pred(X, ctx["origin"]))

    def predict(self, X):
        return self.en_.predict(self._aug_means(X))


class GateDeltaEN:
    """推奨4: 基本は半減期60か月の変化分回帰。Manheim 前月比の絶対値が theta（%/月）以上の月だけ、
    半減期24か月の高速型の予測へ gamma の重みで寄せる。ゲート条件は origin 時点で観測できる
    公表済み指標だけから作る（当月CPIが急変したかでは切り替えない＝先読みなし）。"""

    def __init__(self, alpha=0.01, l1_ratio=0.5, theta=2.0, gamma=0.5):
        self.alpha, self.l1_ratio, self.theta, self.gamma = alpha, l1_ratio, theta, gamma

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        index = pd.DatetimeIndex(index)
        self.slow_ = DeltaEN(self.alpha, self.l1_ratio)
        self.slow_.fit_indexed(X, y, index, sample_weight=sample_weight)
        last = index.max()
        age = np.array([(last.year - t.year) * 12 + (last.month - t.month) for t in index], dtype=float)
        self.fast_ = DeltaEN(self.alpha, self.l1_ratio)
        self.fast_.fit_indexed(X, y, index, sample_weight=0.5 ** (age / 24.0))
        return self

    def fit(self, X, y, sample_weight=None):
        idx = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        return self.fit_indexed(X, y, idx, sample_weight=sample_weight)

    def predict_ctx(self, X, ctx):
        base = self.slow_.predict_ctx(X, ctx)
        try:
            mh1 = float(_mh_values([ctx["origin"]])["gd_manheim__mom1"].iloc[0])
        except Exception:
            mh1 = float("nan")
        if np.isfinite(mh1) and abs(mh1) >= self.theta:
            fast = self.fast_.predict_ctx(X, ctx)
            return base + self.gamma * (fast - base)
        return base

    def predict(self, X):
        return self.slow_.predict(X)


class GateEnetMH:
    """第76弾（監査第5弾の推奨2）: EXP-0239（水準型＋Manheim入力）の条件付き高速化。
    低速型（半減期60か月の重み＝戦略側の sample_weight）と高速型（半減期24か月）はどちらも
    EnetMH で Manheim を入力として含む。origin の Manheim 前月比がゲート条件を満たす月だけ
    高速型へ gamma で寄せる。gate_mode="abs": |mh1|>=theta。"rev": それに加えて
    直前月との符号反転（方向転換）を要求する。0243（変化分型・Manheim非入力）との違いは
    ベースが 0239 と同一であること。"""

    def __init__(self, alpha=0.01, l1_ratio=0.5, theta=2.0, gamma=0.5, gate_mode="abs"):
        self.alpha, self.l1_ratio, self.theta, self.gamma = alpha, l1_ratio, theta, gamma
        self.gate_mode = gate_mode

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        index = pd.DatetimeIndex(index)
        self.slow_ = EnetMH(self.alpha, self.l1_ratio)
        self.slow_.fit_indexed(X, y, index, sample_weight=sample_weight)
        last = index.max()
        age = np.array([(last.year - t.year) * 12 + (last.month - t.month) for t in index], dtype=float)
        self.fast_ = EnetMH(self.alpha, self.l1_ratio)
        self.fast_.fit_indexed(X, y, index, sample_weight=0.5 ** (age / 24.0))
        return self

    def fit(self, X, y, sample_weight=None):
        idx = pd.date_range("2000-01-01", periods=len(y), freq="MS")
        return self.fit_indexed(X, y, idx, sample_weight=sample_weight)

    def predict_ctx(self, X, ctx):
        base = self.slow_.predict_ctx(X, ctx)
        try:
            row = _mh_values([ctx["origin"]]).iloc[0]
            mh1, mh2 = float(row["gd_manheim__mom1"]), float(row["gd_manheim__mom2"])
        except Exception:
            mh1 = mh2 = float("nan")
        fire = np.isfinite(mh1) and abs(mh1) >= self.theta
        if fire and self.gate_mode == "rev":
            fire = np.isfinite(mh2) and mh1 * mh2 < 0
        if fire:
            fast = self.fast_.predict_ctx(X, ctx)
            return base + self.gamma * (fast - base)
        return base

    def predict(self, X):
        return self.slow_.predict(X)


def _dist_values(index):
    """第76弾（監査第5弾の推奨3）: Manheim→中古車CPI の転嫁の遅れを表す特徴量（origin t 行）。
    参照月系列 M(m)=Manheim前月比、B(m)=中古車CPI前月比はどちらも lag1 列を1か月戻して復元し、
    origin t では参照月 t-1 以前だけを使う（因果）。
    blk は 2か月ブロック平均（隣接ラグ係数の暴れを抑える平滑化）、gap は直近3/6か月の
    「卸売の累積変化 − CPIの累積変化」＝未反映分。"""
    _, v3 = _bu_frames()
    M = v3["gd_manheim__mom1"].shift(-1)
    B = v3["drv_usedcar__lag1"].shift(-1)
    D = M - B
    out = pd.DataFrame(index=v3.index)
    out["mh_blk12"] = (M.shift(1) + M.shift(2)) / 2.0
    out["mh_blk34"] = (M.shift(3) + M.shift(4)) / 2.0
    out["mh_blk56"] = (M.shift(5) + M.shift(6)) / 2.0
    out["mh_gap3"] = D.shift(1).rolling(3).sum()
    out["mh_gap6"] = D.shift(1).rolling(6).sum()
    return out.reindex(pd.DatetimeIndex(index))


DIST_COLS = ["mh_blk12", "mh_blk34", "mh_blk56", "mh_gap3", "mh_gap6"]


class EnetMHDist(EnetMH):
    """第76弾（監査第5弾の推奨3）: EXP-0239 に Manheim の分布ラグ（ブロック平均）と
    未反映ギャップ（gap3/gap6）を追加。0239 では Manheim 3特徴量の寄与が相殺していた
    （2021-04 で合計 +0.005pt）ため、ラグ構造と累積差を明示的に与える。"""

    def _aug_fit(self, X, index):
        Xa = super()._aug_fit(X, index)
        D = _dist_values(index)
        self.dist_means_ = D.mean()
        return np.column_stack([Xa, D.fillna(self.dist_means_).values])

    def _aug_pred(self, X, origin):
        Xa = super()._aug_pred(X, origin)
        row = _dist_values([origin]).iloc[0].values.astype(float)
        vals = np.where(np.isfinite(row), row, self.dist_means_.values.astype(float))
        return np.column_stack([Xa, np.tile(vals, (len(Xa), 1))])

    def _aug_means(self, X):
        Xa = super()._aug_means(X)
        return np.column_stack([Xa, np.tile(self.dist_means_.values.astype(float), (len(Xa), 1))])


class BottomUpSplitEN(BottomUpEN):
    """推奨2・3: セル内部を分割し、項目ごとに先行指標と反応速度を変えるボトムアップ。
    - goods 分割: 中古車（Manheim 主導の専用モデル）／新車（PPI新車も使用）／その他（残差）を、
      直近 share_window か月の実効ウエイト（origin 未満のみ、因果）で内部集約して goods セルに戻す。
    - serv 分割: 住居（半減期 shelter_halflife の長期記憶）／住居以外（同 nonshelter_halflife）を同様に集約。
    サブセルの目標系列は panel_v3 の drv_* の lag1 列を1か月戻して復元する（参照月ベースで
    FRED 原系列の前月比と一致することを 2021-04 の +8.44 で確認済み）。
    残差セルは「集約系列 − ウエイト×分割系列 − 定数」をウエイト残りで割った系列として定義する。
    サブモデルの alpha は親セルの alpha そのまま（mult は掛けない）。"""

    def __init__(self, *args, split_goods=False, split_serv=False,
                 shelter_halflife=120, nonshelter_halflife=36, **kw):
        super().__init__(*args, **kw)
        self.split_goods, self.split_serv = split_goods, split_serv
        self.shelter_halflife, self.nonshelter_halflife = shelter_halflife, nonshelter_halflife

    @staticmethod
    def _base_from_lag1(v3, col):
        return v3[col].shift(-1)  # lag1 列を1か月戻すと参照月の前月比そのもの

    def _split_weights(self, origin, agg, subs):
        from scipy.optimize import lsq_linear
        df = pd.DataFrame({"agg": agg}).join(subs)
        hist = df.index[df.index < origin][-self.share_window:]
        d = df.loc[hist].dropna()
        A = np.column_stack([d[s].values for s in subs.columns] + [np.ones(len(d))])
        res = lsq_linear(A, d["agg"].values,
                         bounds=([0.0] * len(subs.columns) + [-np.inf],
                                 [0.8] * len(subs.columns) + [np.inf]))
        return dict(zip(subs.columns, res.x[:-1])), float(res.x[-1])

    def _fit_en(self, frame, target, index, halflife):
        d = frame.loc[[t for t in index if t in frame.index]].copy()
        d["tgt"] = target.loc[d.index]
        d = d[np.isfinite(d).all(axis=1)]
        last = index.max()
        age = np.array([(last.year - t.year) * 12 + (last.month - t.month) for t in d.index], dtype=float)
        w = 0.5 ** (age / float(halflife))
        pipe = _enet_pipe(self.alpha, self.l1_ratio)
        pipe.fit(d.drop(columns=["tgt"]).values, d["tgt"].values, m__sample_weight=w)
        return pipe, d.drop(columns=["tgt"]).mean()

    @staticmethod
    def _pred_en(model_means, frame, origin):
        pipe, means = model_means
        row = frame.loc[[origin]].fillna(means)
        return float(pipe.predict(row.values)[0])

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        super().fit_indexed(X, y, index, sample_weight=sample_weight, feature_names=feature_names)
        panel, v3 = _bu_frames()
        origin = index.max() + pd.DateOffset(months=1)
        self.sub_ = {}
        if self.split_goods:
            used = self._base_from_lag1(v3, "drv_usedcar__lag1").rename("used")
            new = self._base_from_lag1(v3, "drv_newcar__lag1").rename("new")
            w, c = self._split_weights(origin, v3["cm_goods"], pd.DataFrame({"used": used, "new": new}))
            wo = max(1.0 - w["used"] - w["new"], 0.05)
            other = (v3["cm_goods"] - w["used"] * used - w["new"] * new - c) / wo
            f_used = pd.DataFrame(index=v3.index)
            for col in ("drv_usedcar__lag1", "drv_usedcar__avg3", "drv_usedcar__avg12") + tuple(MH_COLS):
                f_used[col] = v3[col]
            f_new = pd.DataFrame(index=v3.index)
            for col in ("drv_newcar__lag1", "drv_newcar__avg3", "drv_newcar__avg12"):
                f_new[col] = v3[col]
            for col in ("gd_ppicars__mom1", "gd_ppicars__avg3"):
                f_new[col] = v3[col]  # 必須列: 無ければ KeyError（監査第5弾: 旧名 wpu141105 の silent skip を修正）
            self.sub_["goods"] = {
                "w": {**w, "other": wo}, "c": c,
                "used": self._fit_en(f_used, used, index, self.halflife),
                "new": self._fit_en(f_new, new, index, self.halflife),
                "other": self._fit_en(self._cell_frame("goods"), other, index, self.halflife),
                "f_used": f_used, "f_new": f_new,
            }
        if self.split_serv:
            shel = self._base_from_lag1(v3, "drv_shelter__lag1").rename("shelter")
            w, c = self._split_weights(origin, v3["cm_serv"], pd.DataFrame({"shelter": shel}))
            wns = max(1.0 - w["shelter"], 0.05)
            nons = (v3["cm_serv"] - w["shelter"] * shel - c) / wns
            f_serv = self._cell_frame("serv")
            self.sub_["serv"] = {
                "w": {"shelter": w["shelter"], "nonshelter": wns}, "c": c,
                "shelter": self._fit_en(f_serv, shel, index, self.shelter_halflife),
                "nonshelter": self._fit_en(f_serv, nons, index, self.nonshelter_halflife),
            }
        return self

    def predict_ctx(self, X, ctx):
        panel, v3 = _bu_frames()
        o = ctx["origin"]
        mhat = {}
        for cell in BU_CELLS:
            if self.mode == "persist":
                mhat[cell] = float(v3[f"cm_{cell}"].shift(1).loc[o])
            elif cell == "goods" and self.split_goods and "goods" in self.sub_:
                g = self.sub_["goods"]
                pu = self._pred_en(g["used"], g["f_used"], o)
                pn = self._pred_en(g["new"], g["f_new"], o)
                po = self._pred_en(g["other"], self._cell_frame("goods"), o)
                mhat[cell] = g["w"]["used"] * pu + g["w"]["new"] * pn + g["w"]["other"] * po + g["c"]
            elif cell == "serv" and self.split_serv and "serv" in self.sub_:
                sv = self.sub_["serv"]
                f_serv = self._cell_frame("serv")
                ps = self._pred_en(sv["shelter"], f_serv, o)
                pn = self._pred_en(sv["nonshelter"], f_serv, o)
                mhat[cell] = sv["w"]["shelter"] * ps + sv["w"]["nonshelter"] * pn + sv["c"]
            else:
                row = self._cell_frame(cell).loc[[o]].fillna(self.means_[cell])
                mhat[cell] = float(self.models_[cell].predict(row.values)[0])
        s = self.shares_
        if getattr(self, "target_col_", "y") == "y_core":
            den = s["goods"] + s["serv"]
            return np.array([(s["goods"] * mhat["goods"] + s["serv"] * mhat["serv"]) / den])
        return np.array([sum(s[c] * mhat[c] for c in BU_CELLS)])


# ---------- 第93弾（2026-11-13 監査第6弾・手順4: エネルギーセルの分割） ----------
class BottomUpSplitEEN(BottomUpSplitEN):
    """EXP-0216 系（ga 緩和つきボトムアップ）のエネルギーセルだけを、財（CUSR0000SACE、
    ガソリン・燃料油等。ドライバーは自セルのラグ＋ガソリン/原油の月次変化）と
    サービス（CUSR0000SEHF、電気・都市ガス。ドライバーは自セルのラグ＋天然ガス価格）に
    分割する版。他セル（食料・コア財・サービス）と集約方法は親クラスと同一に固定し、
    エネルギー分割の効果だけを測る。内部ウエイトは goods/serv 分割と同じ
    直近 share_window か月の制約付き最小二乗（origin 未満のみ、因果）。"""

    def __init__(self, *args, **kw):
        kw["split_goods"] = False
        kw["split_serv"] = False
        super().__init__(*args, **kw)

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        super().fit_indexed(X, y, index, sample_weight=sample_weight, feature_names=feature_names)
        panel, v3 = _bu_frames()
        origin = index.max() + pd.DateOffset(months=1)
        ecomm = v3["cm_ecomm"].rename("ecomm")
        w, c = self._split_weights(origin, v3["cm_energy"], pd.DataFrame({"ecomm": ecomm}))
        wes = max(1.0 - w["ecomm"], 0.05)
        eserv = (v3["cm_energy"] - w["ecomm"] * ecomm - c) / wes
        f_ecomm = pd.DataFrame(index=v3.index)
        for col in ("cm_ecomm__lag1", "cm_ecomm__lag2", "cm_ecomm__avg3", "cm_ecomm__avg6", "cm_ecomm__avg12"):
            f_ecomm[col] = v3[col]
        for col in ("gasregw__mom", "gasregw__mom3", "dcoilbrenteu__mom", "dcoilbrenteu__mom3",
                    "dcoilwtico__mom", "dcoilwtico__mom3"):
            f_ecomm[col] = panel[col]
        f_eserv = pd.DataFrame(index=v3.index)
        for col in ("cm_eserv__lag1", "cm_eserv__lag2", "cm_eserv__avg3", "cm_eserv__avg6", "cm_eserv__avg12"):
            f_eserv[col] = v3[col]
        for col in ("dhhngsp__mom", "dhhngsp__mom3"):
            f_eserv[col] = panel[col]
        self.sub_["energy"] = {
            "w": {"ecomm": w["ecomm"], "eserv": wes}, "c": c,
            "ecomm": self._fit_en(f_ecomm, ecomm, index, self.halflife),
            "eserv": self._fit_en(f_eserv, eserv, index, self.halflife),
            "f_ecomm": f_ecomm, "f_eserv": f_eserv,
        }
        return self

    def predict_ctx(self, X, ctx):
        panel, v3 = _bu_frames()
        o = ctx["origin"]
        mhat = {}
        for cell in BU_CELLS:
            if self.mode == "persist":
                mhat[cell] = float(v3[f"cm_{cell}"].shift(1).loc[o])
            elif cell == "energy" and "energy" in self.sub_:
                e = self.sub_["energy"]
                pe = self._pred_en(e["ecomm"], e["f_ecomm"], o)
                ps = self._pred_en(e["eserv"], e["f_eserv"], o)
                mhat[cell] = e["w"]["ecomm"] * pe + e["w"]["eserv"] * ps + e["c"]
            else:
                row = self._cell_frame(cell).loc[[o]].fillna(self.means_[cell])
                mhat[cell] = float(self.models_[cell].predict(row.values)[0])
        s = self.shares_
        if getattr(self, "target_col_", "y") == "y_core":
            den = s["goods"] + s["serv"]
            return np.array([(s["goods"] * mhat["goods"] + s["serv"] * mhat["serv"]) / den])
        return np.array([sum(s[c] * mhat[c] for c in BU_CELLS)])


# ---------- 第95弾（2026-11-13 監査第6弾・手順2: 個別条件を維持した 0239+0322 平均） ----------
class EnsOwnMH:
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0322 系（水準型+Manheim、real_lag）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    旧 EnsDirectBU との違い: 構成モデルへ同一の (alpha, l1) を渡さず、直接型の学習条件も
    単体実験と同一に保つ（監査第6弾の指摘への対応）。パラメータは修正済みパネルでの
    基準再計算 EXP-0332（0239系）・EXP-0333（0322系）の DEV 選定値を事前固定として使う:
    総合 a=(0.03, 0.5) b=(0.03, 0.8)、コア a=(0.003, 0.5) b=(0.03, 0.2)。混合比率は探索しない。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.03, "b_l1_c": 0.2, "w": 0.5}

    def __init__(self, spec=None):
        self.spec = dict(spec) if spec else dict(self.SPEC)
        self.w = float(self.spec.get("w", 0.5))

    def set_target(self, target_col):
        self.target_col_ = target_col

    def _params(self):
        suf = "h" if getattr(self, "target_col_", "y") == "y" else "c"
        s = self.spec
        return (s[f"a_alpha_{suf}"], s[f"a_l1_{suf}"]), (s[f"b_alpha_{suf}"], s[f"b_l1_{suf}"])

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        names = list(feature_names)
        pos = {n: i for i, n in enumerate(names)}
        fa = features_for("lag_gas")
        fb = features_for(getattr(self, "b_set", "real_lag"))
        self.ia_ = [pos[n] for n in fa]
        self.ib_ = [pos[n] for n in fb]
        (aa, al), (ba, bl) = self._params()
        Xa = np.asarray(X, dtype=float)[:, self.ia_]
        Xb = np.asarray(X, dtype=float)[:, self.ib_]
        self.a_ = EnetMH(alpha=aa, l1_ratio=al).fit_indexed(Xa, y, index, sample_weight=sample_weight, feature_names=fa)
        self.b_ = EnetMH(alpha=ba, l1_ratio=bl).fit_indexed(Xb, y, index, sample_weight=sample_weight, feature_names=fb)
        return self

    def predict_ctx(self, X, ctx):
        X = np.asarray(X, dtype=float)
        pa = float(np.asarray(self.a_.predict_ctx(X[:, self.ia_], ctx)).ravel()[0])
        pb = float(np.asarray(self.b_.predict_ctx(X[:, self.ib_], ctx)).ravel()[0])
        return np.array([self.w * pa + (1.0 - self.w) * pb])

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return self.w * self.a_.predict(X[:, self.ia_]) + (1.0 - self.w) * self.b_.predict(X[:, self.ib_])


# ---------- 第97弾（2026-11-13、0239系＋0340系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaims(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0340 の
    DEV 選定値（総合 (0.03, 0.8)、コア (0.01, 0.5)）を事前固定として使う。混合比率は探索しない。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "w": 0.5}
    b_set = "real_lag_claims"


# ---------- 第98弾（2026-11-13、0239系＋0342系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsSlow(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0342 系（水準型+Manheim、slow_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0342 の
    DEV 選定値（総合 (0.03, 0.8)、コア (0.01, 0.5)）を事前固定として使う。混合比率は探索しない。
    0342 の DEV 選定値は 0340 の値と同一（総合 (0.03, 0.8)、コア (0.01, 0.5)）のため
    SPEC は EnsOwnMHClaims と同一で、b_set だけが slow_lag_claims に変わる。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "w": 0.5}
    b_set = "slow_lag_claims"


# ---------- 第101弾（2026-11-13、0239系＋0351系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsExp(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0351 系（水準型+Manheim、expectations_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0351 の
    DEV 選定値（総合 (0.01, 0.5)、コア (0.01, 0.8)）を事前固定として使う。混合比率は探索しない。
    0351系は単体コア 0.1371 で claims 付き単体の中では 0239系に次ぐ強さのため、0343・0346 と
    同じ流儀で弱い側を置き換えた切り分け。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.01, "b_l1_h": 0.5,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "w": 0.5}
    b_set = "expectations_lag_claims"


# ---------- 第102弾（2026-11-13、0239系＋0355系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsMkt(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0355 系（水準型+Manheim、market_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0355 の
    DEV 選定値（総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率は探索しない。
    0355系は単体コア 0.1408 で claims 付き単体では 0351系（0.1371）に次ぐ強さのため、0343・0346・
    0353 と同じ流儀で弱い側を置き換えた切り分け。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "w": 0.5}
    b_set = "market_lag_claims"


# ---------- 第103弾（2026-11-13、0239系＋0350系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsNoenergy(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0350 系（水準型+Manheim、noenergy_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0350 の
    DEV 選定値（総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率は探索しない。
    0350系は単体コア 0.1423 で claims 付き単体では 0351系（0.1371）・0355系（0.1408）に次ぐ強さのため、0343・0346・
    0353・0358 と同じ流儀で弱い側を置き換えた切り分け。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "w": 0.5}
    b_set = "noenergy_lag_claims"


# ---------- 第103弾（2026-11-13、0239系＋0354系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsGoods(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0354 系（水準型+Manheim、goods_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0354 の
    DEV 選定値（総合 (0.03, 0.5)、コア (0.003, 0.8)）を事前固定として使う。混合比率は探索しない。
    0354系は単体コア 0.1514 で claims 付き単体の中では中位だが、総合 OOS 0.1683 は claims 付き単体で
    0357系（0.1663）に次ぐ強さのため、コアだけでなく総合側の切り分けとしても測る。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.5,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.003, "b_l1_c": 0.8, "w": 0.5}
    b_set = "goods_lag_claims"


# ---------- 第103弾（2026-11-13、0239系＋0357系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsEnergy(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0357 系（水準型+Manheim、energy_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0357 の
    DEV 選定値（総合 (0.03, 0.5)、コア (0.003, 0.5)）を事前固定として使う。混合比率は探索しない。
    0357系は単体総合 OOS 0.1663 で claims 付き単体では最強、コアは 0.1577 と中位のため、総合側の
    切り分けとして測る。エネルギーセットはガソリン・ブレントの速い価格が中心で、a 側（lag_gas）と
    特徴量が重なるため誤差相関が高い可能性があり、相殺が弱まる留保がある。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.5,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.003, "b_l1_c": 0.5, "w": 0.5}
    b_set = "energy_lag_claims"


# ---------- 第104弾（2026-11-13、0239系＋0356系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsPpi(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0356 系（水準型+Manheim、ppi_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0356 の
    DEV 選定値（総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率は探索しない。
    0356系は単体コア 0.1629 で claims 付き単体の中では最も弱く第103弾では見送ったが、
    2者アンサンブルの格子を全 claims 単体で完結させるための切り分け。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.003, "b_l1_c": 0.5, "w": 0.5}
    b_set = "ppi_lag_claims"


# ---------- 第105弾（2026-11-13、0239系＋0362系の条件維持 50:50 アンサンブル） ----------
class EnsOwnMHClaimsAll(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0362 系（水準型+Manheim、all_lag_claims）の
    予測だけを 50:50 で平均するアンサンブル。各構成モデルは自前の特徴量セット・自前の
    DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習をそのまま維持する。
    a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、b は EXP-0362 の
    DEV 選定値（総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率は探索しない。
    0362系は claims 転移の最後の1件（全指標）で、単体コア 0.1436・総合 0.1759 の候補。
    2者アンサンブルの格子を全 claims 単体で完結させるための切り分け。
    留保: all_lag_claims は期待系列を含むため和集合では a 側の学習行が減る（学習行だけが
    和集合の可用性で決まる）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "w": 0.5}
    b_set = "all_lag_claims"


# ---------- 第99弾（2026-11-13、0239系＋0340系＋0342系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3Way(EnsOwnMH):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0342 系（水準型+Manheim、slow_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値、c は EXP-0342 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)。b と同一）を
    事前固定として使う。混合比率の探索はしない。"""

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.01, "c_l1_c": 0.5}
    b_set = "real_lag_claims"
    c_set = "slow_lag_claims"

    def __init__(self, spec=None):
        super().__init__(spec)
        # 第100弾: a（0239系）の重み w_a。既定 1/3 で等重み版と同一。w_a=0.5 なら弱い側は各 0.25。
        self.wa = float(self.spec.get("w_a", 1.0 / 3.0))

    def _params3(self):
        suf = "h" if getattr(self, "target_col_", "y") == "y" else "c"
        s = self.spec
        return ((s[f"a_alpha_{suf}"], s[f"a_l1_{suf}"]),
                (s[f"b_alpha_{suf}"], s[f"b_l1_{suf}"]),
                (s[f"c_alpha_{suf}"], s[f"c_l1_{suf}"]))

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        names = list(feature_names)
        pos = {n: i for i, n in enumerate(names)}
        fa = features_for("lag_gas")
        fb = features_for(getattr(self, "b_set", "real_lag"))
        fc = features_for(getattr(self, "c_set", "slow_lag_claims"))
        self.ia_ = [pos[n] for n in fa]
        self.ib_ = [pos[n] for n in fb]
        self.ic_ = [pos[n] for n in fc]
        (aa, al), (ba, bl), (ca, cl) = self._params3()
        Xa = np.asarray(X, dtype=float)[:, self.ia_]
        Xb = np.asarray(X, dtype=float)[:, self.ib_]
        Xc = np.asarray(X, dtype=float)[:, self.ic_]
        self.a_ = EnetMH(alpha=aa, l1_ratio=al).fit_indexed(Xa, y, index, sample_weight=sample_weight, feature_names=fa)
        self.b_ = EnetMH(alpha=ba, l1_ratio=bl).fit_indexed(Xb, y, index, sample_weight=sample_weight, feature_names=fb)
        self.c_ = EnetMH(alpha=ca, l1_ratio=cl).fit_indexed(Xc, y, index, sample_weight=sample_weight, feature_names=fc)
        return self

    def predict_ctx(self, X, ctx):
        X = np.asarray(X, dtype=float)
        pa = float(np.asarray(self.a_.predict_ctx(X[:, self.ia_], ctx)).ravel()[0])
        pb = float(np.asarray(self.b_.predict_ctx(X[:, self.ib_], ctx)).ravel()[0])
        pc = float(np.asarray(self.c_.predict_ctx(X[:, self.ic_], ctx)).ravel()[0])
        wb = (1.0 - self.wa) / 2.0
        return np.array([self.wa * pa + wb * pb + wb * pc])

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        wb = (1.0 - self.wa) / 2.0
        return self.wa * self.a_.predict(X[:, self.ia_]) + wb * self.b_.predict(X[:, self.ib_]) + wb * self.c_.predict(X[:, self.ic_])


# ---------- 第104弾（2026-11-13、0239系＋0351系＋0355系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayExpMkt(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0351 系（水準型+Manheim、expectations_lag_claims）と
    EXP-0355 系（水準型+Manheim、market_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0351 の値（総合 (0.01, 0.5)、コア (0.01, 0.8)）、c は EXP-0355 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0351系（コア 0.1371）と 0355系（コア 0.1408）は claims 付き単体の最強2件で、2者平均では
    0353（コア 0.1374）・0358（コア 0.1390）といずれも 0343（0.1318）に届かなかったため、
    強い弱い側2系統を両方入れた 3者平均が 0343 を上回るかの切り分け。和集合は
    lag_gas_market_claims と同一（expectations_lag_claims ⊂ market_lag_claims のため）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.01, "b_l1_h": 0.5, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "expectations_lag_claims"
    c_set = "market_lag_claims"


# ---------- 第106弾（2026-11-13、0239系＋0351系＋0362系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayExpAll(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0351 系（水準型+Manheim、expectations_lag_claims）と
    EXP-0362 系（水準型+Manheim、all_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0351 の値（総合 (0.01, 0.5)、コア (0.01, 0.8)）、c は EXP-0362 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0351系（コア 0.1371）と 0362系（コア 0.1436）は claims 付き単体の最強・3番手で、2者平均では
    0353（コア 0.1374）・0365（コア 0.1372）といずれも 0343（0.1318）に届かなかったため、
    強い弱い側2系統を両方入れた 3者平均が 0343 を上回るかの切り分け。和集合は
    lag_gas_all_claims と同一（expectations_lag_claims ⊂ all_lag_claims、lag_gas ⊂ all_lag_claims のため）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.01, "b_l1_h": 0.5, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "expectations_lag_claims"
    c_set = "all_lag_claims"


# ---------- 第107弾（2026-11-13、0239系＋0355系＋0362系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayMktAll(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0355 系（水準型+Manheim、market_lag_claims）と
    EXP-0362 系（水準型+Manheim、all_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0355 の値（総合 (0.03, 0.8)、コア (0.01, 0.8)）、c は EXP-0362 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0355系（コア 0.1408）と 0362系（コア 0.1436）は claims 付き単体の2番手・3番手で、2者平均では
    0358（コア 0.1390）・0365（コア 0.1372）といずれも 0343（0.1318）に届かなかったため、
    強い弱い側2系統を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0370（0239+0351+0362、
    コア 0.1354）で弱い側を 0351系から 0355系に置き換えたもの。和集合は
    lag_gas_all_claims と同一（market_lag_claims ⊂ all_lag_claims、lag_gas ⊂ all_lag_claims のため）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "market_lag_claims"
    c_set = "all_lag_claims"


# ---------- 第108弾（2026-11-13、0239系＋0350系＋0362系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayNoenergyAll(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0350 系（水準型+Manheim、noenergy_lag_claims）と
    EXP-0362 系（水準型+Manheim、all_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0350 の値（総合 (0.03, 0.8)、コア (0.01, 0.8)）、c は EXP-0362 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0350系（コア 0.1423）と 0362系（コア 0.1436）は claims 付き単体の4番手・3番手で、2者平均では
    0359（コア 0.1364）・0365（コア 0.1372）といずれも 0343（0.1318）に届かなかったため、
    強い弱い側2系統を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0370（0239+0351+0362、
    コア 0.1354）で弱い側を 0351系から 0350系に置き換えたもの。和集合は
    lag_gas_all_claims と同一（noenergy_lag_claims ⊂ all_lag_claims、lag_gas ⊂ all_lag_claims のため）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "noenergy_lag_claims"
    c_set = "all_lag_claims"


# ---------- 第109弾（2026-11-13、0239系＋0340系＋0351系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealExp(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0351 系（水準型+Manheim、expectations_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0351 の値
    （総合 (0.01, 0.5)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0351系（コア 0.1371）は claims 付き単体の最強。2者平均では
    0343（コア 0.1318）・0353（コア 0.1374）といずれも首位に届かなかったため、首位の弱い側と
    最強の弱い側を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0349（0239+0340+0342、
    コア 0.1355）で弱い側を 0342系から 0351系に置き換えたもの。和集合は
    lag_gas_real_expectations_claims（lag_gas ∪ real_lag_claims ∪ expectations_lag_claims）。
    期待系列を含むため和集合では a 側の学習行が減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.01, "c_l1_h": 0.5,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "real_lag_claims"
    c_set = "expectations_lag_claims"


# ---------- 第110弾（2026-11-13、0239系＋0340系＋0355系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealMkt(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0355 系（水準型+Manheim、market_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0355 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0355系（コア 0.1408）は claims 付き単体の2番手。2者平均では
    0343（コア 0.1318）・0358（コア 0.1390）といずれも首位に届かなかったため、首位の弱い側と
    2番手の弱い側を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0379（0239+0340+0351、
    コア 0.1318 で首位タイ）で弱い側を 0351系から 0355系に置き換えたもの。和集合は
    lag_gas_real_market_claims（lag_gas ∪ real_lag_claims ∪ market_lag_claims）。
    市場セットは期待系列を含むため和集合では a 側の学習行が減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "real_lag_claims"
    c_set = "market_lag_claims"


# ---------- 第111弾（2026-11-13、0239系＋0340系＋0357系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealEnergy(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0357 系（水準型+Manheim、energy_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0357 の値
    （総合 (0.03, 0.5)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0357系（総合 0.1663）は claims 付き単体の最強。
    2者平均では 0343（コア 0.1318）・0361（コア 0.1377）といずれも首位に届かなかったため、首位の
    弱い側と総合最強の弱い側を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0382
    （0239+0340+0355、コア 0.1332）で弱い側を 0355系から 0357系に置き換えたもの。和集合は
    lag_gas_real_energy_claims（lag_gas ∪ real_lag_claims ∪ energy_lag_claims）。
    0357系はエネルギーセットでガソリン・ブレント経由で a 側と特徴量が重なるため、誤差相関が
    高いと相殺が弱まる留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.5,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "real_lag_claims"
    c_set = "energy_lag_claims"


# ---------- 第112弾（2026-11-13、0239系＋0340系＋0350系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealNoenergy(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0350 系（水準型+Manheim、noenergy_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0350 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0350系（コア 0.1423）は claims 付き単体の4番手。
    2者平均では 0343（コア 0.1318）・0359（コア 0.1364）といずれも首位に届かなかったため、首位の
    弱い側と4番手の弱い側を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0379
    （0239+0340+0351、コア 0.1318 で首位タイ）で弱い側を 0351系から 0350系に置き換えたもの。和集合は
    lag_gas_noenergy_claims と同一（real_lag_claims ⊂ noenergy_lag_claims のため新規セットは不要。
    第99弾と同じ流儀）。noenergy セットは期待系列を含むため和集合では a 側の学習行が減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "real_lag_claims"
    c_set = "noenergy_lag_claims"


# ---------- 第112弾（2026-11-13、0239系＋0340系＋0354系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealGoods(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0354 系（水準型+Manheim、goods_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0354 の値
    （総合 (0.03, 0.5)、コア (0.003, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0354系（総合 0.1683）は claims 付き単体の総合2番手。
    2者平均では 0343（コア 0.1318）・0360（コア 0.1372）といずれも首位に届かなかったため、首位の
    弱い側と総合2番手の弱い側を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0382
    （0239+0340+0355、コア 0.1332）で弱い側を 0355系から 0354系に置き換えたもの。和集合は
    lag_gas_real_goods_claims（lag_gas ∪ real_lag_claims ∪ goods_lag_claims）。
    0354系は財セットでガソリン・ブレント経由で a 側と特徴量が重なるため、誤差相関が高いと
    相殺が弱まる留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.5,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.003, "c_l1_c": 0.8}
    b_set = "real_lag_claims"
    c_set = "goods_lag_claims"


# ---------- 第112弾（2026-11-13、0239系＋0340系＋0362系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealAll(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0362 系（水準型+Manheim、all_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0362 の値
    （総合 (0.03, 0.8)、コア (0.01, 0.8)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0362系（コア 0.1436）は claims 付き単体の3番手。
    2者平均では 0343（コア 0.1318）・0365（コア 0.1372）といずれも首位に届かなかったため、首位の
    弱い側と3番手の弱い側を両方入れた 3者平均が 0343 を上回るかの切り分け。EXP-0379
    （0239+0340+0351、コア 0.1318 で首位タイ）で弱い側を 0351系から 0362系に置き換えたもの。和集合は
    lag_gas_all_claims と同一（lag_gas ∪ real_lag_claims ⊂ all_lag_claims のため新規セットは不要）。
    all_lag_claims は期待系列を含むため和集合では a 側の学習行が 300→162か月に減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.8,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.01, "c_l1_c": 0.8}
    b_set = "real_lag_claims"
    c_set = "all_lag_claims"


# ---------- 第113弾（2026-11-13、0239系＋0340系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayRealPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0340 系（水準型+Manheim、real_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0340 の値（総合 (0.03, 0.8)、コア (0.01, 0.5)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0340系は首位 EXP-0343 の弱い側で、0356系（コア 0.1629）は claims 付き単体で最も弱いが
    PPI の上流価格シグナルは a 側・b 側と別系統のため、弱い側同士の誤差が相殺されれば 0343 を
    上回るかの切り分け。第112弾で「0356系との組み合わせは残し、次弾以降で扱う」としていた
    0340固定 3者格子の最後の1件。和集合は lag_gas_real_ppi_claims
    （lag_gas ∪ real_lag_claims ∪ ppi_lag_claims）。
    real_lag_claims が labor 群を含むため和集合では a 側の学習行が 300→162か月に減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.5, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "real_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第113弾（2026-11-13、0239系＋0351系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayExpPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0351 系（水準型+Manheim、expectations_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0351 の値（総合 (0.01, 0.5)、コア (0.01, 0.8)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0351系（コア 0.1371）は claims 付き単体の最強で、0356系（コア 0.1629）は最も弱いが
    PPI の上流価格シグナルは期待系列と別系統のため、弱い側同士の誤差が相殺されれば 0343 を
    上回るかの切り分け。EXP-0379（0239+0340+0351、コア 0.1318 で首位タイ）で弱い側を
    0340系から 0356系に置き換えたもの。和集合は lag_gas_expectations_ppi_claims
    （lag_gas ∪ expectations_lag_claims ∪ ppi_lag_claims）。
    期待系列を含むため和集合では a 側の学習行が 300→203か月に減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.01, "b_l1_h": 0.5, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "expectations_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第113弾（2026-11-13、0239系＋0355系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayMktPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0355 系（水準型+Manheim、market_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0355 の値（総合 (0.03, 0.8)、コア (0.01, 0.8)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0355系（コア 0.1408）は claims 付き単体の2番手で、0356系（コア 0.1629）は最も弱いが
    PPI の上流価格シグナルは市場系列と別系統のため、弱い側同士の誤差が相殺されれば 0343 を
    上回るかの切り分け。EXP-0382（0239+0340+0355、コア 0.1332）で弱い側を 0340系から
    0356系に置き換えたもの。和集合は lag_gas_market_ppi_claims
    （lag_gas ∪ market_lag_claims ∪ ppi_lag_claims）。
    市場セットは期待系列を含むため和集合では a 側の学習行が 300→165か月に減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "market_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第114弾（2026-11-13、0239系＋0350系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayNoenergyPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0350 系（水準型+Manheim、noenergy_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0350 の値（総合 (0.03, 0.8)、コア (0.01, 0.8)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0350系（コア 0.1423）は claims 付き単体の4番手で、0356系（コア 0.1629）は最も弱いが
    PPI の上流価格シグナルはエネルギー除外系列と別系統のため、弱い側同士の誤差が相殺されれば
    0343 を上回るかの切り分け。EXP-0386（0239+0340+0350、コア 0.1339）で弱い側を 0340系から
    0356系に置き換えたもの。和集合は lag_gas_noenergy_claims と同一
    （ppi_lag_claims ⊂ lag_gas_noenergy_claims のため）。
    noenergy セットは期待系列を含むため和集合では a 側の学習行が 300→162か月に減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "noenergy_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第114弾（2026-11-13、0239系＋0354系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayGoodsPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0354 系（水準型+Manheim、goods_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0354 の値（総合 (0.03, 0.5)、コア (0.003, 0.8)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0354系（総合 0.1683）は claims 付き単体の総合2番手で、0356系（コア 0.1629）は最も弱いが
    PPI の上流価格シグナルは財系列と別系統のため、弱い側同士の誤差が相殺されれば 0343 を
    上回るかの切り分け。EXP-0387（0239+0340+0354、コア 0.1373）で弱い側を 0340系から
    0356系に置き換えたもの。和集合は lag_gas_goods_claims と同一
    （ppi_lag_claims ⊂ lag_gas_goods_claims のため）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.5, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.003, "b_l1_c": 0.8, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "goods_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第114弾（2026-11-13、0239系＋0357系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayEnergyPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0357 系（水準型+Manheim、energy_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0357 の値（総合 (0.03, 0.5)、コア (0.003, 0.5)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0357系（総合 0.1663）は claims 付き単体の総合最強で、0356系（コア 0.1629）は最も弱いが
    PPI の上流価格シグナルはエネルギー系列と別系統のため、弱い側同士の誤差が相殺されれば 0343 を
    上回るかの切り分け。EXP-0385（0239+0340+0357、コア 0.1381）で弱い側を 0340系から
    0356系に置き換えたもの。和集合は lag_gas_energy_ppi_claims
    （lag_gas ∪ energy_lag_claims ∪ ppi_lag_claims）。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.5, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.003, "b_l1_c": 0.5, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "energy_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第115弾（2026-11-13、0239系＋0362系＋0356系の条件維持 3者等重みアンサンブル） ----------
class EnsOwnMH3WayAllPpi(EnsOwnMH3Way):
    """EXP-0239 系（水準型+Manheim、lag_gas）と EXP-0362 系（水準型+Manheim、all_lag_claims）と
    EXP-0356 系（水準型+Manheim、ppi_lag_claims）の予測だけを 1/3 ずつ等重みで平均するアンサンブル。
    各構成モデルは自前の特徴量セット・自前の DEV 選定パラメータ（対象ごと）・半減期60・毎月再学習を
    そのまま維持する。a のパラメータは修正済みパネルでの EXP-0332（0239系）の DEV 選定値、
    b は EXP-0362 の値（総合 (0.03, 0.8)、コア (0.01, 0.8)）、c は EXP-0356 の値
    （総合 (0.03, 0.2)、コア (0.003, 0.5)）を事前固定として使う。混合比率の探索はしない。
    0362系（コア 0.1436）は claims 付き単体の3番手で、0356系（コア 0.1629）は最も弱いが
    PPI の上流価格シグナルは全指標系列と別系統のため、弱い側同士の誤差が相殺されれば 0343 を
    上回るかの切り分け。第114弾で「0362系との組み合わせは残し、次弾以降で扱う」としていた
    0356格子の最後の1件。EXP-0388（0239+0340+0362、コア 0.1345）で弱い側を 0340系から
    0356系に置き換えたもの。和集合は lag_gas_all_claims と同一
    （ppi_lag_claims ⊂ all_lag_claims のため新規セットは不要）。
    all_lag_claims は期待系列を含むため和集合では a 側の学習行が 300→162か月に減る留保あり。
    """

    SPEC = {"a_alpha_h": 0.03, "a_l1_h": 0.5, "b_alpha_h": 0.03, "b_l1_h": 0.8, "c_alpha_h": 0.03, "c_l1_h": 0.2,
            "a_alpha_c": 0.003, "a_l1_c": 0.5, "b_alpha_c": 0.01, "b_l1_c": 0.8, "c_alpha_c": 0.003, "c_l1_c": 0.5}
    b_set = "all_lag_claims"
    c_set = "ppi_lag_claims"


# ---------- 第75弾（2026-11-13、直接型×ボトムアップのアンサンブル） ----------
# EXP-0239（水準型+Manheim）と EXP-0242（財3分割＋サービス2分割のボトムアップ）の
# OOS誤差相関は 0.864 と、直接型×ボトムアップで過去最も低く、アンサンブルの素材候補。
# 重みは事前固定の等重み（0.5/0.5）で、DEVで重みは選ばない。両モデルとも DEV で
# 同一 (alpha, l1_ratio) を使う。直接型は lag_gas 特徴量＋Manheim内部追加、
# ボトムアップ側は X を使わず panel_v3 からセルを推定するため、特徴量セットは lag_gas。
class EnsDirectBU:
    """直接型（Manheim追加の水準型 or 変化分回帰）とボトムアップ分割版の重み付き平均。
    w は直接型の重み（既定 0.5 で等重み）。w をグリッドに入れたモデルは DEV で選択する。"""

    def __init__(self, alpha=0.01, l1_ratio=0.5, direct="enet_mh", bottomup="split2", w=0.5):
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.direct_kind, self.bottomup_kind = direct, bottomup
        self.w = w

    def set_target(self, target_col):
        self.target_col_ = target_col

    def _make_direct(self):
        if self.direct_kind == "enet_delta_mh":
            return DeltaENMH(alpha=self.alpha, l1_ratio=self.l1_ratio)
        return EnetMH(alpha=self.alpha, l1_ratio=self.l1_ratio)

    def _make_bottomup(self):
        kw = dict(alpha=self.alpha, l1_ratio=self.l1_ratio, use_path=False, goods_manheim=True,
                  split_goods=True, split_serv=True)
        if self.bottomup_kind == "split2_hl36":
            kw["halflife"] = 36
        return BottomUpSplitEN(**kw)

    def fit_indexed(self, X, y, index, sample_weight=None, feature_names=None):
        self.direct_ = self._make_direct()
        self.bottomup_ = self._make_bottomup()
        self.bottomup_.set_target(getattr(self, "target_col_", "y"))
        self.direct_.fit_indexed(X, y, index, sample_weight=sample_weight, feature_names=feature_names)
        self.bottomup_.fit_indexed(X, y, index, sample_weight=sample_weight, feature_names=feature_names)
        return self

    def predict_ctx(self, X, ctx):
        pd_ = float(np.asarray(self.direct_.predict_ctx(X, ctx)).ravel()[0])
        pb = float(np.asarray(self.bottomup_.predict_ctx(X, ctx)).ravel()[0])
        return np.array([self.w * pd_ + (1.0 - self.w) * pb])


MODELS = {
    "ridge": (lambda p: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=p["alpha"]))]),
              _grid({"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]})),
    "lasso": (lambda p: Pipeline([("sc", StandardScaler()), ("m", Lasso(alpha=p["alpha"], max_iter=8000))]),
              _grid({"alpha": [0.001, 0.003, 0.01, 0.03, 0.1]})),
    "enet": (lambda p: Pipeline([("sc", StandardScaler()), ("m", ElasticNet(alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=8000))]),
             _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "rf": (lambda p: RandomForestRegressor(n_estimators=400, max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"], random_state=SEED, n_jobs=2),
           _grid({"max_depth": [3, 5, None], "min_samples_leaf": [5, 20]})),
    "gbm": (lambda p: HistGradientBoostingRegressor(max_iter=300, learning_rate=p["learning_rate"], max_depth=p["max_depth"], random_state=SEED),
            _grid({"learning_rate": [0.03, 0.1], "max_depth": [2, 3]})),
    "pca_ridge": (lambda p: Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=p["n_components"], random_state=SEED)), ("m", Ridge(alpha=p["alpha"]))]),
                  _grid({"n_components": [3, 5, 8], "alpha": [1.0, 10.0, 100.0]})),
    "locallevel": (lambda p: LocalLevel(q=p["q"]), _grid({"q": [0.01, 0.1, 1.0]})),
    "kalman_tvp": (lambda p: KalmanTVP(q=p["q"]), _grid({"q": [1e-5, 1e-4, 1e-3]})),
    "enet_bias": (lambda p: BiasCorrectedEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                  _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_avg": (lambda p: EnsembleAvg(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "enet_delta": (lambda p: DeltaEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                   _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "enet_delta_mh": (lambda p: DeltaENMH(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                      _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "enet_mh": (lambda p: EnetMH(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_own_mh": (lambda p: EnsOwnMH(p), [dict(EnsOwnMH.SPEC)]),
    # 第96弾: EnsOwnMH の混合重みを事前固定した版（w=0.75 / w=0.25）。グリッドは w 固定の1点のみ。
    "ens_own_mh_w75": (lambda p: EnsOwnMH(p), [dict(EnsOwnMH.SPEC, w=0.75)]),
    "ens_own_mh_w25": (lambda p: EnsOwnMH(p), [dict(EnsOwnMH.SPEC, w=0.25)]),
    # 第97弾: 0239系+0340系（claims付き実物）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims": (lambda p: EnsOwnMHClaims(p), [dict(EnsOwnMHClaims.SPEC)]),
    # 第98弾: 0239系+0340系アンサンブルの混合重みを事前固定した版（w=0.75 / w=0.25）。グリッドは w 固定の1点のみ。
    "ens_own_mh_claims_w75": (lambda p: EnsOwnMHClaims(p), [dict(EnsOwnMHClaims.SPEC, w=0.75)]),
    "ens_own_mh_claims_w25": (lambda p: EnsOwnMHClaims(p), [dict(EnsOwnMHClaims.SPEC, w=0.25)]),
    # 第98弾: 0239系+0342系（claims付き slow）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims_slow": (lambda p: EnsOwnMHClaimsSlow(p), [dict(EnsOwnMHClaimsSlow.SPEC)]),
    # 第99弾: 0239系+0342系アンサンブルの混合重みを事前固定した版（w=0.75 / w=0.25）。グリッドは w 固定の1点のみ。
    "ens_own_mh_claims_slow_w75": (lambda p: EnsOwnMHClaimsSlow(p), [dict(EnsOwnMHClaimsSlow.SPEC, w=0.75)]),
    "ens_own_mh_claims_slow_w25": (lambda p: EnsOwnMHClaimsSlow(p), [dict(EnsOwnMHClaimsSlow.SPEC, w=0.25)]),
    # 第99弾: 0239系+0340系+0342系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way": (lambda p: EnsOwnMH3Way(p), [dict(EnsOwnMH3Way.SPEC)]),
    # 第100弾: 0239系+0340系+0342系の条件維持 3者アンサンブルで、0239系の重みを事前固定 w_a=0.5（弱い側は各 0.25）。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_w50": (lambda p: EnsOwnMH3Way(p), [dict(EnsOwnMH3Way.SPEC, w_a=0.5)]),
    # 第101弾: 0239系+0351系（claims付き期待）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims_exp": (lambda p: EnsOwnMHClaimsExp(p), [dict(EnsOwnMHClaimsExp.SPEC)]),
    # 第107弾: 0239系+0351系アンサンブルの混合重みを事前固定（50:50 の EXP-0353 からの両方向）。
    "ens_own_mh_claims_exp_w75": (lambda p: EnsOwnMHClaimsExp(p), [dict(EnsOwnMHClaimsExp.SPEC, w=0.75)]),
    "ens_own_mh_claims_exp_w25": (lambda p: EnsOwnMHClaimsExp(p), [dict(EnsOwnMHClaimsExp.SPEC, w=0.25)]),
    # 第102弾: 0239系+0355系（claims付き市場）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims_mkt": (lambda p: EnsOwnMHClaimsMkt(p), [dict(EnsOwnMHClaimsMkt.SPEC)]),
    # 第111弾: 0239系+0355系アンサンブルの混合重みを事前固定（50:50 の EXP-0358 からの両方向）。
    "ens_own_mh_claims_mkt_w75": (lambda p: EnsOwnMHClaimsMkt(p), [dict(EnsOwnMHClaimsMkt.SPEC, w=0.75)]),
    "ens_own_mh_claims_mkt_w25": (lambda p: EnsOwnMHClaimsMkt(p), [dict(EnsOwnMHClaimsMkt.SPEC, w=0.25)]),
    # 第103弾: 0239系+0350系（claims付きエネルギー除外）/ 0239系+0354系（claims付き財）/ 0239系+0357系（claims付きエネルギー）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims_noenergy": (lambda p: EnsOwnMHClaimsNoenergy(p), [dict(EnsOwnMHClaimsNoenergy.SPEC)]),
    "ens_own_mh_claims_goods": (lambda p: EnsOwnMHClaimsGoods(p), [dict(EnsOwnMHClaimsGoods.SPEC)]),
    "ens_own_mh_claims_energy": (lambda p: EnsOwnMHClaimsEnergy(p), [dict(EnsOwnMHClaimsEnergy.SPEC)]),
    # 第104弾: 0239系+0356系（claims付きPPI）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims_ppi": (lambda p: EnsOwnMHClaimsPpi(p), [dict(EnsOwnMHClaimsPpi.SPEC)]),
    # 第105弾: 0239系+0356系アンサンブルの混合重みを事前固定（50:50 の EXP-0363 からの両方向）。
    "ens_own_mh_claims_ppi_w75": (lambda p: EnsOwnMHClaimsPpi(p), [dict(EnsOwnMHClaimsPpi.SPEC, w=0.75)]),
    "ens_own_mh_claims_ppi_w25": (lambda p: EnsOwnMHClaimsPpi(p), [dict(EnsOwnMHClaimsPpi.SPEC, w=0.25)]),
    # 第105弾: 0239系+0362系（claims付き全指標）の条件維持 50:50 アンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_claims_all": (lambda p: EnsOwnMHClaimsAll(p), [dict(EnsOwnMHClaimsAll.SPEC)]),
    # 第106弾: 0239系+0362系アンサンブルの混合重みを事前固定（50:50 の EXP-0365 からの両方向）。
    "ens_own_mh_claims_all_w75": (lambda p: EnsOwnMHClaimsAll(p), [dict(EnsOwnMHClaimsAll.SPEC, w=0.75)]),
    "ens_own_mh_claims_all_w25": (lambda p: EnsOwnMHClaimsAll(p), [dict(EnsOwnMHClaimsAll.SPEC, w=0.25)]),
    # 第104弾: 0239系+0351系+0355系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_exp_mkt": (lambda p: EnsOwnMH3WayExpMkt(p), [dict(EnsOwnMH3WayExpMkt.SPEC)]),
    # 第106弾: 0239系+0351系+0362系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_exp_all": (lambda p: EnsOwnMH3WayExpAll(p), [dict(EnsOwnMH3WayExpAll.SPEC)]),
    # 第107弾: 0239系+0355系+0362系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_mkt_all": (lambda p: EnsOwnMH3WayMktAll(p), [dict(EnsOwnMH3WayMktAll.SPEC)]),
    # 第108弾: 0239系+0350系アンサンブルの混合重みを事前固定（50:50 の EXP-0359 からの両方向）。
    "ens_own_mh_claims_noenergy_w75": (lambda p: EnsOwnMHClaimsNoenergy(p), [dict(EnsOwnMHClaimsNoenergy.SPEC, w=0.75)]),
    "ens_own_mh_claims_noenergy_w25": (lambda p: EnsOwnMHClaimsNoenergy(p), [dict(EnsOwnMHClaimsNoenergy.SPEC, w=0.25)]),
    # 第108弾: 0239系+0350系+0362系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_noenergy_all": (lambda p: EnsOwnMH3WayNoenergyAll(p), [dict(EnsOwnMH3WayNoenergyAll.SPEC)]),
    # 第109弾: 0239系+0354系アンサンブルの混合重みを事前固定（50:50 の EXP-0360 からの両方向）。
    "ens_own_mh_claims_goods_w75": (lambda p: EnsOwnMHClaimsGoods(p), [dict(EnsOwnMHClaimsGoods.SPEC, w=0.75)]),
    "ens_own_mh_claims_goods_w25": (lambda p: EnsOwnMHClaimsGoods(p), [dict(EnsOwnMHClaimsGoods.SPEC, w=0.25)]),
    # 第109弾: 0239系+0340系+0351系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_real_exp": (lambda p: EnsOwnMH3WayRealExp(p), [dict(EnsOwnMH3WayRealExp.SPEC)]),
    # 第110弾: 0239系+0357系アンサンブルの混合重みを事前固定（50:50 の EXP-0361 からの両方向）。
    "ens_own_mh_claims_energy_w75": (lambda p: EnsOwnMHClaimsEnergy(p), [dict(EnsOwnMHClaimsEnergy.SPEC, w=0.75)]),
    "ens_own_mh_claims_energy_w25": (lambda p: EnsOwnMHClaimsEnergy(p), [dict(EnsOwnMHClaimsEnergy.SPEC, w=0.25)]),
    # 第110弾: 0239系+0340系+0355系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_real_mkt": (lambda p: EnsOwnMH3WayRealMkt(p), [dict(EnsOwnMH3WayRealMkt.SPEC)]),
    # 第111弾: 0239系+0340系+0357系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_real_energy": (lambda p: EnsOwnMH3WayRealEnergy(p), [dict(EnsOwnMH3WayRealEnergy.SPEC)]),
    # 第112弾: 0239系+0340系+0350系 / +0354系 / +0362系の条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_real_noenergy": (lambda p: EnsOwnMH3WayRealNoenergy(p), [dict(EnsOwnMH3WayRealNoenergy.SPEC)]),
    "ens_own_mh_3way_real_goods": (lambda p: EnsOwnMH3WayRealGoods(p), [dict(EnsOwnMH3WayRealGoods.SPEC)]),
    "ens_own_mh_3way_real_all": (lambda p: EnsOwnMH3WayRealAll(p), [dict(EnsOwnMH3WayRealAll.SPEC)]),
    # 第113弾: 0356系を共通の第3構成要素とする条件維持 3者等重みアンサンブル。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_real_ppi": (lambda p: EnsOwnMH3WayRealPpi(p), [dict(EnsOwnMH3WayRealPpi.SPEC)]),
    "ens_own_mh_3way_exp_ppi": (lambda p: EnsOwnMH3WayExpPpi(p), [dict(EnsOwnMH3WayExpPpi.SPEC)]),
    "ens_own_mh_3way_mkt_ppi": (lambda p: EnsOwnMH3WayMktPpi(p), [dict(EnsOwnMH3WayMktPpi.SPEC)]),
    # 第114弾: 0356系を共通の第3構成要素とする条件維持 3者等重みアンサンブル（続き）。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_noenergy_ppi": (lambda p: EnsOwnMH3WayNoenergyPpi(p), [dict(EnsOwnMH3WayNoenergyPpi.SPEC)]),
    "ens_own_mh_3way_goods_ppi": (lambda p: EnsOwnMH3WayGoodsPpi(p), [dict(EnsOwnMH3WayGoodsPpi.SPEC)]),
    "ens_own_mh_3way_energy_ppi": (lambda p: EnsOwnMH3WayEnergyPpi(p), [dict(EnsOwnMH3WayEnergyPpi.SPEC)]),
    # 第115弾: 0356格子の最後の1件（0239+0362+0356）と、首位タイの3者アンサンブル2件の a 重み括り（w_a=0.5、弱い側は各 0.25）。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_all_ppi": (lambda p: EnsOwnMH3WayAllPpi(p), [dict(EnsOwnMH3WayAllPpi.SPEC)]),
    "ens_own_mh_3way_real_exp_w50": (lambda p: EnsOwnMH3WayRealExp(p), [dict(EnsOwnMH3WayRealExp.SPEC, w_a=0.5)]),
    "ens_own_mh_3way_real_mkt_w50": (lambda p: EnsOwnMH3WayRealMkt(p), [dict(EnsOwnMH3WayRealMkt.SPEC, w_a=0.5)]),
    # 第116弾: 3者等重みの上位3件（0390・0386・0388）の a 重み括り（w_a=0.5、弱い側は各 0.25）。グリッドは SPEC 固定の1点のみ。
    "ens_own_mh_3way_exp_ppi_w50": (lambda p: EnsOwnMH3WayExpPpi(p), [dict(EnsOwnMH3WayExpPpi.SPEC, w_a=0.5)]),
    "ens_own_mh_3way_real_noenergy_w50": (lambda p: EnsOwnMH3WayRealNoenergy(p), [dict(EnsOwnMH3WayRealNoenergy.SPEC, w_a=0.5)]),
    "ens_own_mh_3way_real_all_w50": (lambda p: EnsOwnMH3WayRealAll(p), [dict(EnsOwnMH3WayRealAll.SPEC, w_a=0.5)]),
    "enet_delta_gate": (lambda p: GateDeltaEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], theta=p["theta"], gamma=p["gamma"]),
                        _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.2, 0.5], "theta": [2.0, 3.5], "gamma": [0.5, 1.0]})),
    "enet_mh_gate": (lambda p: GateEnetMH(alpha=p["alpha"], l1_ratio=p["l1_ratio"], theta=p["theta"], gamma=p["gamma"], gate_mode="abs"),
                     _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.2, 0.5], "theta": [2.0, 3.5], "gamma": [0.5, 1.0]})),
    "enet_mh_gate_rev": (lambda p: GateEnetMH(alpha=p["alpha"], l1_ratio=p["l1_ratio"], theta=p["theta"], gamma=p["gamma"], gate_mode="rev"),
                         _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.2, 0.5], "theta": [2.0, 3.5], "gamma": [0.5, 1.0]})),
    "enet_mh_dist": (lambda p: EnetMHDist(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                     _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_split": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_goods=True),
                          _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_sserv": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_serv=True),
                          _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_split2": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_goods=True, split_serv=True),
                           _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_split2_hl36": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_goods=True, split_serv=True, halflife=36),
                                _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_sserv_fast": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_serv=True, shelter_halflife=60, nonshelter_halflife=24),
                               _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_split_sw60": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_goods=True, share_window=60),
                               _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_split2_sw60": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_goods=True, split_serv=True, share_window=60),
                                _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_split2_hl36_sw60": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_goods=True, split_serv=True, halflife=36, share_window=60),
                                     _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_sserv_slow": (lambda p: BottomUpSplitEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, split_serv=True, shelter_halflife=180, nonshelter_halflife=48),
                               _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_direct_bu": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], direct="enet_mh", bottomup="split2"),
                      _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_direct_bu_hl36": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], direct="enet_mh", bottomup="split2_hl36"),
                           _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_delta_bu": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], direct="enet_delta_mh", bottomup="split2"),
                     _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_direct_bu_w": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=p["w"], direct="enet_mh", bottomup="split2"),
                        _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8], "w": [0.25, 0.5, 0.75]})),
    "ens_direct_bu_hl36_w": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=p["w"], direct="enet_mh", bottomup="split2_hl36"),
                             _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8], "w": [0.25, 0.5, 0.75]})),
    "ens_delta_bu_w": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=p["w"], direct="enet_delta_mh", bottomup="split2"),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8], "w": [0.25, 0.5, 0.75]})),
    "ens_delta_bu_hl36_w": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=p["w"], direct="enet_delta_mh", bottomup="split2_hl36"),
                            _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8], "w": [0.25, 0.5, 0.75]})),
    "ens_direct_bu_w75": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=0.75, direct="enet_mh", bottomup="split2"),
                          _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_direct_bu_hl36_w75": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=0.75, direct="enet_mh", bottomup="split2_hl36"),
                               _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_delta_bu_w75": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=0.75, direct="enet_delta_mh", bottomup="split2"),
                        _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_delta_bu_hl36": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], direct="enet_delta_mh", bottomup="split2_hl36"),
                          _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "ens_delta_bu_hl36_w75": (lambda p: EnsDirectBU(alpha=p["alpha"], l1_ratio=p["l1_ratio"], w=0.75, direct="enet_delta_mh", bottomup="split2_hl36"),
                              _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "enet_shrinklong": (lambda p: ShrinkLongEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], lam=p["lam"]),
                        _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8], "lam": [0.25, 0.5, 0.75]})),
    "enet_seasgas": (lambda p: SeasonalGasEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"]),
                     _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=True),
                 _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_np": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False),
                    _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_persist": (lambda p: BottomUpEN(mode="persist"), _grid({"alpha": [0.01]})),
    "bottomup_mh": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=True, goods_manheim=True),
                    _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_np_ga": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, goods_alpha_mult=p["ga_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_esplit": (lambda p: BottomUpSplitEEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, goods_alpha_mult=p["ga_mult"]),
                                 _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3]})),
    "bottomup_mh_np": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_np_hl36": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_np_hl24": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=24),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_hl36": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=True, goods_manheim=True, halflife=36),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_hl24": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=True, goods_manheim=True, halflife=24),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_np_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, share_window=60),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_np_hl36_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, share_window=60),
                       _grid({"alpha": [0.003, 0.01, 0.03], "l1_ratio": [0.2, 0.5, 0.8]})),
    "bottomup_mh_np_ga_hl36": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, goods_alpha_mult=p["ga_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_hl24": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=24, goods_alpha_mult=p["ga_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, share_window=60, goods_alpha_mult=p["ga_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_hl36_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, share_window=60, goods_alpha_mult=p["ga_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3]})),
    "bottomup_mh_np_sa": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_sa_hl36": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_sa_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, share_window=60, serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa_hl36": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, share_window=60, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa_hl24": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=24, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_sa_hl24": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=24, serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa_hl36_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, share_window=60, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_sa_hl36_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, share_window=60, serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa_hl24_sw60": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=24, share_window=60, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3]})),
    "bottomup_mh_np_en": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, energy_alpha_mult=p["en_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "en_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_sa_en": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, goods_alpha_mult=p["ga_mult"], serv_alpha_mult=p["sa_mult"], energy_alpha_mult=p["en_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "sa_mult": [1.0, 0.3], "en_mult": [1.0, 0.3]})),
    "bottomup_mh_np_ga_en": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, goods_alpha_mult=p["ga_mult"], energy_alpha_mult=p["en_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "ga_mult": [1.0, 0.3], "en_mult": [1.0, 0.3]})),
    "bottomup_mh_np_sa_en": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, serv_alpha_mult=p["sa_mult"], energy_alpha_mult=p["en_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "sa_mult": [1.0, 0.3], "en_mult": [1.0, 0.3]})),
    "bottomup_mh_np_en_hl36": (lambda p: BottomUpEN(alpha=p["alpha"], l1_ratio=p["l1_ratio"], use_path=False, goods_manheim=True, halflife=36, energy_alpha_mult=p["en_mult"]),
                          _grid({"alpha": [0.01, 0.03], "l1_ratio": [0.5, 0.8], "en_mult": [1.0, 0.3]})),
}

STRATEGIES = {
    "ridge_all": ("all", "ridge"),
    # 第80弾: ラグなし初期実験（EXP-0001〜0027）のラグあり版
    "pca_ridge_all_lag": ("all_lag", "pca_ridge"),
    "ridge_goods_lag": ("goods_lag", "ridge"),
    "ridge_market_lag": ("market_lag", "ridge"),
    "ridge_real_lag": ("real_lag", "ridge"),
    "ridge_ppi_lag": ("ppi_lag", "ridge"),
    "ridge_energy_lag": ("energy_lag", "ridge"),
    "ridge_expectations_lag": ("expectations_lag", "ridge"),
    "ridge_slow_lag": ("slow_lag", "ridge"),
    "ridge_noenergy_lag": ("noenergy_lag", "ridge"),
    "enet_energy_lag": ("energy_lag", "enet"),
    "enet_goods_lag": ("goods_lag", "enet"),
    "enet_noenergy_lag": ("noenergy_lag", "enet"),
    "enet_slow_lag": ("slow_lag", "enet"),
    "gbm_goods_lag": ("goods_lag", "gbm"),
    "gbm_market_lag": ("market_lag", "gbm"),
    "gbm_noenergy_lag": ("noenergy_lag", "gbm"),
    "gbm_slow_lag": ("slow_lag", "gbm"),
    "lasso_expectations_lag": ("expectations_lag", "lasso"),
    "lasso_goods_lag": ("goods_lag", "lasso"),
    # 第82弾: ラグセット×他モデルの未実施セル
    "gbm_energy_lag": ("energy_lag", "gbm"),
    "enet_expectations_lag": ("expectations_lag", "enet"),
    "enet_market_lag": ("market_lag", "enet"),
    # 第83弾: ラグセット×他モデルの未実施セル
    "rf_expectations_lag": ("expectations_lag", "rf"),
    "gbm_expectations_lag": ("expectations_lag", "gbm"),
    "pca_ridge_market_lag": ("market_lag", "pca_ridge"),
    # 第84弾: ラグセット×他モデルの未実施セル（残り）
    "pca_ridge_expectations_lag": ("expectations_lag", "pca_ridge"),
    "lasso_market_lag": ("market_lag", "lasso"),
    "pca_ridge_goods_lag": ("goods_lag", "pca_ridge"),
    # 第85弾: ラグセット×他モデルの未実施セル（エネルギーセットの残り）
    "lasso_energy_lag": ("energy_lag", "lasso"),
    "rf_energy_lag": ("energy_lag", "rf"),
    "pca_ridge_energy_lag": ("energy_lag", "pca_ridge"),
    # 第86弾: ラグセット×他モデルの未実施セル（PPI・実物セットの残り）
    "enet_ppi_lag": ("ppi_lag", "enet"),
    "enet_real_lag": ("real_lag", "enet"),
    "gbm_ppi_lag": ("ppi_lag", "gbm"),
    # 第87弾: ラグセット×他モデルの未実施セル（PPI・実物セットの残り）
    "lasso_ppi_lag": ("ppi_lag", "lasso"),
    "rf_real_lag": ("real_lag", "rf"),
    "pca_ridge_real_lag": ("real_lag", "pca_ridge"),
    # 第88弾: ラグセット×他モデルの未実施セル（実物・PPIセットの残り）
    "lasso_real_lag": ("real_lag", "lasso"),
    "gbm_real_lag": ("real_lag", "gbm"),
    "rf_ppi_lag": ("ppi_lag", "rf"),
    # 第89弾: ラグセット×モデル格子の最後の未実施セル（PPI×pca_ridge、slow×rf・pca_ridge）
    "pca_ridge_ppi_lag": ("ppi_lag", "pca_ridge"),
    "rf_slow_lag": ("slow_lag", "rf"),
    "pca_ridge_slow_lag": ("slow_lag", "pca_ridge"),
    "lasso_noenergy_lag": ("noenergy_lag", "lasso"),
    "lasso_slow_lag": ("slow_lag", "lasso"),
    "pca_ridge_noenergy_lag": ("noenergy_lag", "pca_ridge"),
    "rf_goods_lag": ("goods_lag", "rf"),
    "rf_market_lag": ("market_lag", "rf"),
    "rf_noenergy_lag": ("noenergy_lag", "rf"),
    "ridge_goods": ("goods", "ridge"),
    "ridge_market": ("market", "ridge"),
    "ridge_real": ("real", "ridge"),
    "lasso_all": ("all", "lasso"),
    "enet_all": ("all", "enet"),
    "rf_all": ("all", "rf"),
    "gbm_all": ("all", "gbm"),
    "pca_ridge_all": ("all", "pca_ridge"),
    "ridge_ppi": ("ppi", "ridge"),
    "ridge_energy": ("energy", "ridge"),
    "ridge_expectations": ("expectations", "ridge"),
    "ridge_slow": ("slow", "ridge"),
    "ridge_noenergy": ("noenergy", "ridge"),
    "enet_noenergy": ("noenergy", "enet"),
    "gbm_goods": ("goods", "gbm"),
    "gbm_slow": ("slow", "gbm"),
    "rf_noenergy": ("noenergy", "rf"),
    "enet_slow": ("slow", "enet"),
    "rf_goods": ("goods", "rf"),
    "gbm_noenergy": ("noenergy", "gbm"),
    "lasso_slow": ("slow", "lasso"),
    "gbm_market": ("market", "gbm"),
    "pca_ridge_noenergy": ("noenergy", "pca_ridge"),
    "lasso_noenergy": ("noenergy", "lasso"),
    "rf_market": ("market", "rf"),
    "enet_goods": ("goods", "enet"),
    "enet_all_lag": ("all_lag", "enet"),
    "ridge_all_lag": ("all_lag", "ridge"),
    "ridge_lag": ("lag", "ridge"),
    "gbm_all_lag": ("all_lag", "gbm"),
    "lasso_all_lag": ("all_lag", "lasso"),
    "rf_all_lag": ("all_lag", "rf"),
    "enet_lag": ("lag", "enet"),
    "enet_lag_gas": ("lag_gas", "enet"),
    "enet_lag_gasreg": ("lag_gasreg", "enet"),
    "enet_lag_brent": ("lag_brent", "enet"),
    "kalman_tvp_lag_gas": ("lag_gas", "kalman_tvp"),
    "locallevel_lag_gas": ("lag_gas", "locallevel"),
    "enet_lag_gas_biascorr": ("lag_gas", "enet_bias"),
    "ens_avg_lag_gas": ("lag_gas", "ens_avg"),
    "enet_lag_gas_roll120_m": ("lag_gas", "enet", {"train_window": 120, "refit_every": 1}),
    "enet_lag_gas_ew60_m": ("lag_gas", "enet", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_ew60_m_cal": ("lag_gas", "enet", {"halflife": 60, "refit_every": 1,
                                "calibrate": {"window": 48, "min_pairs": 12, "clip_lo": 1.0, "clip_hi": 1.6}}),
    "ridge_lag_gas_ew60_m": ("lag_gas", "ridge", {"halflife": 60, "refit_every": 1}),
    "ridge_lag_gas_roll120_m": ("lag_gas", "ridge", {"train_window": 120, "refit_every": 1}),
    "gbm_lag_gas_ew60_m": ("lag_gas", "gbm", {"halflife": 60, "refit_every": 1}),
    "lasso_lag_gas_ew60_m": ("lag_gas", "lasso", {"halflife": 60, "refit_every": 1}),
    "gbm_lag_gas_roll120_m": ("lag_gas", "gbm", {"train_window": 120, "refit_every": 1}),
    "lasso_lag_gas_roll120_m": ("lag_gas", "lasso", {"train_window": 120, "refit_every": 1}),
    "rf_lag_gas_ew60_m": ("lag_gas", "rf", {"halflife": 60, "refit_every": 1}),
    "rf_lag_gas_roll120_m": ("lag_gas", "rf", {"train_window": 120, "refit_every": 1}),
    "kalman_tvp_lag_gas_m": ("lag_gas", "kalman_tvp", {"refit_every": 1}),
    "locallevel_lag_gas_m": ("lag_gas", "locallevel", {"refit_every": 1}),
    "enet_lag_gas_biascorr_m": ("lag_gas", "enet_bias", {"refit_every": 1}),
    "ens_avg_lag_gas_m": ("lag_gas", "ens_avg", {"refit_every": 1}),
    "enet_lag_gas_delta_m": ("lag_gas", "enet_delta", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_mh_delta_m": ("lag_gas_mh", "enet_delta_mh", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_mh_ew60_m": ("lag_gas_mh", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_delta_gate_m": ("lag_gas", "enet_delta_gate", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_mh_ew24_m": ("lag_gas_mh", "enet_mh", {"halflife": 24, "refit_every": 1}),
    "enet_lag_gas_mh_gate_m": ("lag_gas_mh", "enet_mh_gate", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_mh_gate_rev_m": ("lag_gas_mh", "enet_mh_gate_rev", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_mh_dist_m": ("lag_gas_mh", "enet_mh_dist", {"halflife": 60, "refit_every": 1}),
    "bottomup_mh_split_np_lag_gas": ("lag_gas", "bottomup_mh_split", {"refit_every": 1}),
    "bottomup_mh_sserv_np_lag_gas": ("lag_gas", "bottomup_mh_sserv", {"refit_every": 1}),
    "bottomup_mh_split2_np_lag_gas": ("lag_gas", "bottomup_mh_split2", {"refit_every": 1}),
    "bottomup_mh_split2_np_lag_gas_hl36": ("lag_gas", "bottomup_mh_split2_hl36", {"refit_every": 1}),
    "bottomup_mh_sserv_np_fast_lag_gas": ("lag_gas", "bottomup_mh_sserv_fast", {"refit_every": 1}),
    "bottomup_mh_split_np_lag_gas_sw60": ("lag_gas", "bottomup_mh_split_sw60", {"refit_every": 1}),
    "bottomup_mh_split2_np_lag_gas_sw60": ("lag_gas", "bottomup_mh_split2_sw60", {"refit_every": 1}),
    "bottomup_mh_split2_np_lag_gas_hl36_sw60": ("lag_gas", "bottomup_mh_split2_hl36_sw60", {"refit_every": 1}),
    "bottomup_mh_sserv_np_slow_lag_gas": ("lag_gas", "bottomup_mh_sserv_slow", {"refit_every": 1}),
    "ens_direct_bu_split2": ("lag_gas", "ens_direct_bu", {"refit_every": 1}),
    "ens_direct_bu_split2_hl36": ("lag_gas", "ens_direct_bu_hl36", {"refit_every": 1}),
    "ens_delta_bu_split2": ("lag_gas", "ens_delta_bu", {"refit_every": 1}),
    "ens_direct_bu_split2_w": ("lag_gas", "ens_direct_bu_w", {"refit_every": 1}),
    "ens_direct_bu_split2_hl36_w": ("lag_gas", "ens_direct_bu_hl36_w", {"refit_every": 1}),
    "ens_delta_bu_split2_w": ("lag_gas", "ens_delta_bu_w", {"refit_every": 1}),
    "ens_delta_bu_split2_hl36_w": ("lag_gas", "ens_delta_bu_hl36_w", {"refit_every": 1}),
    "ens_direct_bu_split2_w75": ("lag_gas", "ens_direct_bu_w75", {"refit_every": 1}),
    "ens_direct_bu_split2_hl36_w75": ("lag_gas", "ens_direct_bu_hl36_w75", {"refit_every": 1}),
    "ens_delta_bu_split2_w75": ("lag_gas", "ens_delta_bu_w75", {"refit_every": 1}),
    "ens_delta_bu_split2_hl36": ("lag_gas", "ens_delta_bu_hl36", {"refit_every": 1}),
    "ens_delta_bu_split2_hl36_w75": ("lag_gas", "ens_delta_bu_hl36_w75", {"refit_every": 1}),
    "enet_lag_gas_mh_ew48_m": ("lag_gas_mh", "enet_mh", {"halflife": 48, "refit_every": 1}),
    "enet_lag_gas_mh_ew36_m": ("lag_gas_mh", "enet_mh", {"halflife": 36, "refit_every": 1}),
    "enet_lag_gas_mh_ew72_m": ("lag_gas_mh", "enet_mh", {"halflife": 72, "refit_every": 1}),
    "enet_lag_gas_mh_ew96_m": ("lag_gas_mh", "enet_mh", {"halflife": 96, "refit_every": 1}),
    "enet_lag_gas_mh_ew120_m": ("lag_gas_mh", "enet_mh", {"halflife": 120, "refit_every": 1}),
    # 第90弾: ラグセット格子最良3セット × 水準型+Manheim（EXP-0239 の鍵の転移）
    "enet_mh_goods_lag": ("goods_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_energy_lag": ("energy_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_market_lag": ("market_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第91弾: ラグセット格子残り3セット（PPI・実物・粘着性）× 水準型+Manheim
    "enet_mh_ppi_lag": ("ppi_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_real_lag": ("real_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_slow_lag": ("slow_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第92弾: ラグセット格子残り3セット（期待・エネルギー除外・全指標）× 水準型+Manheim
    "enet_mh_expectations_lag": ("expectations_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_noenergy_lag": ("noenergy_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_all_lag": ("all_lag", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第95弾（2026-11-13 監査第6弾）: 手順2 = 0239系+0322系の条件維持 50:50 アンサンブル
    "ens_239_322_own": ("lag_gas_real", "ens_own_mh", {"halflife": 60, "refit_every": 1}),
    # 第96弾: 0239系+0322系アンサンブルの混合重みを事前固定（50:50 の EXP-0337 からの両方向）
    "ens_239_322_own_w75": ("lag_gas_real", "ens_own_mh_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_322_own_w25": ("lag_gas_real", "ens_own_mh_w25", {"halflife": 60, "refit_every": 1}),
    # 第96弾: 0322系（実物+Manheim）に claims 派生列を追加（回復遅れの切り分け）
    "enet_mh_real_lag_claims_ew60_m": ("real_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第97弾: 0239系+0340系（claims付き実物）の条件維持 50:50 アンサンブル
    "ens_239_340_own": ("lag_gas_real_claims", "ens_own_mh_claims", {"halflife": 60, "refit_every": 1}),
    # 第98弾: 0239系+0340系アンサンブルの混合重みを事前固定（50:50 の EXP-0343 からの両方向）
    "ens_239_340_own_w75": ("lag_gas_real_claims", "ens_own_mh_claims_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_own_w25": ("lag_gas_real_claims", "ens_own_mh_claims_w25", {"halflife": 60, "refit_every": 1}),
    # 第98弾: 0239系+0342系（claims付き slow）の条件維持 50:50 アンサンブル
    "ens_239_342_own": ("lag_gas_slow_claims", "ens_own_mh_claims_slow", {"halflife": 60, "refit_every": 1}),
    # 第99弾: 0239系+0342系アンサンブルの混合重みを事前固定（50:50 の EXP-0346 からの両方向）
    "ens_239_342_own_w75": ("lag_gas_slow_claims", "ens_own_mh_claims_slow_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_342_own_w25": ("lag_gas_slow_claims", "ens_own_mh_claims_slow_w25", {"halflife": 60, "refit_every": 1}),
    # 第99弾: 0239系+0340系+0342系の条件維持 3者等重みアンサンブル（和集合は lag_gas_slow_claims と同一。real_lag_claims ⊂ slow_lag_claims のため）
    "ens_239_340_342_own": ("lag_gas_slow_claims", "ens_own_mh_3way", {"halflife": 60, "refit_every": 1}),
    # 第100弾: claims 派生列つき noenergy_lag / expectations_lag（0340・0342 の転移の続き）
    "enet_mh_noenergy_lag_claims_ew60_m": ("noenergy_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_expectations_lag_claims_ew60_m": ("expectations_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第100弾: 0239系+0340系+0342系の条件維持 3者アンサンブルで 0239系の重みを事前固定 0.5（弱い側は各 0.25）
    "ens_239_340_342_own_w50": ("lag_gas_slow_claims", "ens_own_mh_3way_w50", {"halflife": 60, "refit_every": 1}),
    # 第101弾: 0239系+0351系（claims付き期待）の条件維持 50:50 アンサンブル
    "ens_239_351_own": ("lag_gas_expectations_claims", "ens_own_mh_claims_exp", {"halflife": 60, "refit_every": 1}),
    # 第107弾: 0239系+0351系アンサンブルの混合重みを事前固定（50:50 の EXP-0353 からの両方向）/ 0239系+0355系+0362系の条件維持 3者等重みアンサンブル
    "ens_239_351_own_w75": ("lag_gas_expectations_claims", "ens_own_mh_claims_exp_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_351_own_w25": ("lag_gas_expectations_claims", "ens_own_mh_claims_exp_w25", {"halflife": 60, "refit_every": 1}),
    "ens_239_355_362_own": ("lag_gas_all_claims", "ens_own_mh_3way_mkt_all", {"halflife": 60, "refit_every": 1}),
    # 第108弾: 0239系+0350系アンサンブルの混合重みを事前固定（50:50 の EXP-0359 からの両方向）/ 0239系+0350系+0362系の条件維持 3者等重みアンサンブル
    "ens_239_350_own_w75": ("lag_gas_noenergy_claims", "ens_own_mh_claims_noenergy_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_350_own_w25": ("lag_gas_noenergy_claims", "ens_own_mh_claims_noenergy_w25", {"halflife": 60, "refit_every": 1}),
    "ens_239_350_362_own": ("lag_gas_all_claims", "ens_own_mh_3way_noenergy_all", {"halflife": 60, "refit_every": 1}),
    # 第109弾: 0239系+0354系アンサンブルの混合重みを事前固定（50:50 の EXP-0360 からの両方向）/ 0239系+0340系+0351系の条件維持 3者等重みアンサンブル
    "ens_239_354_own_w75": ("lag_gas_goods_claims", "ens_own_mh_claims_goods_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_354_own_w25": ("lag_gas_goods_claims", "ens_own_mh_claims_goods_w25", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_351_own": ("lag_gas_real_expectations_claims", "ens_own_mh_3way_real_exp", {"halflife": 60, "refit_every": 1}),
    # 第110弾: 0239系+0357系アンサンブルの混合重みを事前固定（50:50 の EXP-0361 からの両方向）/ 0239系+0340系+0355系の条件維持 3者等重みアンサンブル
    "ens_239_357_own_w75": ("lag_gas_energy_claims", "ens_own_mh_claims_energy_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_357_own_w25": ("lag_gas_energy_claims", "ens_own_mh_claims_energy_w25", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_355_own": ("lag_gas_real_market_claims", "ens_own_mh_3way_real_mkt", {"halflife": 60, "refit_every": 1}),
    # 第111弾: 0239系+0355系アンサンブルの混合重みを事前固定（50:50 の EXP-0358 からの両方向）/ 0239系+0340系+0357系の条件維持 3者等重みアンサンブル
    "ens_239_355_own_w75": ("lag_gas_market_claims", "ens_own_mh_claims_mkt_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_355_own_w25": ("lag_gas_market_claims", "ens_own_mh_claims_mkt_w25", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_357_own": ("lag_gas_real_energy_claims", "ens_own_mh_3way_real_energy", {"halflife": 60, "refit_every": 1}),
    # 第101弾: claims 派生列つき goods_lag / market_lag（0340・0342・0350・0351 の転移の続き）
    "enet_mh_goods_lag_claims_ew60_m": ("goods_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_market_lag_claims_ew60_m": ("market_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第102弾: claims 派生列つき ppi_lag / energy_lag（0340・0342・0350・0351・0354・0355 の転移の続き）
    "enet_mh_ppi_lag_claims_ew60_m": ("ppi_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "enet_mh_energy_lag_claims_ew60_m": ("energy_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第102弾: 0239系+0355系（claims付き市場）の条件維持 50:50 アンサンブル
    "ens_239_355_own": ("lag_gas_market_claims", "ens_own_mh_claims_mkt", {"halflife": 60, "refit_every": 1}),
    # 第103弾: 0239系+0350系（claims付きエネルギー除外）/ 0239系+0354系（claims付き財）/ 0239系+0357系（claims付きエネルギー）の条件維持 50:50 アンサンブル
    "ens_239_350_own": ("lag_gas_noenergy_claims", "ens_own_mh_claims_noenergy", {"halflife": 60, "refit_every": 1}),
    "ens_239_354_own": ("lag_gas_goods_claims", "ens_own_mh_claims_goods", {"halflife": 60, "refit_every": 1}),
    "ens_239_357_own": ("lag_gas_energy_claims", "ens_own_mh_claims_energy", {"halflife": 60, "refit_every": 1}),
    # 第104弾: claims 派生列つき all_lag（全指標への転移の完結）/ 0239系+0356系（claims付きPPI）の条件維持 50:50 アンサンブル / 0239系+0351系+0355系の条件維持 3者等重みアンサンブル
    "enet_mh_all_lag_claims_ew60_m": ("all_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    "ens_239_356_own": ("lag_gas_ppi_claims", "ens_own_mh_claims_ppi", {"halflife": 60, "refit_every": 1}),
    "ens_239_351_355_own": ("lag_gas_market_claims", "ens_own_mh_3way_exp_mkt", {"halflife": 60, "refit_every": 1}),
    # 第105弾: 0239系+0362系（claims付き全指標）の条件維持 50:50 アンサンブル / 0239系+0356系アンサンブルの混合重みを事前固定（50:50 の EXP-0363 からの両方向）
    "ens_239_362_own": ("lag_gas_all_claims", "ens_own_mh_claims_all", {"halflife": 60, "refit_every": 1}),
    "ens_239_362_own_w75": ("lag_gas_all_claims", "ens_own_mh_claims_all_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_362_own_w25": ("lag_gas_all_claims", "ens_own_mh_claims_all_w25", {"halflife": 60, "refit_every": 1}),
    "ens_239_351_362_own": ("lag_gas_all_claims", "ens_own_mh_3way_exp_all", {"halflife": 60, "refit_every": 1}),
    "ens_239_356_own_w75": ("lag_gas_ppi_claims", "ens_own_mh_claims_ppi_w75", {"halflife": 60, "refit_every": 1}),
    "ens_239_356_own_w25": ("lag_gas_ppi_claims", "ens_own_mh_claims_ppi_w25", {"halflife": 60, "refit_every": 1}),
    # 第97弾: claims 派生列つき slow_lag（EXP-0341 の同一パネル比較用）
    "enet_mh_slow_lag_claims_ew60_m": ("slow_lag_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第95弾（2026-11-13 監査第6弾）: 手順3 = EXP-0239 系に claims 派生列（急増と正常化の区別）を追加
    "enet_mh_lag_gas_claims_ew60_m": ("lag_gas_claims", "enet_mh", {"halflife": 60, "refit_every": 1}),
    # 第95弾・手順4 = EXP-0216 系のエネルギーセルだけを財/サービスに分割
    "bottomup_mh_np_ga_esplit_lag_gas": ("lag_gas", "bottomup_mh_np_ga_esplit", {"refit_every": 1}),
    "enet_lag_gas_delta_ew36_m": ("lag_gas", "enet_delta", {"halflife": 36, "refit_every": 1}),
    "enet_lag_gas_delta_ew48_m": ("lag_gas", "enet_delta", {"halflife": 48, "refit_every": 1}),
    "enet_lag_gas_delta_ew24_m": ("lag_gas", "enet_delta", {"halflife": 24, "refit_every": 1}),
    "enet_lag_gas_delta_ew12_m": ("lag_gas", "enet_delta", {"halflife": 12, "refit_every": 1}),
    "enet_lag_gas_shrinklong_m": ("lag_gas", "enet_shrinklong", {"refit_every": 1}),
    "enet_lag_gas_seasgas_m": ("lag_gas", "enet_seasgas", {"halflife": 60, "refit_every": 1}),
    "enet_lag_gas_delta": ("lag_gas", "enet_delta", {"halflife": 60}),
    "enet_lag_gas_shrinklong": ("lag_gas", "enet_shrinklong"),
    "enet_lag_gas_seasgas": ("lag_gas", "enet_seasgas", {"halflife": 60}),
    "ridge_all_lag_comp_ew3": ("all_lag_comp", "ridge", {"halflife": 3}),
    "gbm_all_lag_comp_ew3": ("all_lag_comp", "gbm", {"halflife": 3}),
    "lasso_all_lag_comp_ew3": ("all_lag_comp", "lasso", {"halflife": 3}),
    "enet_lag_gas_roll120": ("lag_gas", "enet", {"train_window": 120}),
    "enet_lag_gas_roll60": ("lag_gas", "enet", {"train_window": 60}),
    "enet_lag_gas_ew36": ("lag_gas", "enet", {"halflife": 36}),
    "enet_lag_gas_ew60": ("lag_gas", "enet", {"halflife": 60}),
    "enet_all_lag_ew60": ("all_lag", "enet", {"halflife": 60}),
    "enet_lag_comp_ew60": ("lag_comp", "enet", {"halflife": 60}),
    "ridge_lag_gas_ew60": ("lag_gas", "ridge", {"halflife": 60}),
    "enet_all_lag_ew36": ("all_lag", "enet", {"halflife": 36}),
    "gbm_lag_gas_ew60": ("lag_gas", "gbm", {"halflife": 60}),
    "ridge_lag_gas_ew36": ("lag_gas", "ridge", {"halflife": 36}),
    "gbm_lag_gas_ew36": ("lag_gas", "gbm", {"halflife": 36}),
    "ridge_lag_comp_ew60": ("lag_comp", "ridge", {"halflife": 60}),
    "enet_lag_comp_ew36": ("lag_comp", "enet", {"halflife": 36}),
    "enet_lag_comp": ("lag_comp", "enet"),
    "enet_all_lag_comp": ("all_lag_comp", "enet"),
    "ridge_lag_gas": ("lag_gas", "ridge"),
    "gbm_lag_gas": ("lag_gas", "gbm"),
    "ridge_lag_comp": ("lag_comp", "ridge"),
    "ridge_lag_gasreg": ("lag_gasreg", "ridge"),
    "gbm_lag_gasreg": ("lag_gasreg", "gbm"),
    "ridge_lag_brent": ("lag_brent", "ridge"),
    "gbm_lag_brent": ("lag_brent", "gbm"),
    "lasso_lag_gasreg": ("lag_gasreg", "lasso"),
    "gbm_lag_comp": ("lag_comp", "gbm"),
    "lasso_lag_gas": ("lag_gas", "lasso"),
    "rf_lag_gas": ("lag_gas", "rf"),
    "ridge_all_lag_comp": ("all_lag_comp", "ridge"),
    "ridge_lag_comp_ew36": ("lag_comp", "ridge", {"halflife": 36}),
    "lasso_lag_gas_ew60": ("lag_gas", "lasso", {"halflife": 60}),
    "rf_lag_gas_ew60": ("lag_gas", "rf", {"halflife": 60}),
    "lasso_lag_gas_ew36": ("lag_gas", "lasso", {"halflife": 36}),
    "rf_lag_gas_ew36": ("lag_gas", "rf", {"halflife": 36}),
    "gbm_lag_comp_ew60": ("lag_comp", "gbm", {"halflife": 60}),
    "gbm_lag_comp_ew36": ("lag_comp", "gbm", {"halflife": 36}),
    "lasso_lag_comp_ew60": ("lag_comp", "lasso", {"halflife": 60}),
    "rf_lag_comp_ew60": ("lag_comp", "rf", {"halflife": 60}),
    "lasso_lag_comp_ew36": ("lag_comp", "lasso", {"halflife": 36}),
    "rf_lag_comp_ew36": ("lag_comp", "rf", {"halflife": 36}),
    "ridge_all_lag_ew60": ("all_lag", "ridge", {"halflife": 60}),
    "ridge_all_lag_ew36": ("all_lag", "ridge", {"halflife": 36}),
    "gbm_all_lag_ew60": ("all_lag", "gbm", {"halflife": 60}),
    "lasso_all_lag_ew60": ("all_lag", "lasso", {"halflife": 60}),
    "gbm_all_lag_ew36": ("all_lag", "gbm", {"halflife": 36}),
    "lasso_all_lag_ew36": ("all_lag", "lasso", {"halflife": 36}),
    "rf_all_lag_ew60": ("all_lag", "rf", {"halflife": 60}),
    "rf_all_lag_ew36": ("all_lag", "rf", {"halflife": 36}),
    "enet_all_lag_comp_ew60": ("all_lag_comp", "enet", {"halflife": 60}),
    "ridge_all_lag_comp_ew60": ("all_lag_comp", "ridge", {"halflife": 60}),
    "gbm_all_lag_comp_ew60": ("all_lag_comp", "gbm", {"halflife": 60}),
    "lasso_all_lag_comp_ew60": ("all_lag_comp", "lasso", {"halflife": 60}),
    "rf_all_lag_comp_ew60": ("all_lag_comp", "rf", {"halflife": 60}),
    "gbm_all_lag_comp_ew36": ("all_lag_comp", "gbm", {"halflife": 36}),
    "lasso_all_lag_comp_ew36": ("all_lag_comp", "lasso", {"halflife": 36}),
    "rf_all_lag_comp_ew36": ("all_lag_comp", "rf", {"halflife": 36}),
    "enet_all_lag_comp_ew36": ("all_lag_comp", "enet", {"halflife": 36}),
    "ridge_all_lag_comp_ew36": ("all_lag_comp", "ridge", {"halflife": 36}),
    "ridge_lag_gas_ew24": ("lag_gas", "ridge", {"halflife": 24}),
    "enet_lag_gas_ew24": ("lag_gas", "enet", {"halflife": 24}),
    "gbm_lag_gas_ew24": ("lag_gas", "gbm", {"halflife": 24}),
    "lasso_lag_gas_ew24": ("lag_gas", "lasso", {"halflife": 24}),
    "rf_lag_gas_ew24": ("lag_gas", "rf", {"halflife": 24}),
    "enet_lag_comp_ew24": ("lag_comp", "enet", {"halflife": 24}),
    "ridge_lag_comp_ew24": ("lag_comp", "ridge", {"halflife": 24}),
    "gbm_lag_comp_ew24": ("lag_comp", "gbm", {"halflife": 24}),
    "lasso_lag_comp_ew24": ("lag_comp", "lasso", {"halflife": 24}),
    "rf_lag_comp_ew24": ("lag_comp", "rf", {"halflife": 24}),
    "enet_all_lag_ew24": ("all_lag", "enet", {"halflife": 24}),
    "ridge_all_lag_ew24": ("all_lag", "ridge", {"halflife": 24}),
    "gbm_all_lag_ew24": ("all_lag", "gbm", {"halflife": 24}),
    "lasso_all_lag_ew24": ("all_lag", "lasso", {"halflife": 24}),
    "rf_all_lag_ew24": ("all_lag", "rf", {"halflife": 24}),
    "enet_all_lag_comp_ew24": ("all_lag_comp", "enet", {"halflife": 24}),
    "ridge_all_lag_comp_ew24": ("all_lag_comp", "ridge", {"halflife": 24}),
    "gbm_all_lag_comp_ew24": ("all_lag_comp", "gbm", {"halflife": 24}),
    "lasso_all_lag_comp_ew24": ("all_lag_comp", "lasso", {"halflife": 24}),
    "rf_all_lag_comp_ew24": ("all_lag_comp", "rf", {"halflife": 24}),
    "ridge_lag_gas_ew12": ("lag_gas", "ridge", {"halflife": 12}),
    "enet_lag_gas_ew12": ("lag_gas", "enet", {"halflife": 12}),
    "gbm_lag_gas_ew12": ("lag_gas", "gbm", {"halflife": 12}),
    "lasso_lag_gas_ew12": ("lag_gas", "lasso", {"halflife": 12}),
    "rf_lag_gas_ew12": ("lag_gas", "rf", {"halflife": 12}),
    "enet_lag_comp_ew12": ("lag_comp", "enet", {"halflife": 12}),
    "ridge_lag_comp_ew12": ("lag_comp", "ridge", {"halflife": 12}),
    "gbm_lag_comp_ew12": ("lag_comp", "gbm", {"halflife": 12}),
    "lasso_lag_comp_ew12": ("lag_comp", "lasso", {"halflife": 12}),
    "rf_lag_comp_ew12": ("lag_comp", "rf", {"halflife": 12}),
    "enet_all_lag_ew12": ("all_lag", "enet", {"halflife": 12}),
    "ridge_all_lag_ew12": ("all_lag", "ridge", {"halflife": 12}),
    "gbm_all_lag_ew12": ("all_lag", "gbm", {"halflife": 12}),
    "lasso_all_lag_ew12": ("all_lag", "lasso", {"halflife": 12}),
    "rf_all_lag_ew12": ("all_lag", "rf", {"halflife": 12}),
    "enet_all_lag_comp_ew12": ("all_lag_comp", "enet", {"halflife": 12}),
    "ridge_all_lag_comp_ew12": ("all_lag_comp", "ridge", {"halflife": 12}),
    "gbm_all_lag_comp_ew12": ("all_lag_comp", "gbm", {"halflife": 12}),
    "lasso_all_lag_comp_ew12": ("all_lag_comp", "lasso", {"halflife": 12}),
    "rf_all_lag_comp_ew12": ("all_lag_comp", "rf", {"halflife": 12}),
    "ridge_lag_gas_ew6": ("lag_gas", "ridge", {"halflife": 6}),
    "enet_lag_gas_ew6": ("lag_gas", "enet", {"halflife": 6}),
    "gbm_lag_gas_ew6": ("lag_gas", "gbm", {"halflife": 6}),
    "lasso_lag_gas_ew6": ("lag_gas", "lasso", {"halflife": 6}),
    "rf_lag_gas_ew6": ("lag_gas", "rf", {"halflife": 6}),
    "enet_lag_comp_ew6": ("lag_comp", "enet", {"halflife": 6}),
    "ridge_lag_comp_ew6": ("lag_comp", "ridge", {"halflife": 6}),
    "gbm_lag_comp_ew6": ("lag_comp", "gbm", {"halflife": 6}),
    "lasso_lag_comp_ew6": ("lag_comp", "lasso", {"halflife": 6}),
    "rf_lag_comp_ew6": ("lag_comp", "rf", {"halflife": 6}),
    "enet_all_lag_ew6": ("all_lag", "enet", {"halflife": 6}),
    "ridge_all_lag_ew6": ("all_lag", "ridge", {"halflife": 6}),
    "gbm_all_lag_ew6": ("all_lag", "gbm", {"halflife": 6}),
    "lasso_all_lag_ew6": ("all_lag", "lasso", {"halflife": 6}),
    "rf_all_lag_ew6": ("all_lag", "rf", {"halflife": 6}),
    "enet_all_lag_comp_ew6": ("all_lag_comp", "enet", {"halflife": 6}),
    "ridge_all_lag_comp_ew6": ("all_lag_comp", "ridge", {"halflife": 6}),
    "gbm_all_lag_comp_ew6": ("all_lag_comp", "gbm", {"halflife": 6}),
    "lasso_all_lag_comp_ew6": ("all_lag_comp", "lasso", {"halflife": 6}),
    "rf_all_lag_comp_ew6": ("all_lag_comp", "rf", {"halflife": 6}),
    "ridge_lag_gas_ew3": ("lag_gas", "ridge", {"halflife": 3}),
    "enet_lag_gas_ew3": ("lag_gas", "enet", {"halflife": 3}),
    "gbm_lag_gas_ew3": ("lag_gas", "gbm", {"halflife": 3}),
    "lasso_lag_gas_ew3": ("lag_gas", "lasso", {"halflife": 3}),
    "rf_lag_gas_ew3": ("lag_gas", "rf", {"halflife": 3}),
    "enet_lag_comp_ew3": ("lag_comp", "enet", {"halflife": 3}),
    "ridge_lag_comp_ew3": ("lag_comp", "ridge", {"halflife": 3}),
    "gbm_lag_comp_ew3": ("lag_comp", "gbm", {"halflife": 3}),
    "lasso_lag_comp_ew3": ("lag_comp", "lasso", {"halflife": 3}),
    "rf_lag_comp_ew3": ("lag_comp", "rf", {"halflife": 3}),
    "enet_all_lag_ew3": ("all_lag", "enet", {"halflife": 3}),
    "ridge_all_lag_ew3": ("all_lag", "ridge", {"halflife": 3}),
    "gbm_all_lag_ew3": ("all_lag", "gbm", {"halflife": 3}),
    "lasso_all_lag_ew3": ("all_lag", "lasso", {"halflife": 3}),
    "rf_all_lag_ew3": ("all_lag", "rf", {"halflife": 3}),
    "enet_all_lag_comp_ew3": ("all_lag_comp", "enet", {"halflife": 3}),
    "rf_all_lag_comp_ew3": ("all_lag_comp", "rf", {"halflife": 3}),
    "bottomup_lag_gas": ("lag_gas", "bottomup", {"refit_every": 1}),
    "bottomup_np_lag_gas": ("lag_gas", "bottomup_np", {"refit_every": 1}),
    "bottomup_persist_lag_gas": ("lag_gas", "bottomup_persist", {"refit_every": 1}),
    "bottomup_mh_lag_gas": ("lag_gas", "bottomup_mh", {"refit_every": 1}),
    "bottomup_mh_np_lag_gas": ("lag_gas", "bottomup_mh_np", {"refit_every": 1}),
    "bottomup_mh_np_lag_gas_cal": ("lag_gas", "bottomup_mh_np", {"refit_every": 1,
                                   "calibrate": {"window": 48, "min_pairs": 12, "clip_lo": 1.0, "clip_hi": 1.6}}),
    "bottomup_mh_np_ga_lag_gas": ("lag_gas", "bottomup_mh_np_ga", {"refit_every": 1}),
    "bottomup_mh_np_lag_gas_hl36": ("lag_gas", "bottomup_mh_np_hl36", {"refit_every": 1}),
    "bottomup_mh_np_lag_gas_hl24": ("lag_gas", "bottomup_mh_np_hl24", {"refit_every": 1}),
    "bottomup_mh_lag_gas_hl36": ("lag_gas", "bottomup_mh_hl36", {"refit_every": 1}),
    "bottomup_mh_lag_gas_hl24": ("lag_gas", "bottomup_mh_hl24", {"refit_every": 1}),
    "bottomup_mh_np_lag_gas_sw60": ("lag_gas", "bottomup_mh_np_sw60", {"refit_every": 1}),
    "bottomup_mh_np_lag_gas_hl36_sw60": ("lag_gas", "bottomup_mh_np_hl36_sw60", {"refit_every": 1}),
    "bottomup_mh_np_ga_lag_gas_hl36": ("lag_gas", "bottomup_mh_np_ga_hl36", {"refit_every": 1}),
    "bottomup_mh_np_ga_lag_gas_hl24": ("lag_gas", "bottomup_mh_np_ga_hl24", {"refit_every": 1}),
    "bottomup_mh_np_ga_lag_gas_sw60": ("lag_gas", "bottomup_mh_np_ga_sw60", {"refit_every": 1}),
    "bottomup_mh_np_ga_lag_gas_hl36_sw60": ("lag_gas", "bottomup_mh_np_ga_hl36_sw60", {"refit_every": 1}),
    "bottomup_mh_np_sa_lag_gas": ("lag_gas", "bottomup_mh_np_sa", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_lag_gas": ("lag_gas", "bottomup_mh_np_ga_sa", {"refit_every": 1}),
    "bottomup_mh_np_sa_lag_gas_hl36": ("lag_gas", "bottomup_mh_np_sa_hl36", {"refit_every": 1}),
    "bottomup_mh_np_sa_lag_gas_sw60": ("lag_gas", "bottomup_mh_np_sa_sw60", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_lag_gas_hl36": ("lag_gas", "bottomup_mh_np_ga_sa_hl36", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_lag_gas_sw60": ("lag_gas", "bottomup_mh_np_ga_sa_sw60", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_lag_gas_hl24": ("lag_gas", "bottomup_mh_np_ga_sa_hl24", {"refit_every": 1}),
    "bottomup_mh_np_sa_lag_gas_hl24": ("lag_gas", "bottomup_mh_np_sa_hl24", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_lag_gas_hl36_sw60": ("lag_gas", "bottomup_mh_np_ga_sa_hl36_sw60", {"refit_every": 1}),
    "bottomup_mh_np_sa_lag_gas_hl36_sw60": ("lag_gas", "bottomup_mh_np_sa_hl36_sw60", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_lag_gas_hl24_sw60": ("lag_gas", "bottomup_mh_np_ga_sa_hl24_sw60", {"refit_every": 1}),
    "bottomup_mh_np_en_lag_gas": ("lag_gas", "bottomup_mh_np_en", {"refit_every": 1}),
    "bottomup_mh_np_ga_sa_en_lag_gas": ("lag_gas", "bottomup_mh_np_ga_sa_en", {"refit_every": 1}),
    "bottomup_mh_np_ga_en_lag_gas": ("lag_gas", "bottomup_mh_np_ga_en", {"refit_every": 1}),
    "bottomup_mh_np_sa_en_lag_gas": ("lag_gas", "bottomup_mh_np_sa_en", {"refit_every": 1}),
    "bottomup_mh_np_en_lag_gas_hl36": ("lag_gas", "bottomup_mh_np_en_hl36", {"refit_every": 1}),
    # 第112弾: 0239系+0340系+0350系 / +0354系 / +0362系の条件維持 3者等重みアンサンブル
    "ens_239_340_350_own": ("lag_gas_noenergy_claims", "ens_own_mh_3way_real_noenergy", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_354_own": ("lag_gas_real_goods_claims", "ens_own_mh_3way_real_goods", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_362_own": ("lag_gas_all_claims", "ens_own_mh_3way_real_all", {"halflife": 60, "refit_every": 1}),
    # 第113弾: 0356系を共通の第3構成要素とする条件維持 3者等重みアンサンブル
    "ens_239_340_356_own": ("lag_gas_real_ppi_claims", "ens_own_mh_3way_real_ppi", {"halflife": 60, "refit_every": 1}),
    "ens_239_351_356_own": ("lag_gas_expectations_ppi_claims", "ens_own_mh_3way_exp_ppi", {"halflife": 60, "refit_every": 1}),
    "ens_239_355_356_own": ("lag_gas_market_ppi_claims", "ens_own_mh_3way_mkt_ppi", {"halflife": 60, "refit_every": 1}),
    # 第114弾: 0356系を共通の第3構成要素とする条件維持 3者等重みアンサンブル（続き）
    "ens_239_350_356_own": ("lag_gas_noenergy_claims", "ens_own_mh_3way_noenergy_ppi", {"halflife": 60, "refit_every": 1}),
    "ens_239_354_356_own": ("lag_gas_goods_claims", "ens_own_mh_3way_goods_ppi", {"halflife": 60, "refit_every": 1}),
    "ens_239_357_356_own": ("lag_gas_energy_ppi_claims", "ens_own_mh_3way_energy_ppi", {"halflife": 60, "refit_every": 1}),
    # 第115弾: 0356格子の最後の1件（0239+0362+0356）/ 首位タイの3者アンサンブル2件の a 重み括り（w_a=0.5、弱い側は各 0.25）
    "ens_239_362_356_own": ("lag_gas_all_claims", "ens_own_mh_3way_all_ppi", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_351_own_w50": ("lag_gas_real_expectations_claims", "ens_own_mh_3way_real_exp_w50", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_355_own_w50": ("lag_gas_real_market_claims", "ens_own_mh_3way_real_mkt_w50", {"halflife": 60, "refit_every": 1}),
    # 第116弾: 3者等重みの上位3件（0390・0386・0388）の a 重み括り（w_a=0.5、弱い側は各 0.25）
    "ens_239_351_356_own_w50": ("lag_gas_expectations_ppi_claims", "ens_own_mh_3way_exp_ppi_w50", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_350_own_w50": ("lag_gas_noenergy_claims", "ens_own_mh_3way_real_noenergy_w50", {"halflife": 60, "refit_every": 1}),
    "ens_239_340_362_own_w50": ("lag_gas_all_claims", "ens_own_mh_3way_real_all_w50", {"halflife": 60, "refit_every": 1}),
}


def _fit(model, X, y, train_index, origin, halflife, feature_names=None):
    """学習方式オプション: halflife（月）があれば時間減衰の重み付きで学習する。
    fit_indexed を持つモデル（変化分回帰・季節交互作用など）には暦月指数と列名も渡す。"""
    w = None
    if halflife is not None:
        ages = (origin - train_index).days / 30.4375
        w = 0.5 ** (ages / halflife)
    if hasattr(model, "fit_indexed"):
        model.fit_indexed(X, y, train_index, sample_weight=w, feature_names=feature_names)
        return
    if w is None:
        model.fit(X, y)
    elif isinstance(model, Pipeline):
        key = f"{model.steps[-1][0]}__sample_weight"
        model.fit(X, y, **{key: w})
    else:
        model.fit(X, y, sample_weight=w)


def backtest(features, build, params, origin_start, origin_end, target_col, train_window=None, halflife=None, refit_every=None, calibrate=None):
    panel, _ = load_panel()
    origin_start, origin_end = pd.Timestamp(origin_start), pd.Timestamp(origin_end)
    usable = panel[features + [target_col]].dropna()
    origins = [t for t in usable.index if origin_start <= t <= origin_end]
    y_all = panel[target_col]
    rows = []
    model = None
    eff_refit = REFIT_EVERY if refit_every is None else refit_every
    since_fit = eff_refit
    for o in origins:
        train = usable[usable.index < o]
        if train_window is not None:
            train = train.tail(train_window)  # 直近N観測（特徴量が揃う月）で学習する
        if len(train) < MIN_TRAIN:
            continue
        if model is None or since_fit >= eff_refit:
            model = build(params)
            if hasattr(model, "set_target"):
                model.set_target(target_col)  # 対象で集約方法が変わるモデル（ボトムアップ）用
            _fit(model, train[features].values, train[target_col].values, train.index, o, halflife,
                 feature_names=features)
            since_fit = 0
        x_row = usable.loc[[o], features].values
        # y_prev は暦月の前月（パネルv2はカレンダー維持。前月が欠測なら NaN になり、
        # evaluator がモデル・ナイーブ同一月集合のため行ごと除外する）
        y_prev_o = float(y_all.shift(1).loc[o])
        if hasattr(model, "predict_ctx"):
            # 予測時点の文脈（実際の前月値・予測月）を使うモデル（アンサンブル修正・変化分・季節）
            pred = float(np.asarray(model.predict_ctx(x_row, {"y_prev": y_prev_o, "month": int(o.month), "origin": o})).ravel()[0])
        else:
            pred = float(model.predict(x_row)[0])
        rows.append({"origin": o, "y": float(usable.loc[o, target_col]), "pred": pred,
                     "y_prev": y_prev_o})
        since_fit += 1
    df = pd.DataFrame(rows)
    if calibrate and len(df):
        # 第64弾: 逐次キャリブレーション。起源 i の補正は「それ以前の起源の生予測と実績」だけから
        # 傾き b（y~pred の OLS）を推定して行うため因果的（先読みなし）。履歴は同一ウィンドウ内の
        # 行だけを使う（DEV/OOS は別ランなので OOS 冒頭は履歴が貯まるまで無補正）。
        w = int(calibrate.get("window", 48)); mp = int(calibrate.get("min_pairs", 12))
        lo = float(calibrate.get("clip_lo", 1.0)); hi = float(calibrate.get("clip_hi", 1.6))
        raw = df["pred"].values.copy(); ys = df["y"].values
        adj = raw.copy()
        for i in range(len(df)):
            hp, hy = raw[max(0, i - w):i], ys[max(0, i - w):i]
            if len(hp) >= mp:
                dp = hp - hp.mean()
                den = float((dp ** 2).sum())
                if den > 1e-12:
                    b = float((dp * (hy - hy.mean())).sum() / den)
                    b = min(max(b, lo), hi)
                    adj[i] = float(hy.mean() + b * (raw[i] - hp.mean()))
        df["pred"] = adj
    return df


def window_metrics(features, build, params, origin_start, origin_end, target_col, train_window=None, halflife=None, refit_every=None, calibrate=None):
    df = backtest(features, build, params, origin_start, origin_end, target_col, train_window=train_window, halflife=halflife, refit_every=refit_every, calibrate=calibrate)
    if df.empty:
        return None, df
    return evaluator.metrics(df["y"], df["pred"], df["y_prev"]), df


def _naive_on(df, target_col):
    # 監査第3弾・指摘4の修正: ナイーブRMSEはモデルと同一月集合（y・pred・y_prev が揃う月）で計算する。
    # 旧実装は evaluator.metrics の第3引数に前々月値を渡していたため、metrics の欠測除外が
    # ナイーブだけ前々月まで要求し、欠測位置によっては月集合がずれる余地があった。
    # 現行ウィンドウでは差ゼロを再計算で確認済み（EXP-0180: 総合 0.3179・コア 0.1789、n=78 で不変）。
    # evaluator.py は変更禁止のため、修正は engine 側のこの集計に閉じる。
    ok = np.isfinite(df["y"]) & np.isfinite(df["pred"]) & np.isfinite(df["y_prev"])
    d = df[ok]
    rmse = float(np.sqrt(np.mean((d["y_prev"] - d["y"]) ** 2))) if len(d) else float("nan")
    return {"rmse": rmse, "n": int(len(d))}


def next_oos_look(key):
    path = os.path.join(BASE, "loop", "oos_counter.json")
    try:
        with open(path) as f:
            c = json.load(f)
    except Exception:
        c = {}
    c[key] = int(c.get(key, 0)) + 1
    with open(path, "w") as f:
        json.dump(c, f)
    return c[key]


def _eval_target(features, build, grid, target_col, look_key, oos_end, train_window=None, halflife=None, refit_every=None, calibrate=None):
    kw = dict(train_window=train_window, halflife=halflife, refit_every=refit_every, calibrate=calibrate)
    best = None
    for params in grid:
        m, _ = window_metrics(features, build, params, DEV_START, DEV_END, target_col, **kw)
        if m is None:
            continue
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    if best is None:
        raise RuntimeError("DEVバックテストが全セル空でした")
    dev_m, best_params = best
    oos_look = next_oos_look(look_key)
    oos_m, oos_df = window_metrics(features, build, best_params, OOS_START, oos_end, target_col, **kw)
    _, dev_df = window_metrics(features, build, best_params, DEV_START, DEV_END, target_col, **kw)
    nd = _naive_on(dev_df, target_col)
    no = _naive_on(oos_df, target_col)
    verdict = "candidate" if evaluator.is_candidate(dev_m["rmse"], oos_m["rmse"], nd["rmse"], no["rmse"]) else "rejected"
    return {
        "best_params": best_params, "dev": dev_m, "oos": oos_m,
        "naive_dev_rmse": nd["rmse"], "naive_oos_rmse": no["rmse"],
        "oos_look": oos_look, "verdict": verdict,
        "dev_pred_range": [str(dev_df["origin"].min().date())[:7], str(dev_df["origin"].max().date())[:7]] if len(dev_df) else None,
        "oos_pred_range": [str(oos_df["origin"].min().date())[:7], str(oos_df["origin"].max().date())[:7]] if len(oos_df) else None,
    }


def run_experiment(exp_id, strategy_name):
    panel, _ = load_panel()
    spec = STRATEGIES[strategy_name]
    set_name, model_name = spec[0], spec[1]
    opts = spec[2] if len(spec) > 2 else {}
    features = features_for(set_name)
    build, grid = MODELS[model_name]
    oos_end = panel.index.max()
    targets = {}
    for tname, tcol in TARGETS.items():
        targets[tname] = _eval_target(features, build, grid, tcol, f"{tname}_oos", oos_end,
                                      train_window=opts.get("train_window"), halflife=opts.get("halflife"),
                                      refit_every=opts.get("refit_every"), calibrate=opts.get("calibrate"))
    return {
        "exp_id": exp_id, "strategy": strategy_name, "feature_set": set_name,
        "model": model_name, "n_features": len(features), "train_opts": opts,
        "targets": targets,
        "oos_window": ["2020-01", str(oos_end.date())[:7]],
        "dev_window": ["2008-01", "2019-12"],
    }
