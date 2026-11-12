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
}

STRATEGIES = {
    "ridge_all": ("all", "ridge"),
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
    "ridge_lag_gas_ew60_m": ("lag_gas", "ridge", {"halflife": 60, "refit_every": 1}),
    "ridge_lag_gas_roll120_m": ("lag_gas", "ridge", {"train_window": 120, "refit_every": 1}),
    "gbm_lag_gas_ew60_m": ("lag_gas", "gbm", {"halflife": 60, "refit_every": 1}),
    "lasso_lag_gas_ew60_m": ("lag_gas", "lasso", {"halflife": 60, "refit_every": 1}),
    "gbm_lag_gas_roll120_m": ("lag_gas", "gbm", {"train_window": 120, "refit_every": 1}),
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
}


def _fit(model, X, y, train_index, origin, halflife):
    """学習方式オプション: halflife（月）があれば時間減衰の重み付きで学習する。"""
    if halflife is None:
        model.fit(X, y)
        return
    ages = (origin - train_index).days / 30.4375
    w = 0.5 ** (ages / halflife)
    if isinstance(model, Pipeline):
        key = f"{model.steps[-1][0]}__sample_weight"
        model.fit(X, y, **{key: w})
    else:
        model.fit(X, y, sample_weight=w)


def backtest(features, build, params, origin_start, origin_end, target_col, train_window=None, halflife=None, refit_every=None):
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
            _fit(model, train[features].values, train[target_col].values, train.index, o, halflife)
            since_fit = 0
        pred = float(model.predict(usable.loc[[o], features].values)[0])
        # y_prev は暦月の前月（パネルv2はカレンダー維持。前月が欠測なら NaN になり、
        # evaluator がモデル・ナイーブ同一月集合のため行ごと除外する）
        rows.append({"origin": o, "y": float(usable.loc[o, target_col]), "pred": pred,
                     "y_prev": float(y_all.shift(1).loc[o])})
        since_fit += 1
    return pd.DataFrame(rows)


def window_metrics(features, build, params, origin_start, origin_end, target_col, train_window=None, halflife=None, refit_every=None):
    df = backtest(features, build, params, origin_start, origin_end, target_col, train_window=train_window, halflife=halflife, refit_every=refit_every)
    if df.empty:
        return None, df
    return evaluator.metrics(df["y"], df["pred"], df["y_prev"]), df


def _naive_on(df, target_col):
    panel, _ = load_panel()
    y = panel[target_col]
    prev2 = [y.shift(2).loc[o] for o in df["origin"]]
    return evaluator.metrics(df["y"].values, df["y_prev"].values, prev2)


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


def _eval_target(features, build, grid, target_col, look_key, oos_end, train_window=None, halflife=None, refit_every=None):
    kw = dict(train_window=train_window, halflife=halflife, refit_every=refit_every)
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
                                      refit_every=opts.get("refit_every"))
    return {
        "exp_id": exp_id, "strategy": strategy_name, "feature_set": set_name,
        "model": model_name, "n_features": len(features), "train_opts": opts,
        "targets": targets,
        "oos_window": ["2020-01", str(oos_end.date())[:7]],
        "dev_window": ["2008-01", "2019-12"],
    }
