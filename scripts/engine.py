"""CPI予測エンジン: 特徴量セット × モデルの実験を実行する。
選定はDEVバックテストのみ。OOSは選定後に一度だけ評価し、参照回数を記録する。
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

FEATURE_SETS = {
    "all": None,  # 全グループ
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
    wanted = set(FEATURE_SETS[set_name])
    return sorted([c for c, g in groups.items() if g in wanted])


def _grid(param_grid):
    keys = sorted(param_grid.keys())
    return [dict(zip(keys, v)) for v in itertools.product(*[param_grid[k] for k in keys])]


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
}


def backtest(features, build, params, origin_start, origin_end):
    panel, _ = load_panel()
    origin_start, origin_end = pd.Timestamp(origin_start), pd.Timestamp(origin_end)
    usable = panel[features + ["y"]].dropna()
    origins = [t for t in usable.index if origin_start <= t <= origin_end]
    y_all = panel["y"]
    rows = []
    model = None
    since_fit = REFIT_EVERY
    for o in origins:
        train = usable[usable.index < o]
        if len(train) < MIN_TRAIN:
            continue
        if model is None or since_fit >= REFIT_EVERY:
            model = build(params)
            model.fit(train[features].values, train["y"].values)
            since_fit = 0
        pred = float(model.predict(usable.loc[[o], features].values)[0])
        rows.append({"origin": o, "y": float(usable.loc[o, "y"]), "pred": pred,
                     "y_prev": float(y_all.shift(1).loc[o])})
        since_fit += 1
    return pd.DataFrame(rows)


def window_metrics(features, build, params, origin_start, origin_end):
    panel, _ = load_panel()
    df = backtest(features, build, params, origin_start, origin_end)
    if df.empty:
        return None, df
    return evaluator.metrics(df["y"], df["pred"], df["y_prev"]), df


def naive_metrics(origin_start, origin_end):
    panel, _ = load_panel()
    origin_start, origin_end = pd.Timestamp(origin_start), pd.Timestamp(origin_end)
    y = panel["y"]
    origins = [t for t in y.index if origin_start <= t <= origin_end and not np.isnan(y.shift(1).loc[t])]
    preds = evaluator.naive_prev(y, origins)
    prevs = [y.shift(2).loc[o] for o in origins]
    return evaluator.metrics([y.loc[o] for o in origins], preds, prevs)


def _naive_on(df):
    """モデルの予測対象月と同一の月集合でナイーブ（前月値そのまま）を評価する。"""
    panel, _ = load_panel()
    y = panel["y"]
    prev2 = [y.shift(2).loc[o] for o in df["origin"]]
    return evaluator.metrics(df["y"].values, df["y_prev"].values, prev2)


def next_oos_look():
    path = os.path.join(BASE, "loop", "oos_counter.json")
    try:
        with open(path) as f:
            c = json.load(f)
    except Exception:
        c = {}
    c["monthly_oos"] = int(c.get("monthly_oos", 0)) + 1
    with open(path, "w") as f:
        json.dump(c, f)
    return c["monthly_oos"]


def run_experiment(exp_id, strategy_name):
    panel, _ = load_panel()
    set_name, model_name = STRATEGIES[strategy_name]
    features = features_for(set_name)
    build, grid = MODELS[model_name]
    oos_end = panel.index.max()
    best = None
    for params in grid:
        m, _ = window_metrics(features, build, params, DEV_START, DEV_END)
        if m is None:
            continue
        if best is None or m["rmse"] < best[0]["rmse"]:
            best = (m, params)
    if best is None:
        raise RuntimeError("DEVバックテストが全セル空でした")
    dev_m, best_params = best
    oos_look = next_oos_look()
    oos_m, oos_df = window_metrics(features, build, best_params, "2020-01-01", oos_end)
    _, dev_df = window_metrics(features, build, best_params, DEV_START, DEV_END)
    nd = _naive_on(dev_df)
    no = _naive_on(oos_df)
    verdict = "candidate" if evaluator.is_candidate(dev_m["rmse"], oos_m["rmse"], nd["rmse"], no["rmse"]) else "rejected"
    return {
        "exp_id": exp_id, "strategy": strategy_name, "feature_set": set_name,
        "model": model_name, "n_features": len(features), "best_params": best_params,
        "dev": dev_m, "oos": oos_m,
        "naive_dev_rmse": nd["rmse"], "naive_oos_rmse": no["rmse"],
        "naive_dev_n": nd["n"], "naive_oos_n": no["n"],
        "oos_look": oos_look, "verdict": verdict,
        "oos_window": ["2020-01", str(oos_end.date())[:7]],
        "dev_window": ["2008-01", "2019-12"],
        "dev_pred_range": [str(dev_df["origin"].min().date())[:7], str(dev_df["origin"].max().date())[:7]] if len(dev_df) else None,
        "oos_pred_range": [str(oos_df["origin"].min().date())[:7], str(oos_df["origin"].max().date())[:7]] if len(oos_df) else None,
    }
