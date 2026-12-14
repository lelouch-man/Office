import ast, builtins
import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis

SAFE = {n: getattr(builtins, n) for n in
        "abs min max len range sum float int bool round zip enumerate list dict tuple set sorted any all isinstance".split()}
BAD_NAMES = {"open", "eval", "exec", "compile", "getattr", "setattr", "globals", "locals", "input", "__import__"}

def _check(code):
    if "shift(-" in code.replace(" ", ""):
        raise ValueError("negative shift")
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("imports not allowed")
        if isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            raise ValueError("dunder access")
        if isinstance(n, ast.Name) and n.id in BAD_NAMES:
            raise ValueError(f"banned name {n.id}")

def compile_strategy(code):
    _check(code)
    ns = {"np": np, "pd": pd, "__builtins__": SAFE}
    exec(code, ns)
    return ns

def compile_signal(code):
    return compile_strategy(code)["signal"]

def causal_check_strategy(ns, df, rs, n=6):
    for name in ("entry", "stop", "trail"):
        fn = ns[name]
        full = fn(df, rs).reindex(df.index)
        for t in np.linspace(len(df) // 2, len(df) - 1, n).astype(int):
            part = fn(df.iloc[:t], rs.iloc[:t]).reindex(df.index[:t])
            a, b = part.iloc[-1], full.iloc[t - 1]
            if pd.isna(a) and pd.isna(b):
                continue
            if pd.isna(a) != pd.isna(b) or abs(float(a) - float(b)) > 1e-9:
                return False
    return True

def causal_check(fn, df, n=8):
    full = fn(df).reindex(df.index).fillna(0).astype(float)
    for t in np.linspace(len(df) // 2, len(df) - 1, n).astype(int):
        part = fn(df.iloc[:t]).reindex(df.index[:t]).fillna(0).astype(float)
        if abs(part.iloc[-1] - full.iloc[t - 1]) > 1e-9:
            return False
    return True

def strat_returns(fn, data, cost_bps):
    rets = []
    for df in data.values():
        pos = fn(df).reindex(df.index).fillna(0).clip(0, 1).astype(float)
        r = df["close"].pct_change().fillna(0)
        turn = pos.diff().abs().fillna(0)
        rets.append(pos.shift(1).fillna(0) * r - turn.shift(1).fillna(0) * cost_bps / 1e4)
    return pd.concat(rets, axis=1).mean(axis=1)

def sharpe(r, annual=True):
    s = r.std()
    sr = 0.0 if s == 0 or np.isnan(s) else r.mean() / s
    return sr * np.sqrt(252) if annual else sr

def max_drawdown(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())

def deflated_sharpe(r, trial_srs):
    sr, T = sharpe(r, False), len(r)
    n = max(len(trial_srs), 2)
    var = np.var(trial_srs) if len(trial_srs) > 1 else sr ** 2 + 1e-6
    g = 0.5772156649
    sr0 = np.sqrt(var) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e)))
    sk, ku = skew(r), kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-9))
    return float(norm.cdf((sr - sr0) * np.sqrt(T - 1) / denom))

def evaluate(rets, cut, n_folds):
    research, holdout = rets[rets.index < cut], rets[rets.index >= cut]
    folds = [f for f in np.array_split(research, n_folds)]
    return research, holdout, [sharpe(f) for f in folds]
