import sys, os, hashlib
import numpy as np, pandas as pd
from office import config as C, data, backtest as B, stockbt as K, memory

def universe():
    s = [l.strip().upper() for l in open("universe.txt") if l.strip() and not l.startswith("#")]
    return s if "SPY" in s else s + ["SPY"]

def evaluate(path, d, M, cut, state):
    code = open(path).read(); h = hashlib.sha1(code.encode()).hexdigest()[:10]
    rec = {"file": os.path.basename(path), "hash": h, "passed": False, "stage": "start", "sharpe": 0.0}
    try:
        ns = B.compile_strategy(code)
        for s in [x for x in list(d)[:12] if x != "SPY"]:
            if not B.causal_check_strategy(ns, d[s], M["RS"][s].reindex(d[s].index)):
                rec["stage"] = "failed_causality"; return rec
        E, S, T = K.signals(ns, d, M)
        P = ns["PARAMS"]
        rets, tr = K.simulate(M, E, S, T, P, C.COST_BPS)
        research, holdout, folds = B.evaluate(rets, cut, C.N_FOLDS)
        trr = tr[tr["exit"] < cut]
        sr_a = B.sharpe(research)
        nulls = K.null_sharpes(M, E, S, T, P, C.COST_BPS, B.sharpe, cut)
        prior = [t["sr_daily"] for t in state["trials"] if "sr_daily" in t and t.get("hash") != h]
        sr_d = B.sharpe(research, False)
        wins, losses = trr.loc[trr.R > 0, "R"].sum(), -trr.loc[trr.R < 0, "R"].sum()
        yearly = research.groupby(research.index.year).apply(lambda r: (1 + r).prod() - 1)
        rec.update(stage="research_gate", sharpe=round(sr_a, 2), sr_daily=sr_d,
                   max_dd=round(B.max_drawdown(research), 3), fold_sharpes=[round(x, 2) for x in folds],
                   dsr=round(B.deflated_sharpe(research, prior + [sr_d]), 3), trades=len(trr),
                   expectancy_R=round(float(trr.R.mean()), 2) if len(trr) else None,
                   win_rate=round(float((trr.R > 0).mean()), 2) if len(trr) else None,
                   profit_factor=round(float(wins / losses), 2) if losses > 0 else None,
                   null_p=round(float((np.array(nulls) >= sr_a).mean()), 2),
                   yearly={int(k): round(float(v), 3) for k, v in yearly.items()})
        if (rec["trades"] >= 100 and rec["dsr"] > 0.95 and rec["null_p"] <= 0.05
                and sum(x > 0 for x in folds) >= C.N_FOLDS - 1):
            rec["holdout_ok"] = bool(B.sharpe(holdout) > 0)
            rec["passed"] = rec["holdout_ok"]; rec["stage"] = "holdout"
    except Exception as e:
        rec.update(stage="error", error=str(e)[:150])
    return rec

def main(paths):
    state = memory.load(); d = data.load(universe(), C.START)
    cut = d["SPY"].index[-1] - pd.DateOffset(months=C.HOLDOUT_MONTHS)
    M = K.prep(d)
    spy = M["C"]["SPY"].pct_change().fillna(0); spy = spy[spy.index < cut]
    rows = [f"SPY buy-and-hold research Sharpe: {B.sharpe(spy):.2f}", "",
            "| file | stage | Sharpe | max DD | trades | win rate | exp. R | PF | null p | DSR | folds | passed |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    yearly = []
    for p in paths:
        r = evaluate(p, d, M, cut, state)
        state["trials"] = [t for t in state["trials"] if t.get("hash") != r["hash"]] + [r]
        rows.append(f"| {r['file']} | {r['stage']} | {r.get('sharpe')} | {r.get('max_dd','-')} | {r.get('trades','-')} | "
                    f"{r.get('win_rate','-')} | {r.get('expectancy_R','-')} | {r.get('profit_factor','-')} | "
                    f"{r.get('null_p','-')} | {r.get('dsr','-')} | {r.get('fold_sharpes','-')} | {r['passed']} |")
        yearly.append(f"{r['file']} yearly: {r.get('yearly','-')}")
    memory.save(state); os.makedirs("results", exist_ok=True)
    open("results/last_stock.md", "w").write("\n".join(rows + [""] + yearly))

if __name__ == "__main__":
    main(sys.argv[1:])
