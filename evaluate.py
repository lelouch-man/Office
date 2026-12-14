import sys, os, hashlib
import pandas as pd
from office import config as C, data, backtest as B, memory

def evaluate(path, d, cut, state):
    code = open(path).read()
    h = hashlib.sha1(code.encode()).hexdigest()[:10]
    rec = {"file": os.path.basename(path), "hash": h, "passed": False, "stage": "start", "sharpe": 0.0}
    try:
        fn = B.compile_signal(code)
        if not all(B.causal_check(fn, df) for df in d.values()):
            rec["stage"] = "failed_causality"; return rec
        rets = B.strat_returns(fn, d, C.COST_BPS)
        research, holdout, folds = B.evaluate(rets, cut, C.N_FOLDS)
        prior = [t["sr_daily"] for t in state["trials"] if "sr_daily" in t and t.get("hash") != h]
        sr_d = B.sharpe(research, False)
        post = research[research.index >= C.LLM_CUTOFF]
        rec.update(sharpe=round(B.sharpe(research), 2), sr_daily=sr_d,
                   max_dd=round(B.max_drawdown(research), 3),
                   fold_sharpes=[round(x, 2) for x in folds],
                   dsr=round(B.deflated_sharpe(research, prior + [sr_d]), 3),
                   post_cutoff_sharpe=round(B.sharpe(post), 2) if len(post) > 60 else None,
                   stage="research_gate")
        if rec["dsr"] > 0.95 and sum(s > 0 for s in folds) >= C.N_FOLDS - 1:
            rec["holdout_ok"] = bool(B.sharpe(holdout) > 0)   # pass/fail only, number is never shown
            rec["passed"] = rec["holdout_ok"]
            rec["stage"] = "holdout"
    except Exception as e:
        rec.update(stage="error", error=str(e)[:150])
    return rec

def main(paths):
    state = memory.load()
    d = data.load(C.SYMBOLS, C.START)
    last = max(df.index[-1] for df in d.values())
    cut = last - pd.DateOffset(months=C.HOLDOUT_MONTHS)
    rows = ["| file | stage | Sharpe | max DD | fold Sharpes | DSR | post-cutoff Sharpe | passed |",
            "|---|---|---|---|---|---|---|---|"]
    for p in paths:
        r = evaluate(p, d, cut, state)
        state["trials"] = [t for t in state["trials"] if t.get("hash") != r["hash"]] + [r]
        rows.append(f"| {r['file']} | {r['stage']} | {r.get('sharpe')} | {r.get('max_dd','-')} | "
                    f"{r.get('fold_sharpes','-')} | {r.get('dsr','-')} | {r.get('post_cutoff_sharpe','-')} | {r['passed']} |")
    memory.save(state)
    os.makedirs("results", exist_ok=True)
    open("results/last.md", "w").write("\n".join(rows))

if __name__ == "__main__":
    main(sys.argv[1:])
