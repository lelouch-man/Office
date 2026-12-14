import json, os, pandas as pd
from office import config as C, data, backtest as B, agents, memory

def main():
    state = memory.load()
    d = data.load(C.SYMBOLS, C.START)
    last = max(df.index[-1] for df in d.values())
    cut = last - pd.DateOffset(months=C.HOLDOUT_MONTHS)
    os.makedirs("strategies/candidates", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    for _ in range(C.CANDIDATES_PER_RUN):
        c = agents.strategist(state["lessons"],
            [(t["name"], t["sharpe"], t["passed"]) for t in state["trials"]])
        rec = {"name": c["name"], "date": str(last.date()), "passed": False, "stage": "start"}
        try:
            v = agents.judge(c)
            if not v["approved"]:
                rec.update(stage="judge_rejected", issues=v["issues"]); raise StopIteration
            fn = B.compile_signal(c["code"])
            if not all(B.causal_check(fn, df) for df in d.values()):
                rec.update(stage="failed_causality"); raise StopIteration
            rets = B.strat_returns(fn, d, C.COST_BPS)
            research, holdout, fold_srs = B.evaluate(rets, cut, C.N_FOLDS)
            trial_srs = [t["sr_daily"] for t in state["trials"] if "sr_daily" in t]
            rec.update(sharpe=round(B.sharpe(research), 2), sr_daily=B.sharpe(research, False),
                       max_dd=round(B.max_drawdown(research), 3), fold_sharpes=[round(x, 2) for x in fold_srs])
            dsr = B.deflated_sharpe(research, trial_srs + [rec["sr_daily"]])
            post = research[research.index >= C.LLM_CUTOFF]
            rec.update(dsr=round(dsr, 3), post_cutoff_sharpe=round(B.sharpe(post), 2) if len(post) > 60 else None)
            gate = (dsr > 0.95 and sum(s > 0 for s in fold_srs) >= C.N_FOLDS - 1)
            rec["stage"] = "research_gate"
            if gate:
                rec["holdout_sharpe"] = round(B.sharpe(holdout), 2)   # holdout touched once
                rec["passed"] = rec["holdout_sharpe"] > 0
                rec["stage"] = "holdout"
            if rec["passed"]:
                fname = c["name"].lower().replace(" ", "_")[:40]
                open(f"strategies/candidates/{fname}.py", "w").write(c["code"])
        except StopIteration:
            pass
        except Exception as e:
            rec.update(stage="error", error=str(e)[:200])
        rec["sharpe"] = rec.get("sharpe", 0.0)
        state["trials"].append(rec)
        try:
            state["lessons"].append(agents.reviewer(c, rec)["lesson"])
        except Exception:
            pass
        memory.save(state)
        print(json.dumps(rec))
    json.dump(state["trials"][-C.CANDIDATES_PER_RUN:], open("results/latest.json", "w"), indent=2)

if __name__ == "__main__":
    main()
