from office.llm import ask_json

STRATEGIST = """You are a quant researcher. Propose ONE rule-based daily strategy for liquid US ETFs.
Return JSON: {"name": str, "hypothesis": str, "code": str}.
code must define `def signal(df):` where df has columns open, high, low, close, volume (DatetimeIndex)
and return a pd.Series of 0/1 (long/flat) aligned to df.index. Use only np and pd (already imported,
no import statements). The value at each row may use ONLY data up to that row. Never use shift(-n).
Base ideas on economic reasoning, not on remembered historical events. Keep parameters few."""

JUDGE = """You are a sceptical code reviewer. Check the strategy code for look-ahead bias, data leakage,
parameter over-tuning, and non-economic reasoning. Return JSON: {"approved": bool, "issues": [str]}."""

REVIEWER = """You review backtest results. Return JSON: {"lesson": str} with ONE concrete,
reusable lesson (max 25 words) for future strategy design."""

def strategist(lessons, past):
    return ask_json(STRATEGIST, f"Lessons so far: {lessons[-15:]}\nPrevious trials (name, sharpe, passed): {past[-20:]}\nPropose something different.")

def judge(c):
    return ask_json(JUDGE, f"Hypothesis: {c['hypothesis']}\nCode:\n{c['code']}")

def reviewer(c, report):
    return ask_json(REVIEWER, f"Strategy: {c['name']} - {c['hypothesis']}\nResults: {report}")
