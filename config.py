SYMBOLS = ["SPY", "QQQ", "IWM", "XLF", "XLK", "XLE", "XLV", "XLY"]
START = "2016-01-01"
HOLDOUT_MONTHS = 6          # untouched final window, used once per candidate
LLM_CUTOFF = "2026-11-30"   # example only: use your model's real date plus margin
COST_BPS = 5                # per unit of turnover (fees + slippage)
N_FOLDS = 5
CANDIDATES_PER_RUN = 3
PER_SYMBOL_USD = 1000       # paper position size per symbol
