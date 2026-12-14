import glob, os, datetime as dt
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from office import config as C, data, backtest as B

def main():
    files = glob.glob("strategies/promoted/*.py")
    if not files:
        print("no promoted strategies"); return
    fns = [B.compile_signal(open(f).read()) for f in files]
    d = data.load(C.SYMBOLS, C.START)
    tc = TradingClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"], paper=True)
    held = {p.symbol: float(p.market_value) for p in tc.get_all_positions()}
    rows = []
    for s, df in d.items():
        w = sum(float(fn(df).fillna(0).iloc[-1]) for fn in fns) / len(fns)
        diff = w * C.PER_SYMBOL_USD - held.get(s, 0.0)
        if abs(diff) >= 10:
            tc.submit_order(MarketOrderRequest(symbol=s, notional=round(abs(diff), 2),
                side=OrderSide.BUY if diff > 0 else OrderSide.SELL, time_in_force=TimeInForce.DAY))
        rows.append({"time": dt.datetime.utcnow().isoformat(), "symbol": s, "weight": w, "diff_usd": round(diff, 2)})
    os.makedirs("results", exist_ok=True)
    log = "results/paper_log.csv"
    pd.DataFrame(rows).to_csv(log, mode="a", header=not os.path.exists(log), index=False)

if __name__ == "__main__":
    main()
