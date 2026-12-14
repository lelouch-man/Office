import os
import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment

def load(symbols, start):
    client = StockHistoricalDataClient(os.environ["ALPACA_KEY"], os.environ["ALPACA_SECRET"])
    end = (pd.Timestamp.utcnow() - pd.Timedelta(minutes=20)).to_pydatetime()
    req = StockBarsRequest(symbol_or_symbols=symbols, timeframe=TimeFrame.Day,
                           start=pd.Timestamp(start).to_pydatetime(), end=end,
                           adjustment=Adjustment.ALL)
    df = client.get_stock_bars(req).df
    out = {}
    for s in symbols:
        d = df.xs(s, level="symbol")[["open", "high", "low", "close", "volume"]].copy()
        d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
        out[s] = d
    return out
  
