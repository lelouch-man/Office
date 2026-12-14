PARAMS = {"risk": 0.005, "max_pos": 10, "max_expo": 1.0, "pos_cap": 0.25, "max_hold": 60}

def _adr(df):
    return (df["high"] / df["low"]).rolling(20).mean() - 1

def entry(df, rs):
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    sma10, sma20, sma50 = [c.rolling(n).mean() for n in (10, 20, 50)]
    adr = _adr(df)
    dollar_vol = (c * v).rolling(20).mean()
    prior_run = c.shift(5) / l.rolling(60).min() - 1
    surfing = ((c > sma20) & (sma10 > sma20)).astype(float).rolling(5).min() == 1
    tight = (h.rolling(5).max() - l.rolling(5).min()) / c < adr * 3
    breakout = (c > h.shift(1).rolling(5).max()) & (v > v.rolling(20).mean())
    ok = breakout & surfing & tight & (prior_run >= 0.30) & (adr >= 0.04) & (dollar_vol >= 1e7) & (c >= 5) & (c > sma50)
    return ok.fillna(False)

def stop(df, rs):
    dist = (df["close"] - df["low"]) / df["close"]
    return df["low"].where(dist <= _adr(df))

def trail(df, rs):
    return df["close"].rolling(10).mean()
