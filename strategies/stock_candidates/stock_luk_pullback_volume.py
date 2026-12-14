PARAMS = {"risk": 0.005, "max_pos": 8, "max_expo": 0.35, "pos_cap": 0.15, "max_hold": 40}

def _adr(df):
    return (df["high"] / df["low"]).rolling(20).mean() - 1

def entry(df, rs):
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    e9, e21, e50 = [c.ewm(span=n, adjust=False).mean() for n in (9, 21, 50)]
    lead = (e9 > e21) & (e21 > e50)
    touched = (l <= e21 * 1.01).astype(float).rolling(3).max() == 1
    reversal = (c > h.shift(1)) & (c > e9)
    volume_confirmed = v > v.shift(1).rolling(20).mean()
    ok = lead & touched & reversal & (_adr(df) >= 0.05) & ((c * v).rolling(20).mean() >= 1e7)
    return (ok & volume_confirmed).fillna(False)

def stop(df, rs):
    dist = (df["close"] - df["low"]) / df["close"]
    return df["low"].where(dist <= 0.5 * _adr(df))

def trail(df, rs):
    return df["close"].ewm(span=9, adjust=False).mean()
