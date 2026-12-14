PARAMS = {"risk": 0.0075, "max_pos": 8, "max_expo": 1.0, "pos_cap": 0.25, "max_hold": 120}

# Variant of stock_minervini_sepa.py. Three changes vs baseline:
# 1) rs threshold 70 -> 85
# 2) stop floor: 5-day low -> 10-day low
# 3) trail: 50-day SMA -> 21-day EMA

def entry(df, rs):
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    s50, s150, s200 = [c.rolling(n).mean() for n in (50, 150, 200)]
    hi52, lo52 = h.rolling(252).max(), l.rolling(252).min()
    template = ((c > s150) & (c > s200) & (s150 > s200) & (s200 > s200.shift(21)) & (s50 > s150)
                & (c > s50) & (c >= 1.3 * lo52) & (c >= 0.75 * hi52) & (rs >= 85))
    rng = (h - l) / c
    contracting = rng.shift(1).rolling(10).mean() < 0.6 * rng.shift(1).rolling(40).mean()
    dry = v.shift(1).rolling(10).mean() < v.shift(1).rolling(50).mean()
    pivot = (c > h.shift(1).rolling(15).max()) & (v >= 1.4 * v.rolling(50).mean())
    return (template & contracting & dry & pivot & ((c * v).rolling(20).mean() >= 1e7)).fillna(False)

def stop(df, rs):
    return np.maximum(df["close"] * 0.92, df["low"].rolling(10).min())

def trail(df, rs):
    return df["close"].ewm(span=21, adjust=False).mean()
