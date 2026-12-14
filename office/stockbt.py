import numpy as np, pandas as pd

def prep(data):
    idx = data["SPY"].index
    g = lambda col: pd.DataFrame({s: d[col] for s, d in data.items()}).reindex(idx)
    O, H, L, C = g("open"), g("high"), g("low"), g("close")
    RS = (C / C.shift(252) - 1).rank(axis=1, pct=True) * 100
    return {"idx": idx, "O": O, "H": H, "L": L, "C": C, "Cf": C.ffill(), "RS": RS}

def signals(ns, data, M):
    idx = M["idx"]; E, S, T = {}, {}, {}
    for s, d in data.items():
        rs = M["RS"][s].reindex(d.index)
        E[s] = ns["entry"](d, rs).reindex(idx).fillna(False).astype(bool)
        S[s] = ns["stop"](d, rs).reindex(idx).astype(float)
        T[s] = ns["trail"](d, rs).reindex(idx).astype(float)
    E = pd.DataFrame(E); E["SPY"] = False
    return E, pd.DataFrame(S), pd.DataFrame(T)

def simulate(M, E, S, T, P, cost_bps):
    Oa, La, Ca, Cf = (M[k].values for k in ("O", "L", "C", "Cf"))
    Ea, Sa, Ta = E.values, S.values, T.values
    Ra = np.nan_to_num(M["RS"].values, nan=-1)
    names, idx = list(M["C"].columns), M["idx"]; n = len(idx)
    risk = min(P.get("risk", 0.005), 0.01); max_pos = int(P.get("max_pos", 10))
    max_expo = min(P.get("max_expo", 1.0), 1.0); cap = min(P.get("pos_cap", 0.25), 0.25)
    max_hold = int(P.get("max_hold", 60)); k = cost_bps / 1e4
    cash, pos, eq, trades = 1.0, {}, np.ones(n), []

    def close(j, px, t):
        nonlocal cash
        sh, stop, epx, days, flag, r0, t0 = pos.pop(j)
        cash += sh * px * (1 - k)
        trades.append((names[j], idx[t0], idx[t], (px - epx) / r0, px / epx - 1))

    for t in range(1, n):
        for j in list(pos):
            p = pos[j]; o, l = Oa[t, j], La[t, j]
            if np.isnan(o):
                continue
            if l <= p[1]:
                close(j, min(o, p[1]), t)
            elif p[4]:
                close(j, o, t)
        eq0 = eq[t - 1]
        expo = sum(p[0] * Cf[t - 1, j] for j, p in pos.items())
        cand = [j for j in np.where(Ea[t - 1] & ~np.isnan(Sa[t - 1]) & ~np.isnan(Oa[t]))[0] if j not in pos]
        cand.sort(key=lambda j: -Ra[t - 1, j])
        for j in cand:
            if len(pos) >= max_pos:
                break
            o, stop = Oa[t, j], Sa[t - 1, j]
            if stop >= o:
                continue
            r0 = o - stop
            val = min(eq0 * risk * o / r0, eq0 * cap)
            if val * (1 + k) > cash or expo + val > max_expo * eq0:
                continue
            cash -= val * (1 + k); expo += val
            pos[j] = [val / o, stop, o, 0, False, r0, t]
            if La[t, j] <= stop:
                close(j, stop, t)
        for j, p in pos.items():
            p[3] += 1
            c = Ca[t, j]
            if not np.isnan(c) and (c < Ta[t, j] or p[3] >= max_hold):
                p[4] = True
        eq[t] = cash + sum(p[0] * Cf[t, j] for j, p in pos.items())
    rets = pd.Series(eq, index=idx).pct_change().fillna(0)
    return rets, pd.DataFrame(trades, columns=["sym", "entry", "exit", "R", "ret"])

def null_sharpes(M, E, S, T, P, cost_bps, sharpe_fn, cut, n=20):
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        E2 = E.copy()
        for c in E2.columns:
            E2[c] = np.roll(E2[c].values, int(rng.integers(60, len(E2) - 60)))
        r, _ = simulate(M, E2, S, T, P, cost_bps)
        out.append(sharpe_fn(r[r.index < cut]))
    return out
