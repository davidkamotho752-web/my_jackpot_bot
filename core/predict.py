"""Generate daily predictions with independent price validation."""
import numpy as np
import pandas as pd
import core.calibration as cal
import core.db as db
import core.model as model
import core.tax as tax_mod

SEL_LABEL = {"1": "Home Win", "X": "Draw", "2": "Away Win"}
DATE_FMT = "%d/%m/%Y %H:%M"
REQUIRE_INDEPENDENT_PRICE = True
MARKET_HAIRCUT = 0.97
EDGE_MIN = 0.03
MAX_STAKE_PCT = 0.02

def _devig(odds):
    inv = [1.0 / o for o in odds]
    s = sum(inv)
    return [i / s for i in inv]

def _fair_from_row(row):
    dists, used = [], []
    for label, cols in (("avg", ("AvgH", "AvgD", "AvgA")), ("bfe", ("BFEH", "BFED", "BFEA"))):
        vals = [row.get(c) for c in cols]
        if all(v is not None and not pd.isna(v) and v > 1 for v in vals):
            dists.append(_devig([float(v) for v in vals]))
            used.append(label)
    if not dists: return None, None
    return [sum(d[i] for d in dists) / len(dists) for i in range(3)], "+".join(used)

def analyse_row(row, sharp=None, league_count=0):
    o = [row.get("B365H"), row.get("B365D"), row.get("B365A")]
    if any(pd.isna(v) or v <= 1 for v in o):
        return {
            "league": row.get("League"), "home": row["HomeTeam"], "home_in": row["HomeTeam"],
            "away": row["AwayTeam"], "away_in": row["AwayTeam"],
            "o1": None, "ox": None, "o2": None, "pF1": None, "pFX": None, "pF2": None,
            "ref_source": "No odds available", "selection": None, "decision": "SKIP",
            "odds": None, "min_odds": None, "edge_low": None, "stake": 0.0
        }
    if sharp:
        fair, label = _devig(sharp), "given"
    else:
        fair, label = _fair_from_row(row)
    sharp_odds = [1.0 / p for p in fair] if fair else None
    probs, src = model.predict(sharp_odds=sharp_odds, soft_odds=o, league=row.get("League"), matches_in_league=league_count)
    if label: src = f"{src}:{label}"
    edges = [tax_mod.net_edge(p, o[i]) for i, p in enumerate(probs)]
    best = int(np.argmax(edges))
    selection = ["1", "X", "2"][best]
    edge = edges[best]
    odds = o[best]
    haircut = MARKET_HAIRCUT if sharp_odds else cal.current_factor()
    p_low = probs[best] * haircut
    min_odds = tax_mod.min_odds_for(p_low, EDGE_MIN)
    decision = "BET" if edge >= EDGE_MIN and odds >= min_odds else "SKIP"
    if REQUIRE_INDEPENDENT_PRICE and not sharp_odds:
        decision = "SKIP"
        src = f"{src}; no independent price, edge not measurable"
    bankroll = float(db.get("bankroll", 5000))
    stake = cal.kelly_stake(p_low, odds, bankroll, MAX_STAKE_PCT) if decision == "BET" else 0.0
    if decision == "BET" and stake <= 0: decision = "SKIP"
    return {
        "league": row.get("League"), "home": row["HomeTeam"], "home_in": row["HomeTeam"],
        "away": row["AwayTeam"], "away_in": row["AwayTeam"],
        "o1": o[0], "ox": o[1], "o2": o[2],
        "pF1": probs[0], "pFX": probs[1], "pF2": probs[2],
        "pM1": fair[0] if fair else None, "pMX": fair[1] if fair else None, "pM2": fair[2] if fair else None,
        "ref_source": src, "selection": selection, "decision": decision,
        "odds": odds, "min_odds": min_odds, "edge_low": edge, "stake": stake,
    }

def run(df, source="manual", limit=50):
    if df.empty: return []
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam"])
    now = db.now_local()
    created_rows = []
    league_counts = df.groupby("League").size().to_dict() if "League" in df.columns else {}
    existing = {(r["home"], r["away"], r["match_date"]) for r in db.q("SELECT home, away, match_date FROM predictions WHERE result='Pending'")}
    fresh = [(h, a, pd.Timestamp(d).strftime(DATE_FMT)) not in existing for h, a, d in zip(df["HomeTeam"], df["AwayTeam"], df["Date"])]
    df = df[pd.Series(fresh, index=df.index)]
    for _, row in df.head(limit).iterrows():
        res = analyse_row(row, league_count=league_counts.get(row.get("League"), 0))
        if res is None: continue
        payload = {
            "created": db.iso(now), "source": source,
            "match_date": pd.Timestamp(row["Date"]).strftime(DATE_FMT),
            "bet_type": "REAL", "action": "Place bet" if res["decision"] == "BET" else "SKIP",
            **res,
        }
        pid = db.insert("predictions", payload)
        if res["decision"] == "BET":
            db.insert("bets", {
                "pred_id": pid, "created": db.iso(now), "mode": "PAPER",
                "selection": res["selection"], "odds": res["odds"], "stake": res["stake"],
                "home": res["home"], "away": res["away"], "bet_type": "REAL", "decision": "BET",
            })
        created_rows.append(pid)
    return created_rows
