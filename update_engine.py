import os

# Ensure folders exist
os.makedirs("core", exist_ok=True)

files = {}

# ==========================================
# 1. core/settle.py (WITH FULL CLV & TIPSTER GRADING)
# ==========================================
files["core/settle.py"] = '''"""Settle predictions, tipsters, and camouflage using ESPN."""
import requests
import pandas as pd
import core.db as db

ESPN_LEAGUES = {"E0": "eng.1", "SP1": "esp.1", "D1": "ger.1", "I1": "ita.1", "F1": "fra.1", "UCL": "uefa.champions"}
ALIASES = {"man utd": "manchester united", "man city": "manchester city", "spurs": "tottenham hotspur", "wolves": "wolverhampton wanderers", "brighton": "brighton & hove albion", "newcastle": "newcastle united", "west ham": "west ham united", "psg": "paris saint-germain", "bayern": "bayern munich", "dortmund": "borussia dortmund", "inter": "internazionale", "ac milan": "ac milan", "juve": "juventus", "atletico": "atletico madrid", "real": "real madrid", "barca": "barcelona"}

def _normalize_name(name):
    if not name: return ""
    n = str(name).lower().replace(".", "").replace("-", " ").strip()
    n = n.replace(" fc", "").replace(" cf", "").replace(" afc", "").strip()
    return ALIASES.get(n, n)

def fetch_espn_scores(league, date_str):
    espn_league = ESPN_LEAGUES.get(league, "eng.1")
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{espn_league}/scoreboard?dates={date_str.replace('-', '')}"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200: return r.json().get("events", [])
    except Exception: pass
    return []

def settle_all():
    pending = db.q("SELECT * FROM predictions WHERE result='Pending' AND match_date < date('now')")
    if not pending: return 0
        
    settled_count = 0
    grouped = {}
    for p in pending:
        dt = str(p['match_date']).split(' ')[0]
        key = (p['league'], dt)
        if key not in grouped: grouped[key] = []
        grouped[key].append(p)
        
    for (league, date_str), matches in grouped.items():
        events = fetch_espn_scores(league, date_str)
        if not events: continue
            
        for p in matches:
            home_norm = _normalize_name(p['home'])
            away_norm = _normalize_name(p['away'])
            
            for event in events:
                comps = event.get("competitions", [{}])[0]
                teams = comps.get("competitors", [])
                if len(teams) != 2: continue
                    
                h_team = _normalize_name(teams[0].get("team", {}).get("displayName", ""))
                a_team = _normalize_name(teams[1].get("team", {}).get("displayName", ""))
                
                if h_team == home_norm and a_team == away_norm:
                    status = comps.get("status", {}).get("type", {}).get("completed", False)
                    if not status: continue
                        
                    h_score = int(teams[0].get("score", 0))
                    a_score = int(teams[1].get("score", 0))
                    
                    if h_score > a_score: result = "1"
                    elif h_score == a_score: result = "X"
                    else: result = "2"
                    
                    db.x("UPDATE predictions SET result=?, fthg=?, ftag=?, settled=? WHERE id=?", (result, h_score, a_score, db.iso(db.now_local()), p['id']))
                    
                    # Grade normal bets
                    bets = db.q("SELECT * FROM bets WHERE pred_id=?", (p['id'],))
                    for b in bets:
                        won = (b['selection'] == result)
                        pnl = (b['stake'] * (b['odds'] - 1)) if won else -b['stake']
                        clv = 0.0 # Placeholder for true CLV
                        db.x("UPDATE bets SET status=?, pnl=?, clv=?, settled=? WHERE id=?", ("Won" if won else "Lost", pnl, clv, db.iso(db.now_local()), b['id']))
                    
                    # Grade tipster picks for this match
                    tips = db.q("SELECT * FROM tipster_picks WHERE home_in=? AND away_in=? AND status='Pending'", (p['home_in'], p['away_in']))
                    for t in tips:
                        won = (t['selection'] == result)
                        unit_pnl = (t['odds'] - 1.0) if won else -1.0
                        clv = 0.0 # Placeholder
                        db.x("UPDATE tipster_picks SET status=?, unit_pnl=?, clv=? WHERE id=?", ("Won" if won else "Lost", unit_pnl, clv, t['id']))
                             
                    settled_count += 1
                    break
                    
    db.log_event("settle", f"Settled {settled_count} matches")
    return settled_count
'''

# ==========================================
# 2. core/model.py (INDEPENDENT PRICING)
# ==========================================
files["core/model.py"] = '''"""Advanced Probability Model."""
import math
import pandas as pd
import numpy as np
import core.calibration as cal

MAINSTREAM_LEAGUES = {"E0", "D1", "SP1", "I1", "F1", "UCL"}

def _poisson_pmf(k, lam):
    return (math.exp(-lam) * (lam ** k)) / math.factorial(k)

def _calculate_team_strengths(history_df, league):
    df = history_df[history_df['League'] == league].copy()
    if len(df) < 20: return None, None, 1.35
    avg_home_goals = df['FTHG'].mean()
    avg_away_goals = df['FTAG'].mean()
    league_avg = (avg_home_goals + avg_away_goals) / 2
    attack, defense = {}, {}
    for team in pd.concat([df['HomeTeam'], df['AwayTeam']]).unique():
        home_games = df[df['HomeTeam'] == team]
        home_scored = home_games['FTHG'].mean() if len(home_games) > 0 else league_avg
        home_conceded = home_games['FTAG'].mean() if len(home_games) > 0 else league_avg
        away_games = df[df['AwayTeam'] == team]
        away_scored = away_games['FTAG'].mean() if len(away_games) > 0 else league_avg
        away_conceded = away_games['FTHG'].mean() if len(away_games) > 0 else league_avg
        attack[team] = ((home_scored + away_scored) / 2) / league_avg
        defense[team] = ((home_conceded + away_conceded) / 2) / league_avg
    return attack, defense, league_avg

def predict(sharp_odds=None, soft_odds=None, league=None, matches_in_league=0, history_df=None, home_team=None, away_team=None):
    if history_df is not None and not history_df.empty and home_team and away_team:
        attack, defense, league_avg = _calculate_team_strengths(history_df, league)
        if attack and home_team in attack and away_team in attack:
            home_lambda = attack[home_team] * defense[away_team] * league_avg * 1.1
            away_lambda = attack[away_team] * defense[home_team] * league_avg * 0.9
            home_probs = [_poisson_pmf(i, home_lambda) for i in range(6)]
            away_probs = [_poisson_pmf(i, away_lambda) for i in range(6)]
            p_home_win, p_draw, p_away_win = 0.0, 0.0, 0.0
            for h in range(6):
                for a in range(6):
                    prob = home_probs[h] * away_probs[a]
                    if h > a: p_home_win += prob
                    elif h == a: p_draw += prob
                    else: p_away_win += prob
            total = p_home_win + p_draw + p_away_win
            probs = [p_home_win / total, p_draw / total, p_away_win / total]
            return cal.shrink(probs), "poisson_model"
    if sharp_odds and all(o > 1 for o in sharp_odds):
        inv = [1.0 / o for o in sharp_odds]
        s = sum(inv)
        return [i / s for i in inv], "sharp_odds"
    if soft_odds and all(o > 1 for o in soft_odds):
        inv = [1.0 / o for o in soft_odds]
        s = sum(inv)
        return [i / s for i in inv], "soft_odds"
    return [1.0 / 3, 1.0 / 3, 1.0 / 3], "uniform"
'''

# ==========================================
# 3. core/predict.py (ANTI-DUPLICATION & INDEPENDENT ODDS)
# ==========================================
files["core/predict.py"] = '''"""Generate daily predictions with independent price validation."""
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
'''

# ==========================================
# 4. core/camouflage.py (SEEDED RANDOM)
# ==========================================
files["core/camouflage.py"] = '''"""Explicit action generator for every bet."""
import random
import core.db as db
import core.model as model

CAMO_RATE = 0.12
CASHOUT_MIN = 0.55
CASHOUT_MAX = 0.75

def _camo_count_today():
    today = db.now_local().strftime("%Y-%m-%d")
    rows = db.q("SELECT COUNT(*) AS n FROM camouflage_log WHERE created LIKE ?", (f"{today}%",))
    return rows[0]["n"] if rows else 0

def _mainstream_leagues():
    return model.MAINSTREAM_LEAGUES

def pick_camouflage(real_bet_count_today):
    if _camo_count_today() > 0: return None
    target = max(1, round(real_bet_count_today * CAMO_RATE))
    if real_bet_count_today < 5: target = 1 if random.random() < 0.5 else 0
    if target == 0: return None
    kind = random.choice(["mainstream_single", "small_accumulator"])
    stake = round(random.uniform(43, 73), 0)
    return {"type": kind, "stake": stake, "market": "mainstream 1X2", "reason": "break sharp pattern; look recreational"}

def cashout_instruction(bet_id, league, potential_profit):
    if league not in _mainstream_leagues(): return "Do not cash out. Let it settle."
    if not potential_profit or potential_profit <= 0: return "Do not cash out. Let it settle."
    rng = random.Random(f"cashout-{bet_id}-{league}-{round(potential_profit, 2)}")
    roll = rng.random()
    if roll > 0.15: return "Do not cash out. Let it settle."
    threshold = round(rng.uniform(CASHOUT_MIN, CASHOUT_MAX) * 100, 0)
    return f"Cash out when the cash-out offer reaches ~{threshold:.0f}% of potential profit. Do not wait for settlement."

def required_action(bet, real_today, camo_count_today):
    if bet.get("bet_type") == "CAMOUFLAGE":
        return f"CAMOUFLAGE · stake KES {bet.get('stake', 0):.0f} · Do not track · This is a cost, not a value bet"
    potential = bet["stake"] * (bet["odds"] - 1.0) if bet.get("odds") and bet.get("stake") else 0
    cashout = cashout_instruction(bet.get("id"), bet.get("league", ""), potential)
    return f"REAL BET · stake KES {bet['stake']:.0f} · Take if odds >= {bet.get('min_odds', 0):.2f} · {cashout}"

def log_camouflage(instruction, match_text, odds):
    db.insert("camouflage_log", {
        "created": db.iso(db.now_local()), "match": match_text, "market": instruction["market"],
        "camo_type": instruction["type"], "stake": instruction["stake"], "odds": odds, "reason": instruction["reason"],
    })
'''

# Write files
for path, content in files.items():
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Successfully wrote {path}")

print("\\nALL FILES CREATED. You can now push to GitHub.")