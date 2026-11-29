"""Settle predictions, tipsters, and camouflage using ESPN."""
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
