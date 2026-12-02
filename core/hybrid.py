
def fetch_betbetter_picks():
    """Fetch Bet Better's model probabilities for soccer."""
    try:
        import betbetter
        # Get picks for soccer (EPL, La Liga, etc.)
        feed = betbetter.get_picks("soccer")
        picks = feed.get("picks", [])
        
        rows = []
        for p in picks:
            # We need to map Bet Better's game string to Home/Away teams
            game_str = p.get("game", "")
            if " vs " in game_str:
                home, away = game_str.split(" vs ")
            elif " - " in game_str:
                home, away = game_str.split(" - ")
            else:
                continue
                
            rows.append({
                "HomeTeam": home.strip(),
                "AwayTeam": away.strip(),
                "League": "BetBetter", 
                "Date": p.get("gameTimeUtc"),
                "B365H": None, 
                "B365D": None,
                "B365A": None,
                "BetBetter_Selection": p.get("selection"),
                "BetBetter_Prob": p.get("modelProbabilityPct"),
                "BetBetter_FairOdds": p.get("fairOdds")
            })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Bet Better API Error: {e}")
        return pd.DataFrame()
