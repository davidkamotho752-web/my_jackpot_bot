
"""Hybrid Engine: Compares Bet Better model vs Bookmaker odds."""
import core.db as db

def find_betbetter_edges(bookie_odds_df):
    """
    Compares Bet Better fair odds against bookmaker prices.
    If the bookmaker price is higher than Bet Better's fair odds, it's a value bet.
    """
    edges = []
    
    # 1. Get Bet Better picks
    import core.live_api as live_api
    bb_picks = live_api.fetch_betbetter_picks()
    
    if bb_picks.empty:
        return []

    # 2. Loop through Bet Better picks
    for _, bb in bb_picks.iterrows():
        # Find the matching match in the bookmaker data
        match = bookie_odds_df[
            (bookie_odds_df['HomeTeam'].str.lower() == bb['HomeTeam'].lower()) & 
            (bookie_odds_df['AwayTeam'].str.lower() == bb['AwayTeam'].lower())
        ]
        
        if match.empty:
            continue
            
        row = match.iloc[0]
        
        # Determine which bookmaker odd to compare based on Bet Better's selection
        sel = bb['BetBetter_Selection'].lower()
        fair_odds = bb['BetBetter_FairOdds']
        
        if "home" in sel or bb['HomeTeam'].lower() in sel:
            bookie_price = row['B365H']
            selection = "1"
        elif "draw" in sel:
            bookie_price = row['B365D']
            selection = "X"
        elif "away" in sel or bb['AwayTeam'].lower() in sel:
            bookie_price = row['B365A']
            selection = "2"
        else:
            continue
            
        # THE HYBRID EDGE CALCULATION
        if bookie_price and fair_odds and bookie_price > fair_odds:
            edge_pct = ((bookie_price - fair_odds) / fair_odds) * 100
            
            if edge_pct >= 3.0:
                edges.append({
                    "Match": f"{bb['HomeTeam']} vs {bb['AwayTeam']}",
                    "Selection": selection,
                    "Bookie Odds": bookie_price,
                    "BetBetter Fair Odds": fair_odds,
                    "Edge %": round(edge_pct, 2),
                    "Source": "BetBetter Model"
                })
                
    return edges
