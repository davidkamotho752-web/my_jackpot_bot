"""Advanced Probability Model."""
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
