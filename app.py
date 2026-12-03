
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
import core.db as db
import core.fixtures as fixtures
import core.predict as predict
import core.tax as tax
import core.camouflage as camo
import core.settle as settle
import core.team_resolve as team_resolve
import core.hybrid as hybrid

# Auto-initialize the cloud database
try:
    from db_init import main as init_db
    init_db()
except Exception:
    pass

st.set_page_config(page_title="Bet Engine", layout="wide", initial_sidebar_state="collapsed")

st.title("⚽ Bet Engine")
st.markdown("A free, self-hosted football betting analytics system.")

with st.sidebar:
    st.header("Controls")
    mode = st.radio("Mode", ["PAPER", "LIVE"], index=0)
    st.markdown("---")
    
    if st.button("Refresh Upcoming Fixtures"):
        with st.spinner("Downloading latest matches..."):
            df = pd.DataFrame()
            try:
                import core.live_api as live_api
                df = live_api.fetch_live_fixtures()
                st.session_state['last_fixtures'] = df 
            except Exception:
                pass
            
            if df.empty:
                try:
                    df = fixtures.download(days_back=7, max_seasons=1)
                    st.session_state['last_fixtures'] = df
                except Exception:
                    pass
            
            if not df.empty:
                predict.run(df, source="manual")
                st.success(f"Loaded {len(df)} matches and generated predictions!")
            else:
                st.error("No upcoming fixtures found in either source.")

    if st.button("Settle Results"):
        with st.spinner("Checking ESPN for final scores and CLV..."):
            n = settle.settle_all()
            st.success(f"Settled {n} matches and calculated CLV.")

    st.markdown("---")
    with st.expander("➕ Add a Team not in the list"):
        new_team = st.text_input("Team Name (exactly as SportyBet shows it)")
        if st.button("Save Team"):
            if new_team:
                team_resolve.add_custom(new_team)
                st.success(f"Added {new_team}!")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Daily Bets", "Jackpot", "Learning", "Bankroll", "Tipsters"])

with tab1:
    st.header("Daily Recommendations")
    
    # --- HYBRID ENGINE SECTION ---
    st.subheader("🤖 Bet Better Model Edges (Automated)")
    with st.spinner("Checking Bet Better vs Bookmakers..."):
        try:
            if 'last_fixtures' in st.session_state and not st.session_state['last_fixtures'].empty:
                edges = hybrid.find_betbetter_edges(st.session_state['last_fixtures'])
                
                if edges:
                    for edge in edges:
                        st.success(f"**VALUE DETECTED** | {edge['Match']} | Pick: {edge['Selection']} | Bookie: {edge['Bookie Odds']} | BetBetter Fair: {edge['BetBetter Fair Odds']} | Edge: {edge['Edge %']}%")
                else:
                    st.info("No edges found between Bet Better and bookmaker odds today.")
            else:
                st.warning("Please click 'Refresh Upcoming Fixtures' in the sidebar first.")
        except Exception as e:
            st.warning(f"Hybrid engine waiting for data... ({e})")

    st.markdown("---")
    # --- STANDARD PREDICTOR SECTION ---
    st.subheader("📊 Engine Predictions")
    with st.expander("ℹ️ How to use this / Why this matters"):
        st.write("This panel shows matches in the future that passed the model's edge threshold.")
        
    preds = db.q("SELECT * FROM predictions WHERE result='Pending' ORDER BY match_date ASC")
    if not preds:
        st.info("No upcoming predictions.")
    else:
        bets = [p for p in preds if p['decision'] == 'BET']
        skips = [p for p in preds if p['decision'] == 'SKIP']
        
        if not bets:
            st.success("No qualifying upcoming bets. SKIP is the expected answer most days.")
        else:
            for b in bets:
                action = camo.required_action(b, len(bets), 0)
                st.info(f"**{b['match_date']}** | **{b['home']} vs {b['away']}** | {b['selection']} | Odds: {b['odds']:.2f} | {action}")
        
        if skips:
            with st.expander("Show matches checked but skipped (no edge or no odds)"):
                for s in skips:
                    st.text(f"{s['match_date']} | {s['home']} vs {s['away']} - SKIP")

with tab2:
    st.header("Sporty 13 Jackpot")
    with st.expander("ℹ️ How to use this / Why this matters"):
        st.write("Fill the 13 slots in SportyBet's order, or paste all 13 at once.")
    
    if "sj_df" not in st.session_state:
        st.session_state.sj_df = pd.DataFrame({
            "Home": [""] * 13, "Away": [""] * 13, 
            "Odds 1": [np.nan] * 13, "Odds X": [np.nan] * 13, "Odds 2": [np.nan] * 13
        }, index=range(1, 14))
    
    with st.expander("Faster: paste all 13 at once"):
        txt = st.text_area("Home vs Away 1 X 2", height=100, key="sj_paste")
        if st.button("Fill the 13 slots from this"):
            if txt:
                lines = [l.strip() for l in txt.split('\n') if l.strip()]
                rows = []
                for line in lines[:13]:
                    parts = line.replace(" vs ", " ").split()
                    if len(parts) >= 5:
                        try:
                            rows.append({
                                "Home": parts[0], "Away": parts[1], 
                                "Odds 1": float(parts[2]), "Odds X": float(parts[3]), "Odds 2": float(parts[4])
                            })
                        except ValueError:
                            pass
                
                if rows:
                    df = pd.DataFrame(rows)
                    for _ in range(13 - len(df)):
                        df.loc[len(df)] = {"Home": "", "Away": "", "Odds 1": np.nan, "Odds X": np.nan, "Odds 2": np.nan}
                    df.index = range(1, 14)
                    st.session_state.sj_df = df
                    st.rerun()

    custom_ = list(db.get("custom_teams", []) or [])
    known_ = set([r['home'] for r in db.q("SELECT DISTINCT home FROM predictions")] + [r['away'] for r in db.q("SELECT DISTINCT away FROM predictions")])
    opts_ = [""] + sorted(list(known_) + custom_)
    
    cfg_ = {c: st.column_config.NumberColumn(c, min_value=1.01, format="%.2f") for c in ("Odds 1", "Odds X", "Odds 2")}
    for c in ("Home", "Away"):
        cfg_[c] = st.column_config.SelectboxColumn(c, options=opts_, required=False, width="medium") if len(opts_) > 1 else st.column_config.TextColumn(c)

    ed = st.data_editor(st.session_state.sj_df, key="sj_editor", num_rows="fixed", hide_index=False, column_config=cfg_, height=35 * 14 + 3)
    
    odds_ok = ed[["Odds 1", "Odds X", "Odds 2"]].apply(pd.to_numeric, errors="coerce").fillna(0) > 1
    complete = (ed["Home"].astype(str).str.strip() != "") & (ed["Away"].astype(str).str.strip() != "") & odds_ok.all(axis=1)
    todo = [int(i) for i in ed.index[~complete]]
    
    if todo:
        st.info(f"{13 - len(todo)} of 13 slots complete. Still to fill: slot {', '.join(map(str, todo))}.")
    else:
        st.success("All 13 slots complete! Ticket builder logic coming in V2.")

with tab3:
    st.header("Learning & Post-Mortem")
    st.info("As matches finish and you click 'Settle Results', the engine calculates your CLV and analyzes performance here.")
    
    settled = db.q("SELECT * FROM predictions WHERE result != 'Pending' LIMIT 20")
    if settled:
        df_settled = pd.DataFrame(settled)
        st.dataframe(df_settled[['match_date', 'home', 'away', 'selection', 'result', 'clv']])

with tab4:
    st.header("Bankroll & Camouflage")
    st.metric("Current Paper Balance", f"KES {float(db.get('bankroll', 5000)):,.0f}")
    
    st.subheader("Camouflage Log")
    camo_log = db.q("SELECT * FROM camouflage_log ORDER BY id DESC LIMIT 5")
    if camo_log:
        st.dataframe(pd.DataFrame(camo_log)[['created', 'match', 'stake', 'reason']])
    else:
        st.caption("No camouflage bets logged yet.")

with tab5:
    st.header("Tipsters & Tracking")
    
    with st.expander("📖 THE COMPLETE TIPSTER GUIDE (Click to read)", expanded=False):
        st.markdown("""
        ### 🧠 Bet2Invest (Your Best Source)
        This platform certifies records using **Closing Line Value (CLV)**. 
        * **How to use:** Look for tipsters with a **positive CLV** and **300+ settled bets**.
        * **What to log:** Find their latest pick. Log it in your app *before* the match starts.
        * **The Rule:** If their CLV is negative after 50+ bets, ignore them.
        
        ### 🌐 Oddspedia (The Public Leaderboard)
        Useful for finding names, but noisy.
        * **How to use:** Sort by **Yield**, not Profit. 
        * **What to look for:** A realistic yield (**5% to 15%**) and **200+ tips**.
        * **The Trap:** Ignore anyone showing a yield over 30%; that is luck or unverified odds.
        
        ### 📊 Tipstrr (The Transparent Tracker)
        Shows the full picture, including the bad times.
        * **How to use:** Check their **drawdown history** (how much they lost during their worst streak).
        * **The Warning:** If they hide their losing streaks, treat them as a scam.
        
        ### 🏆 OLBG (The Volume Site)
        Massive database. You must filter it yourself.
        * **How to use:** Look for their **12-month profit** record, not just last week's profit.

        ---
        ### 🚩 The Universal Red Flags (Ignore These)
        1. **"Guaranteed Wins":** No legitimate tipster can guarantee a win.
        2. **Only Winning Screenshots:** If there is no full, dated history, it is cherry-picked.
        3. **Fewer than 100 Picks:** They are just lucky.
        4. **80% Win Rate at 1.90 Odds:** Mathematically almost impossible. Ignore them.
        
        ---
        ### 🔄 How to actually use this with your tool:
        1. **Check the platform** using the dropdown below.
        2. **Filter** for 100+ picks and positive CLV.
        3. **Log the pick** in the form below *before* the match.
        4. **Click "Settle Results"** after the match. Your app calculates their CLV.
        5. **The Decision:** If CLV stays positive after 50 bets, keep them. If not, drop them.
        """)
    
    st.markdown("---")
    st.subheader("Open a Platform")
    
    tipster_site = st.selectbox("🌐 Select a site to open:", ["Select...", "Bet2Invest", "Oddspedia", "Tipstrr", "OLBG"])
    
    if tipster_site == "Bet2Invest":
        st.markdown("👉 **[Open Bet2Invest](https://bet2invest.ca/tipsters/football)** - Look for 300+ settled bets and positive CLV.")
    elif tipster_site == "Oddspedia":
        st.markdown("👉 **[Open Oddspedia](https://oddspedia.com/tips/tipsters-ranking)** - Sort by Yield. Ignore anything over 30%.")
    elif tipster_site == "Tipstrr":
        st.markdown("👉 **[Open Tipstrr](https://tipstrr.com/)** - Check drawdown history.")
    elif tipster_site == "OLBG":
        st.markdown("👉 **[Open OLBG](https://www.olbg.com/best-tipsters/Football/1)** - Look for 12-month profitability.")
        
    st.markdown("---")
    st.subheader("Log a Tipster Pick (Before Kickoff)")
    with st.form("tipster_form"):
        t_name = st.text_input("Tipster Name")
        col1, col2 = st.columns(2)
        t_home = col1.text_input("Home Team")
        t_away = col2.text_input("Away Team")
        col3, col4, col5 = st.columns(3)
        t_date = col3.text_input("Date (YYYY-MM-DD)")
        t_sel = col4.selectbox("Pick", ["1 (Home)", "X (Draw)", "2 (Away)"])
        t_odds = col5.number_input("Odds", min_value=1.01, value=2.00)
        
        if st.form_submit_button("Save Pick"):
            sel_code = t_sel.split(" ")[0]
            db.insert("tipster_picks", {
                "created": db.iso(db.now_local()), 
                "tipster": t_name,
                "home_in": t_home, "away_in": t_away,
                "selection": sel_code, "odds": t_odds, "match_date": t_date
            })
            st.success(f"Saved {t_name}'s pick for {t_home} vs {t_away}!")
