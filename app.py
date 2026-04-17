"""
app.py  —  MLB Home Run Predictor  (Fully Automatic)
Fetches today's full MLB slate, scores every batter, surfaces the best HR picks.

Run locally:  streamlit run app.py
"""

import datetime
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

import data_fetcher as df_mod
import scorer
import weather as wx

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MLB HR Predictor",
    page_icon="⚾",
    layout="wide",
)

# ── Session state ─────────────────────────────────────────────────────────────
for _k in ("results", "games_info", "last_run"):
    if _k not in st.session_state:
        st.session_state[_k] = None

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    owm_key = st.text_input(
        "OpenWeatherMap API Key",
        type="password",
        value=st.secrets.get("OWM_API_KEY", ""),
        help="Free key from openweathermap.org — enables wind/temp bonus",
    )
    season_year = st.number_input(
        "Season Year",
        min_value=2019,
        max_value=datetime.date.today().year,
        value=datetime.date.today().year,
        step=1,
    )
    top_n = st.select_slider("Show top N players", options=[5, 7, 10], value=5)
    st.divider()
    st.markdown(
        "**Score Weights**\n"
        "- Barrel % 27 %\n"
        "- PM Barrel % (vs pitch mix) 7 %\n"
        "- Exit Velocity 20 %\n"
        "- ISO (last 45d) 10 %\n"
        "- Hard-Hit % 12 %\n"
        "- Launch Angle 8 %\n"
        "- Pitcher Vulnerability 12 %\n"
        "- Weather 2 %\n"
        "- Park Factor 2 %\n"
    )
    st.divider()
    st.caption(
        "Data: [Baseball Savant](https://baseballsavant.mlb.com) via pybaseball · "
        "[MLB Stats API](https://statsapi.mlb.com) · "
        "[OpenWeatherMap](https://openweathermap.org)"
    )

# ── Header ────────────────────────────────────────────────────────────────────
st.title("⚾ MLB Home Run Predictor")
st.caption(
    f"Automatically scores every batter in today's slate  ·  "
    f"{datetime.date.today().strftime('%A, %B %d, %Y')}"
)

# ── Analyze button ─────────────────────────────────────────────────────────────
analyze_btn = st.button(
    "⚾  Analyze Today's Full Slate",
    type="primary",
    use_container_width=True,
)

if analyze_btn:
    results    = []
    warn_log   = []
    games_info = []

    progress = st.progress(0, text="Fetching today's MLB schedule…")

    # ── 1. Today's schedule (MLB Stats API – free, no key) ────────────────────
    try:
        games = df_mod.get_todays_games()
    except Exception as e:
        st.error(f"Could not fetch today's schedule: {e}")
        st.stop()

    if not games:
        st.warning("No MLB games scheduled for today. Check back on a game day! ⚾")
        progress.empty()
        st.stop()

    games_info = games

    # ── 2. Statcast season leaderboards (one call each) ───────────────────────
    progress.progress(0.05, text="Loading Statcast batter leaderboard…")
    try:
        batter_lb = df_mod.get_statcast_batter_stats(season_year, min_bbe=5)
        if "player_id" not in batter_lb.columns:
            raise RuntimeError("player_id column missing from batter leaderboard")
        # Load prior year as fallback for players with few at-bats this season
        try:
            prior_lb = df_mod.get_statcast_batter_stats(season_year - 1, min_bbe=20)
            if "player_id" in prior_lb.columns:
                batter_lb = pd.concat([batter_lb, prior_lb]).drop_duplicates(
                    subset="player_id", keep="first"
                )
        except Exception:
            pass
        batter_idx = batter_lb.set_index("player_id")
        batter_idx.index = batter_idx.index.astype(int)
    except Exception as e:
        st.error(f"Statcast batter leaderboard failed: {e}")
        st.stop()

    progress.progress(0.10, text="Loading Statcast pitcher leaderboard…")
    try:
        pitcher_lb = df_mod.get_statcast_pitcher_stats(season_year, min_bbe=5)
        if "player_id" in pitcher_lb.columns:
            pitcher_idx = pitcher_lb.set_index("player_id")
            pitcher_idx.index = pitcher_idx.index.astype(int)
        else:
            pitcher_idx = pd.DataFrame()
    except Exception as e:
        pitcher_idx = pd.DataFrame()
        warn_log.append(f"Pitcher leaderboard unavailable: {e}")

    # ── 2b. Pitcher pitch arsenals (pitch mix % per pitcher) ─────────────────
    progress.progress(0.11, text="Loading pitcher pitch arsenals…")
    pitcher_arsenal_idx: dict[int, dict[str, float]] = {}
    try:
        p_ars_df = df_mod.get_pitcher_arsenal_stats(season_year)
        if not p_ars_df.empty and "player_id" in p_ars_df.columns:
            # Build {pitcher_id: {pitch_type: usage_fraction, ...}}
            pt_col = "pitch_usage" if "pitch_usage" in p_ars_df.columns else None
            if pt_col:
                for pid_raw, grp in p_ars_df.groupby("player_id"):
                    try:
                        pid = int(pid_raw)
                    except (TypeError, ValueError):
                        continue
                    total = grp[pt_col].sum()
                    if total <= 0:
                        continue
                    pitcher_arsenal_idx[pid] = {
                        str(row["pitch_type"]).upper(): float(row[pt_col]) / total
                        for _, row in grp.iterrows()
                        if pd.notna(row.get("pitch_type"))
                    }
    except Exception as e:
        warn_log.append(f"Pitcher arsenal unavailable: {e}")

    # ── 2c. Batter stats by pitch type ─────────────────────────────────────
    progress.progress(0.12, text="Loading batter arsenal stats (pitch-type splits)…")
    batter_arsenal_idx: pd.DataFrame = pd.DataFrame()
    try:
        ba_df = df_mod.get_batter_arsenal_stats_recent(season_year)
        if not ba_df.empty and "player_id" in ba_df.columns:
            ba_df["player_id"] = ba_df["player_id"].astype(int)
            batter_arsenal_idx = ba_df.set_index("player_id")
    except Exception as e:
        warn_log.append(f"Batter arsenal (pitch-type) unavailable: {e}")

    # ── 2d. Season ISO leaderboard (single pre-fetch, avoids per-player calls) ─
    progress.progress(0.13, text="Loading season ISO leaderboard…")
    iso_idx: dict[int, float] = {}
    try:
        iso_df = df_mod.get_batter_iso_stats(season_year, min_pa=5)
        iso_idx = {
            int(row["player_id"]): float(row["iso"])
            for _, row in iso_df.iterrows()
        }
    except Exception as e:
        warn_log.append(f"ISO leaderboard unavailable: {e}")

    # ── 3. Weather per unique venue (optional) ────────────────────────────────
    progress.progress(0.15, text="Fetching weather for today's parks…")
    park_weather: dict[str, dict]  = {}
    park_bonus:   dict[str, float] = {}
    if owm_key:
        for venue in {g["venue"] for g in games}:
            _, park_info = df_mod.match_park(venue)
            try:
                w = wx.get_stadium_weather(park_info["lat"], park_info["lon"], owm_key)
                park_weather[venue] = w
                park_bonus[venue]   = wx.weather_hr_bonus(w, park_info["cf_bearing"])
            except Exception as e:
                warn_log.append(f"Weather ({venue}): {e}")

    # ── 4. Helpers ────────────────────────────────────────────────────────────
    def pitcher_vuln(pitcher_id) -> tuple[float, float, float, float]:
        """
        Returns (vuln_score, ev_allowed, barrel_pct_allowed, hr_per_9).
        vuln_score: 0.0 (tough) → 1.0 (very hittable).
        """
        ev_def, brl_def, hr9_def = 88.5, 7.0, 1.2
        if pitcher_idx.empty or pitcher_id is None:
            return 0.50, ev_def, brl_def, hr9_def
        try:
            pid = int(pitcher_id)
        except (TypeError, ValueError):
            return 0.50, ev_def, brl_def, hr9_def
        if pid not in pitcher_idx.index:
            return 0.50, ev_def, brl_def, hr9_def
        row = pitcher_idx.loc[pid]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        ev  = float(row.get("avg_hit_speed",  ev_def)  or ev_def)
        brl = float(row.get("brl_percent",     brl_def) or brl_def)
        # Fetch season HR stats from MLB Stats API (fast, cached implicitly per run)
        hr_info = df_mod.get_pitcher_hr_stats(pid, season_year)
        ip      = max(hr_info["ip"], 1.0)
        hr_per_9 = round((hr_info["hr_allowed"] / ip) * 9.0, 3)
        vuln = scorer.compute_pitcher_vulnerability_score(
            ev_allowed          = ev,
            barrel_pct_allowed  = brl,
            hr_per_9            = hr_per_9,
        )
        return vuln, ev, brl, hr_per_9

    def batter_stats(player_id: int) -> tuple[float, float, float, float]:
        """Returns (exit_vel, launch_angle, barrel_pct, hard_hit_pct)."""
        try:
            pid = int(player_id)
        except (TypeError, ValueError):
            return 87.0, 10.0, 4.0, 34.0
        if pid in batter_idx.index:
            r = batter_idx.loc[pid]
            if isinstance(r, pd.DataFrame):  # duplicate player_id rows
                r = r.iloc[0]
            return (
                float(r.get("avg_hit_speed",  88.0) or 88.0),
                float(r.get("avg_hit_angle",  12.0) or 12.0),
                float(r.get("brl_percent",     5.0) or 5.0),
                float(r.get("ev95percent",    38.0) or 38.0),
            )
        return 87.0, 10.0, 4.0, 34.0   # below-average defaults

    # ── 5. Score every batter in today's games ────────────────────────────────
    total_games = len(games)
    for g_idx, game in enumerate(games):
        venue                = game["venue"]
        park_name, park_info = df_mod.match_park(venue)
        w_bonus              = park_bonus.get(venue, 0.0)
        weather              = park_weather.get(venue)

        # Home pitcher faces away batters; away pitcher faces home batters
        home_vuln, home_ev_all, home_brl_all, home_hr9 = pitcher_vuln(game["home_pitcher_id"])
        away_vuln, away_ev_all, away_brl_all, away_hr9 = pitcher_vuln(game["away_pitcher_id"])
        home_arsenal = pitcher_arsenal_idx.get(
            int(game["home_pitcher_id"]) if game["home_pitcher_id"] else None, {}
        )
        away_arsenal = pitcher_arsenal_idx.get(
            int(game["away_pitcher_id"]) if game["away_pitcher_id"] else None, {}
        )

        progress.progress(
            0.15 + (g_idx / total_games) * 0.80,
            text=f"Scoring {game['away_team']} @ {game['home_team']} "
                 f"({g_idx + 1}/{total_games})…",
        )

        try:
            home_batters = df_mod.get_team_batters(game["home_team_id"])
            away_batters = df_mod.get_team_batters(game["away_team_id"])
        except Exception as e:
            warn_log.append(f"Roster fetch failed ({game['home_team']}): {e}")
            continue

        def score_player(
            batter: dict,
            team: str,
            opp_pitcher: str,
            opp_pitcher_id,
            opp_vuln: float,
            opp_brl_allowed: float,
            opp_hr9: float,
            opp_arsenal: dict,
        ) -> dict:
            ev, la, brl, hh = batter_stats(batter["id"])
            # Pitch-mix barrel % (batter vs pitcher's specific pitch types, last 45 days)
            pm_barrel = df_mod.build_pitch_mix_barrel(
                batter["id"], opp_arsenal, batter_arsenal_idx
            )
            # ISO — pre-fetched from season leaderboard (avoids 200+ API calls)
            iso_val = iso_idx.get(int(batter["id"]), 0.0)
            s = scorer.compute_hr_score_auto(
                exit_velocity         = ev,
                launch_angle          = la,
                barrel_pct            = brl,
                hard_hit_pct          = hh,
                pitcher_vulnerability = opp_vuln,
                weather_bonus         = w_bonus,
                park_factor           = park_info["hr_factor"],
                iso_recent            = iso_val,
                pitch_mix_barrel_pct  = pm_barrel,
            )
            just = scorer.build_justification_auto(
                name                      = batter["name"],
                exit_velocity             = ev,
                launch_angle              = la,
                barrel_pct                = brl,
                hard_hit_pct              = hh,
                pitcher_vulnerability     = opp_vuln,
                weather_bonus             = w_bonus,
                park_factor               = park_info["hr_factor"],
                park_name                 = park_name,
                opp_pitcher               = opp_pitcher,
                score                     = s,
                iso_recent                = iso_val,
                pitch_mix_barrel_pct      = pm_barrel,
                pitcher_hr_per_9          = opp_hr9,
                pitcher_barrel_pct_allowed= opp_brl_allowed,
            )
            return {
                "Batter":            batter["name"],
                "Team":              team,
                "Opp Pitcher":       opp_pitcher,
                "Park":              park_name,
                "EV (mph)":          round(ev,  1),
                "LA (°)":            round(la,  1),
                "Barrel %":          round(brl, 1),
                "PM Hard-Hit %":  round(pm_barrel, 1) if pm_barrel >= 0 else None,
                "Hard Hit %":        round(hh,  1),
                "ISO (45d)":         round(iso_val, 3),
                "Pitcher Vuln":      round(opp_vuln, 2),
                "P Barrel% Allowed": round(opp_brl_allowed, 1),
                "P HR/9":            round(opp_hr9, 2),
                "Weather Bonus":     round(w_bonus,  3),
                "Park Factor":       park_info["hr_factor"],
                "HR Score":          s,
                "_just":             just,
                "_weather":          weather,
                "_barrel_tier":      scorer.barrel_tier_label(
                    brl  # season barrel % tier for the badge
                ),
                "_vuln_label":       scorer.pitcher_vulnerability_label(opp_vuln),
            }

        for b in away_batters:
            try:
                results.append(
                    score_player(
                        b, game["away_team"],
                        game["home_pitcher_name"],
                        game["home_pitcher_id"],
                        home_vuln, home_brl_all, home_hr9,
                        home_arsenal,
                    )
                )
            except Exception as e:
                warn_log.append(f"{b['name']}: {e}")

        for b in home_batters:
            try:
                results.append(
                    score_player(
                        b, game["home_team"],
                        game["away_pitcher_name"],
                        game["away_pitcher_id"],
                        away_vuln, away_brl_all, away_hr9,
                        away_arsenal,
                    )
                )
            except Exception as e:
                warn_log.append(f"{b['name']}: {e}")

    progress.progress(1.0, text="Done!")
    progress.empty()

    if warn_log:
        with st.expander(f"⚠️ {len(warn_log)} warnings during analysis"):
            for msg in warn_log:
                st.caption(msg)

    if not results:
        st.error("No scores could be computed. Check your internet connection.")
        st.stop()

    st.session_state.results    = results
    st.session_state.games_info = games_info
    st.session_state.last_run   = datetime.datetime.now().strftime("%H:%M:%S")

# ── Display results ────────────────────────────────────────────────────────────
if st.session_state.results:
    results    = st.session_state.results
    games_info = st.session_state.games_info
    last_run   = st.session_state.last_run

    sorted_results = sorted(results, key=lambda x: x["HR Score"], reverse=True)

    st.caption(
        f"Last run: {last_run}  ·  "
        f"{len(sorted_results)} batters scored across {len(games_info)} games"
    )

    # Games overview
    with st.expander("📅 Today's Games"):
        for g in games_info:
            st.markdown(
                f"**{g['away_team']}** (SP: *{g['away_pitcher_name']}*) "
                f"@ **{g['home_team']}** (SP: *{g['home_pitcher_name']}*)  ·  {g['venue']}"
            )

    # ── Pitcher Vulnerability Report ─────────────────────────────────────────
    st.subheader("🚨 Pitcher Vulnerability Report")
    st.caption(
        "Pitchers ranked by vulnerability — those allowing the highest barrel % and "
        "HR rate are the prime targets. Focus your HR plays on batters facing these starters."
    )
    # Deduplicate: one row per (pitcher, team) from results
    seen_pitchers: set[str] = set()
    pitcher_rows = []
    for r in results:
        key = r["Opp Pitcher"]
        if key not in seen_pitchers:
            seen_pitchers.add(key)
            pitcher_rows.append({
                "Pitcher":           r["Opp Pitcher"],
                "Facing Team":       r["Team"],
                "Barrel% Allowed":   r["P Barrel% Allowed"],
                "HR/9":              r["P HR/9"],
                "Vuln Score":        r["Pitcher Vuln"],
                "Vuln Label":        r["_vuln_label"],
            })
    pitcher_df = pd.DataFrame(pitcher_rows).sort_values("Vuln Score", ascending=False)
    # Highlight hittable pitchers
    for _, pr in pitcher_df.iterrows():
        badge = pr["Vuln Label"]
        color = "#ff4b4b" if pr["Vuln Score"] >= 0.75 else \
                "#ffa500" if pr["Vuln Score"] >= 0.60 else \
                "#888888"
        col1, col2, col3, col4 = st.columns([3, 1, 1, 2])
        col1.markdown(
            f"<span style='font-weight:700'>{pr['Pitcher']}</span> "
            f"<span style='color:{color};font-size:0.85em'>({badge})</span>",
            unsafe_allow_html=True,
        )
        col2.metric("Barrel% Allowed", f"{pr['Barrel% Allowed']:.1f}%")
        col3.metric("HR/9",           f"{pr['HR/9']:.2f}")
        col4.caption(f"vs {pr['Facing Team']}")
    st.divider()

    # ── Betting Conviction Tiers ──────────────────────────────────────────────
    st.subheader("🎯 Betting Conviction Tiers")
    st.caption(
        "Recommended confidence order: **Hits Parlay** → **Total Bases Parlay** → **HR Plays**. "
        "HR plays carry the most variance; start with hits and bases for higher floor."
    )
    tier_cols = st.columns(3)

    # Hits Parlay: hard-hit rate ≥ 45% + Barrel ≥ 10%
    hits_picks = [
        r for r in sorted_results
        if r["Hard Hit %"] >= 45 and r["Barrel %"] >= 10
    ][:5]
    with tier_cols[0]:
        st.markdown("**🎯 Hits Parlay**")
        st.caption("Hard hit % ≥ 45 · Barrel % ≥ 10")
        for r in hits_picks:
            lbl = r.get("_barrel_tier", "")
            st.markdown(
                f"- **{r['Batter']}** ({r['Team']})  \n"
                f"  HH {r['Hard Hit %']}% · B% {r['Barrel %']}%"
                + (f" · {lbl}" if lbl else "")
            )
        if not hits_picks:
            st.caption("No high-confidence hits plays today.")

    # Total Bases Parlay: EV ≥ 90 + ISO ≥ 0.150
    bases_picks = [
        r for r in sorted_results
        if r["EV (mph)"] >= 90 and r["ISO (45d)"] >= 0.150
    ][:5]
    with tier_cols[1]:
        st.markdown("**🛡️ Total Bases Parlay**")
        st.caption("EV ≥ 90 mph · ISO (45d) ≥ .150")
        for r in bases_picks:
            st.markdown(
                f"- **{r['Batter']}** ({r['Team']})  \n"
                f"  EV {r['EV (mph)']} mph · ISO .{int(r['ISO (45d)'] * 1000):03d}"
            )
        if not bases_picks:
            st.caption("No high-confidence total-bases plays today.")

    # HR Plays: top HR scores facing vulnerable pitchers
    hr_picks = [
        r for r in sorted_results
        if r["Pitcher Vuln"] >= 0.55
    ][:5]
    with tier_cols[2]:
        st.markdown("**💣 HR Plays**")
        st.caption("Top HR Score · P.Vuln ≥ 0.55")
        for r in hr_picks:
            pm = r["PM Hard-Hit %"]
            pm_str = f" · PM HH% {pm:.1f}%" if pm is not None else ""
            st.markdown(
                f"- **{r['Batter']}** ({r['Team']})  \n"
                f"  Score **{r['HR Score']}** · vs {r['Opp Pitcher']}{pm_str}"
            )
        if not hr_picks:
            st.caption("No high-confidence HR plays today.")

    st.divider()

    # ── Top N player cards ────────────────────────────────────────────────────
    medals = ["🥇","🥈","🥉","4️⃣","5️⃣","6️⃣","7️⃣","8️⃣","9️⃣","🔟"]
    top    = sorted_results[:top_n]

    st.subheader(f"🏆 Top {top_n} HR Candidates Today")

    for rank, r in enumerate(top, 1):
        with st.container(border=True):
            col_l, col_r = st.columns([3, 1])

            with col_l:
                m = medals[rank - 1] if rank <= len(medals) else f"#{rank}"
                barrel_badge = r.get("_barrel_tier", "")
                vuln_badge   = r.get("_vuln_label",  "")
                badges = "  ".join(b for b in [barrel_badge, vuln_badge] if b)
                st.markdown(
                    f"### {m} {r['Batter']}  "
                    f"<span style='color:#888;font-size:0.85em'>"
                    f"{r['Team']}  ·  vs {r['Opp Pitcher']}  ·  {r['Park']}"
                    f"</span>",
                    unsafe_allow_html=True,
                )
                if badges:
                    st.markdown(
                        f"<span style='font-size:0.9em'>{badges}</span>",
                        unsafe_allow_html=True,
                    )
                st.markdown(f"*{r['_just']}*")

                if r["_weather"]:
                    w = r["_weather"]
                    st.caption(
                        f"🌡️ {w['temp_f']:.0f}°F  ·  "
                        f"💨 {w['wind_mph']:.1f} mph {w['wind_label']}  ·  "
                        f"{w['description'].title()}"
                    )
                else:
                    st.caption("Weather: add an OWM API key in the sidebar to enable.")

                # Row 1: power metrics
                sc = st.columns(6)
                sc[0].metric("Exit Velo",   f"{r['EV (mph)']} mph")
                sc[1].metric("Barrel %",    f"{r['Barrel %']}%")
                sc[2].metric(
                    "PM Hard-Hit %",
                    f"{r['PM Hard-Hit %']:.1f}%" if r["PM Hard-Hit %"] is not None else "N/A",
                    help="Hard-hit % vs pitcher's specific pitch mix (season splits)",
                )
                sc[3].metric("ISO (45d)",   f".{int(r['ISO (45d)'] * 1000):03d}")
                sc[4].metric("Hard Hit %",  f"{r['Hard Hit %']}%")
                sc[5].metric("Launch Ang",  f"{r['LA (°)']}°")

                # Row 2: pitcher context
                pc = st.columns(3)
                pc[0].metric("Pit. Vuln",        f"{r['Pitcher Vuln']:.2f}")
                pc[1].metric("P Barrel% Allowed", f"{r['P Barrel% Allowed']:.1f}%")
                pc[2].metric("P HR/9",            f"{r['P HR/9']:.2f}")

            with col_r:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=r["HR Score"],
                    title={"text": "HR Score"},
                    number={"suffix": "/100", "font": {"size": 18}},
                    gauge={
                        "axis":  {"range": [0, 100]},
                        "bar":   {"color": "#e63946"},
                        "steps": [
                            {"range": [0,  40], "color": "#2b2d42"},
                            {"range": [40, 65], "color": "#3a3d5c"},
                            {"range": [65, 80], "color": "#4a3f6b"},
                            {"range": [80,100], "color": "#6a3fa0"},
                        ],
                        "threshold": {
                            "line": {"color": "gold", "width": 3},
                            "thickness": 0.75,
                            "value": 65,
                        },
                    },
                ))
                fig.update_layout(
                    height=180,
                    margin=dict(t=30, b=10, l=10, r=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True, key=f"gauge_{rank}")

    st.divider()

    # ── Full ranked table ─────────────────────────────────────────────────────
    st.subheader("📊 Full Rankings — All Batters Today")
    display_cols = [
        "Batter", "Team", "Opp Pitcher", "Park",
        "EV (mph)", "LA (°)", "Barrel %", "PM Hard-Hit %", "ISO (45d)",
        "Hard Hit %", "Pitcher Vuln", "P Barrel% Allowed", "P HR/9",
        "Weather Bonus", "Park Factor", "HR Score",
    ]
    df_disp = pd.DataFrame(sorted_results)[display_cols].reset_index(drop=True)
    df_disp.index += 1
    st.dataframe(
        df_disp.style.background_gradient(subset=["HR Score"], cmap="RdYlGn"),
        use_container_width=True,
        height=min(50 + len(df_disp) * 36, 600),
    )
    csv = df_disp.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Full CSV",
        csv,
        file_name=f"hr_predictions_{datetime.date.today()}.csv",
        mime="text/csv",
    )

else:
    st.markdown(
        """
        ### How it works
        1. Click **Analyze Today's Full Slate** above — no input needed
        2. The app automatically:
           - Fetches today's MLB schedule & probable starting pitchers (MLB Stats API)
           - Pulls every team's active roster
           - Loads this season's Statcast exit velocity, barrel %, and hard-hit % for every batter
           - Scores each starting pitcher's vulnerability from the pitcher leaderboard
           - Optionally fetches live wind speed/direction and temperature at each stadium
        3. Every batter in today's games is scored and ranked — you get the top picks instantly

        **Optional:** Add a free [OpenWeatherMap](https://openweathermap.org/api) API key in
        the sidebar to factor in real-time wind and temperature at each ballpark.
        """
    )

