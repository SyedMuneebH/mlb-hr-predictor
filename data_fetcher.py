"""
data_fetcher.py
Handles all pybaseball / MLB Stats API calls.
"""

import datetime
import requests
import pandas as pd
import numpy as np

try:
    import pybaseball as pb
    pb.cache.enable()
except Exception:
    pb = None  # handled gracefully in UI


# ── Statcast date helpers ──────────────────────────────────────────────────────

def _season_start(year: int) -> str:
    return f"{year}-03-20"

def _today_str() -> str:
    return datetime.date.today().strftime("%Y-%m-%d")


# ── Ballpark factors (approx. park HR factor vs league average = 1.0) ─────────
# Source: FanGraphs 3-year average park factors (HR), scaled so 1.0 = average.
PARK_FACTORS: dict[str, dict] = {
    "Coors Field":              {"hr_factor": 1.18, "lat": 39.7559, "lon": -104.9942, "cf_bearing": 320},
    "Great American Ball Park": {"hr_factor": 1.14, "lat": 39.0975, "lon": -84.5067,  "cf_bearing": 20},
    "Citizens Bank Park":       {"hr_factor": 1.12, "lat": 39.9061, "lon": -75.1665,  "cf_bearing": 20},
    "Globe Life Field":         {"hr_factor": 1.10, "lat": 32.7473, "lon": -97.0845,  "cf_bearing": 30},
    "Chase Field":              {"hr_factor": 1.09, "lat": 33.4453, "lon": -112.0667, "cf_bearing": 25},
    "Yankee Stadium":           {"hr_factor": 1.08, "lat": 40.8296, "lon": -73.9262,  "cf_bearing": 340},
    "Fenway Park":              {"hr_factor": 0.94, "lat": 42.3467, "lon": -71.0972,  "cf_bearing": 10},
    "Petco Park":               {"hr_factor": 0.88, "lat": 32.7076, "lon": -117.1570, "cf_bearing": 340},
    "Oracle Park":              {"hr_factor": 0.82, "lat": 37.7786, "lon": -122.3893, "cf_bearing": 10},
    "Dodger Stadium":           {"hr_factor": 0.96, "lat": 34.0739, "lon": -118.2400, "cf_bearing": 15},
    "Busch Stadium":            {"hr_factor": 0.95, "lat": 38.6226, "lon": -90.1928,  "cf_bearing": 5},
    "Truist Park":              {"hr_factor": 1.02, "lat": 33.8908, "lon": -84.4678,  "cf_bearing": 355},
    "American Family Field":    {"hr_factor": 1.05, "lat": 43.0280, "lon": -87.9712,  "cf_bearing": 10},
    "Minute Maid Park":         {"hr_factor": 1.06, "lat": 29.7572, "lon": -95.3555,  "cf_bearing": 340},
    "Wrigley Field":            {"hr_factor": 1.04, "lat": 41.9484, "lon": -87.6553,  "cf_bearing": 350},
    "Guaranteed Rate Field":    {"hr_factor": 1.07, "lat": 41.8299, "lon": -87.6338,  "cf_bearing": 355},
    "Progressive Field":        {"hr_factor": 0.97, "lat": 41.4962, "lon": -81.6852,  "cf_bearing": 5},
    "T-Mobile Park":            {"hr_factor": 0.91, "lat": 47.5914, "lon": -122.3325, "cf_bearing": 355},
    "loanDepot park":           {"hr_factor": 0.86, "lat": 25.7781, "lon": -80.2197,  "cf_bearing": 5},
    "Tropicana Field":          {"hr_factor": 0.90, "lat": 27.7683, "lon": -82.6534,  "cf_bearing": 0},
    "Camden Yards":             {"hr_factor": 1.03, "lat": 39.2838, "lon": -76.6218,  "cf_bearing": 15},
    "Nationals Park":           {"hr_factor": 1.01, "lat": 38.8730, "lon": -77.0074,  "cf_bearing": 350},
    "Target Field":             {"hr_factor": 0.93, "lat": 44.9817, "lon": -93.2781,  "cf_bearing": 340},
    "Kauffman Stadium":         {"hr_factor": 0.98, "lat": 39.0517, "lon": -94.4803,  "cf_bearing": 5},
    "Oakland Coliseum":         {"hr_factor": 0.89, "lat": 37.7516, "lon": -122.2005, "cf_bearing": 350},
    "Angel Stadium":            {"hr_factor": 0.99, "lat": 33.8003, "lon": -117.8827, "cf_bearing": 5},
    "PNC Park":                 {"hr_factor": 0.96, "lat": 40.4469, "lon": -80.0057,  "cf_bearing": 350},
    "Comerica Park":            {"hr_factor": 0.95, "lat": 42.3390, "lon": -83.0485,  "cf_bearing": 0},
    "Citi Field":               {"hr_factor": 0.93, "lat": 40.7571, "lon": -73.8458,  "cf_bearing": 355},
    "Rogers Centre":            {"hr_factor": 1.00, "lat": 43.6414, "lon": -79.3894,  "cf_bearing": 5},
}
DEFAULT_PARK = {"hr_factor": 1.00, "lat": 39.5, "lon": -98.0, "cf_bearing": 0}


MLB_STATS_API = "https://statsapi.mlb.com/api/v1"


# ── MLB Stats API: today's schedule ──────────────────────────────────────────

def get_todays_games() -> list[dict]:
    """
    Fetch today's MLB schedule with probable pitchers and venues.
    Uses the free, public MLB Stats API — no key required.
    Returns list of dicts with game info for each game.
    """
    today = datetime.date.today().strftime("%Y-%m-%d")
    resp = requests.get(
        f"{MLB_STATS_API}/schedule",
        params={"sportId": 1, "date": today, "hydrate": "probablePitcher,team,venue"},
        timeout=10,
    )
    resp.raise_for_status()
    games = []
    for date_entry in resp.json().get("dates", []):
        for g in date_entry.get("games", []):
            home = g["teams"]["home"]
            away = g["teams"]["away"]
            hp = home.get("probablePitcher", {})
            ap = away.get("probablePitcher", {})
            games.append({
                "gamePk":            g["gamePk"],
                "venue":             g.get("venue", {}).get("name", ""),
                "home_team":         home["team"]["name"],
                "home_team_id":      home["team"]["id"],
                "away_team":         away["team"]["name"],
                "away_team_id":      away["team"]["id"],
                # Home pitcher faces away batters; away pitcher faces home batters
                "home_pitcher_id":   hp.get("id"),
                "home_pitcher_name": hp.get("fullName", "TBD"),
                "away_pitcher_id":   ap.get("id"),
                "away_pitcher_name": ap.get("fullName", "TBD"),
            })
    return games


def get_team_batters(team_id: int) -> list[dict]:
    """
    Get {id, name} for every active non-pitcher on the roster.
    Uses MLBAM IDs which match pybaseball's key_mlbam directly.
    """
    resp = requests.get(
        f"{MLB_STATS_API}/teams/{team_id}/roster",
        params={"rosterType": "active"},
        timeout=10,
    )
    resp.raise_for_status()
    return [
        {"id": p["person"]["id"], "name": p["person"]["fullName"]}
        for p in resp.json().get("roster", [])
        if p.get("position", {}).get("abbreviation", "") not in ("P", "TWP")
    ]


def match_park(venue_name: str) -> tuple[str, dict]:
    """
    Match an MLB Stats API venue name to our PARK_FACTORS dict.
    Falls back to DEFAULT_PARK if no match is found.
    """
    if venue_name in PARK_FACTORS:
        return venue_name, PARK_FACTORS[venue_name]
    venue_lower = venue_name.lower()
    for key, val in PARK_FACTORS.items():
        if key.lower() in venue_lower or venue_lower in key.lower():
            return key, val
    return venue_name, DEFAULT_PARK


# ── Statcast pitcher arsenal (pitch mix %) ───────────────────────────────────

def get_pitcher_arsenal_stats(year: int) -> pd.DataFrame:
    """
    Fetch each pitcher's pitch-type usage % for the given season.
    Returns a DataFrame with player_id, pitch_type, and pitch_usage columns.
    """
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    try:
        return pb.statcast_pitcher_arsenal_stats(year, minPA=5)
    except Exception:
        return pd.DataFrame()


# ── Statcast batter arsenal — last N days (pitch-type specific metrics) ───────

def get_batter_arsenal_stats_recent(year: int) -> pd.DataFrame:
    """
    Batter stats broken down by pitch type for the given season.
    Returns hard_hit_percent and woba per (player_id, pitch_type).
    Note: pybaseball only exposes season-level pitch-type splits, not rolling windows.
    """
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    try:
        return pb.statcast_batter_pitch_arsenal(year, minPA=3)
    except Exception:
        return pd.DataFrame()


def build_pitch_mix_barrel(
    batter_id: int,
    pitcher_arsenal: dict[str, float],
    batter_arsenal_idx: pd.DataFrame,
) -> float:
    """
    Compute a pitch-mix-weighted barrel % for a batter vs a specific pitcher.

    pitcher_arsenal: {pitch_type: usage_pct, …}  (usage_pct values sum ~1.0)
    batter_arsenal_idx: full batter arsenal DataFrame indexed by player_id (multi)

    Returns weighted barrel %, or -1.0 if data is unavailable.
    """
    if batter_arsenal_idx is None or batter_arsenal_idx.empty:
        return -1.0
    if not pitcher_arsenal:
        return -1.0

    try:
        bid = int(batter_id)
    except (TypeError, ValueError):
        return -1.0

    # Filter rows for this batter
    if bid not in batter_arsenal_idx.index:
        return -1.0
    batter_rows = batter_arsenal_idx.loc[[bid]]
    if batter_rows.empty:
        return -1.0

    # Build pitch_type → hard_hit_percent lookup for this batter
    # (barrel% by pitch type is not available via pybaseball; hard_hit_percent
    #  is the best available per-pitch-type power proxy)
    pt_hh: dict[str, float] = {}
    for _, row in batter_rows.iterrows():
        pt = str(row.get("pitch_type", "")).upper()
        hh = row.get("hard_hit_percent", None)
        if pt and hh is not None:
            pt_hh[pt] = float(hh)

    if not pt_hh:
        return -1.0

    # Weighted average hard-hit % across pitcher's pitch mix
    total_w  = 0.0
    weighted = 0.0
    for pt, usage in pitcher_arsenal.items():
        pt = pt.upper()
        if pt in pt_hh:
            weighted += usage * pt_hh[pt]
            total_w  += usage

    if total_w < 0.10:   # not enough pitch-type overlap
        return -1.0

    # Return weighted hard-hit % (0–100 scale, consistent with Hard Hit % elsewhere)
    return round(weighted / total_w, 4)


# ── Pitcher HR stats from MLB Stats API ───────────────────────────────────────

def get_pitcher_hr_stats(pitcher_id: int, year: int) -> dict:
    """
    Fetch season pitching stats (HR allowed, IP) from the free MLB Stats API.
    Returns {"hr_allowed": int, "ip": float} or defaults on failure.
    """
    try:
        resp = requests.get(
            f"{MLB_STATS_API}/people/{pitcher_id}/stats",
            params={
                "stats": "season",
                "group": "pitching",
                "season": year,
                "gameType": "R",
            },
            timeout=8,
        )
        resp.raise_for_status()
        splits = resp.json().get("stats", [{}])[0].get("splits", [])
        if splits:
            s = splits[0].get("stat", {})
            ip_str = str(s.get("inningsPitched", "0.0"))
            try:
                ip = float(ip_str)
            except ValueError:
                ip = 0.0
            return {
                "hr_allowed": int(s.get("homeRuns", 0)),
                "ip":         ip,
            }
    except Exception:
        pass
    return {"hr_allowed": 0, "ip": 0.0}


# ── Season ISO leaderboard (one call, covers all batters) ────────────────────

def get_batter_iso_stats(year: int, min_pa: int = 5) -> pd.DataFrame:
    """
    Returns a DataFrame with player_id and iso (SLG - AVG) for the given season.
    Uses statcast_batter_expected_stats — one single API call for all batters.
    Far more efficient than per-player raw Statcast pulls.
    """
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    df = pb.statcast_batter_expected_stats(year, minPA=min_pa)
    df = df[["player_id", "slg", "ba"]].dropna()
    df["iso"] = (df["slg"] - df["ba"]).clip(lower=0.0).round(4)
    return df[["player_id", "iso"]]


# ── Statcast batter leaderboard for batters ──────────────────────────────────

def get_statcast_batter_stats(year: int, min_bbe: int = 5) -> pd.DataFrame:
    """
    Fetch Statcast batting leaderboard for the given season.
    Returns DataFrame with exit_velocity_avg, launch_angle_avg,
    barrel_batted_rate, hard_hit_percent, player_id, last_name, first_name.
    """
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    df = pb.statcast_batter_exitvelo_barrels(year, minBBE=min_bbe)
    return df


# ── Recent Statcast for a single batter (last N days) ─────────────────────────

def get_recent_batter_statcast(player_id: int, days: int = 30) -> pd.DataFrame:
    """Pull per-PA Statcast data for a batter over the last `days` days."""
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    end = datetime.date.today()
    start = end - datetime.timedelta(days=days)
    df = pb.statcast_batter(
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
        player_id=player_id,
    )
    return df


# ── Pitcher stats ─────────────────────────────────────────────────────────────

def get_statcast_pitcher_stats(year: int, min_bbe: int = 5) -> pd.DataFrame:
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    df = pb.statcast_pitcher_exitvelo_barrels(year, minBBE=min_bbe)
    return df


# ── Batter vs pitcher lookup ──────────────────────────────────────────────────

def get_batter_vs_pitcher(batter_id: int, pitcher_id: int) -> pd.DataFrame:
    """
    Return historical PA-level Statcast data for a specific batter/pitcher matchup.
    """
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    year = datetime.date.today().year
    df = pb.statcast_batter(
        _season_start(year - 3),
        _today_str(),
        player_id=batter_id,
    )
    if df is None or df.empty:
        return pd.DataFrame()
    return df[df["pitcher"] == pitcher_id]


# ── Player lookup helpers ─────────────────────────────────────────────────────

_player_cache: pd.DataFrame | None = None

def lookup_player(name: str) -> pd.DataFrame:
    global _player_cache
    if pb is None:
        raise RuntimeError("pybaseball not installed.")
    if _player_cache is None:
        _player_cache = pb.chadwick_register()
    mask = (
        _player_cache["name_first"].str.lower().str.contains(name.lower(), na=False)
        | _player_cache["name_last"].str.lower().str.contains(name.lower(), na=False)
    )
    return _player_cache[mask][["name_first", "name_last", "key_mlbam"]].dropna()


# ── ISO (Isolated Power) calculation ─────────────────────────────────────────

def compute_iso(df: pd.DataFrame) -> float:
    """
    ISO = SLG - AVG  (proxy from Statcast events).
    """
    if df is None or df.empty:
        return 0.0
    ab_events = df[df["events"].notna()]
    total_ab = len(ab_events)
    if total_ab == 0:
        return 0.0
    singles  = (ab_events["events"] == "single").sum()
    doubles  = (ab_events["events"] == "double").sum()
    triples  = (ab_events["events"] == "triple").sum()
    hrs      = (ab_events["events"] == "home_run").sum()
    hits     = singles + doubles + triples + hrs
    avg      = hits / total_ab
    slg      = (singles + 2 * doubles + 3 * triples + 4 * hrs) / total_ab
    return round(float(slg - avg), 4)


# ── Smash factor proxy ────────────────────────────────────────────────────────

def compute_smash_factor(df: pd.DataFrame) -> float:
    """
    Smash factor = exit_velocity / pitch_speed  (mean over batted balls).
    Higher = more efficient energy transfer.
    """
    if df is None or df.empty:
        return 0.0
    batted = df[df["launch_speed"].notna() & df["release_speed"].notna()]
    if batted.empty:
        return 0.0
    ratio = batted["launch_speed"] / batted["release_speed"]
    return round(float(ratio.mean()), 4)
