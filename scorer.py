"""
scorer.py
Computes a composite Home Run Score (0–100) for a batter given:
  - Statcast power metrics
  - Batter vs pitcher matchup history
  - Weather bonus
  - Park factor
"""

import numpy as np
import pandas as pd


# ─── Weights (must sum to 1.0) ────────────────────────────────────────────────
W_EV        = 0.20   # Exit velocity (avg)
W_LA        = 0.10   # Launch angle (proximity to optimal 25-30°)
W_BARREL    = 0.15   # Barrel %
W_HARD_HIT  = 0.10   # Hard Hit %
W_SMASH     = 0.10   # Smash factor vs starting pitcher
W_ISO       = 0.10   # ISO vs starting pitcher
W_MATCHUP   = 0.10   # HR rate vs this specific pitcher
W_WEATHER   = 0.05   # Weather bonus
W_PARK      = 0.10   # Park factor
# Total = 1.00


def _norm(value: float, low: float, high: float) -> float:
    """Linearly normalize value to [0, 1] clamped."""
    if high == low:
        return 0.5
    return float(np.clip((value - low) / (high - low), 0.0, 1.0))


def compute_hr_score(
    *,
    # Statcast season averages
    exit_velocity: float,   # mph, typical range 85–95
    launch_angle: float,    # degrees, optimal ~27
    barrel_pct: float,      # percent, 0–25
    hard_hit_pct: float,    # percent, 0–60
    # Matchup-derived
    smash_factor: float,    # ratio ~1.1–1.5
    iso_vs_pitcher: float,  # 0–0.600
    hr_rate_vs_pitcher: float,  # HR/PA, 0–0.25
    # Weather (pre-computed bonus, -0.30 to +0.30)
    weather_bonus: float,
    # Park factor (e.g. 0.82–1.18)
    park_factor: float,
) -> float:
    """
    Returns a Home Run Score between 0 and 100.
    """
    # --- component scores (0-1) ---
    s_ev        = _norm(exit_velocity,   85.0, 95.0)
    # Launch angle: peak at 27.5°, decay symmetrically
    s_la        = max(0.0, 1.0 - abs(launch_angle - 27.5) / 15.0)
    s_barrel    = _norm(barrel_pct,      0.0,  20.0)
    s_hard_hit  = _norm(hard_hit_pct,    30.0, 55.0)
    s_smash     = _norm(smash_factor,    1.10, 1.45)
    s_iso       = _norm(iso_vs_pitcher,  0.0,  0.400)
    s_matchup   = _norm(hr_rate_vs_pitcher, 0.0, 0.15)

    # weather bonus is already in [-0.30, +0.30] — remap to [0.35, 0.65]
    s_weather   = 0.50 + weather_bonus

    # park factor: remap 0.80–1.20 → 0–1
    s_park      = _norm(park_factor, 0.80, 1.20)

    raw = (
        W_EV       * s_ev       +
        W_LA       * s_la       +
        W_BARREL   * s_barrel   +
        W_HARD_HIT * s_hard_hit +
        W_SMASH    * s_smash    +
        W_ISO      * s_iso      +
        W_MATCHUP  * s_matchup  +
        W_WEATHER  * s_weather  +
        W_PARK     * s_park
    )

    return round(raw * 100, 2)


# ─── Auto-mode weights (no per-PA matchup data needed) ───────────────────────
W_A_EV      = 0.25
W_A_LA      = 0.12
W_A_BARREL  = 0.22
W_A_HH      = 0.16
W_A_PITCHER = 0.15   # pitcher vulnerability (0–1 from pitcher leaderboard)
W_A_WEATHER = 0.05
W_A_PARK    = 0.05


def compute_hr_score_auto(
    *,
    exit_velocity: float,
    launch_angle: float,
    barrel_pct: float,
    hard_hit_pct: float,
    pitcher_vulnerability: float,  # 0.0 = unhittable, 1.0 = very hittable
    weather_bonus: float,
    park_factor: float,
) -> float:
    """Auto-mode score using season leaderboard + pitcher leaderboard only."""
    s_ev      = _norm(exit_velocity, 85.0, 95.0)
    s_la      = max(0.0, 1.0 - abs(launch_angle - 27.5) / 15.0)
    s_barrel  = _norm(barrel_pct, 0.0, 20.0)
    s_hh      = _norm(hard_hit_pct, 30.0, 55.0)
    s_weather = 0.50 + weather_bonus
    s_park    = _norm(park_factor, 0.80, 1.20)
    raw = (
        W_A_EV      * s_ev                   +
        W_A_LA      * s_la                   +
        W_A_BARREL  * s_barrel               +
        W_A_HH      * s_hh                   +
        W_A_PITCHER * pitcher_vulnerability   +
        W_A_WEATHER * s_weather              +
        W_A_PARK    * s_park
    )
    return round(raw * 100, 2)


def build_justification_auto(
    *,
    name: str,
    exit_velocity: float,
    launch_angle: float,
    barrel_pct: float,
    hard_hit_pct: float,
    pitcher_vulnerability: float,
    weather_bonus: float,
    park_factor: float,
    park_name: str,
    opp_pitcher: str,
    score: float,
) -> str:
    parts = []
    if exit_velocity >= 92:
        parts.append(f"elite exit velocity ({exit_velocity:.1f} mph)")
    elif exit_velocity >= 90:
        parts.append(f"above-average exit velocity ({exit_velocity:.1f} mph)")
    if barrel_pct >= 12:
        parts.append(f"high barrel rate ({barrel_pct:.1f}%)")
    if hard_hit_pct >= 48:
        parts.append(f"hard-hit rate of {hard_hit_pct:.1f}%")
    if 20 <= launch_angle <= 35:
        parts.append(f"optimal launch angle ({launch_angle:.1f}°)")
    if pitcher_vulnerability >= 0.65:
        parts.append(f"{opp_pitcher} allows hard contact (vuln {pitcher_vulnerability:.2f})")
    elif pitcher_vulnerability <= 0.35:
        parts.append(f"{opp_pitcher} is a tough matchup today")
    if weather_bonus > 0.05:
        parts.append("wind/temperature conditions favor distance today")
    elif weather_bonus < -0.05:
        parts.append("weather slightly unfavorable")
    if park_factor >= 1.08:
        parts.append(f"{park_name} is a hitter-friendly park")
    elif park_factor <= 0.91:
        parts.append(f"{park_name} suppresses home runs")
    if not parts:
        parts.append("solid across all power metrics")
    return "; ".join(parts).capitalize() + "."


def build_justification(
    *,
    name: str,
    exit_velocity: float,
    launch_angle: float,
    barrel_pct: float,
    hard_hit_pct: float,
    smash_factor: float,
    iso_vs_pitcher: float,
    hr_rate_vs_pitcher: float,
    pa_vs_pitcher: int,
    weather_bonus: float,
    park_factor: float,
    park_name: str,
    score: float,
) -> str:
    parts = []
    if exit_velocity >= 92:
        parts.append(f"elite exit velocity ({exit_velocity:.1f} mph)")
    elif exit_velocity >= 89:
        parts.append(f"solid exit velocity ({exit_velocity:.1f} mph)")
    if barrel_pct >= 12:
        parts.append(f"high barrel rate ({barrel_pct:.1f}%)")
    if hard_hit_pct >= 45:
        parts.append(f"hard-hit rate of {hard_hit_pct:.1f}%")
    if 20 <= launch_angle <= 35:
        parts.append(f"ideal launch angle ({launch_angle:.1f}°)")
    if pa_vs_pitcher >= 5 and hr_rate_vs_pitcher >= 0.05:
        parts.append(
            f"{hr_rate_vs_pitcher*100:.1f}% HR rate vs today's starter "
            f"({pa_vs_pitcher} PA sample)"
        )
    if iso_vs_pitcher >= 0.200:
        parts.append(f"ISO of .{int(iso_vs_pitcher*1000):03d} vs this pitcher")
    if smash_factor >= 1.30:
        parts.append(f"great smash factor ({smash_factor:.2f})")
    if weather_bonus > 0.05:
        parts.append("favorable wind/temp conditions today")
    elif weather_bonus < -0.05:
        parts.append("weather conditions slightly unfavorable")
    if park_factor >= 1.08:
        parts.append(f"{park_name} is a hitter-friendly park (factor {park_factor:.2f})")
    elif park_factor <= 0.92:
        parts.append(f"{park_name} suppresses HRs (factor {park_factor:.2f})")

    if not parts:
        parts.append("balanced profile across all metrics")

    return "; ".join(parts).capitalize() + "."
