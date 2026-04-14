"""
weather.py
Fetches current weather at a given stadium's coordinates using OpenWeatherMap API.
Returns structured data used in the HR scoring formula.
"""

import requests

# Direction in degrees -> human-readable label
def _wind_direction_label(degrees: float) -> str:
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    ix = round(degrees / 45) % 8
    return dirs[ix]


def get_stadium_weather(lat: float, lon: float, api_key: str) -> dict:
    """
    Call OpenWeatherMap current weather endpoint.
    Returns a dict with keys:
        temp_f, wind_mph, wind_deg, wind_label, description
    Raises RuntimeError on API failure.
    """
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "lat": lat,
        "lon": lon,
        "appid": api_key,
        "units": "imperial",   # Fahrenheit, mph
    }
    resp = requests.get(url, params=params, timeout=10)
    if resp.status_code != 200:
        raise RuntimeError(
            f"OpenWeatherMap error {resp.status_code}: {resp.text[:200]}"
        )
    data = resp.json()
    wind = data.get("wind", {})
    main = data.get("main", {})
    weather_desc = data.get("weather", [{}])[0].get("description", "N/A")
    wind_deg = wind.get("deg", 0)
    return {
        "temp_f": main.get("temp", 70),
        "wind_mph": wind.get("speed", 0),
        "wind_deg": wind_deg,
        "wind_label": _wind_direction_label(wind_deg),
        "description": weather_desc,
    }


def weather_hr_bonus(weather: dict, park_orientation_deg: float) -> float:
    """
    Returns a bonus multiplier (0.0 – 1.0) based on:
      - Temperature: warmer air = less dense = ball travels farther
      - Wind: tailwind toward CF/OF adds distance; headwind subtracts

    park_orientation_deg: approximate compass bearing from home plate to
    center field (used to compute tailwind vs headwind angle).
    """
    # Temperature bonus: baseline 70F. Each 10F above adds ~0.03
    temp_bonus = max(0.0, (weather["temp_f"] - 70) / 10) * 0.03

    # Wind angle relative to a hitter going toward CF
    import math
    wind_toward_outfield = (weather["wind_deg"] - park_orientation_deg + 180) % 360 - 180
    # cos(0) = 1 means pure tailwind, cos(180) = -1 means pure headwind
    wind_component = math.cos(math.radians(wind_toward_outfield))
    # 10 mph tailwind ~ +0.10 bonus; headwind negative
    wind_bonus = wind_component * weather["wind_mph"] * 0.01

    total = temp_bonus + wind_bonus
    # Clamp to [-0.30, +0.30] so weather never dominates completely
    return round(max(-0.30, min(0.30, total)), 4)
