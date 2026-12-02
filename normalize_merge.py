import os
import re
from pathlib import Path
import pandas as pd

OLD_DATA_DIR = Path(r"C:\Machine Learning\Betting Data")
REPO_HIST_DIR = Path("data/historical")
RAW_2627_DIR = Path("data/raw_2627")
PROCESSED_DIR = Path("data/processed")

os.makedirs(PROCESSED_DIR, exist_ok=True)

# Maps historical 22-column headers to the standardized lowercase schema
HIST_COL_MAP = {
    "Date": "date",
    "HomeTeam": "home",
    "AwayTeam": "away",
    "FTHG": "ft_home",
    "FTAG": "ft_away",
    "FTR": "ft_result",
    "HTHG": "ht_home",
    "HTAG": "ht_away",
    "HTR": "ht_result",
    "Referee": "referee",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_target",
    "AST": "away_target",
    "HF": "home_fouls",
    "AF": "away_fouls",
    "HC": "home_corners",
    "AC": "away_corners",
    "HY": "home_yellow",
    "AY": "away_yellow",
    "HR": "home_red",
    "AR": "away_red",
}

# Canonical club names so every season (2005-2027) links to the exact same entity
TEAM_NAME_MAP = {
    # Premier League
    "Man Utd": "Manchester United",
    "Man United": "Manchester United",
    "Man City": "Manchester City",
    "Spurs": "Tottenham Hotspur",
    "Tottenham": "Tottenham Hotspur",
    "Coventry": "Coventry City",
    "Nott'm Forest": "Nottingham Forest",
    "Nottingham": "Nottingham Forest",
    "Newcastle": "Newcastle United",
    "West Ham": "West Ham United",
    "Wolves": "Wolverhampton Wanderers",
    "Wolverhampton": "Wolverhampton Wanderers",
    "Leicester": "Leicester City",
    "Leeds": "Leeds United",
    "Sheffield United": "Sheffield United",
    "Sheffield Utd": "Sheffield United",
    "Sheffield Weds": "Sheffield Wednesday",
    "Brighton": "Brighton & Hove Albion",
    "West Brom": "West Bromwich Albion",
    "Blackburn": "Blackburn Rovers",
    "Bolton": "Bolton Wanderers",
    "Wigan": "Wigan Athletic",
    "Stoke": "Stoke City",
    "Swansea": "Swansea City",
    "Cardiff": "Cardiff City",
    "Hull": "Hull City",
    "Norwich": "Norwich City",
    "Ipswich": "Ipswich Town",
    "Luton": "Luton Town",
    "Huddersfield": "Huddersfield Town",
    "QPR": "Queens Park Rangers",
    "Birmingham": "Birmingham City",
    "Charlton": "Charlton Athletic",
    "Derby": "Derby County",
    # La Liga
    "Athletic Club": "Athletic Bilbao",
    "Ath Bilbao": "Athletic Bilbao",
    "Atlético de Madrid": "Atletico Madrid",
    "Ath Madrid": "Atletico Madrid",
    "CA Osasuna": "Osasuna",
    "Deportivo Alavés": "Alaves",
    "Alavés": "Alaves",
    "Elche CF": "Elche",
    "FC Barcelona": "Barcelona",
    "Getafe CF": "Getafe",
    "Levante UD": "Levante",
    "Málaga CF": "Malaga",
    "Málaga": "Malaga",
    "R. Racing Club": "Racing Santander",
    "Santander": "Racing Santander",
    "RC Deportivo": "Deportivo La Coruna",
    "La Coruna": "Deportivo La Coruna",
    "RCD Espanyol de Barcelona": "Espanyol",
    "Espanol": "Espanyol",
    "RCD Mallorca": "Mallorca",
    "Rayo Vallecano": "Vallecano",
    "Real Betis": "Betis",
    "Real Sociedad": "Sociedad",
    "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia",
    "Villarreal CF": "Villarreal",
    "RC Celta": "Celta Vigo",
    "Celta": "Celta Vigo",
    "Cádiz CF": "Cadiz",
    "Cádiz": "Cadiz",
    "UD Almería": "Almeria",
    "Almería": "Almeria",
    "UD Las Palmas": "Las Palmas",
    "CD Leganés": "Leganes",
    "Leganés": "Leganes",
    "Real Valladolid CF": "Valladolid",
    "Real Sporting": "Sporting Gijon",
    "Sp Gijon": "Sporting Gijon",
    "Real Zaragoza": "Zaragoza",
    "CD Tenerife": "Tenerife",
    "CD Numancia": "Numancia",
    "Hércules CF": "Hercules",
    "Córdoba CF": "Cordoba",
    "SD Eibar": "Eibar",
    "SD Huesca": "Huesca",
    "Granada CF": "Granada",
    "Girona FC": "Girona",
}

INT_COLS = [
    "gw", "ft_home", "ft_away", "ht_home", "ht_away",
    "home_shots", "away_shots", "home_target", "away_target",
    "home_fouls", "away_fouls", "home_corners", "away_corners",
    "home_corners_1h", "away_corners_1h", "home_corners_2h", "away_corners_2h",
    "home_yellow", "away_yellow", "home_red", "away_red",
]

MASTER_COLS = [
    "league", "season", "is_current_season", "gw", "date", "time",
    "home", "away", "ft_home", "ft_away", "ft_result",
    "ht_home", "ht_away", "ht_result", "referee",
    "home_shots", "away_shots", "home_target", "away_target",
    "home_fouls", "away_fouls", "home_corners", "away_corners",
    "home_corners_1h", "away_corners_1h", "home_corners_2h", "away_corners_2h",
    "home_yellow", "away_yellow", "home_red", "away_red", "goal_minutes",
]


def clean_team(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    return cleaned.replace(TEAM_NAME_MAP)


def parse_dates(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    iso_mask = s.str.match(r"^\d{4}-\d{2}-\d{2}")
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if iso_mask.any():
        parsed.loc[iso_mask] = pd.to_datetime(s.loc[iso_mask], format="%Y-%m-%d", errors="coerce")
    if (~iso_mask).any():
        parsed.loc[~iso_mask] = pd.to_datetime(s.loc[~iso_mask], format="mixed", dayfirst=True, errors="coerce")
    return parsed


def extract_season(filename: str) -> str:
    match = re.search(r"season-(\d{4})", filename)
    return match.group(1) if match else "unknown"


def _resolve_hist_folder(folder_name: str) -> Path | None:
    for candidate in (OLD_DATA_DIR / folder_name, REPO_HIST_DIR / folder_name):
        if candidate.exists() and any(candidate.glob("*.csv")):
            return candidate
    return None


def load_historical_league(folder_name: str, league_code: str, fallback_processed_name: str | None = None) -> pd.DataFrame:
    folder = _resolve_hist_folder(folder_name)
    frames = []
    if folder is not None:
        for f in sorted(folder.glob("*.csv")):
            df = None
            for enc in ("utf-8-sig", "latin1"):
                try:
                    df = pd.read_csv(f, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                continue
            df = df.rename(columns=HIST_COL_MAP)
            if not {"date", "home", "away"}.issubset(df.columns):
                continue
            df = df.dropna(subset=["date", "home", "away"])
            df["league"] = league_code
            df["season"] = extract_season(f.name)
            df["is_current_season"] = 0
            frames.append(df)

    if frames:
        return pd.concat(frames, ignore_index=True)

    # Fallback when running in CI without OLD_DATA_DIR: reuse existing historical rows if available
    if fallback_processed_name:
        existing_path = PROCESSED_DIR / fallback_processed_name
        if existing_path.exists():
            existing_df = pd.read_csv(existing_path)
            if "is_current_season" in existing_df.columns:
                hist_only = existing_df[existing_df["is_current_season"] == 0].copy()
                if not hist_only.empty:
                    print(f"[{league_code}] No raw historical CSVs found; reusing {len(hist_only)} historical rows from {existing_path}")
                    return hist_only

    print(f"[{league_code}] Warning: No historical CSV files found; returning empty DataFrame.")
    return pd.DataFrame(columns=MASTER_COLS)


def load_current_file(filename: str, league_code: str) -> pd.DataFrame:
    path = RAW_2627_DIR / filename
    if not path.exists():
        print(f"[{league_code}] Warning: {path} not found; returning empty DataFrame.")
        return pd.DataFrame(columns=MASTER_COLS)
    df = pd.read_csv(path)
    if df.empty or not {"date", "home", "away"}.issubset(df.columns):
        return pd.DataFrame(columns=MASTER_COLS)
    df = df.dropna(subset=["date", "home", "away"])
    df["league"] = league_code
    df["season"] = "2627"
    df["is_current_season"] = 1
    return df


def standardize_df(df: pd.DataFrame, is_fixture: bool = False) -> pd.DataFrame:
    if df is None or df.empty:
        out = pd.DataFrame(columns=MASTER_COLS)
        out["date"] = pd.to_datetime(out["date"])
        return out

    df = df.copy()
    df["date"] = parse_dates(df["date"])
    df = df.dropna(subset=["date"])
    df["home"] = clean_team(df["home"])
    df["away"] = clean_team(df["away"])

    for col in MASTER_COLS:
        if col not in df.columns:
            df[col] = pd.NA

    for col in INT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").round().astype("Int64")

    df = df[MASTER_COLS]
    df = df.drop_duplicates(subset=["league", "date", "home", "away"], keep="last")
    df = df.sort_values(["date", "league", "home"]).reset_index(drop=True)
    return df


def _date_range_str(df: pd.DataFrame) -> str:
    if df.empty or df["date"].dropna().empty:
        return "no dates"
    return f"{df['date'].min().date()} to {df['date'].max().date()}"


# 1. Load & merge completed matches (Historical + 2026/27 Results)
epl_hist = load_historical_league("EPL", "EPL", "epl_all_matches.csv")
epl_curr = load_current_file("epl_results_2627.csv", "EPL")
epl_all = standardize_df(pd.concat([epl_hist, epl_curr], ignore_index=True))

laliga_hist = load_historical_league("Laliga", "LaLiga", "laliga_all_matches.csv")
laliga_curr = load_current_file("laliga_results_2627.csv", "LaLiga")
laliga_all = standardize_df(pd.concat([laliga_hist, laliga_curr], ignore_index=True))

combined_all = pd.concat([epl_all, laliga_all], ignore_index=True)
if not combined_all.empty:
    combined_all = combined_all.sort_values(["date", "league", "home"]).reset_index(drop=True)

# 2. Load & normalize upcoming 2026/27 fixtures
epl_fix = load_current_file("epl_fixtures_2627.csv", "EPL")
laliga_fix = load_current_file("laliga_fixtures_2627.csv", "LaLiga")
fixtures_all = standardize_df(pd.concat([epl_fix, laliga_fix], ignore_index=True), is_fixture=True)

# 3. Save to data/processed/
epl_all.to_csv(PROCESSED_DIR / "epl_all_matches.csv", index=False)
laliga_all.to_csv(PROCESSED_DIR / "laliga_all_matches.csv", index=False)
combined_all.to_csv(PROCESSED_DIR / "all_matches_combined.csv", index=False)
fixtures_all.to_csv(PROCESSED_DIR / "upcoming_fixtures_2627.csv", index=False)

print("=== Merge Complete ===")
print(f"EPL completed matches:      {len(epl_all)} ({_date_range_str(epl_all)})")
print(f"La Liga completed matches:  {len(laliga_all)} ({_date_range_str(laliga_all)})")
print(f"Combined training dataset:  {len(combined_all)} rows -> data/processed/all_matches_combined.csv")
print(f"Upcoming 2026/27 fixtures:  {len(fixtures_all)} rows -> data/processed/upcoming_fixtures_2627.csv")

# 4. Integrity check: confirm 2026/27 teams link cleanly to historical records
for lg, df_lg in [("EPL", epl_all), ("LaLiga", laliga_all)]:
    hist_clubs = set(df_lg.loc[df_lg["is_current_season"] == 0, "home"].dropna())
    curr_clubs = set(df_lg.loc[df_lg["is_current_season"] == 1, "home"].dropna())
    unmatched = sorted(curr_clubs - hist_clubs)
    print(f"\n[{lg}] 2026/27 clubs with 0 pre-2026/27 matches: {unmatched}")