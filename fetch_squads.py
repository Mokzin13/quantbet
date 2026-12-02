import json
import unicodedata
from pathlib import Path
import pandas as pd
import requests

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
SQUAD_JSON_PATH = PROCESSED_DIR / "squad_availability.json"
AVAILABILITY_CSV_PATH = Path("availability_updates.csv")

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) QuantBet/1.0"}

# Maps external API club names to exact fixture club names in features_upcoming.csv
TEAM_NAME_MAP = {
    # Premier League
    "arsenal": "Arsenal",
    "aston villa": "Aston Villa",
    "bournemouth": "Bournemouth",
    "afc bournemouth": "Bournemouth",
    "brentford": "Brentford",
    "brighton": "Brighton & Hove Albion",
    "brighton & hove albion": "Brighton & Hove Albion",
    "brighton and hove albion": "Brighton & Hove Albion",
    "burnley": "Burnley",
    "chelsea": "Chelsea",
    "coventry": "Coventry City",
    "coventry city": "Coventry City",
    "crystal palace": "Crystal Palace",
    "everton": "Everton",
    "fulham": "Fulham",
    "hull": "Hull City",
    "hull city": "Hull City",
    "ipswich": "Ipswich Town",
    "ipswich town": "Ipswich Town",
    "leeds": "Leeds United",
    "leeds united": "Leeds United",
    "leicester": "Leicester City",
    "leicester city": "Leicester City",
    "liverpool": "Liverpool",
    "luton": "Luton Town",
    "luton town": "Luton Town",
    "man city": "Manchester City",
    "manchester city": "Manchester City",
    "man utd": "Manchester United",
    "manchester united": "Manchester United",
    "newcastle": "Newcastle United",
    "newcastle united": "Newcastle United",
    "nott'm forest": "Nottingham Forest",
    "nottingham forest": "Nottingham Forest",
    "sheffield utd": "Sheffield United",
    "sheffield united": "Sheffield United",
    "southampton": "Southampton",
    "sunderland": "Sunderland",
    "spurs": "Tottenham Hotspur",
    "tottenham": "Tottenham Hotspur",
    "tottenham hotspur": "Tottenham Hotspur",
    "west ham": "West Ham United",
    "west ham united": "West Ham United",
    "wolves": "Wolverhampton Wanderers",
    "wolverhampton wanderers": "Wolverhampton Wanderers",
    # La Liga
    "alaves": "Alaves",
    "deportivo alaves": "Alaves",
    "almeria": "Almeria",
    "ud almeria": "Almeria",
    "athletic bilbao": "Athletic Bilbao",
    "athletic club": "Athletic Bilbao",
    "atletico madrid": "Atletico Madrid",
    "club atletico de madrid": "Atletico Madrid",
    "barcelona": "Barcelona",
    "fc barcelona": "Barcelona",
    "betis": "Betis",
    "real betis": "Betis",
    "cadiz": "Cadiz",
    "celta vigo": "Celta Vigo",
    "rc celta": "Celta Vigo",
    "deportivo la coruna": "Deportivo La Coruna",
    "elche": "Elche",
    "elche cf": "Elche",
    "espanyol": "Espanyol",
    "rcd espanyol": "Espanyol",
    "getafe": "Getafe",
    "getafe cf": "Getafe",
    "girona": "Girona",
    "girona fc": "Girona",
    "granada": "Granada",
    "las palmas": "Las Palmas",
    "ud las palmas": "Las Palmas",
    "leganes": "Leganes",
    "cd leganes": "Leganes",
    "levante": "Levante",
    "levante ud": "Levante",
    "malaga": "Malaga",
    "mallorca": "Mallorca",
    "rcd mallorca": "Mallorca",
    "osasuna": "Osasuna",
    "ca osasuna": "Osasuna",
    "racing santander": "Racing Santander",
    "real madrid": "Real Madrid",
    "sevilla": "Sevilla",
    "sevilla fc": "Sevilla",
    "sociedad": "Sociedad",
    "real sociedad": "Sociedad",
    "valencia": "Valencia",
    "valencia cf": "Valencia",
    "valladolid": "Valladolid",
    "real valladolid": "Valladolid",
    "vallecano": "Vallecano",
    "rayo vallecano": "Vallecano",
    "villarreal": "Villarreal",
    "villarreal cf": "Villarreal",
}


def normalize_club(raw_name: str) -> str:
    clean = unicodedata.normalize("NFKD", str(raw_name)).encode("ascii", "ignore").decode("ascii")
    key = clean.strip().lower()
    return TEAM_NAME_MAP.get(key, clean.strip())


def fetch_epl_squads() -> dict:
    """Fetches full available & injured squads for all Premier League clubs via official FPL endpoint."""
    url = "https://fantasy.premierleague.com/api/bootstrap-static/"
    resp = requests.get(url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    data = resp.json()

    team_id_to_name = {t["id"]: normalize_club(t["name"]) for t in data.get("teams", [])}
    pos_map = {1: ("GK", "GOALKEEPER"), 2: ("DEF", "DEFENSE"), 3: ("MID", "MIDFIELD"), 4: ("FWD", "ATTACK")}

    squads = {name: {"league": "EPL", "available": [], "unavailable": []} for name in team_id_to_name.values()}

    for p in data.get("elements", []):
        club = team_id_to_name.get(p.get("team"))
        if not club:
            continue

        pos_short, role = pos_map.get(p.get("element_type"), ("MID", "MIDFIELD"))
        minutes = int(p.get("minutes") or 0)
        ga = int(p.get("goals_scored") or 0) + int(p.get("assists") or 0)
        cost = int(p.get("now_cost") or 0)

        if minutes >= 850 or ga >= 5 or cost >= 80:
            tier = "KEY"
        elif minutes >= 300 or cost >= 55:
            tier = "STARTER"
        else:
            tier = "ROTATION"

        status_code = str(p.get("status", "a")).lower()
        chance = p.get("chance_of_playing_next_round")
        news = str(p.get("news") or "").strip()
        full_name = f"{p.get('first_name', '')} {p.get('second_name', '')}".strip() or p.get("web_name", "Unknown")

        entry = {
            "name": full_name,
            "pos": pos_short,
            "role": role,
            "tier": tier,
            "minutes": minutes,
            "goals_assists": ga,
            "news": news,
            "chance": 100 if chance is None else int(chance),
        }

        if status_code == "a" and (chance is None or int(chance) >= 75):
            entry["status"] = "AVAILABLE"
            squads[club]["available"].append(entry)
        else:
            if status_code == "s":
                entry["status"] = "SUSPENDED"
            elif status_code == "d" or (chance is not None and 25 <= int(chance) < 75):
                entry["status"] = "DOUBTFUL"
            else:
                entry["status"] = "INJURED"
            squads[club]["unavailable"].append(entry)

    # Sort players by importance (minutes played)
    for club in squads:
        squads[club]["available"].sort(key=lambda x: x["minutes"], reverse=True)
        squads[club]["unavailable"].sort(key=lambda x: x["minutes"], reverse=True)

    return squads


def fetch_laliga_squads() -> dict:
    """Fetches available & injured squads for all La Liga clubs via ESPN public soccer endpoints."""
    teams_url = "https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/teams"
    resp = requests.get(teams_url, headers=HEADERS, timeout=25)
    resp.raise_for_status()
    teams_data = resp.json()

    esp_pos_map = {
        "G": ("GK", "GOALKEEPER"),
        "D": ("DEF", "DEFENSE"),
        "M": ("MID", "MIDFIELD"),
        "F": ("FWD", "ATTACK"),
    }

    squads = {}
    leagues = teams_data.get("sports", [{}])[0].get("leagues", [{}])
    team_entries = leagues[0].get("teams", []) if leagues else []

    for item in team_entries:
        t = item.get("team", {})
        tid = t.get("id")
        club = normalize_club(t.get("displayName", t.get("name", "")))
        if not tid or not club:
            continue

        squads[club] = {"league": "LaLiga", "available": [], "unavailable": []}
        roster_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/esp.1/teams/{tid}/roster"
        try:
            r_resp = requests.get(roster_url, headers=HEADERS, timeout=20)
            r_resp.raise_for_status()
            athletes = r_resp.json().get("athletes", [])
        except Exception:
            continue

        for idx, a in enumerate(athletes):
            name = a.get("displayName") or a.get("fullName") or "Unknown"
            pos_abbr = str(a.get("position", {}).get("abbreviation", "M"))[:1].upper()
            pos_short, role = esp_pos_map.get(pos_abbr, ("MID", "MIDFIELD"))

            # First 14 listed squad members are typically primary starters/core players
            tier = "KEY" if idx < 6 else ("STARTER" if idx < 15 else "ROTATION")
            injuries = a.get("injuries") or []

            entry = {
                "name": name,
                "pos": pos_short,
                "role": role,
                "tier": tier,
                "minutes": max(0, 1500 - idx * 60),
                "goals_assists": 0,
                "news": "",
                "chance": 100,
            }

            if injuries:
                inj = injuries[0]
                status_txt = str(inj.get("status", "INJURED")).upper()
                detail = inj.get("details", {}).get("type") or inj.get("longComment") or inj.get("shortComment") or status_txt
                entry["status"] = "SUSPENDED" if "SUSP" in status_txt else ("DOUBTFUL" if "DOUBT" in status_txt or "DAY" in status_txt else "INJURED")
                entry["news"] = str(detail)
                entry["chance"] = 50 if entry["status"] == "DOUBTFUL" else 0
                squads[club]["unavailable"].append(entry)
            else:
                entry["status"] = "AVAILABLE"
                squads[club]["available"].append(entry)

    return squads


def sync_availability_files():
    print("Fetching live Premier League squads & injuries (FPL API)...")
    all_squads = {}
    try:
        epl = fetch_epl_squads()
        all_squads.update(epl)
        print(f"  -> Loaded {len(epl)} Premier League clubs")
    except Exception as exc:
        print(f"  -> Warning: EPL fetch skipped ({exc})")

    print("Fetching live La Liga squads & injuries (ESPN API)...")
    try:
        laliga = fetch_laliga_squads()
        all_squads.update(laliga)
        print(f"  -> Loaded {len(laliga)} La Liga clubs")
    except Exception as exc:
        print(f"  -> Warning: La Liga fetch skipped ({exc})")

    if not all_squads:
        print("No new squad data retrieved; existing files left untouched.")
        return

    # Save complete available + injured JSON for the web dashboard
    SQUAD_JSON_PATH.write_text(json.dumps(all_squads, indent=2), encoding="utf-8")
    print(f"Saved full squad & injury report -> {SQUAD_JSON_PATH}")

    # Preserve any manual rows in availability_updates.csv while refreshing auto-fetched absences
    manual_rows = pd.DataFrame()
    if AVAILABILITY_CSV_PATH.exists():
        existing = pd.read_csv(AVAILABILITY_CSV_PATH)
        if "source" in existing.columns:
            manual_rows = existing[existing["source"].astype(str).str.upper() == "MANUAL"].copy()

    auto_records = []
    for club, info in sorted(all_squads.items()):
        for p in info["unavailable"]:
            # Automatically activate confirmed OUT/SUSPENDED players (chance <= 25%) for KEY/STARTER tiers
            is_confirmed_out = p["status"] in ("INJURED", "SUSPENDED") or p["chance"] <= 25
            active_flag = "YES" if (is_confirmed_out and p["tier"] in ("KEY", "STARTER")) else "NO"
            auto_records.append({
                "active": active_flag,
                "source": "AUTO_API",
                "date": "",
                "team": club,
                "player_name": p["name"],
                "status": "OUT",
                "role": p["role"],
                "impact_tier": p["tier"],
                "notes": f"{p['status']} ({p['chance']}% fit) - {p['news']}".strip(" -"),
            })

    auto_df = pd.DataFrame(auto_records)
    combined = pd.concat([manual_rows, auto_df], ignore_index=True) if not manual_rows.empty else auto_df
    combined.to_csv(AVAILABILITY_CSV_PATH, index=False)
    active_count = (combined["active"].astype(str).str.upper() == "YES").sum() if not combined.empty else 0
    print(f"Updated {AVAILABILITY_CSV_PATH} -> {len(combined)} total absences logged ({active_count} active KEY/STARTER impacts)")


if __name__ == "__main__":
    sync_availability_files()