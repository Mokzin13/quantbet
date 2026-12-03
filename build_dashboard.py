import json
import math
import os
import re
import urllib.request
import webbrowser
from datetime import datetime, timezone, timedelta, date
from pathlib import Path
from urllib.parse import quote
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PROCESSED = BASE_DIR / "data" / "processed"
DATA_RAW = BASE_DIR / "data" / "raw"

UPCOMING_CSV = DATA_PROCESSED / "predictions_upcoming.csv"
HISTORY_CSV = DATA_PROCESSED / "prediction_history.csv"
SQUADS_JSON = DATA_PROCESSED / "squad_availability.json"
OUT_DASHBOARD = BASE_DIR / "predictions_dashboard.html"
OUT_INDEX = BASE_DIR / "index.html"
OUT_MANIFEST = BASE_DIR / "manifest.webmanifest"

SAST = timezone(timedelta(hours=2))

ICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'>"
    "<rect width='64' height='64' rx='14' fill='#1f9d45'/>"
    "<text x='32' y='45' font-family='Arial,Helvetica,sans-serif' font-size='38' "
    "font-weight='800' text-anchor='middle' fill='#ffffff'>Q</text></svg>"
)
ICON_URI = "data:image/svg+xml," + quote(ICON_SVG)

CLUB_CRESTS = {
    # Premier League
    "arsenal": "https://a.espncdn.com/i/teamlogos/soccer/500/359.png",
    "aston villa": "https://a.espncdn.com/i/teamlogos/soccer/500/362.png",
    "bournemouth": "https://a.espncdn.com/i/teamlogos/soccer/500/349.png",
    "brentford": "https://a.espncdn.com/i/teamlogos/soccer/500/337.png",
    "brighton": "https://a.espncdn.com/i/teamlogos/soccer/500/331.png",
    "burnley": "https://a.espncdn.com/i/teamlogos/soccer/500/379.png",
    "chelsea": "https://a.espncdn.com/i/teamlogos/soccer/500/363.png",
    "coventry": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/KHpmY4tIwqiutl8Cfl0MAw_500x500.png",
    "coventry city": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/KHpmY4tIwqiutl8Cfl0MAw_500x500.png",
    "crystal palace": "https://a.espncdn.com/i/teamlogos/soccer/500/384.png",
    "everton": "https://a.espncdn.com/i/teamlogos/soccer/500/368.png",
    "fulham": "https://a.espncdn.com/i/teamlogos/soccer/500/370.png",
    "hull": "https://a.espncdn.com/i/teamlogos/soccer/500/306.png",
    "hull city": "https://a.espncdn.com/i/teamlogos/soccer/500/306.png",
    "ipswich": "https://a.espncdn.com/i/teamlogos/soccer/500/373.png",
    "leeds": "https://a.espncdn.com/i/teamlogos/soccer/500/357.png",
    "leeds united": "https://a.espncdn.com/i/teamlogos/soccer/500/357.png",
    "leicester": "https://a.espncdn.com/i/teamlogos/soccer/500/375.png",
    "liverpool": "https://a.espncdn.com/i/teamlogos/soccer/500/364.png",
    "luton": "https://a.espncdn.com/i/teamlogos/soccer/500/301.png",
    "manchester city": "https://a.espncdn.com/i/teamlogos/soccer/500/382.png",
    "manchester united": "https://a.espncdn.com/i/teamlogos/soccer/500/360.png",
    "newcastle": "https://a.espncdn.com/i/teamlogos/soccer/500/361.png",
    "nottingham forest": "https://a.espncdn.com/i/teamlogos/soccer/500/393.png",
    "sheffield united": "https://a.espncdn.com/i/teamlogos/soccer/500/398.png",
    "southampton": "https://a.espncdn.com/i/teamlogos/soccer/500/376.png",
    "sunderland": "https://a.espncdn.com/i/teamlogos/soccer/500/366.png",
    "tottenham": "https://a.espncdn.com/i/teamlogos/soccer/500/367.png",
    "west ham": "https://a.espncdn.com/i/teamlogos/soccer/500/371.png",
    "wolverhampton": "https://a.espncdn.com/i/teamlogos/soccer/500/380.png",
    # La Liga
    "alaves": "https://a.espncdn.com/i/teamlogos/soccer/500/96.png",
    "athletic bilbao": "https://a.espncdn.com/i/teamlogos/soccer/500/93.png",
    "atletico madrid": "https://a.espncdn.com/i/teamlogos/soccer/500/1068.png",
    "barcelona": "https://a.espncdn.com/i/teamlogos/soccer/500/83.png",
    "celta": "https://a.espncdn.com/i/teamlogos/soccer/500/85.png",
    "elche": "https://a.espncdn.com/i/teamlogos/soccer/500/3751.png",
    "espanyol": "https://a.espncdn.com/i/teamlogos/soccer/500/88.png",
    "getafe": "https://a.espncdn.com/i/teamlogos/soccer/500/2922.png",
    "girona": "https://a.espncdn.com/i/teamlogos/soccer/500/9812.png",
    "granada": "https://a.espncdn.com/i/teamlogos/soccer/500/3747.png",
    "las palmas": "https://a.espncdn.com/i/teamlogos/soccer/500/98.png",
    "leganes": "https://a.espncdn.com/i/teamlogos/soccer/500/17534.png",
    "levante": "https://a.espncdn.com/i/teamlogos/soccer/500/1538.png",
    "mallorca": "https://a.espncdn.com/i/teamlogos/soccer/500/84.png",
    "osasuna": "https://a.espncdn.com/i/teamlogos/soccer/500/97.png",
    "oviedo": "https://a.espncdn.com/i/teamlogos/soccer/500/92.png",
    "real oviedo": "https://a.espncdn.com/i/teamlogos/soccer/500/92.png",
    "rayo": "https://a.espncdn.com/i/teamlogos/soccer/500/101.png",
    "real betis": "https://a.espncdn.com/i/teamlogos/soccer/500/244.png",
    "real madrid": "https://a.espncdn.com/i/teamlogos/soccer/500/86.png",
    "sociedad": "https://a.espncdn.com/i/teamlogos/soccer/500/89.png",
    "sevilla": "https://a.espncdn.com/i/teamlogos/soccer/500/243.png",
    "valencia": "https://a.espncdn.com/i/teamlogos/soccer/500/94.png",
    "valladolid": "https://a.espncdn.com/i/teamlogos/soccer/500/95.png",
    "villarreal": "https://a.espncdn.com/i/teamlogos/soccer/500/102.png",
}

REC_CODE_MARKET_MAP = {
    "1": "Match Result",
    "X": "Match Result",
    "2": "Match Result",
    "1X": "Double Chance",
    "12": "Double Chance",
    "X2": "Double Chance",
    "O15": "Total Goals",
    "O25": "Total Goals",
    "U25": "Total Goals",
    "O35": "Total Goals",
    "BTTS_Y": "Both Teams to Score",
    "BTTS_N": "Both Teams to Score",
    "C_O85": "Corners",
    "C_O95": "Corners",
    "Y_O35": "Bookings",
    "RED_Y": "Red Card",
}


def norm_team(name: str) -> str:
    if not isinstance(name, str):
        return ""
    s = name.lower().strip()
    s = re.sub(r"\b(fc|cf|afc|rcd|ud|cd|ca|rc|real club|club)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    aliases = {
        "man united": "manchester united",
        "man utd": "manchester united",
        "man city": "manchester city",
        "spurs": "tottenham",
        "tottenham hotspur": "tottenham",
        "wolves": "wolverhampton",
        "wolverhampton wanderers": "wolverhampton",
        "nott m forest": "nottingham forest",
        "nottm forest": "nottingham forest",
        "west ham united": "west ham",
        "newcastle united": "newcastle",
        "brighton hove albion": "brighton",
        "leicester city": "leicester",
        "hull city": "hull",
        "ipswich town": "ipswich",
        "coventry city": "coventry",
        "ath madrid": "atletico madrid",
        "atletico de madrid": "atletico madrid",
        "ath bilbao": "athletic bilbao",
        "athletic club": "athletic bilbao",
        "real betis balompie": "real betis",
        "betis": "real betis",
        "celta vigo": "celta",
        "deportivo alaves": "alaves",
        "espanyol barcelona": "espanyol",
        "rayo vallecano": "rayo",
        "vallecano": "rayo",
        "real sociedad": "sociedad",
    }
    return aliases.get(s, s)


def get_crest_url(team_name: str, explicit_url: str = "", squad_obj: dict | None = None) -> str:
    if explicit_url and explicit_url.startswith("http"):
        return explicit_url
    if isinstance(squad_obj, dict):
        for k in ("crest", "logo", "badge", "team_logo"):
            val = str(squad_obj.get(k, "")).strip()
            if val.startswith("http"):
                return val
    return CLUB_CRESTS.get(norm_team(team_name), "")


def parse_date_safe(val) -> date | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "nat"):
        return None

    token = s.split(" ")[0].split("T")[0]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y", "%m/%d/%Y", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            return datetime.strptime(token, fmt).date()
        except ValueError:
            continue
    return None


def parse_date_series(ser: pd.Series) -> pd.Series:
    return ser.apply(parse_date_safe)


def find_col(df: pd.DataFrame, candidates: list[str]):
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for cand in candidates:
        for col_low, orig in lower_map.items():
            if cand.lower() in col_low:
                return orig
    return None


def league_label(raw_val: str) -> str:
    s = str(raw_val or "").strip().lower()
    if s in ("e0", "epl", "premier league", "england", "eng premier league"):
        return "Premier League"
    if s in ("sp1", "laliga", "la liga", "spain", "esp la liga"):
        return "La Liga"
    return str(raw_val).strip() if raw_val else "Football"


def poisson_pmf(lam: float, k: int) -> float:
    lam = max(0.05, float(lam))
    return math.exp(-lam) * (lam ** k) / math.factorial(k)


def poisson_over(lam: float, line: float) -> float:
    max_k = int(math.floor(line))
    under = sum(poisson_pmf(lam, k) for k in range(max_k + 1))
    return min(0.96, max(0.04, 1.0 - under))


def clamp_prob(p: float, default: float = 0.50) -> float:
    try:
        val = float(p)
        if not math.isfinite(val):
            return default
    except Exception:
        return default
    if val > 1.0:
        val = val / 100.0
    return min(0.96, max(0.04, val))


def fair_odds_from_prob(p: float) -> float:
    return round(1.0 / max(p, 0.04), 2)


def sanitize_json(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, (np.floating, np.integer)):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def _extract_espn_stat(comp_obj: dict, stat_keys: tuple[str, ...]) -> float:
    for st in comp_obj.get("statistics", []) or []:
        name = str(st.get("name", "")).strip()
        if name in stat_keys:
            try:
                return float(st.get("displayValue", ""))
            except (ValueError, TypeError):
                continue
    return np.nan


def load_espn_live_results(target_dates: set[date]) -> pd.DataFrame:
    cols = ["date_obj", "home_norm", "away_norm", "fthg", "ftag", "corners", "yellows", "reds", "shots"]
    if not target_dates:
        return pd.DataFrame(columns=cols)

    # Expand +/- 1 day around pending match dates to handle UTC vs SAST evening kickoffs
    query_days: set[date] = set()
    for d in target_dates:
        query_days.add(d - timedelta(days=1))
        query_days.add(d)
        query_days.add(d + timedelta(days=1))

    today_sast = datetime.now(SAST).date()
    query_days = {d for d in query_days if d <= today_sast}
    if not query_days:
        return pd.DataFrame(columns=cols)

    records = []
    leagues = ("eng.1", "esp.1", "eng.2")
    headers = {"User-Agent": "Mozilla/5.0"}

    for d in sorted(query_days):
        ymd = d.strftime("%Y%m%d")
        for lg in leagues:
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/scoreboard?dates={ymd}"
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=8) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            except Exception:
                continue

            for ev in payload.get("events", []) or []:
                comps = ev.get("competitions", []) or []
                if not comps:
                    continue
                comp = comps[0]
                st_type = comp.get("status", {}).get("type", {})
                if st_type.get("state") != "post" and not st_type.get("completed", False):
                    continue

                competitors = comp.get("competitors", []) or []
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not home_c or not away_c:
                    continue

                h_name = home_c.get("team", {}).get("displayName", "")
                a_name = away_c.get("team", {}).get("displayName", "")
                h_norm = norm_team(h_name)
                a_norm = norm_team(a_name)
                if not h_norm or not a_norm:
                    continue

                try:
                    fthg = float(home_c.get("score"))
                    ftag = float(away_c.get("score"))
                except (TypeError, ValueError):
                    continue

                ev_date_str = str(comp.get("date") or ev.get("date") or "")
                ev_date_obj = parse_date_safe(ev_date_str) or d

                h_crn = _extract_espn_stat(home_c, ("wonCorners", "corners"))
                a_crn = _extract_espn_stat(away_c, ("wonCorners", "corners"))
                h_yel = _extract_espn_stat(home_c, ("yellowCards",))
                a_yel = _extract_espn_stat(away_c, ("yellowCards",))
                h_red = _extract_espn_stat(home_c, ("redCards",))
                a_red = _extract_espn_stat(away_c, ("redCards",))
                h_sht = _extract_espn_stat(home_c, ("totalShots", "shots"))
                a_sht = _extract_espn_stat(away_c, ("totalShots", "shots"))

                records.append({
                    "date_obj": ev_date_obj,
                    "home_norm": h_norm,
                    "away_norm": a_norm,
                    "fthg": fthg,
                    "ftag": ftag,
                    "corners": (h_crn + a_crn) if (pd.notna(h_crn) and pd.notna(a_crn)) else np.nan,
                    "yellows": (h_yel + a_yel) if (pd.notna(h_yel) and pd.notna(a_yel)) else np.nan,
                    "reds": (h_red + a_red) if (pd.notna(h_red) and pd.notna(a_red)) else np.nan,
                    "shots": (h_sht + a_sht) if (pd.notna(h_sht) and pd.notna(a_sht)) else np.nan,
                })

    if not records:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(records).drop_duplicates(subset=["date_obj", "home_norm", "away_norm"], keep="last")


def load_finished_results(extra_target_dates: set[date] | None = None) -> pd.DataFrame:
    frames = []

    if extra_target_dates:
        espn_df = load_espn_live_results(extra_target_dates)
        if not espn_df.empty:
            frames.append(espn_df)

    search_dirs = [DATA_PROCESSED, DATA_RAW, BASE_DIR / "data"]
    seen_files = set()

    for folder in search_dirs:
        if not folder.exists():
            continue
        for csv_path in folder.rglob("*.csv"):
            if csv_path.resolve() in seen_files:
                continue
            if csv_path.name in ("predictions_upcoming.csv", "prediction_history.csv", "availability_updates.csv", "features_upcoming.csv"):
                continue
            seen_files.add(csv_path.resolve())
            try:
                df = pd.read_csv(csv_path, low_memory=False)
            except Exception:
                continue

            c_home = find_col(df, ["HomeTeam", "home_team", "Home", "home"])
            c_away = find_col(df, ["AwayTeam", "away_team", "Away", "away"])
            c_hg = find_col(df, ["FTHG", "ft_home", "home_goals", "HG", "HomeGoals"])
            c_ag = find_col(df, ["FTAG", "ft_away", "away_goals", "AG", "AwayGoals"])
            c_date = find_col(df, ["Date", "date", "match_date", "Kickoff"])

            if not (c_home and c_away and c_hg and c_ag and c_date):
                continue

            sub = pd.DataFrame({
                "date_obj": parse_date_series(df[c_date]),
                "home_norm": df[c_home].apply(norm_team),
                "away_norm": df[c_away].apply(norm_team),
                "fthg": pd.to_numeric(df[c_hg], errors="coerce"),
                "ftag": pd.to_numeric(df[c_ag], errors="coerce"),
            })

            c_hc = find_col(df, ["HC", "home_corners"])
            c_ac = find_col(df, ["AC", "away_corners"])
            c_hy = find_col(df, ["HY", "home_yellow"])
            c_ay = find_col(df, ["AY", "away_yellow"])
            c_hr = find_col(df, ["HR", "home_red"])
            c_ar = find_col(df, ["AR", "away_red"])
            c_hs = find_col(df, ["HS", "home_shots"])
            c_as = find_col(df, ["AS", "away_shots"])

            sub["corners"] = (
                pd.to_numeric(df[c_hc], errors="coerce") + pd.to_numeric(df[c_ac], errors="coerce")
                if (c_hc and c_ac) else np.nan
            )
            sub["yellows"] = (
                pd.to_numeric(df[c_hy], errors="coerce") + pd.to_numeric(df[c_ay], errors="coerce")
                if (c_hy and c_ay) else np.nan
            )
            sub["reds"] = (
                pd.to_numeric(df[c_hr], errors="coerce") + pd.to_numeric(df[c_ar], errors="coerce")
                if (c_hr and c_ar) else np.nan
            )
            sub["shots"] = (
                pd.to_numeric(df[c_hs], errors="coerce") + pd.to_numeric(df[c_as], errors="coerce")
                if (c_hs and c_as) else np.nan
            )

            sub = sub.dropna(subset=["date_obj", "fthg", "ftag"])
            sub = sub[(sub["home_norm"] != "") & (sub["away_norm"] != "")]
            if not sub.empty:
                frames.append(sub)

    if not frames:
        return pd.DataFrame(columns=["date_obj", "home_norm", "away_norm", "fthg", "ftag", "corners", "yellows", "reds", "shots"])

    all_res = pd.concat(frames, ignore_index=True)
    return all_res.drop_duplicates(subset=["date_obj", "home_norm", "away_norm"], keep="last")


def format_match_stats_summary(row_res: pd.Series) -> str:
    parts = []
    if pd.notna(row_res.get("shots", np.nan)):
        parts.append(f"{int(row_res['shots'])} shots")
    if pd.notna(row_res.get("corners", np.nan)):
        parts.append(f"{int(row_res['corners'])} crn")
    if pd.notna(row_res.get("yellows", np.nan)):
        parts.append(f"{int(row_res['yellows'])} yel")
    if pd.notna(row_res.get("reds", np.nan)) and float(row_res["reds"]) > 0:
        parts.append(f"{int(row_res['reds'])} red")
    return ", ".join(parts)


def evaluate_pick(market: str, selection: str, row_res: pd.Series) -> tuple[str, str]:
    hg = int(row_res["fthg"])
    ag = int(row_res["ftag"])
    total_goals = hg + ag
    base_score = f"{hg} - {ag}"
    stats_note = format_match_stats_summary(row_res)
    score_with_stats = f"{base_score} ({stats_note})" if stats_note else base_score
    m = f"{market} {selection}".lower()

    if "home or draw" in m or "1x" in m:
        return ("WON" if hg >= ag else "LOST"), score_with_stats
    if "away or draw" in m or "x2" in m:
        return ("WON" if ag >= hg else "LOST"), score_with_stats
    if "home or away" in m or "12" in m:
        return ("WON" if hg != ag else "LOST"), score_with_stats
    if "home win" in m or "(1)" in m or selection.strip().lower() in ("home", "1"):
        return ("WON" if hg > ag else "LOST"), score_with_stats
    if "away win" in m or "(2)" in m or selection.strip().lower() in ("away", "2"):
        return ("WON" if ag > hg else "LOST"), score_with_stats
    if "draw" in m or "(x)" in m or selection.strip().lower() in ("draw", "x"):
        return ("WON" if hg == ag else "LOST"), score_with_stats

    if "btts" in m or "both teams" in m:
        both = (hg > 0 and ag > 0)
        if "no" in m:
            return ("WON" if not both else "LOST"), score_with_stats
        return ("WON" if both else "LOST"), score_with_stats

    if "red" in m:
        if pd.isna(row_res.get("reds", np.nan)):
            return "VOID", score_with_stats
        r_tot = float(row_res["reds"])
        if "no" in m:
            return ("WON" if r_tot == 0 else "LOST"), score_with_stats
        return ("WON" if r_tot > 0 else "LOST"), score_with_stats

    if "corner" in m:
        if pd.isna(row_res.get("corners", np.nan)):
            return "VOID", score_with_stats
        c_tot = float(row_res["corners"])
        num = re.search(r"(\d+\.?\d*)", m)
        line = float(num.group(1)) if num else 9.5
        if "under" in m:
            return ("WON" if c_tot < line else "LOST"), score_with_stats
        return ("WON" if c_tot > line else "LOST"), score_with_stats

    if "card" in m or "booking" in m:
        if pd.isna(row_res.get("yellows", np.nan)):
            return "VOID", score_with_stats
        y_tot = float(row_res["yellows"])
        num = re.search(r"(\d+\.?\d*)", m)
        line = float(num.group(1)) if num else 3.5
        if "under" in m:
            return ("WON" if y_tot < line else "LOST"), score_with_stats
        return ("WON" if y_tot > line else "LOST"), score_with_stats

    num = re.search(r"(\d+\.?\d*)", m)
    if num and ("over" in m or "under" in m or "goal" in m):
        line = float(num.group(1))
        if "under" in m:
            return ("WON" if total_goals < line else "LOST"), score_with_stats
        return ("WON" if total_goals > line else "LOST"), score_with_stats

    return "VOID", score_with_stats


def get_pending_history_dates() -> set[date]:
    if not HISTORY_CSV.exists():
        return set()
    try:
        hist = pd.read_csv(HISTORY_CSV, dtype=str).fillna("")
    except Exception:
        return set()
    if "status" not in hist.columns or "match_date" not in hist.columns:
        return set()
    pending_rows = hist[hist["status"].astype(str).str.upper() == "PENDING"]
    dates: set[date] = set()
    for val in pending_rows["match_date"]:
        d = parse_date_safe(val)
        if d:
            dates.add(d)
    return dates


def load_and_settle_history(results_df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "pick_id", "match_date", "league", "home_team", "away_team",
        "market", "selection", "probability", "fair_odds", "surety",
        "rationale", "status", "actual_score", "saved_at", "settled_at"
    ]
    if HISTORY_CSV.exists():
        hist = pd.read_csv(HISTORY_CSV, dtype=str).fillna("")
        for c in cols:
            if c not in hist.columns:
                hist[c] = ""
    else:
        hist = pd.DataFrame(columns=cols)

    if hist.empty or results_df.empty:
        return hist[cols]

    now_str = datetime.now(SAST).strftime("%Y-%m-%d %H:%M")

    for idx, row in hist.iterrows():
        st_up = str(row.get("status", "")).upper()
        if st_up not in ("PENDING", "WON", "LOST"):
            continue

        m_date = parse_date_safe(row.get("match_date"))
        h_norm = norm_team(str(row.get("home_team", "")))
        a_norm = norm_team(str(row.get("away_team", "")))
        if not m_date or not h_norm or not a_norm:
            continue

        cand = results_df[(results_df["home_norm"] == h_norm) & (results_df["away_norm"] == a_norm)]
        if cand.empty:
            continue

        cand = cand.copy()
        cand["day_diff"] = cand["date_obj"].apply(lambda d: abs((d - m_date).days))
        cand = cand[cand["day_diff"] <= 3].sort_values("day_diff")
        if cand.empty:
            continue

        matched = cand.iloc[0]
        outcome, actual_score = evaluate_pick(str(row.get("market", "")), str(row.get("selection", "")), matched)

        if st_up == "PENDING":
            hist.at[idx, "status"] = outcome
            hist.at[idx, "actual_score"] = actual_score
            hist.at[idx, "settled_at"] = now_str
        elif "(" not in str(row.get("actual_score", "")) and "(" in actual_score:
            hist.at[idx, "actual_score"] = actual_score

    return hist[cols]


def parse_upcoming_matches(squads_data: dict, results_df: pd.DataFrame, hist_df: pd.DataFrame) -> list[dict]:
    if not UPCOMING_CSV.exists():
        return []

    df = pd.read_csv(UPCOMING_CSV, low_memory=False)
    if df.empty:
        return []

    c_date = find_col(df, ["Date", "date", "match_date", "Kickoff"])
    c_time = find_col(df, ["Time", "time", "kickoff_time"])
    c_league = find_col(df, ["League", "league", "Div", "competition"])
    c_home = find_col(df, ["HomeTeam", "home_team", "Home", "home"])
    c_away = find_col(df, ["AwayTeam", "away_team", "Away", "away"])
    c_hg = find_col(df, ["FTHG", "ft_home", "home_goals", "HG"])
    c_ag = find_col(df, ["FTAG", "ft_away", "away_goals", "AG"])

    c_ph = find_col(df, ["prob_home", "prob_H", "p_home", "home_win_prob", "P_H"])
    c_pd = find_col(df, ["prob_draw", "prob_D", "p_draw", "draw_prob", "P_D"])
    c_pa = find_col(df, ["prob_away", "prob_A", "p_away", "away_win_prob", "P_A"])

    c_o15 = find_col(df, ["prob_over_1_5", "prob_over15", "p_over15", "over_15_prob", "P_O15"])
    c_o25 = find_col(df, ["prob_over_2_5", "prob_over25", "p_over25", "over_25_prob", "P_O25"])
    c_u25 = find_col(df, ["prob_under_2_5", "prob_under25", "p_under25", "under_25_prob", "P_U25"])
    c_o35 = find_col(df, ["prob_over_3_5", "prob_over35", "p_over35", "over_35_prob", "P_O35"])
    c_btts = find_col(df, ["prob_btts_yes", "prob_btts", "p_btts", "btts_yes_prob", "P_BTTS"])

    c_crn95 = find_col(df, ["prob_over_9_5_corners", "prob_corners_o95", "p_corners_o95", "over_95_corners", "P_C95"])
    c_crn85 = find_col(df, ["prob_over_8_5_corners", "prob_corners_o85", "p_corners_o85", "over_85_corners", "P_C85"])
    c_crn105 = find_col(df, ["prob_over_10_5_corners", "prob_corners_o105", "p_corners_o105", "over_105_corners", "P_C105"])

    c_crd35 = find_col(df, ["prob_over_3_5_cards", "prob_cards_o35", "p_cards_o35", "over_35_cards", "P_Y35"])
    c_crd45 = find_col(df, ["prob_over_4_5_cards", "prob_cards_o45", "p_cards_o45", "over_45_cards", "P_Y45"])
    c_red = find_col(df, ["prob_red_card", "prob_red", "p_red", "red_card_prob", "P_RED"])

    c_pick = find_col(df, ["rec_label", "top_pick", "recommended_pick", "best_pick", "selection"])
    c_mkt_code = find_col(df, ["rec_code", "top_market", "recommended_market", "market"])
    c_pprob = find_col(df, ["rec_prob", "top_prob", "recommended_prob", "pick_prob", "confidence"])
    c_surety = find_col(df, ["rec_surety", "surety", "surety_tier", "tier"])
    c_reason = find_col(df, ["rec_reason", "rationale", "reason", "explanation", "insight"])
    c_scores = find_col(df, ["top_3_scorelines", "top_scores", "exact_scores", "likely_scores"])
    c_xg_h = find_col(df, ["exp_goals_home", "exp_home_goals", "lambda_h", "xg_home"])
    c_xg_a = find_col(df, ["exp_goals_away", "exp_away_goals", "lambda_a", "xg_away"])
    c_h_crest = find_col(df, ["home_crest", "home_logo"])
    c_a_crest = find_col(df, ["away_crest", "away_logo"])

    today_sast = datetime.now(SAST).date()

    played_lookup: dict[tuple[str, str], list[date]] = {}
    if not results_df.empty:
        for _, rr in results_df.iterrows():
            key = (rr["home_norm"], rr["away_norm"])
            played_lookup.setdefault(key, []).append(rr["date_obj"])

    if hist_df is not None and not hist_df.empty:
        settled_hist = hist_df[hist_df["status"].astype(str).str.upper().isin(["WON", "LOST"])]
        for _, hr in settled_hist.iterrows():
            hd = parse_date_safe(hr.get("match_date"))
            if hd:
                key = (norm_team(str(hr.get("home_team", ""))), norm_team(str(hr.get("away_team", ""))))
                played_lookup.setdefault(key, []).append(hd)

    squad_lookup = {}
    if isinstance(squads_data, dict):
        for k, v in squads_data.items():
            squad_lookup[norm_team(k)] = v

    raw_rows = []
    for idx, r in df.iterrows():
        if c_hg and c_ag and pd.notna(r[c_hg]) and pd.notna(r[c_ag]):
            continue

        home = str(r[c_home]).strip() if c_home else "Home Team"
        away = str(r[c_away]).strip() if c_away else "Away Team"
        h_norm = norm_team(home)
        a_norm = norm_team(away)
        m_date_obj = parse_date_safe(r[c_date]) if c_date else None

        if m_date_obj and m_date_obj < today_sast:
            continue

        if m_date_obj and (h_norm, a_norm) in played_lookup:
            if any(abs((d - m_date_obj).days) <= 3 for d in played_lookup[(h_norm, a_norm)]):
                continue

        raw_rows.append((m_date_obj or date(2099, 1, 1), idx, r, m_date_obj))

    if not raw_rows:
        return []

    raw_rows.sort(key=lambda x: (x[0], x[1]))
    dated_only = [x[3] for x in raw_rows if x[3] is not None]
    if dated_only:
        first_kickoff = min(dated_only)
        cutoff_date = first_kickoff + timedelta(days=14)
        filtered_rows = [x for x in raw_rows if x[3] is None or x[3] <= cutoff_date][:40]
    else:
        filtered_rows = raw_rows[:30]

    matches = []
    for _, i, r, m_date_obj in filtered_rows:
        home = str(r[c_home]).strip() if c_home else "Home Team"
        away = str(r[c_away]).strip() if c_away else "Away Team"
        m_date_str = m_date_obj.strftime("%Y-%m-%d") if m_date_obj else (str(r[c_date]).strip() if c_date else "Upcoming")
        m_time_str = str(r[c_time]).strip() if (c_time and pd.notna(r[c_time])) else ""
        league = league_label(r[c_league] if c_league else "")

        p_h = clamp_prob(r[c_ph], 0.42) if c_ph else 0.42
        p_d = clamp_prob(r[c_pd], 0.27) if c_pd else 0.27
        p_a = clamp_prob(r[c_pa], 0.31) if c_pa else 0.31
        tot_1x2 = p_h + p_d + p_a
        p_h, p_d, p_a = p_h / tot_1x2, p_d / tot_1x2, p_a / tot_1x2

        xg_h = round(float(r[c_xg_h]), 2) if (c_xg_h and pd.notna(r[c_xg_h]) and math.isfinite(float(r[c_xg_h]))) else round(p_h * 2.25 + p_d * 0.85, 2)
        xg_a = round(float(r[c_xg_a]), 2) if (c_xg_a and pd.notna(r[c_xg_a]) and math.isfinite(float(r[c_xg_a]))) else round(p_a * 2.15 + p_d * 0.85, 2)
        lam_tot = max(0.8, xg_h + xg_a)

        p_o25 = clamp_prob(r[c_o25], poisson_over(lam_tot, 2.5)) if c_o25 else poisson_over(lam_tot, 2.5)
        p_u25 = clamp_prob(r[c_u25], 1.0 - p_o25) if c_u25 else clamp_prob(1.0 - p_o25)
        p_o15 = clamp_prob(r[c_o15], poisson_over(lam_tot, 1.5)) if c_o15 else poisson_over(lam_tot, 1.5)
        p_u15 = clamp_prob(1.0 - p_o15)
        p_o35 = clamp_prob(r[c_o35], poisson_over(lam_tot, 3.5)) if c_o35 else poisson_over(lam_tot, 3.5)
        p_u35 = clamp_prob(1.0 - p_o35)

        btts_def = (1.0 - math.exp(-xg_h)) * (1.0 - math.exp(-xg_a))
        p_btts_yes = clamp_prob(r[c_btts], btts_def) if c_btts else clamp_prob(btts_def)
        p_btts_no = clamp_prob(1.0 - p_btts_yes)

        p_1x = clamp_prob(p_h + p_d)
        p_x2 = clamp_prob(p_a + p_d)
        p_12 = clamp_prob(p_h + p_a)

        p_crn95 = clamp_prob(r[c_crn95], poisson_over(9.8, 9.5)) if c_crn95 else poisson_over(9.8, 9.5)
        p_crn85 = clamp_prob(r[c_crn85], min(0.94, p_crn95 + 0.13)) if c_crn85 else min(0.94, p_crn95 + 0.13)
        p_crn105 = clamp_prob(r[c_crn105], max(0.12, p_crn95 - 0.14)) if c_crn105 else max(0.12, p_crn95 - 0.14)
        p_crn_u95 = clamp_prob(1.0 - p_crn95)

        p_crd35 = clamp_prob(r[c_crd35], poisson_over(4.1, 3.5)) if c_crd35 else poisson_over(4.1, 3.5)
        p_crd45 = clamp_prob(r[c_crd45], max(0.15, p_crd35 - 0.18)) if c_crd45 else max(0.15, p_crd35 - 0.18)
        red_def = 0.14 + (p_crd35 - 0.5) * 0.12
        p_red_yes = clamp_prob(r[c_red], red_def) if c_red else clamp_prob(red_def)
        p_red_no = clamp_prob(1.0 - p_red_yes)

        def opt(opt_id: str, mkt: str, label: str, prob: float) -> dict:
            p_pct = round(prob * 100, 1)
            return {
                "opt_id": f"m_{i}_{opt_id}",
                "market": mkt,
                "label": label,
                "prob": p_pct,
                "odds": fair_odds_from_prob(prob),
            }

        market_groups = [
            {
                "group": "Match Result (1X2)",
                "options": [
                    opt("1x2_1", "Match Result", f"{home} (1)", p_h),
                    opt("1x2_x", "Match Result", "Draw (X)", p_d),
                    opt("1x2_2", "Match Result", f"{away} (2)", p_a),
                ],
            },
            {
                "group": "Double Chance",
                "options": [
                    opt("dc_1x", "Double Chance", f"{home} or Draw (1X)", p_1x),
                    opt("dc_12", "Double Chance", "Either Team Wins (12)", p_12),
                    opt("dc_x2", "Double Chance", f"{away} or Draw (X2)", p_x2),
                ],
            },
            {
                "group": "Total Goals (Over / Under)",
                "options": [
                    opt("o15", "Total Goals", "Over 1.5 Goals", p_o15),
                    opt("u15", "Total Goals", "Under 1.5 Goals", p_u15),
                    opt("o25", "Total Goals", "Over 2.5 Goals", p_o25),
                    opt("u25", "Total Goals", "Under 2.5 Goals", p_u25),
                    opt("o35", "Total Goals", "Over 3.5 Goals", p_o35),
                    opt("u35", "Total Goals", "Under 3.5 Goals", p_u35),
                ],
            },
            {
                "group": "Both Teams to Score (GG / NG)",
                "options": [
                    opt("btts_y", "Both Teams to Score", "BTTS — Yes (GG)", p_btts_yes),
                    opt("btts_n", "Both Teams to Score", "BTTS — No (NG)", p_btts_no),
                ],
            },
            {
                "group": "Total Corners",
                "options": [
                    opt("crn_o85", "Corners", "Over 8.5 Corners", p_crn85),
                    opt("crn_o95", "Corners", "Over 9.5 Corners", p_crn95),
                    opt("crn_u95", "Corners", "Under 9.5 Corners", p_crn_u95),
                    opt("crn_o105", "Corners", "Over 10.5 Corners", p_crn105),
                ],
            },
            {
                "group": "Bookings & Red Cards",
                "options": [
                    opt("crd_o35", "Bookings", "Over 3.5 Yellow Cards", p_crd35),
                    opt("crd_o45", "Bookings", "Over 4.5 Yellow Cards", p_crd45),
                    opt("red_y", "Red Card", "Red Card in Match — Yes", p_red_yes),
                    opt("red_n", "Red Card", "Red Card in Match — No", p_red_no),
                ],
            },
        ]

        candidates = [
            ("Match Result", f"{home} Win (1)", p_h, f"{home} holds a clear edge in recent home form and chance creation."),
            ("Match Result", f"{away} Win (2)", p_a, f"{away} enters with strong away form and higher scoring efficiency."),
            ("Double Chance", f"{home} or Draw (1X)", p_1x, f"{home} is strongly favored to control possession and avoid defeat."),
            ("Double Chance", f"{away} or Draw (X2)", p_x2, f"{away} shows strong road resilience with solid draw protection."),
            ("Total Goals", "Over 2.5 Goals", p_o25, "High attacking output from both sides points toward 3 or more goals."),
            ("Total Goals", "Under 2.5 Goals", p_u25, "Compact defensive records point to a tight, low-scoring contest."),
            ("Total Goals", "Over 1.5 Goals", p_o15, "Consistent shot volume from both teams strongly supports at least 2 goals."),
            ("Both Teams to Score", "BTTS — Yes (GG)", p_btts_yes, "Both clubs score regularly while conceding high-quality chances."),
            ("Corners", "Over 9.5 Corners", p_crn95, "Wide attacking play and high shot counts support steady corner kicks."),
            ("Bookings", "Over 3.5 Yellow Cards", p_crd35, "Physical midfield matchups and foul rates point to a card-heavy game."),
        ]

        if c_pick and pd.notna(r[c_pick]) and str(r[c_pick]).strip():
            best_sel = str(r[c_pick]).strip()
            raw_code = str(r[c_mkt_code]).strip() if (c_mkt_code and pd.notna(r[c_mkt_code])) else ""
            best_mkt = REC_CODE_MARKET_MAP.get(raw_code, raw_code or "Top Selection")
            best_prob = clamp_prob(r[c_pprob], max(x[2] for x in candidates)) if c_pprob else max(x[2] for x in candidates)
            best_reason = str(r[c_reason]).strip() if (c_reason and pd.notna(r[c_reason])) else "Backed by recent form, home/away splits, and squad fitness."
        else:
            best_mkt, best_sel, best_prob, best_reason = max(candidates, key=lambda x: x[2])

        if c_surety and pd.notna(r[c_surety]) and str(r[c_surety]).strip():
            surety = str(r[c_surety]).strip()
        elif best_prob >= 0.78:
            surety = "VERY HIGH"
        elif best_prob >= 0.68:
            surety = "STRONG"
        else:
            surety = "MODERATE"

        fair_odds = fair_odds_from_prob(best_prob)
        h_squad = squad_lookup.get(norm_team(home), {})
        a_squad = squad_lookup.get(norm_team(away), {})

        h_crest = get_crest_url(home, str(r[c_h_crest]).strip() if (c_h_crest and pd.notna(r[c_h_crest])) else "", h_squad)
        a_crest = get_crest_url(away, str(r[c_a_crest]).strip() if (c_a_crest and pd.notna(r[c_a_crest])) else "", a_squad)

        if c_scores and pd.notna(r[c_scores]) and str(r[c_scores]).strip():
            scores_str = str(r[c_scores]).strip()
        else:
            score_grid = []
            for gh in range(5):
                for ga in range(5):
                    sp = poisson_pmf(xg_h, gh) * poisson_pmf(xg_a, ga)
                    score_grid.append((sp, f"{gh}-{ga}"))
            score_grid.sort(reverse=True)
            scores_str = ", ".join(f"{sc} ({round(sp*100)}%)" for sp, sc in score_grid[:3])

        matches.append({
            "id": f"m_{i}",
            "date": m_date_str,
            "time": m_time_str,
            "league": league,
            "home": home,
            "away": away,
            "home_crest": h_crest,
            "away_crest": a_crest,
            "xg_home": xg_h,
            "xg_away": xg_a,
            "likely_scores": scores_str,
            "best_opt_id": f"m_{i}_top",
            "best_market": best_mkt,
            "best_pick": best_sel,
            "best_prob": round(best_prob * 100, 1),
            "fair_odds": fair_odds,
            "surety": surety,
            "rationale": best_reason,
            "market_groups": market_groups,
            "home_injuries": h_squad.get("unavailable", h_squad.get("injured", [])),
            "away_injuries": a_squad.get("unavailable", a_squad.get("injured", [])),
            "home_available": h_squad.get("available", [])[:12],
            "away_available": a_squad.get("available", [])[:12],
        })

    return matches


def upsert_upcoming_to_history(hist: pd.DataFrame, matches: list[dict]) -> pd.DataFrame:
    now_str = datetime.now(SAST).strftime("%Y-%m-%d %H:%M")

    existing_ids = set(hist["pick_id"].astype(str).tolist()) if not hist.empty else set()
    new_rows = []

    for m in matches:
        pick_id = f"{m['date']}|{norm_team(m['home'])}|{norm_team(m['away'])}|{m['best_market']}|{m['best_pick']}"
        if pick_id in existing_ids:
            mask = (hist["pick_id"] == pick_id) & (hist["status"].astype(str).str.upper() == "PENDING")
            if mask.any():
                hist.loc[mask, "probability"] = str(m["best_prob"])
                hist.loc[mask, "fair_odds"] = str(m["fair_odds"])
                hist.loc[mask, "surety"] = m["surety"]
                hist.loc[mask, "rationale"] = m["rationale"]
        else:
            new_rows.append({
                "pick_id": pick_id,
                "match_date": m["date"],
                "league": m["league"],
                "home_team": m["home"],
                "away_team": m["away"],
                "market": m["best_market"],
                "selection": m["best_pick"],
                "probability": str(m["best_prob"]),
                "fair_odds": str(m["fair_odds"]),
                "surety": m["surety"],
                "rationale": m["rationale"],
                "status": "PENDING",
                "actual_score": "-",
                "saved_at": now_str,
                "settled_at": "",
            })

    if new_rows:
        hist = pd.concat([hist, pd.DataFrame(new_rows)], ignore_index=True)

    hist = hist.sort_values(by=["match_date", "saved_at"], ascending=[False, False]).reset_index(drop=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    hist.to_csv(HISTORY_CSV, index=False)
    return hist


def compute_accuracy_stats(hist: pd.DataFrame) -> dict:
    today_sast = datetime.now(SAST).date()
    week_start = today_sast - timedelta(days=today_sast.weekday())
    week_end = week_start + timedelta(days=6)
    week_label = f"{week_start.strftime('%d %b')} - {week_end.strftime('%d %b')}"

    if hist.empty:
        return {
            "total_saved": 0, "settled": 0, "pending": 0, "won": 0, "lost": 0,
            "win_rate": 0.0, "weekly_settled": 0, "weekly_won": 0, "weekly_lost": 0,
            "weekly_win_rate": 0.0, "week_label": week_label,
            "banker_rate": 0.0, "banker_record": "0/0",
            "roi_pct": 0.0, "streak": [], "by_league": [], "by_market": [], "rows": []
        }

    h = hist.copy()
    h["status_up"] = h["status"].astype(str).str.upper()
    h["date_obj"] = h["match_date"].apply(parse_date_safe)

    settled_df = h[h["status_up"].isin(["WON", "LOST"])]
    pending_df = h[h["status_up"] == "PENDING"]

    won = int((settled_df["status_up"] == "WON").sum())
    lost = int((settled_df["status_up"] == "LOST").sum())
    settled = won + lost
    win_rate = round((won / settled) * 100, 1) if settled > 0 else 0.0

    weekly_settled_df = settled_df[
        settled_df["date_obj"].apply(lambda d: d is not None and week_start <= d <= week_end)
    ]
    weekly_won = int((weekly_settled_df["status_up"] == "WON").sum())
    weekly_lost = int((weekly_settled_df["status_up"] == "LOST").sum())
    weekly_settled = weekly_won + weekly_lost
    weekly_win_rate = round((weekly_won / weekly_settled) * 100, 1) if weekly_settled > 0 else 0.0

    top_tiers = ["banker", "high surety", "very high"]
    bankers = settled_df[settled_df["surety"].astype(str).str.lower().isin(top_tiers)]
    b_won = int((bankers["status_up"] == "WON").sum())
    b_tot = len(bankers)
    banker_rate = round((b_won / b_tot) * 100, 1) if b_tot > 0 else 0.0

    profit = 0.0
    for _, r in settled_df.iterrows():
        try:
            odds = float(r["fair_odds"])
            if not math.isfinite(odds) or odds <= 1.0:
                odds = 1.50
        except Exception:
            odds = 1.50
        profit += (odds - 1.0) if r["status_up"] == "WON" else -1.0
    roi_pct = round((profit / settled) * 100, 1) if settled > 0 else 0.0

    streak = settled_df.head(14)["status_up"].apply(lambda x: "W" if x == "WON" else "L").tolist()

    by_league = []
    for lg, grp in settled_df.groupby("league"):
        w = int((grp["status_up"] == "WON").sum())
        t = len(grp)
        by_league.append({"name": str(lg), "won": w, "total": t, "rate": round((w / t) * 100, 1)})

    by_market = []
    for mkt, grp in settled_df.groupby("market"):
        w = int((grp["status_up"] == "WON").sum())
        t = len(grp)
        by_market.append({"name": str(mkt), "won": w, "total": t, "rate": round((w / t) * 100, 1)})

    rows = []
    for _, r in h.head(200).iterrows():
        try:
            p_val = float(r["probability"])
            if not math.isfinite(p_val):
                p_val = 0.0
        except Exception:
            p_val = 0.0
        try:
            o_val = float(r["fair_odds"])
            if not math.isfinite(o_val):
                o_val = 1.0
        except Exception:
            o_val = 1.0
        rows.append({
            "match_date": str(r["match_date"]),
            "league": str(r["league"]),
            "home_team": str(r["home_team"]),
            "away_team": str(r["away_team"]),
            "market": str(r["market"]),
            "selection": str(r["selection"]),
            "probability": p_val,
            "fair_odds": o_val,
            "surety": str(r["surety"]),
            "status": str(r["status_up"]),
            "actual_score": str(r["actual_score"]) if str(r["actual_score"]).strip() else "-",
        })

    return {
        "total_saved": len(h),
        "settled": settled,
        "pending": len(pending_df),
        "won": won,
        "lost": lost,
        "win_rate": win_rate,
        "weekly_settled": weekly_settled,
        "weekly_won": weekly_won,
        "weekly_lost": weekly_lost,
        "weekly_win_rate": weekly_win_rate,
        "week_label": week_label,
        "banker_rate": banker_rate,
        "banker_record": f"{b_won}/{b_tot}",
        "roi_pct": roi_pct,
        "streak": streak,
        "by_league": by_league,
        "by_market": by_market,
        "rows": rows,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-title" content="QuantBet" />
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
  <meta name="theme-color" content="#101214" />
  <link rel="manifest" href="manifest.webmanifest" />
  <link rel="icon" href="__ICON_URI__" />
  <title>QuantBet Sportsbook &amp; Match Centre</title>
  <style>
    :root {
      --bg: #101214;
      --surface: #161a1e;
      --surface-2: #1d2227;
      --surface-3: #262c33;
      --line: #262c33;
      --text: #eceff3;
      --muted: #8b95a1;
      --green: #1f9d45;
      --green-hover: #1a8a3c;
      --green-text: #5fd183;
      --green-soft: rgba(31, 157, 69, 0.14);
      --amber: #d9a441;
      --amber-soft: rgba(217, 164, 65, 0.14);
      --red: #d9534f;
      --red-soft: rgba(217, 83, 79, 0.14);
      --left-w: 220px;
      --right-w: 320px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; -webkit-tap-highlight-color: transparent; }
    html { scroll-behavior: smooth; }
    body {
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      font-variant-numeric: tabular-nums;
      font-size: 14px;
      line-height: 1.35;
      overflow-x: hidden;
      min-height: 100vh;
    }
    button { font-family: inherit; }

    /* ---------- Left rail ---------- */
    .sidebar {
      position: fixed; top: 0; left: 0; bottom: 0; width: var(--left-w);
      background: #131619; border-right: 1px solid var(--line);
      padding: calc(16px + env(safe-area-inset-top, 0px)) 12px calc(16px + env(safe-area-inset-bottom, 0px));
      display: flex; flex-direction: column; gap: 20px; z-index: 1200;
      transition: transform 0.22s ease; overflow-y: auto;
    }
    .brand { display: flex; align-items: center; gap: 10px; padding: 2px 6px; }
    .brand-mark {
      width: 30px; height: 30px; border-radius: 7px; background: var(--green); color: #fff;
      font-weight: 800; font-size: 16px; display: grid; place-items: center;
    }
    .brand-name { font-size: 16px; font-weight: 700; }
    .brand-tag { font-size: 11px; color: var(--muted); }

    .rail-label {
      font-size: 10px; font-weight: 700; text-transform: uppercase;
      letter-spacing: 0.08em; color: var(--muted); padding: 0 8px 6px;
    }
    .nav-group { display: flex; flex-direction: column; gap: 2px; }
    .nav-btn, .league-btn {
      display: flex; align-items: center; justify-content: space-between; width: 100%;
      padding: 10px 10px; border-radius: 6px; border: none; border-left: 2px solid transparent;
      background: transparent; color: var(--muted); font-size: 13px; font-weight: 600;
      cursor: pointer; text-align: left; min-height: 40px;
    }
    .nav-btn:hover, .league-btn:hover { background: var(--surface-2); color: var(--text); }
    .nav-btn.active, .league-btn.active { background: var(--surface-2); border-left-color: var(--green); color: #fff; }
    .pill-count { font-size: 11px; font-weight: 600; color: var(--muted); }
    .nav-btn.active .pill-count { color: var(--green-text); }

    .rail-foot { margin-top: auto; padding: 4px 8px; font-size: 11px; color: var(--muted); line-height: 1.5; }
    .rail-foot strong { color: var(--text); font-weight: 600; }

    /* ---------- Bet slip ---------- */
    .slip-dock {
      position: fixed; top: 0; right: 0; bottom: 0; width: var(--right-w);
      background: #131619; border-left: 1px solid var(--line);
      display: flex; flex-direction: column; z-index: 1300;
    }
    .slip-head {
      padding: 14px 16px; display: flex; align-items: center; justify-content: space-between;
      font-weight: 700; font-size: 14px; border-bottom: 1px solid var(--line);
    }
    .slip-badge {
      background: var(--green); color: #fff; border-radius: 999px;
      padding: 1px 8px; font-size: 12px; font-weight: 700; margin-left: 8px;
    }
    .slip-close-mob {
      background: none; border: none; color: var(--text); font-size: 26px; line-height: 1;
      cursor: pointer; width: 40px; height: 40px;
    }
    .slip-body { flex: 1; overflow-y: auto; padding: 4px 16px; }
    .slip-item { padding: 12px 0; border-bottom: 1px solid var(--line); }
    .slip-item:last-child { border-bottom: none; }
    .slip-item-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; font-size: 13px; font-weight: 600; }
    .slip-remove {
      background: none; border: none; color: var(--muted); font-size: 22px; cursor: pointer;
      line-height: 1; width: 32px; height: 32px; margin: -6px -8px 0 0;
    }
    .slip-remove:hover { color: var(--red); }
    .slip-meta { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .slip-odds-row { display: flex; justify-content: space-between; align-items: center; margin-top: 6px; font-size: 12px; color: var(--muted); }
    .slip-odds-tag { color: var(--green-text); font-weight: 700; font-size: 13px; }
    .slip-empty { font-size: 13px; color: var(--muted); padding: 28px 4px; text-align: center; line-height: 1.5; }
    .slip-foot { border-top: 1px solid var(--line); padding: 14px 16px calc(14px + env(safe-area-inset-bottom, 0px)); }
    .stake-row { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; }
    .stake-row label { font-size: 12px; font-weight: 600; color: var(--muted); }
    .stake-box {
      display: flex; align-items: center; background: var(--bg);
      border: 1px solid var(--line); border-radius: 6px; padding: 0 10px; width: 130px;
    }
    .stake-box:focus-within { border-color: var(--green); }
    .stake-box span { color: var(--muted); font-weight: 600; font-size: 13px; }
    .stake-box input {
      width: 100%; background: transparent; border: none; color: #fff;
      font-weight: 700; font-size: 16px; padding: 9px 6px; outline: none; font-family: inherit;
    }
    .quick-stakes { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 12px; }
    .q-stake {
      background: var(--surface-2); border: 1px solid var(--line); color: var(--text);
      font-size: 12px; font-weight: 600; padding: 9px 0; border-radius: 6px; cursor: pointer;
    }
    .q-stake:hover { border-color: var(--green); }
    .calc-line { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 5px; }
    .calc-line strong { color: var(--text); font-weight: 600; }
    .calc-total {
      display: flex; justify-content: space-between; font-size: 15px; font-weight: 700;
      padding-top: 8px; border-top: 1px solid var(--line); margin: 8px 0 12px;
    }
    .slip-actions { display: grid; grid-template-columns: 1fr 2fr; gap: 8px; }
    .btn-clear {
      padding: 11px; border-radius: 6px; border: 1px solid var(--line);
      background: transparent; color: var(--muted); font-weight: 600; font-size: 13px; cursor: pointer;
    }
    .btn-copy {
      padding: 11px; border-radius: 6px; border: none;
      background: var(--green); color: #fff; font-weight: 700; font-size: 13px; cursor: pointer;
    }
    .btn-copy:hover { background: var(--green-hover); }

    /* ---------- Main column ---------- */
    .center-wrap { margin-left: var(--left-w); margin-right: var(--right-w); padding: 18px 22px 80px; max-width: 980px; }
    .topbar {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 10px; margin-bottom: 14px;
    }
    .topbar h1 { font-size: 19px; font-weight: 700; }
    .topbar p { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .topbar-tools { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
    .search-box {
      background: var(--surface); border: 1px solid var(--line); border-radius: 6px;
      padding: 9px 12px; color: var(--text); font-size: 14px; width: 210px; outline: none; font-family: inherit;
    }
    .search-box:focus { border-color: var(--green); }

    .kpi-strip {
      display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
      border-top: 1px solid var(--line); border-bottom: 1px solid var(--line);
      margin-bottom: 14px;
    }
    .kpi { padding: 10px 12px; border-left: 1px solid var(--line); }
    .kpi:first-child { border-left: none; padding-left: 0; }
    .kpi span { font-size: 11px; color: var(--muted); display: block; }
    .kpi strong { font-size: 18px; font-weight: 700; margin-top: 2px; display: block; }

    .tab-view { display: none; }
    .tab-view.active { display: block; }

    .day-head {
      display: flex; align-items: baseline; justify-content: space-between;
      font-size: 12px; font-weight: 700; color: var(--muted); text-transform: uppercase;
      letter-spacing: 0.05em; padding: 14px 2px 6px;
    }
    .day-head:first-child { padding-top: 2px; }
    .day-head em { font-style: normal; font-weight: 500; text-transform: none; letter-spacing: 0; }

    /* ---------- Match rows ---------- */
    .fixture-list { display: flex; flex-direction: column; }
    .match-card { background: var(--surface); border: 1px solid var(--line); border-radius: 8px; margin-bottom: 6px; overflow: hidden; }
    .match-head {
      padding: 7px 12px 0; display: flex; align-items: center; justify-content: space-between;
      font-size: 11px; color: var(--muted);
    }
    .match-head b { color: var(--text); font-weight: 600; }
    .tier { display: inline-flex; align-items: center; gap: 5px; font-size: 11px; color: var(--muted); }
    .tier i { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); display: inline-block; }
    .tier-top i { background: var(--green); }
    .tier-mid i { background: var(--amber); }

    .match-main { padding: 6px 12px 8px; display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: center; }
    .teams-stack { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
    .team-line { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 600; min-width: 0; }
    .team-line .nm { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .crest { width: 20px; height: 20px; object-fit: contain; flex-shrink: 0; }
    .crest-shield {
      width: 20px; height: 20px; border-radius: 50%; background: var(--surface-3); color: var(--muted);
      font-size: 9px; font-weight: 700; display: grid; place-items: center; flex-shrink: 0;
    }
    .xg { font-size: 11px; font-weight: 400; color: var(--muted); margin-left: auto; padding-left: 6px; flex-shrink: 0; }

    .odds-1x2 { display: grid; grid-template-columns: repeat(3, 68px); gap: 5px; }
    .odd-btn {
      background: var(--surface-2); border: 1px solid transparent; border-radius: 6px;
      padding: 6px 2px; cursor: pointer; display: flex; flex-direction: column;
      align-items: center; justify-content: center; gap: 1px; color: var(--text); min-height: 48px;
    }
    .odd-btn:hover { border-color: var(--green); }
    .odd-btn.selected { background: var(--green); color: #fff; }
    .odd-lbl { font-size: 10px; color: var(--muted); font-weight: 600; }
    .odd-val { font-size: 14px; font-weight: 700; }
    .odd-pct { font-size: 10px; color: var(--muted); }
    .odd-btn.selected .odd-lbl, .odd-btn.selected .odd-pct { color: rgba(255,255,255,0.85); }

    .best-bar {
      margin: 0 12px; padding: 8px 0; border-top: 1px solid var(--line);
      display: flex; align-items: center; justify-content: space-between; gap: 10px;
    }
    .best-info { min-width: 0; font-size: 13px; }
    .best-kicker { font-size: 11px; color: var(--muted); margin-right: 6px; }
    .best-title { font-weight: 700; }
    .best-title span { color: var(--muted); font-weight: 500; }
    .best-note { font-size: 12px; color: var(--muted); margin-top: 3px; line-height: 1.4; }
    .best-pick-btn {
      flex-shrink: 0; padding: 8px 12px; border-radius: 6px; min-height: 36px;
      border: 1px solid var(--line); background: transparent; color: var(--green-text);
      font-size: 12px; font-weight: 700; cursor: pointer; white-space: nowrap;
    }
    .best-pick-btn:hover { border-color: var(--green); }
    .best-pick-btn.selected { background: var(--green); border-color: var(--green); color: #fff; }

    .match-foot {
      border-top: 1px solid var(--line); padding: 6px 12px; min-height: 40px;
      display: flex; align-items: center; justify-content: space-between; gap: 8px;
      font-size: 11px; color: var(--muted); flex-wrap: wrap;
    }
    .match-foot strong { color: var(--text); font-weight: 600; }
    .foot-btns { display: flex; align-items: center; gap: 6px; }
    .more-btn {
      background: transparent; border: 1px solid var(--line); color: var(--text);
      padding: 7px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; white-space: nowrap;
    }
    .more-btn:hover { border-color: var(--green); }
    .more-btn.active-btn { border-color: var(--green); color: var(--green-text); }

    .markets-drawer, .squads-drawer {
      display: none; padding: 12px; border-top: 1px solid var(--line);
      background: #12151a; flex-direction: column; gap: 14px;
    }
    .markets-drawer.open, .squads-drawer.open { display: flex; }
    .mkt-group-title { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 6px; }
    .mkt-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 6px; }
    .mkt-btn {
      background: var(--surface-2); border: 1px solid transparent; border-radius: 6px;
      padding: 8px 10px; display: flex; align-items: center; justify-content: space-between;
      gap: 6px; cursor: pointer; color: var(--text); text-align: left; min-height: 44px;
    }
    .mkt-btn:hover { border-color: var(--green); }
    .mkt-btn.selected { background: var(--green); color: #fff; }
    .mkt-btn-name { font-weight: 500; font-size: 12px; line-height: 1.25; }
    .mkt-btn-right { text-align: right; flex-shrink: 0; }
    .mkt-btn-odds { font-weight: 700; font-size: 13px; display: block; }
    .mkt-btn-prob { font-size: 10px; color: var(--muted); }
    .mkt-btn.selected .mkt-btn-prob { color: rgba(255,255,255,0.85); }
    .inj-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; font-size: 12px; color: var(--muted); line-height: 1.5; }
    .inj-grid strong { color: var(--text); font-weight: 600; }
    .inj-item { margin-top: 4px; padding: 4px 7px; border-radius: 4px; background: var(--surface-2); font-size: 11px; }
    .inj-out { color: #e98480; font-weight: 600; }
    .inj-doubt { color: var(--amber); font-weight: 600; }

    .empty { color: var(--muted); font-size: 13px; padding: 24px 4px; }

    /* ---------- Accuracy / Results ---------- */
    .box { border-top: 1px solid var(--line); padding: 14px 2px 6px; margin-bottom: 10px; }
    .box-title { font-size: 14px; font-weight: 700; margin-bottom: 10px; }
    .bar-item { margin-bottom: 10px; }
    .bar-head { display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }
    .bar-bg { height: 5px; background: var(--surface-3); border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; background: var(--green); }
    .sum-line { font-size: 13px; color: var(--muted); margin-top: 8px; line-height: 1.5; }
    .sum-line strong { color: var(--text); }
    .streak-strip { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 10px; }
    .st-pill { width: 22px; height: 22px; border-radius: 4px; display: grid; place-items: center; font-size: 10px; font-weight: 700; }
    .st-w { background: var(--green-soft); color: var(--green-text); }
    .st-l { background: var(--red-soft); color: #e98480; }
    .chip-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 4px; }
    .chip {
      padding: 8px 12px; border-radius: 999px; border: 1px solid var(--line);
      background: transparent; color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer; min-height: 36px;
    }
    .chip.active { background: var(--surface-3); border-color: var(--surface-3); color: #fff; }

    .h-sec { font-size: 11px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; padding: 16px 0 4px; }
    .h-row { display: grid; grid-template-columns: 52px 1fr auto; gap: 10px; align-items: center; padding: 10px 0; border-bottom: 1px solid var(--line); }
    .h-date { font-size: 12px; color: var(--muted); }
    .h-main { min-width: 0; }
    .h-main b { font-weight: 600; font-size: 13px; display: block; }
    .h-main span { font-size: 12px; color: var(--muted); display: block; margin-top: 1px; }
    .h-res { text-align: right; font-size: 12px; }
    .h-res .score { display: block; font-weight: 600; color: var(--text); margin-bottom: 2px; }
    .st { font-size: 11px; font-weight: 700; }
    .st-won { color: var(--green-text); }
    .st-lost { color: #e98480; }
    .st-pending { color: var(--muted); font-weight: 600; }
    .st-void { color: var(--muted); }

    /* ---------- Scroll button ---------- */
    .scroll-controls { position: fixed; right: calc(var(--right-w) + 16px); bottom: 18px; display: flex; flex-direction: column; gap: 6px; z-index: 950; }
    .scroll-btn {
      width: 40px; height: 40px; border-radius: 50%; border: 1px solid var(--line);
      background: rgba(22, 26, 30, 0.96); color: var(--text); cursor: pointer; display: grid; place-items: center;
    }
    .scroll-btn:hover { border-color: var(--green); color: var(--green-text); }
    #btnScrollTop { opacity: 0; pointer-events: none; transition: opacity 0.15s; }
    #btnScrollTop.show { opacity: 1; pointer-events: auto; }

    /* ---------- Mobile chrome ---------- */
    .mob-top {
      display: none; position: sticky; top: 0; z-index: 1000; background: #131619;
      border-bottom: 1px solid var(--line);
      padding: calc(8px + env(safe-area-inset-top, 0px)) 12px 8px; align-items: center; justify-content: space-between; gap: 8px;
    }
    .mob-menu-btn {
      width: 40px; height: 40px; border-radius: 6px; border: 1px solid var(--line);
      background: transparent; color: var(--text); display: grid; place-items: center; cursor: pointer;
    }
    .backdrop { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.6); z-index: 1250; }
    .backdrop.open { display: block; }

    .mob-slip-bar {
      display: none; position: fixed; left: 10px; right: 10px;
      bottom: calc(60px + env(safe-area-inset-bottom, 0px));
      background: var(--green); color: #fff; border-radius: 8px; padding: 10px 14px;
      align-items: center; justify-content: space-between; box-shadow: 0 6px 18px rgba(0,0,0,0.5);
      z-index: 990; cursor: pointer;
    }
    .mob-slip-bar.has-items { display: flex; }

    .mob-bottom {
      display: none; position: fixed; left: 0; right: 0; bottom: 0; background: #131619;
      border-top: 1px solid var(--line); padding: 6px 6px calc(6px + env(safe-area-inset-bottom, 0px));
      justify-content: space-around; z-index: 1000;
    }
    .mnav-btn {
      background: none; border: none; color: var(--muted); font-size: 11px; font-weight: 600;
      display: flex; flex-direction: column; align-items: center; gap: 3px; cursor: pointer;
      min-width: 64px; min-height: 44px; justify-content: center;
    }
    .mnav-btn.active { color: var(--green-text); }

    @media (max-width: 1120px) {
      .slip-dock { transform: translateX(100%); transition: transform 0.24s ease; width: 100%; max-width: 380px; z-index: 1350; }
      .slip-dock.open { transform: translateX(0); }
      .center-wrap { margin-right: 0; max-width: none; }
      .scroll-controls { right: 14px; bottom: calc(124px + env(safe-area-inset-bottom, 0px)); }
    }
    @media (min-width: 1121px) {
      .mob-slip-bar { display: none !important; }
      .slip-close-mob { display: none; }
    }
    @media (max-width: 820px) {
      .sidebar { transform: translateX(-100%); z-index: 1350; width: 260px; }
      .sidebar.open { transform: translateX(0); }
      .mob-top { display: flex; }
      .mob-bottom { display: flex; }
      .center-wrap { margin-left: 0; padding: 12px 12px calc(140px + env(safe-area-inset-bottom, 0px)); }
      .kpi-strip { grid-template-columns: repeat(2, 1fr); }
      .kpi:nth-child(odd) { border-left: none; padding-left: 0; }
      .kpi:nth-child(n+3) { border-top: 1px solid var(--line); }
      .topbar-tools { width: 100%; }
      .search-box { flex: 1; min-width: 0; }
      .inj-grid { grid-template-columns: 1fr; }
      #btnScrollBottom { display: none; }
    }
    @media (max-width: 560px) {
      .match-main { grid-template-columns: 1fr; gap: 8px; }
      .odds-1x2 { grid-template-columns: repeat(3, 1fr); }
      .best-bar { flex-wrap: wrap; }
      .h-row { grid-template-columns: 44px 1fr auto; gap: 8px; }
    }
  </style>
</head>
<body>

  <div class="backdrop" id="backdrop"></div>

  <aside class="sidebar" id="sidebar">
    <div class="brand">
      <div class="brand-mark">Q</div>
      <div>
        <div class="brand-name">QuantBet</div>
        <div class="brand-tag">Match Centre</div>
      </div>
    </div>

    <div>
      <div class="rail-label">Sections</div>
      <div class="nav-group">
        <button class="nav-btn active" data-tab="matches">
          <span>All Matches</span>
          <span class="pill-count" id="cntMatches">0</span>
        </button>
        <button class="nav-btn" data-tab="picks">
          <span>Top Picks</span>
          <span class="pill-count" id="cntPicks">0</span>
        </button>
        <button class="nav-btn" data-tab="accuracy">
          <span>Results</span>
          <span class="pill-count" id="cntAcc">--%</span>
        </button>
      </div>
    </div>

    <div>
      <div class="rail-label">Leagues</div>
      <div class="nav-group">
        <button class="league-btn active" data-league="ALL">All Leagues</button>
        <button class="league-btn" data-league="Premier League">Premier League</button>
        <button class="league-btn" data-league="La Liga">La Liga</button>
      </div>
    </div>

    <div class="rail-foot">
      <strong>Last updated</strong><br />
      __UPDATED_AT__<br /><br />
      Played fixtures move automatically to Results with final scores &amp; match stats.
    </div>
  </aside>

  <header class="mob-top">
    <button class="mob-menu-btn" id="btnOpenMenu" aria-label="Menu">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="3" y1="6" x2="21" y2="6"/><line x1="3" y1="12" x2="21" y2="12"/><line x1="3" y1="18" x2="21" y2="18"/></svg>
    </button>
    <div style="font-weight:700;font-size:16px;">QuantBet</div>
    <div style="display:flex;align-items:center;gap:6px;">
      <button class="more-btn" id="btnRefreshMobile" title="Refresh data">Refresh</button>
      <button class="more-btn" id="btnOpenSlipTop">Slip (<span id="mobTopSlipCnt">0</span>)</button>
    </div>
  </header>

  <main class="center-wrap">
    <div class="topbar">
      <div>
        <h1 id="pageTitle">All Matches</h1>
        <p id="pageSub">Tap any odds to add it to your slip. One pick per match.</p>
      </div>
      <div class="topbar-tools">
        <input type="search" class="search-box" id="teamSearch" placeholder="Search club..." />
        <button class="more-btn" id="btnRefreshDesktop" title="Reload latest fixtures &amp; results">Refresh</button>
      </div>
    </div>

    <section class="kpi-strip">
      <div class="kpi"><span>Fixtures</span><strong id="kpiFixtures">0</strong></div>
      <div class="kpi"><span>Weekly Win Rate</span><strong id="kpiWeeklyRate">0%</strong></div>
      <div class="kpi"><span>Overall Win Rate</span><strong id="kpiHitRate">--%</strong></div>
      <div class="kpi"><span>Pending</span><strong id="kpiPending">0</strong></div>
    </section>

    <section class="tab-view active" id="view-matches">
      <div class="fixture-list" id="matchesContainer"></div>
    </section>

    <section class="tab-view" id="view-picks">
      <div class="fixture-list" id="picksContainer"></div>
    </section>

    <section class="tab-view" id="view-accuracy">
      <div class="box">
        <div class="box-title">Win Rate &amp; Match History</div>
        <div id="accBreakdown"></div>
        <div class="sum-line" id="accSummaryLine"></div>
        <div class="streak-strip" id="accStreak"></div>
      </div>

      <div class="box">
        <div class="box-title">Saved Picks &amp; Played Results</div>
        <div class="chip-row" id="histFilterRow">
          <button class="chip active" data-status="ALL">All</button>
          <button class="chip" data-status="WON">Won</button>
          <button class="chip" data-status="LOST">Lost</button>
          <button class="chip" data-status="PENDING">Pending</button>
        </div>
        <div id="histList"></div>
      </div>
    </section>
  </main>

  <aside class="slip-dock" id="slipDock">
    <div class="slip-head">
      <div style="display:flex;align-items:center;">
        <span>Bet Slip</span>
        <span class="slip-badge" id="slipCountBadge">0</span>
      </div>
      <button class="slip-close-mob" id="btnCloseSlip" aria-label="Close slip">&times;</button>
    </div>

    <div class="slip-body" id="slipItemsList"></div>

    <div class="slip-foot">
      <div class="stake-row">
        <label for="stakeInput">Stake (ZAR)</label>
        <div class="stake-box">
          <span>R</span>
          <input type="number" id="stakeInput" value="100" min="1" inputmode="decimal" />
        </div>
      </div>
      <div class="quick-stakes">
        <button class="q-stake" data-stake="50">R50</button>
        <button class="q-stake" data-stake="100">R100</button>
        <button class="q-stake" data-stake="250">R250</button>
        <button class="q-stake" data-stake="500">R500</button>
      </div>
      <div class="calc-line"><span>Total Odds</span><strong id="slipOdds">1.00</strong></div>
      <div class="calc-line"><span>Combined Probability</span><strong id="slipProb">0.0%</strong></div>
      <div class="calc-total"><span>Potential Return</span><span style="color:var(--green-text);" id="slipReturn">R0.00</span></div>
      <div class="slip-actions">
        <button class="btn-clear" id="btnClearSlip">Clear</button>
        <button class="btn-copy" id="copySlipBtn">Copy Slip</button>
      </div>
    </div>
  </aside>

  <div class="scroll-controls">
    <button class="scroll-btn" id="btnScrollTop" title="Back to top" aria-label="Back to top">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="18 15 12 9 6 15"/></svg>
    </button>
    <button class="scroll-btn" id="btnScrollBottom" title="Jump to bottom" aria-label="Jump to bottom">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="6 9 12 15 18 9"/></svg>
    </button>
  </div>

  <div class="mob-slip-bar" id="mobSlipBar">
    <div>
      <div style="font-size:13px;font-weight:700;">Slip (<span id="barCount">0</span>) &bull; Odds <span id="barOdds">1.00</span></div>
      <div style="font-size:11px;opacity:0.9;">Tap to set stake</div>
    </div>
    <div style="font-size:15px;font-weight:800;" id="barReturn">R0.00</div>
  </div>

  <nav class="mob-bottom">
    <button class="mnav-btn active" data-tab="matches">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></svg>
      <span>Matches</span>
    </button>
    <button class="mnav-btn" data-tab="picks">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 15 9 22 9 16.5 14 18.5 21 12 17 5.5 21 7.5 14 2 9 9 9"/></svg>
      <span>Top Picks</span>
    </button>
    <button class="mnav-btn" data-tab="accuracy">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="20 6 9 17 4 12"/></svg>
      <span>Results</span>
    </button>
    <button class="mnav-btn" id="btnOpenSlipBottom">
      <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="3" width="16" height="18" rx="2"/><line x1="8" y1="8" x2="16" y2="8"/><line x1="8" y1="12" x2="16" y2="12"/></svg>
      <span>Slip (<span id="mnavSlipCnt">0</span>)</span>
    </button>
  </nav>

  <script>
    const APP_DATA = __DATA_JSON__;
    let activeTab = 'matches';
    let activeLeague = 'ALL';
    let histStatus = 'ALL';
    let expandedMatches = new Set();
    let expandedSquads = new Set();
    let betSlip = [];

    const OPTION_MAP = new Map();
    (APP_DATA.matches || []).forEach(m => {
      OPTION_MAP.set(m.best_opt_id, {
        matchId: m.id,
        optId: m.best_opt_id,
        fixture: `${m.home} vs ${m.away}`,
        league: m.league,
        market: m.best_market,
        label: m.best_pick,
        prob: m.best_prob,
        odds: m.fair_odds
      });
      (m.market_groups || []).forEach(g => {
        (g.options || []).forEach(o => {
          OPTION_MAP.set(o.opt_id, {
            matchId: m.id,
            optId: o.opt_id,
            fixture: `${m.home} vs ${m.away}`,
            league: m.league,
            market: o.market,
            label: o.label,
            prob: o.prob,
            odds: o.odds
          });
        });
      });
    });

    const VIEW_INFO = {
      matches: ['All Matches', 'Tap any odds to add it to your slip. One pick per match.'],
      picks: ['Top Picks', 'Each match\u2019s strongest selection, highest probability first.'],
      accuracy: ['Results', 'Played matches, stats & graded picks.']
    };

    function forceRefreshPage() {
      const url = new URL(window.location.href);
      url.searchParams.set('r', Date.now());
      window.location.replace(url.toString());
    }

    function esc(str) {
      return String(str == null ? '' : str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
    }

    function fmtDay(ds) {
      const p = String(ds || '').split('-');
      if (p.length === 3 && !isNaN(+p[0]) && !isNaN(+p[1]) && !isNaN(+p[2])) {
        const d = new Date(Date.UTC(+p[0], +p[1] - 1, +p[2]));
        return d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short', timeZone: 'UTC' });
      }
      return String(ds || 'Upcoming');
    }

    function fmtShortDate(ds) {
      const p = String(ds || '').split('-');
      if (p.length === 3 && !isNaN(+p[0]) && !isNaN(+p[1]) && !isNaN(+p[2])) {
        const d = new Date(Date.UTC(+p[0], +p[1] - 1, +p[2]));
        return d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', timeZone: 'UTC' });
      }
      return String(ds || '');
    }

    function openSidebar() {
      document.getElementById('sidebar').classList.add('open');
      document.getElementById('backdrop').classList.add('open');
    }

    function openSlipDrawer() {
      document.getElementById('sidebar').classList.remove('open');
      document.getElementById('slipDock').classList.add('open');
      document.getElementById('backdrop').classList.add('open');
    }

    function closeDrawers() {
      document.getElementById('sidebar').classList.remove('open');
      document.getElementById('slipDock').classList.remove('open');
      document.getElementById('backdrop').classList.remove('open');
    }

    function switchTab(tab) {
      activeTab = tab;
      document.querySelectorAll('.tab-view').forEach(v => v.classList.remove('active'));
      const target = document.getElementById('view-' + tab);
      if (target) target.classList.add('active');
      document.querySelectorAll('.nav-btn, .mnav-btn').forEach(b => {
        if (b.dataset.tab) b.classList.toggle('active', b.dataset.tab === tab);
      });
      document.getElementById('pageTitle').textContent = VIEW_INFO[tab][0];
      document.getElementById('pageSub').textContent = VIEW_INFO[tab][1];
      closeDrawers();
      window.scrollTo({ top: 0 });
    }

    function toggleSelection(optId) {
      const idx = betSlip.findIndex(x => x.optId === optId);
      if (idx >= 0) {
        betSlip.splice(idx, 1);
      } else {
        const item = OPTION_MAP.get(optId);
        if (!item) return;
        betSlip = betSlip.filter(x => x.matchId !== item.matchId);
        betSlip.push(item);
      }
      renderMain();
      renderSlip();
    }

    function logoHtml(url, team) {
      const initials = (team || 'FC').split(' ').map(w => w[0]).join('').slice(0, 2).toUpperCase();
      if (url && url.startsWith('http')) {
        return `<img class="crest" src="${esc(url)}" alt="" loading="lazy" onerror="this.outerHTML='<div class=&quot;crest-shield&quot;>${esc(initials)}</div>'" />`;
      }
      return `<div class="crest-shield">${esc(initials)}</div>`;
    }

    function tierInfo(s) {
      const low = (s || '').toLowerCase();
      if (low.includes('banker') || low.includes('very high')) return { cls: 'tier-top', label: s };
      if (low.includes('surety') || low.includes('strong') || low.includes('high')) return { cls: 'tier-mid', label: s };
      return { cls: '', label: s || 'Lean' };
    }

    function titleCase(s) {
      return String(s || '').toLowerCase().replace(/\b\w/g, c => c.toUpperCase());
    }

    function getVisibleMatches() {
      const q = (document.getElementById('teamSearch').value || '').trim().toLowerCase();
      return (APP_DATA.matches || []).filter(m => {
        if (activeLeague !== 'ALL' && m.league !== activeLeague) return false;
        if (q && !m.home.toLowerCase().includes(q) && !m.away.toLowerCase().includes(q)) return false;
        return true;
      });
    }

    function isSelected(optId) {
      return betSlip.some(x => x.optId === optId);
    }

    function renderSquadColumn(team, unavailList, availList) {
      const unavail = (unavailList || []);
      const avail = (availList || []).slice(0, 8);
      const unavailHtml = unavail.length
        ? unavail.map(p => {
            if (typeof p === 'string') return `<div class="inj-item"><span class="inj-out">OUT</span> ${esc(p)}</div>`;
            const st = String(p.status || 'OUT').toUpperCase();
            const cls = st === 'DOUBTFUL' ? 'inj-doubt' : 'inj-out';
            const pos = p.pos ? ` (${esc(p.pos)})` : '';
            const news = p.news ? ` \u2014 ${esc(p.news)}` : '';
            return `<div class="inj-item"><span class="${cls}">${esc(st)}</span> <strong>${esc(p.name || 'Player')}</strong>${pos}${news}</div>`;
          }).join('')
        : `<div style="margin-top:4px;">No injuries or suspensions reported.</div>`;

      const fitNames = avail.map(p => typeof p === 'string' ? p : (p.name || '')).filter(Boolean);
      const fitHtml = fitNames.length
        ? `<div style="margin-top:8px;font-size:11px;"><strong>Key fit:</strong> ${esc(fitNames.join(', '))}</div>`
        : '';

      return `<div><strong>${esc(team)} (${unavail.length} out)</strong>${unavailHtml}${fitHtml}</div>`;
    }

    function buildMatchCard(m, showFullRationale) {
      const isOpen = expandedMatches.has(m.id);
      const isSquadOpen = expandedSquads.has(m.id);
      const grp1x2 = m.market_groups[0].options;
      const extraGroups = m.market_groups.slice(1);
      const injCount = (m.home_injuries || []).length + (m.away_injuries || []).length;
      const totalMarketBtns = extraGroups.reduce((acc, g) => acc + g.options.length, 0);
      const tier = tierInfo(m.surety);

      return `
        <article class="match-card">
          <div class="match-head">
            <span><b>${esc(m.time || 'TBC')}</b> &middot; ${esc(m.league)}${showFullRationale ? ' &middot; ' + esc(fmtShortDate(m.date)) : ''}</span>
            <span class="tier ${tier.cls}"><i></i>${esc(titleCase(tier.label))}</span>
          </div>

          <div class="match-main">
            <div class="teams-stack">
              <div class="team-line">${logoHtml(m.home_crest, m.home)}<span class="nm">${esc(m.home)}</span><span class="xg">xG ${m.xg_home}</span></div>
              <div class="team-line">${logoHtml(m.away_crest, m.away)}<span class="nm">${esc(m.away)}</span><span class="xg">xG ${m.xg_away}</span></div>
            </div>

            <div class="odds-1x2">
              ${grp1x2.map((o, idx) => {
                const shortLbl = idx === 0 ? '1' : (idx === 1 ? 'X' : '2');
                const sel = isSelected(o.opt_id) ? 'selected' : '';
                return `
                  <button class="odd-btn ${sel}" data-opt="${esc(o.opt_id)}">
                    <span class="odd-lbl">${shortLbl}</span>
                    <span class="odd-val">${o.odds.toFixed(2)}</span>
                    <span class="odd-pct">${o.prob}%</span>
                  </button>
                `;
              }).join('')}
            </div>
          </div>

          <div class="best-bar">
            <div class="best-info">
              <div><span class="best-kicker">Top pick</span><span class="best-title">${esc(m.best_pick)} <span>${m.best_prob}%</span></span></div>
              ${showFullRationale ? `<div class="best-note">${esc(m.best_market)} &middot; ${esc(m.rationale)}</div>` : ''}
            </div>
            <button class="best-pick-btn ${isSelected(m.best_opt_id) ? 'selected' : ''}" data-opt="${esc(m.best_opt_id)}">
              ${isSelected(m.best_opt_id) ? 'Added @ ' + m.fair_odds.toFixed(2) : '+ ' + m.fair_odds.toFixed(2)}
            </button>
          </div>

          <div class="match-foot">
            <span>Likely: <strong>${esc(m.likely_scores)}</strong></span>
            <div class="foot-btns">
              <button class="more-btn ${isSquadOpen ? 'active-btn' : ''}" data-toggle-squad="${esc(m.id)}">
                ${isSquadOpen ? 'Hide injuries' : 'Injuries (' + injCount + ')'}
              </button>
              <button class="more-btn ${isOpen ? 'active-btn' : ''}" data-toggle-match="${esc(m.id)}">
                ${isOpen ? 'Hide markets' : 'More markets (' + totalMarketBtns + ')'}
              </button>
            </div>
          </div>

          <div class="squads-drawer ${isSquadOpen ? 'open' : ''}">
            <div class="mkt-group-title">Squad Availability &amp; Injuries</div>
            <div class="inj-grid">
              ${renderSquadColumn(m.home, m.home_injuries, m.home_available)}
              ${renderSquadColumn(m.away, m.away_injuries, m.away_available)}
            </div>
          </div>

          <div class="markets-drawer ${isOpen ? 'open' : ''}">
            ${extraGroups.map(g => `
              <div>
                <div class="mkt-group-title">${esc(g.group)}</div>
                <div class="mkt-grid">
                  ${g.options.map(o => `
                    <button class="mkt-btn ${isSelected(o.opt_id) ? 'selected' : ''}" data-opt="${esc(o.opt_id)}">
                      <span class="mkt-btn-name">${esc(o.label)}</span>
                      <span class="mkt-btn-right">
                        <span class="mkt-btn-odds">${o.odds.toFixed(2)}</span>
                        <span class="mkt-btn-prob">${o.prob}%</span>
                      </span>
                    </button>
                  `).join('')}
                </div>
              </div>
            `).join('')}
          </div>
        </article>
      `;
    }

    function renderKPIs() {
      const vis = getVisibleMatches();
      const acc = APP_DATA.accuracy;
      document.getElementById('kpiFixtures').textContent = vis.length;
      document.getElementById('cntMatches').textContent = vis.length;
      document.getElementById('cntPicks').textContent = vis.length;

      document.getElementById('kpiWeeklyRate').textContent = acc.weekly_win_rate + '%';
      document.getElementById('kpiHitRate').textContent = acc.settled > 0 ? acc.win_rate + '%' : '--';
      document.getElementById('cntAcc').textContent = acc.settled > 0 ? acc.win_rate + '%' : 'New';
      document.getElementById('kpiPending').textContent = acc.pending;
    }

    function renderMain() {
      renderKPIs();
      const vis = getVisibleMatches();

      if (!vis.length) {
        document.getElementById('matchesContainer').innerHTML = `<div class="empty">No upcoming fixtures match your filter.</div>`;
        document.getElementById('picksContainer').innerHTML = `<div class="empty">No upcoming picks match your filter.</div>`;
      } else {
        const groups = [];
        vis.forEach(m => {
          const last = groups[groups.length - 1];
          if (last && last.date === m.date) last.items.push(m);
          else groups.push({ date: m.date, items: [m] });
        });
        document.getElementById('matchesContainer').innerHTML = groups.map(g => `
          <div class="day-head"><span>${esc(fmtDay(g.date))}</span><em>${g.items.length} ${g.items.length === 1 ? 'match' : 'matches'}</em></div>
          ${g.items.map(m => buildMatchCard(m, false)).join('')}
        `).join('');

        const ranked = [...vis].sort((a, b) => b.best_prob - a.best_prob);
        document.getElementById('picksContainer').innerHTML = ranked.map(m => buildMatchCard(m, true)).join('');
      }

      renderAccuracy();
    }

    function histRowHtml(r) {
      const st = String(r.status || '').toUpperCase();
      const cls = st === 'WON' ? 'st-won' : (st === 'LOST' ? 'st-lost' : (st === 'PENDING' ? 'st-pending' : 'st-void'));
      const word = st === 'PENDING' ? 'Pending' : titleCase(st);
      const score = st === 'PENDING' ? '' : `<span class="score">${esc(r.actual_score)}</span>`;
      return `
        <div class="h-row">
          <div class="h-date">${esc(fmtShortDate(r.match_date))}</div>
          <div class="h-main">
            <b>${esc(r.home_team)} v ${esc(r.away_team)}</b>
            <span>${esc(r.selection)} &middot; ${esc(r.market)} &middot; ${r.probability}%</span>
          </div>
          <div class="h-res">${score}<span class="st ${cls}">${esc(word)}</span></div>
        </div>
      `;
    }

    function renderAccuracy() {
      const acc = APP_DATA.accuracy;
      const bd = document.getElementById('accBreakdown');
      const items = [...(acc.by_league || []), ...(acc.by_market || [])];

      if (!items.length) {
        bd.innerHTML = `<div class="sum-line">No finished matches graded yet. <strong>${acc.pending}</strong> picks are saved and will move here with full stats once played.</div>`;
      } else {
        bd.innerHTML = items.map(it => `
          <div class="bar-item">
            <div class="bar-head"><span>${esc(it.name)} (${it.won}/${it.total})</span><strong>${it.rate}%</strong></div>
            <div class="bar-bg"><div class="bar-fill" style="width:${it.rate}%"></div></div>
          </div>
        `).join('');
      }

      const weekLine = `This week (${esc(acc.week_label)}): <strong>${acc.weekly_won}/${acc.weekly_settled} (${acc.weekly_win_rate}%)</strong>. `;
      document.getElementById('accSummaryLine').innerHTML = acc.settled > 0
        ? `${weekLine}Overall: <strong>${acc.settled}</strong> graded (<strong style="color:var(--green-text);">${acc.won} won</strong>, <strong style="color:#e98480;">${acc.lost} lost</strong>, <strong>${acc.win_rate}%</strong>). Flat-stake return: <strong>${acc.roi_pct >= 0 ? '+' : ''}${acc.roi_pct}%</strong>.`
        : `${weekLine}Waiting on full-time scores for <strong>${acc.pending}</strong> saved picks.`;

      document.getElementById('accStreak').innerHTML = (acc.streak || []).map(s =>
        `<div class="st-pill ${s === 'W' ? 'st-w' : 'st-l'}">${s}</div>`
      ).join('');

      let rows = acc.rows || [];
      if (activeLeague !== 'ALL') rows = rows.filter(r => r.league === activeLeague);

      const countOf = (st) => rows.filter(r => r.status === st).length;
      const labels = { ALL: 'All', WON: 'Won', LOST: 'Lost', PENDING: 'Pending' };
      document.querySelectorAll('#histFilterRow .chip').forEach(c => {
        const k = c.dataset.status;
        const n = k === 'ALL' ? rows.length : countOf(k);
        c.textContent = labels[k] + ' ' + n;
      });

      const listEl = document.getElementById('histList');
      if (histStatus !== 'ALL') {
        const sub = rows.filter(r => r.status === histStatus);
        listEl.innerHTML = sub.length ? sub.map(histRowHtml).join('') : `<div class="empty">Nothing here yet.</div>`;
        return;
      }

      const settled = rows.filter(r => r.status !== 'PENDING');
      const pending = rows.filter(r => r.status === 'PENDING');
      let html = '';
      if (settled.length) html += `<div class="h-sec">Played &amp; Graded (${settled.length})</div>` + settled.map(histRowHtml).join('');
      if (pending.length) html += `<div class="h-sec">Upcoming Saved (${pending.length})</div>` + pending.map(histRowHtml).join('');
      listEl.innerHTML = html || `<div class="empty">No saved picks yet.</div>`;
    }

    function renderSlip() {
      const cnt = betSlip.length;
      document.getElementById('slipCountBadge').textContent = cnt;
      document.getElementById('mobTopSlipCnt').textContent = cnt;
      document.getElementById('mnavSlipCnt').textContent = cnt;
      document.getElementById('barCount').textContent = cnt;

      document.getElementById('mobSlipBar').classList.toggle('has-items', cnt > 0);

      const listEl = document.getElementById('slipItemsList');
      if (!cnt) {
        listEl.innerHTML = `<div class="slip-empty">Your slip is empty.<br />Tap any odds on a match to add it.</div>`;
        document.getElementById('slipOdds').textContent = '1.00';
        document.getElementById('slipProb').textContent = '0.0%';
        document.getElementById('slipReturn').textContent = 'R0.00';
        document.getElementById('barOdds').textContent = '1.00';
        document.getElementById('barReturn').textContent = 'R0.00';
        return;
      }

      let totalOdds = 1.0;
      let combProb = 1.0;

      listEl.innerHTML = betSlip.map(l => {
        totalOdds *= l.odds;
        combProb *= (l.prob / 100.0);
        return `
          <div class="slip-item">
            <div class="slip-item-top">
              <span>${esc(l.label)}</span>
              <button class="slip-remove" aria-label="Remove" data-remove-opt="${esc(l.optId)}">&times;</button>
            </div>
            <div class="slip-meta">${esc(l.fixture)} &middot; ${esc(l.market)}</div>
            <div class="slip-odds-row">
              <span>Chance ${l.prob}%</span>
              <span class="slip-odds-tag">@ ${l.odds.toFixed(2)}</span>
            </div>
          </div>
        `;
      }).join('');

      const stake = Math.max(0, parseFloat(document.getElementById('stakeInput').value) || 0);
      const payout = stake * totalOdds;

      document.getElementById('slipOdds').textContent = totalOdds.toFixed(2);
      document.getElementById('slipProb').textContent = (combProb * 100).toFixed(1) + '%';
      document.getElementById('slipReturn').textContent = 'R' + payout.toFixed(2);

      document.getElementById('barOdds').textContent = totalOdds.toFixed(2);
      document.getElementById('barReturn').textContent = 'R' + payout.toFixed(2);
    }

    function copyText(text, done) {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done).catch(() => legacyCopy(text, done));
      } else {
        legacyCopy(text, done);
      }
    }

    function legacyCopy(text, done) {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); } catch (e) { /* ignore */ }
      document.body.removeChild(ta);
      done();
    }

    document.addEventListener('click', (e) => {
      const optBtn = e.target.closest('[data-opt]');
      if (optBtn) {
        toggleSelection(optBtn.dataset.opt);
        return;
      }

      const remBtn = e.target.closest('[data-remove-opt]');
      if (remBtn) {
        betSlip = betSlip.filter(x => x.optId !== remBtn.dataset.removeOpt);
        renderMain();
        renderSlip();
        return;
      }

      const squadBtn = e.target.closest('[data-toggle-squad]');
      if (squadBtn) {
        const mid = squadBtn.dataset.toggleSquad;
        if (expandedSquads.has(mid)) expandedSquads.delete(mid);
        else expandedSquads.add(mid);
        renderMain();
        return;
      }

      const moreBtn = e.target.closest('[data-toggle-match]');
      if (moreBtn) {
        const mid = moreBtn.dataset.toggleMatch;
        if (expandedMatches.has(mid)) expandedMatches.delete(mid);
        else expandedMatches.add(mid);
        renderMain();
        return;
      }

      const tabBtn = e.target.closest('[data-tab]');
      if (tabBtn) {
        switchTab(tabBtn.dataset.tab);
        return;
      }

      const lgBtn = e.target.closest('[data-league]');
      if (lgBtn) {
        activeLeague = lgBtn.dataset.league;
        document.querySelectorAll('.league-btn').forEach(b => b.classList.toggle('active', b.dataset.league === activeLeague));
        renderMain();
        closeDrawers();
        return;
      }

      const stBtn = e.target.closest('[data-status]');
      if (stBtn) {
        histStatus = stBtn.dataset.status;
        document.querySelectorAll('#histFilterRow .chip').forEach(c => c.classList.toggle('active', c === stBtn));
        renderAccuracy();
        return;
      }

      const stakeBtn = e.target.closest('[data-stake]');
      if (stakeBtn) {
        document.getElementById('stakeInput').value = stakeBtn.dataset.stake;
        renderSlip();
        return;
      }
    });

    document.getElementById('teamSearch').addEventListener('input', renderMain);
    document.getElementById('stakeInput').addEventListener('input', renderSlip);
    document.getElementById('backdrop').addEventListener('click', closeDrawers);
    document.getElementById('btnOpenMenu').addEventListener('click', openSidebar);
    document.getElementById('btnOpenSlipTop').addEventListener('click', openSlipDrawer);
    document.getElementById('btnOpenSlipBottom').addEventListener('click', openSlipDrawer);
    document.getElementById('mobSlipBar').addEventListener('click', openSlipDrawer);
    document.getElementById('btnCloseSlip').addEventListener('click', closeDrawers);
    document.getElementById('btnRefreshDesktop').addEventListener('click', forceRefreshPage);
    document.getElementById('btnRefreshMobile').addEventListener('click', forceRefreshPage);

    document.getElementById('btnClearSlip').addEventListener('click', () => {
      betSlip = [];
      renderMain();
      renderSlip();
    });

    document.getElementById('copySlipBtn').addEventListener('click', () => {
      if (!betSlip.length) return;
      const stake = Math.max(0, parseFloat(document.getElementById('stakeInput').value) || 0);
      let totOdds = 1.0;
      const lines = betSlip.map((l, idx) => {
        totOdds *= l.odds;
        return `${idx + 1}. ${l.fixture} \u2014 ${l.label} (${l.market}) @ ${l.odds.toFixed(2)}`;
      });
      const NL = String.fromCharCode(10);
      const text = [
        `QuantBet Slip (${betSlip.length} ${betSlip.length === 1 ? 'leg' : 'legs'})`,
        ...lines,
        `Total Odds: ${totOdds.toFixed(2)} | Stake: R${stake} | Est. Return: R${(stake * totOdds).toFixed(2)}`
      ].join(NL);
      copyText(text, () => {
        const btn = document.getElementById('copySlipBtn');
        btn.textContent = 'Copied';
        setTimeout(() => { btn.textContent = 'Copy Slip'; }, 1500);
      });
    });

    const topBtn = document.getElementById('btnScrollTop');
    window.addEventListener('scroll', () => {
      topBtn.classList.toggle('show', window.scrollY > 500);
    }, { passive: true });
    topBtn.addEventListener('click', () => {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
    document.getElementById('btnScrollBottom').addEventListener('click', () => {
      window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' });
    });

    renderMain();
    renderSlip();
  </script>
</body>
</html>
"""


def write_manifest():
    manifest = {
        "name": "QuantBet Match Centre",
        "short_name": "QuantBet",
        "start_url": "./index.html",
        "scope": "./",
        "display": "standalone",
        "background_color": "#101214",
        "theme_color": "#101214",
        "icons": [
            {"src": ICON_URI, "sizes": "any", "type": "image/svg+xml", "purpose": "any"}
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main():
    squads_data = {}
    if SQUADS_JSON.exists():
        try:
            squads_data = json.loads(SQUADS_JSON.read_text(encoding="utf-8"))
        except Exception:
            squads_data = {}

    pending_dates = get_pending_history_dates()
    results_df = load_finished_results(extra_target_dates=pending_dates)
    hist_df = load_and_settle_history(results_df)
    matches = parse_upcoming_matches(squads_data, results_df, hist_df)
    hist_df = upsert_upcoming_to_history(hist_df, matches)
    accuracy = compute_accuracy_stats(hist_df)

    safe_obj = sanitize_json({
        "matches": matches,
        "accuracy": accuracy,
    })
    payload = json.dumps(safe_obj, ensure_ascii=True, allow_nan=False).replace("</", "<\\/")

    updated_at = datetime.now(SAST).strftime("%d %b %Y, %H:%M SAST")
    html_out = (
        HTML_TEMPLATE
        .replace("__DATA_JSON__", payload)
        .replace("__UPDATED_AT__", updated_at)
        .replace("__ICON_URI__", ICON_URI)
    )

    OUT_DASHBOARD.write_text(html_out, encoding="utf-8")
    OUT_INDEX.write_text(html_out, encoding="utf-8")
    write_manifest()

    print(f"Active matchweek fixtures loaded: {len(matches)}")
    print(f"Saved prediction history -> {HISTORY_CSV} (Total: {accuracy['total_saved']}, Settled: {accuracy['settled']}, Pending: {accuracy['pending']})")
    print(f"Weekly win rate ({accuracy['week_label']}): {accuracy['weekly_won']}/{accuracy['weekly_settled']} ({accuracy['weekly_win_rate']}%)")
    print(f"Built dashboard -> {OUT_DASHBOARD} & {OUT_INDEX} (+ {OUT_MANIFEST.name})")

    if not os.environ.get("CI"):
        webbrowser.open(OUT_DASHBOARD.as_uri())


if __name__ == "__main__":
    main()