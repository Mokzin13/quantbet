import json
from pathlib import Path
import webbrowser
import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson

PROCESSED_DIR = Path("data/processed")
MODEL_PATH = Path("models/betting_models.joblib")
UPCOMING_FEAT_PATH = PROCESSED_DIR / "features_upcoming.csv"
SQUAD_JSON_PATH = PROCESSED_DIR / "squad_availability.json"
AVAILABILITY_PATH = Path("availability_updates.csv")
OUTPUT_PRED_PATH = PROCESSED_DIR / "predictions_upcoming.csv"
OUTPUT_HTML_PATH = Path("predictions_dashboard.html")

ELO_HOME_ADV = 55.0

TIER_ELO_DELTA = {
    "KEY": 65.0,
    "STARTER": 30.0,
    "ROTATION": 12.0,
}

TIER_RATE_MULT = {
    "KEY": 0.16,
    "STARTER": 0.08,
    "ROTATION": 0.03,
}

TEAM_CRESTS = {
    "Arsenal": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/4us2nCgl6kgZc0t3hpW75Q_500x500.png",
    "Aston Villa": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/uyNNelfnFvCEnsLrUL-j2Q_500x500.png",
    "Bournemouth": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/IcOt-hrK04B-RlRwI3R0yA_500x500.png",
    "Brentford": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/QOUce0WQBYqnkSmN6_TxGA_500x500.png",
    "Brighton & Hove Albion": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/EKIe0e-ZIphOcfQAwsuEEQ_500x500.png",
    "Burnley": "https://crests.football-data.org/328.png",
    "Chelsea": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/fhBITrIlbQxhVB6IjxUO6Q_500x500.png",
    "Coventry City": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/KHpmY4tIwqiutl8Cfl0MAw_500x500.png",
    "Crystal Palace": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/8piQOzndGmApKYTcvyN9vA_500x500.png",
    "Everton": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/C3J47ea36cMBc4XPbp9aaA_500x500.png",
    "Fulham": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/Gh7_5p3n364p4vxeM8FhNg_500x500.png",
    "Hull City": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/riiyZbb1JHuFQgZ3831jUQ_500x500.png",
    "Ipswich Town": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/56vquJBk5U16Dng7txLXCw_500x500.png",
    "Leeds United": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/5dqfOKpjjW6EwTAx_FysKQ_500x500.png",
    "Leicester City": "https://crests.football-data.org/338.png",
    "Liverpool": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/nGfV05dipbAc7zzojivKew_500x500.png",
    "Luton Town": "https://crests.football-data.org/389.png",
    "Manchester City": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/z44l-a0W1v5FmgPnemV6Xw_500x500.png",
    "Manchester United": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/udQ6ns69PctCv143h-GeYw_500x500.png",
    "Newcastle United": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/96CcNNQ0AYDAbssP0V9LuQ_500x500.png",
    "Nottingham Forest": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/Zr6FbE-8pDH7UBpWCO8U9A_500x500.png",
    "Sheffield United": "https://crests.football-data.org/356.png",
    "Southampton": "https://crests.football-data.org/340.png",
    "Sunderland": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/CQFeTfHrtxqgr3VKWtTwfA_500x500.png",
    "Tottenham Hotspur": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/k3Q_mKE98Dnohrcea0JFgQ_500x500.png",
    "West Ham United": "https://crests.football-data.org/563.png",
    "Wolverhampton Wanderers": "https://crests.football-data.org/76.png",
    "Alaves": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/RUcTOeFcBc7q7uku1nR_iQ_500x500.png",
    "Almeria": "https://crests.football-data.org/267.png",
    "Athletic Bilbao": "https://ssl.gstatic.com/onebox/media/sports/logos/WnwStUjLyaWfqWoT2gpX-w_500x500.png",
    "Atletico Madrid": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/pEqmA7CL-VRo4Llq3rwIPA_500x500.png",
    "Barcelona": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/paYnEE8hcrP96neHRNofhQ_500x500.png",
    "Betis": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/XDClkrMKtkm3UTP2YKN6oQ_500x500.png",
    "Cadiz": "https://crests.football-data.org/264.png",
    "Celta Vigo": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/wpdhixHP_sloegfP0UlwAw_500x500.png",
    "Deportivo La Coruna": "https://ssl.gstatic.com/onebox/media/sports/logos/24AIbS9gqrkm2oS_PKqKEw_500x500.png",
    "Elche": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/uyyqqxLIYT_lQIXRyMI_RA_500x500.png",
    "Espanyol": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/TKitIqelDyN6M-kYt4Uc0g_500x500.png",
    "Getafe": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/1UDHZMdKZD15W5gus7dJyg_500x500.png",
    "Girona": "https://crests.football-data.org/298.png",
    "Granada": "https://crests.football-data.org/83.png",
    "Las Palmas": "https://crests.football-data.org/275.png",
    "Leganes": "https://crests.football-data.org/745.png",
    "Levante": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/SQB-jlVosxVV1Ce79FhbOA_500x500.png",
    "Malaga": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/cPQnNrl3qcM5x70V14TuYA_500x500.png",
    "Mallorca": "https://crests.football-data.org/89.png",
    "Osasuna": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/pk-hNCNpGM_JDoHHvLVF-Q_500x500.png",
    "Racing Santander": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/2qlWr1sH_7xAfbRZDRoK3A_500x500.png",
    "Real Madrid": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/Th4fAVAZeCJWRcKoLW7koA_500x500.png",
    "Sevilla": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/hCTs5EX3WjCMC5Jl3QE4Rw_500x500.png",
    "Sociedad": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/w8tb1aeBfVZIj9tZXf7eZg_500x500.png",
    "Valencia": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/QPbjvDwI_0Wuu4tCS2O6uw_500x500.png",
    "Valladolid": "https://crests.football-data.org/250.png",
    "Vallecano": "https://ssl.gstatic.com/onebox/media/sports/logos/WVBerNAwvOewUNzDJKnuww_500x500.png",
    "Villarreal": "https://ssl.gstatic.com/onebox/media/sports/logos/optimized/WKH7Ak5cYD6Qm1EEqXzmVw_500x500.png",
}


def ensure_availability_template():
    if not AVAILABILITY_PATH.exists():
        template = pd.DataFrame([
            {
                "active": "NO",
                "source": "MANUAL",
                "date": "2026-12-05",
                "team": "Manchester City",
                "player_name": "Example Striker",
                "status": "OUT",
                "role": "ATTACK",
                "impact_tier": "KEY",
                "notes": "Example manual entry",
            }
        ])
        template.to_csv(AVAILABILITY_PATH, index=False)


def apply_player_availability(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    logs = []
    if not AVAILABILITY_PATH.exists():
        return df, logs

    updates = pd.read_csv(AVAILABILITY_PATH)
    if updates.empty or "active" not in updates.columns:
        return df, logs

    active_rows = updates[updates["active"].astype(str).str.strip().str.upper() == "YES"]
    if active_rows.empty:
        return df, logs

    for _, u in active_rows.iterrows():
        team = str(u["team"]).strip()
        status = str(u["status"]).strip().upper()
        role = str(u["role"]).strip().upper()
        tier = str(u["impact_tier"]).strip().upper()
        player = str(u.get("player_name", "Player")).strip()
        u_date = str(u.get("date", "")).strip()

        elo_shift = TIER_ELO_DELTA.get(tier, 30.0)
        rate_shift = TIER_RATE_MULT.get(tier, 0.08)
        sign = -1.0 if status == "OUT" else 1.0

        team_mask = (df["home"] == team) | (df["away"] == team)
        if u_date and u_date.lower() != "nan":
            date_mask = team_mask & (df["date"].dt.strftime("%Y-%m-%d") == u_date)
            target_idx = df.index[date_mask] if date_mask.any() else df.index[team_mask][:1]
        else:
            target_idx = df.index[team_mask][:1]

        for idx in target_idx:
            is_home = df.loc[idx, "home"] == team
            side = "home" if is_home else "away"

            df.loc[idx, f"{side}_elo"] += sign * elo_shift
            h_elo = df.loc[idx, "home_elo"]
            a_elo = df.loc[idx, "away_elo"]
            df.loc[idx, "elo_diff"] = (h_elo + ELO_HOME_ADV) - a_elo
            df.loc[idx, "elo_win_prob_home"] = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + ELO_HOME_ADV)) / 400.0))

            if role in ("ATTACK", "MIDFIELD"):
                mult = max(0.5, 1.0 + sign * rate_shift)
                for col in (f"{side}_gf_r5", f"{side}_gf_r15", f"{side}_gf_venue_r10", f"{side}_sotf_r5", f"{side}_cf_r5"):
                    df.loc[idx, col] *= mult
            if role in ("DEFENSE", "GOALKEEPER", "MIDFIELD"):
                def_mult = max(0.5, 1.0 - sign * rate_shift)
                for col in (f"{side}_ga_r5", f"{side}_ga_r15", f"{side}_ga_venue_r10", f"{side}_sota_r5"):
                    df.loc[idx, col] *= def_mult
            if role == "DISCIPLINE":
                card_mult = max(0.5, 1.0 + sign * 0.20)
                df.loc[idx, f"{side}_yf_r5"] *= card_mult
                df.loc[idx, f"{side}_rf_r15"] *= card_mult

            df.loc[idx, "poisson_lambda_home"] *= (1.0 + (sign * rate_shift if is_home and role in ("ATTACK", "MIDFIELD") else 0.0))
            df.loc[idx, "poisson_lambda_home"] *= (1.0 - (sign * rate_shift if (not is_home) and role in ("DEFENSE", "GOALKEEPER") else 0.0))
            df.loc[idx, "poisson_lambda_away"] *= (1.0 + (sign * rate_shift if (not is_home) and role in ("ATTACK", "MIDFIELD") else 0.0))
            df.loc[idx, "poisson_lambda_away"] *= (1.0 - (sign * rate_shift if is_home and role in ("DEFENSE", "GOALKEEPER") else 0.0))
            df.loc[idx, "poisson_total_goals"] = df.loc[idx, "poisson_lambda_home"] + df.loc[idx, "poisson_lambda_away"]
            df.loc[idx, "sot_diff_r5"] = (df.loc[idx, "home_sotf_r5"] - df.loc[idx, "home_sota_r5"]) - (
                df.loc[idx, "away_sotf_r5"] - df.loc[idx, "away_sota_r5"]
            )
            df.loc[idx, "expected_corners_total"] = 0.5 * (
                (df.loc[idx, "home_cf_r5"] + df.loc[idx, "away_ca_r5"]) + (df.loc[idx, "away_cf_r5"] + df.loc[idx, "home_ca_r5"])
            )
            df.loc[idx, "expected_yellow_total"] = 0.5 * (
                (df.loc[idx, "home_yf_r5"] + df.loc[idx, "away_ya_r5"]) + (df.loc[idx, "away_yf_r5"] + df.loc[idx, "home_ya_r5"])
            )

            fixture_str = f"{df.loc[idx, 'home']} vs {df.loc[idx, 'away']} ({df.loc[idx, 'date'].strftime('%Y-%m-%d')})"
            logs.append(f"[{status}] {player} ({role}, {tier}) — {team} in {fixture_str}")

    return df, logs


def stack_multiclass(p_glm, p_nn, p_lgb):
    eps = 1e-6
    return np.hstack([
        np.log(np.clip(p_glm, eps, 1.0 - eps)),
        np.log(np.clip(p_nn, eps, 1.0 - eps)),
        np.log(np.clip(p_lgb, eps, 1.0 - eps)),
    ])


def stack_binary(p_glm, p_nn, p_lgb):
    eps = 1e-6
    def to_logit(p):
        pc = np.clip(p, eps, 1.0 - eps)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)
    return np.hstack([to_logit(p_glm), to_logit(p_nn), to_logit(p_lgb)])


def compute_all_goal_markets(lam_h: np.ndarray, lam_a: np.ndarray, max_goals: int = 8):
    n = len(lam_h)
    over_1_5 = np.zeros(n)
    over_2_5 = np.zeros(n)
    over_3_5 = np.zeros(n)
    btts = np.zeros(n)
    top_scores = []

    goals = np.arange(max_goals + 1)
    for i in range(n):
        pmf_h = poisson.pmf(goals, max(lam_h[i], 0.05))
        pmf_a = poisson.pmf(goals, max(lam_a[i], 0.05))
        grid = np.outer(pmf_h, pmf_a)
        grid /= grid.sum()

        score_list = []
        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                p = grid[hg, ag]
                tot = hg + ag
                if tot >= 2:
                    over_1_5[i] += p
                if tot >= 3:
                    over_2_5[i] += p
                if tot >= 4:
                    over_3_5[i] += p
                if hg >= 1 and ag >= 1:
                    btts[i] += p
                score_list.append((p, f"{hg}-{ag}"))

        score_list.sort(reverse=True)
        top_3 = ", ".join(f"{sc} ({pr:.1%})" for pr, sc in score_list[:3])
        top_scores.append(top_3)

    return over_1_5, over_2_5, over_3_5, btts, top_scores


def select_best_recommendation(row: dict, elo_diff: float) -> tuple[str, str, float, str, str]:
    """
    Evaluates all betting options for a match and returns the highest-surety recommended pick:
    (market_code, market_label, win_prob, surety_tier, stat_reason)
    """
    h, a = row["home"], row["away"]
    xg_h, xg_a = row["exp_goals_home"], row["exp_goals_away"]
    xg_tot = row["exp_goals_total"]

    candidates = [
        ("1", f"{h} Win (1)", row["prob_home"], f"Home xG {xg_h:.2f} vs Away {xg_a:.2f} • Elo edge {elo_diff:+.0f}"),
        ("2", f"{a} Win (2)", row["prob_away"], f"Away xG {xg_a:.2f} vs Home {xg_h:.2f} • Elo edge {elo_diff:+.0f}"),
        ("1X", f"{h} or Draw (1X)", row["prob_1X"], f"Home unbeaten dominance • xG {xg_h:.2f}–{xg_a:.2f}"),
        ("X2", f"{a} or Draw (X2)", row["prob_X2"], f"Away unbeaten edge • xG {xg_h:.2f}–{xg_a:.2f}"),
        ("O15", "Over 1.5 Goals", row["prob_over_1_5"], f"Combined expected goals: {xg_tot:.2f} xG"),
        ("O25", "Over 2.5 Goals", row["prob_over_2_5"], f"High-tempo matchup ({xg_tot:.2f} total xG)"),
        ("U25", "Under 2.5 Goals", row["prob_under_2_5"], f"Tight defensive profile ({xg_tot:.2f} total xG)"),
        ("BTTS_Y", "Both Teams to Score (Yes)", row["prob_btts_yes"], f"Balanced attack: {xg_h:.2f} vs {xg_a:.2f} xG"),
        ("C_O85", "Over 8.5 Corners", row["prob_over_8_5_corners"], f"Expected {row['exp_corners']:.1f} match corners"),
        ("Y_O35", "Over 3.5 Yellow Cards", row["prob_over_3_5_cards"], f"Expected {row['exp_yellow_cards']:.1f} yellow cards"),
    ]

    # Prefer decisive straight wins or strong goal/double-chance edges with highest win probability
    best_code, best_label, best_prob, best_reason = max(candidates, key=lambda x: x[2])

    if best_prob >= 0.78:
        surety = "VERY HIGH"
    elif best_prob >= 0.68:
        surety = "STRONG"
    elif best_prob >= 0.58:
        surety = "MODERATE"
    else:
        surety = "COMPETITIVE"

    return best_code, best_label, round(float(best_prob), 4), surety, best_reason


def build_betway_dashboard(records: list[dict], update_logs: list[str], squads_data: dict, generated_ts: str):
    data_json = json.dumps(records)
    crests_json = json.dumps(TEAM_CRESTS)
    logs_json = json.dumps(update_logs)
    squads_json = json.dumps(squads_data)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>QuantBet Pro | Recommended Bets &amp; 2026/27 Prediction Engine</title>
<style>
  :root {{
    --bg-main: #111417;
    --bg-card: #1a1f24;
    --bg-sub: #14181c;
    --bg-pill: #252c34;
    --bg-pill-hover: #2f3842;
    --bw-green: #00a826;
    --bw-green-bright: #00c832;
    --bw-green-dark: #007d1c;
    --text-primary: #f2f5f7;
    --text-secondary: #9aa5b1;
    --text-muted: #6c7783;
    --border-color: #29313a;
    --gold: #f5b014;
    --red: #e53935;
    --blue: #29b6f6;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; }}
  body {{ background: var(--bg-main); color: var(--text-primary); line-height: 1.4; }}

  header {{
    background: #0b0d0f;
    border-bottom: 3px solid var(--bw-green);
    padding: 12px 24px;
    position: sticky;
    top: 0;
    z-index: 100;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }}
  .brand {{ display: flex; align-items: center; gap: 10px; }}
  .brand-logo {{
    background: var(--bw-green);
    color: #fff;
    font-weight: 900;
    font-size: 1.25rem;
    padding: 4px 10px;
    border-radius: 4px;
    letter-spacing: -0.5px;
  }}
  .brand-sub {{ font-size: 0.85rem; color: var(--text-secondary); }}
  .model-badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .model-badge {{
    background: #1b2228;
    border: 1px solid var(--border-color);
    color: var(--bw-green-bright);
    font-size: 0.72rem;
    font-weight: 600;
    padding: 4px 9px;
    border-radius: 999px;
  }}

  .lineup-banner {{
    background: rgba(0, 168, 38, 0.14);
    border-bottom: 1px solid var(--bw-green);
    padding: 9px 24px;
    font-size: 0.82rem;
    color: #b9f6ca;
    display: none;
  }}

  .toolbar {{
    background: #161a1e;
    border-bottom: 1px solid var(--border-color);
    padding: 12px 24px;
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
  }}
  .filter-group {{ display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }}
  .tab-btn {{
    background: var(--bg-pill);
    color: var(--text-secondary);
    border: 1px solid var(--border-color);
    padding: 7px 13px;
    border-radius: 5px;
    cursor: pointer;
    font-weight: 600;
    font-size: 0.82rem;
    transition: all 0.15s ease;
  }}
  .tab-btn:hover {{ background: var(--bg-pill-hover); color: #fff; }}
  .tab-btn.active {{ background: var(--bw-green); color: #fff; border-color: var(--bw-green); }}
  .tab-btn.gold-tab.active {{ background: var(--gold); color: #111; border-color: var(--gold); }}
  .search-box {{
    background: #0f1215;
    border: 1px solid var(--border-color);
    color: #fff;
    padding: 8px 14px;
    border-radius: 5px;
    font-size: 0.84rem;
    min-width: 230px;
  }}
  .search-box:focus {{ outline: none; border-color: var(--bw-green); }}

  .container {{
    max-width: 1460px;
    margin: 0 auto;
    padding: 18px 24px;
    display: grid;
    grid-template-columns: 1fr 340px;
    gap: 20px;
    align-items: start;
  }}
  @media (max-width: 1040px) {{
    .container {{ grid-template-columns: 1fr; }}
  }}

  /* Top Recommended Banker Picks Panel */
  .top-picks-section {{
    background: linear-gradient(135deg, #17211c 0%, #181e24 100%);
    border: 1px solid #284b36;
    border-radius: 7px;
    padding: 14px 16px;
    margin-bottom: 18px;
  }}
  .top-picks-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .top-picks-title {{
    font-size: 0.92rem;
    font-weight: 800;
    color: #fff;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .top-picks-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 10px;
  }}
  .rec-card {{
    background: #13181d;
    border: 1px solid #2b3844;
    border-radius: 6px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 8px;
  }}
  .rec-card-top {{ display: flex; justify-content: space-between; align-items: center; font-size: 0.72rem; color: var(--text-secondary); }}
  .rec-teams {{ font-size: 0.84rem; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 6px; }}
  .rec-pick-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #1b242c;
    padding: 7px 9px;
    border-radius: 4px;
    border-left: 3px solid var(--bw-green-bright);
  }}
  .rec-pick-name {{ font-size: 0.84rem; font-weight: 800; color: var(--bw-green-bright); }}
  .rec-add-btn {{
    background: var(--bw-green);
    color: #fff;
    border: none;
    border-radius: 4px;
    padding: 4px 9px;
    font-size: 0.74rem;
    font-weight: 700;
    cursor: pointer;
  }}
  .rec-add-btn.added {{ background: var(--gold); color: #111; }}

  /* Surety Badge Colors */
  .surety-pill {{
    font-size: 0.67rem;
    font-weight: 800;
    padding: 2px 7px;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }}
  .surety-VERY-HIGH {{ background: rgba(0, 200, 50, 0.2); color: #00e676; border: 1px solid #00c853; }}
  .surety-STRONG {{ background: rgba(41, 182, 246, 0.18); color: #4fc3f7; border: 1px solid #29b6f6; }}
  .surety-MODERATE {{ background: rgba(245, 176, 20, 0.18); color: #ffd54f; border: 1px solid #f5b014; }}
  .surety-COMPETITIVE {{ background: rgba(154, 165, 177, 0.16); color: #cfd8dc; border: 1px solid #546e7a; }}

  .date-header {{
    background: #1f252c;
    color: var(--text-secondary);
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    padding: 7px 14px;
    border-radius: 5px;
    margin: 14px 0 8px;
    display: flex;
    justify-content: space-between;
  }}
  .date-header:first-child {{ margin-top: 0; }}

  .match-card {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    margin-bottom: 10px;
    overflow: hidden;
  }}
  .match-card:hover {{ border-color: #3c4754; }}

  /* Recommended Guide Strip inside every match card */
  .match-rec-strip {{
    background: #141a18;
    border-bottom: 1px solid #24332b;
    padding: 7px 14px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 0.8rem;
  }}
  .rec-strip-left {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  .rec-star {{ color: var(--gold); font-weight: 900; }}
  .rec-choice {{ font-weight: 800; color: #fff; }}
  .rec-prob-val {{ font-weight: 800; color: var(--bw-green-bright); }}
  .rec-reason {{ color: var(--text-secondary); font-size: 0.75rem; }}

  .match-main {{
    display: grid;
    grid-template-columns: 2.1fr 2.3fr 1.4fr auto;
    align-items: center;
    gap: 12px;
    padding: 12px 14px;
  }}
  @media (max-width: 860px) {{
    .match-main {{ grid-template-columns: 1fr; }}
  }}

  .match-meta {{
    font-size: 0.74rem;
    color: var(--text-muted);
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .league-tag {{
    background: #262e37;
    color: #d0d7de;
    padding: 1px 6px;
    border-radius: 3px;
    font-weight: 700;
    font-size: 0.68rem;
  }}
  .league-tag.EPL {{ border-left: 3px solid #9b51e0; }}
  .league-tag.LaLiga {{ border-left: 3px solid #ff5722; }}

  .team-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 3px 0;
  }}
  .team-id {{ display: flex; align-items: center; gap: 9px; }}
  .crest {{
    width: 24px;
    height: 24px;
    object-fit: contain;
    flex-shrink: 0;
  }}
  .crest-sm {{ width: 18px; height: 18px; object-fit: contain; }}
  .team-name {{ font-weight: 600; font-size: 0.92rem; color: #fff; }}
  .xg-tag {{
    font-size: 0.74rem;
    color: var(--text-secondary);
    background: #13171b;
    padding: 2px 7px;
    border-radius: 4px;
    font-variant-numeric: tabular-nums;
  }}

  .market-col-label {{
    font-size: 0.68rem;
    color: var(--text-muted);
    text-transform: uppercase;
    text-align: center;
    margin-bottom: 4px;
    font-weight: 700;
  }}
  .pill-grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 5px; }}
  .pill-grid-2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 5px; }}
  .odd-pill {{
    background: var(--bg-pill);
    border: 1px solid #323b46;
    border-radius: 4px;
    padding: 6px 5px;
    cursor: pointer;
    text-align: center;
    transition: all 0.12s ease;
    user-select: none;
    position: relative;
  }}
  .odd-pill:hover {{ background: var(--bg-pill-hover); border-color: var(--bw-green); }}
  .odd-pill.recommended {{
    border-color: var(--gold);
    box-shadow: inset 0 0 0 1px rgba(245, 176, 20, 0.35);
  }}
  .odd-pill.selected {{
    background: var(--bw-green);
    border-color: var(--bw-green-bright);
    color: #fff;
  }}
  .odd-pill .lbl {{ display: block; font-size: 0.67rem; color: var(--text-secondary); }}
  .odd-pill.selected .lbl {{ color: #e8f5e9; }}
  .odd-pill .prob {{ display: block; font-size: 0.88rem; font-weight: 800; color: var(--bw-green-bright); font-variant-numeric: tabular-nums; }}
  .odd-pill.selected .prob {{ color: #fff; }}
  .odd-pill .fair {{ display: block; font-size: 0.67rem; color: var(--text-muted); font-variant-numeric: tabular-nums; }}
  .odd-pill.selected .fair {{ color: #dcedc8; }}

  .action-stack {{ display: flex; flex-direction: column; gap: 6px; }}
  .more-btn {{
    background: #222930;
    border: 1px solid var(--border-color);
    color: var(--text-secondary);
    border-radius: 4px;
    padding: 6px 10px;
    cursor: pointer;
    font-size: 0.74rem;
    font-weight: 700;
    white-space: nowrap;
  }}
  .more-btn:hover {{ color: #fff; border-color: var(--bw-green); }}
  .squad-btn {{
    background: #1b242c;
    border: 1px solid #2e4052;
    color: #81d4fa;
    border-radius: 4px;
    padding: 6px 10px;
    cursor: pointer;
    font-size: 0.74rem;
    font-weight: 700;
    white-space: nowrap;
  }}
  .squad-btn:hover {{ border-color: #4fc3f7; color: #fff; }}

  /* Expandable Drawers */
  .markets-drawer, .squad-drawer {{
    display: none;
    background: var(--bg-sub);
    border-top: 1px solid var(--border-color);
    padding: 14px;
  }}
  .markets-drawer.open, .squad-drawer.open {{ display: block; }}
  .drawer-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
  }}
  .squad-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
  }}
  @media (max-width: 720px) {{
    .squad-grid {{ grid-template-columns: 1fr; }}
  }}
  .sub-box {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 5px;
    padding: 10px;
  }}
  .sub-box h4 {{
    font-size: 0.75rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    margin-bottom: 8px;
    display: flex;
    justify-content: space-between;
  }}
  .player-chip-list {{ display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }}
  .p-chip {{
    font-size: 0.72rem;
    padding: 3px 7px;
    border-radius: 4px;
    background: #20272f;
    border: 1px solid #303a45;
    color: #e0e6ed;
  }}
  .p-chip.out {{
    background: rgba(229, 57, 53, 0.16);
    border-color: rgba(229, 57, 53, 0.55);
    color: #ffcdd2;
  }}
  .p-chip.doubt {{
    background: rgba(245, 176, 20, 0.16);
    border-color: rgba(245, 176, 20, 0.55);
    color: #ffe082;
  }}

  /* Sticky Bet Slip */
  .betslip {{
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-radius: 6px;
    position: sticky;
    top: 76px;
    overflow: hidden;
  }}
  .betslip-header {{
    background: var(--bw-green);
    color: #fff;
    padding: 11px 14px;
    font-weight: 800;
    font-size: 0.92rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
  }}
  .slip-count {{
    background: #fff;
    color: var(--bw-green-dark);
    border-radius: 999px;
    padding: 1px 8px;
    font-size: 0.78rem;
    font-weight: 900;
  }}
  .betslip-body {{ padding: 12px; max-height: 440px; overflow-y: auto; }}
  .empty-slip {{ text-align: center; color: var(--text-muted); font-size: 0.83rem; padding: 26px 10px; }}
  .slip-item {{
    background: var(--bg-sub);
    border: 1px solid var(--border-color);
    border-radius: 4px;
    padding: 8px 10px;
    margin-bottom: 8px;
    position: relative;
  }}
  .slip-item .si-match {{ font-size: 0.75rem; color: var(--text-secondary); padding-right: 18px; }}
  .slip-item .si-pick {{ font-size: 0.85rem; font-weight: 700; color: #fff; margin-top: 2px; display: flex; justify-content: space-between; }}
  .slip-item .si-remove {{
    position: absolute;
    top: 6px;
    right: 8px;
    cursor: pointer;
    color: var(--text-muted);
    font-weight: 700;
    font-size: 0.85rem;
  }}
  .betslip-footer {{
    background: #14181c;
    border-top: 1px solid var(--border-color);
    padding: 12px;
  }}
  .calc-row {{
    display: flex;
    justify-content: space-between;
    font-size: 0.82rem;
    margin-bottom: 6px;
    color: var(--text-secondary);
  }}
  .calc-row strong {{ color: #fff; font-variant-numeric: tabular-nums; }}
  .stake-row {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; margin: 10px 0; }}
  .stake-input {{
    background: #0d1013;
    border: 1px solid var(--border-color);
    color: #fff;
    padding: 6px 10px;
    border-radius: 4px;
    width: 110px;
    text-align: right;
    font-weight: 700;
  }}
  .slip-actions {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }}
  .btn-copy {{
    background: var(--bw-green);
    color: #fff;
    border: none;
    padding: 8px;
    border-radius: 4px;
    font-weight: 700;
    cursor: pointer;
    font-size: 0.8rem;
  }}
  .btn-clear {{
    background: #272f38;
    color: var(--text-secondary);
    border: 1px solid var(--border-color);
    padding: 8px;
    border-radius: 4px;
    font-weight: 700;
    cursor: pointer;
    font-size: 0.8rem;
  }}
</style>
</head>
<body>

<header>
  <div class="brand">
    <div class="brand-logo">QUANTBET</div>
    <div>
      <div style="font-weight:700; font-size:0.98rem;">2026/27 Recommended Bets &amp; Prediction Engine</div>
      <div class="brand-sub">Generated: {generated_ts} &bull; {len(records)} Fixtures</div>
    </div>
  </div>
  <div class="model-badges">
    <span class="model-badge">GLM + Neural Net + LightGBM</span>
    <span class="model-badge">★ Auto-Recommended Picks</span>
    <span class="model-badge">Live Squads &amp; Injuries</span>
  </div>
</header>

<div id="lineupBanner" class="lineup-banner"></div>

<div class="toolbar">
  <div class="filter-group">
    <button class="tab-btn active" data-league="ALL">All Leagues</button>
    <button class="tab-btn" data-league="EPL">Premier League</button>
    <button class="tab-btn" data-league="LaLiga">La Liga</button>
    <button id="highSuretyBtn" class="tab-btn gold-tab">★ High Surety Only (≥68%)</button>
  </div>
  <div class="filter-group">
    <button class="tab-btn window-btn active" data-days="14">Next 14 Days</button>
    <button class="tab-btn window-btn" data-days="30">Next 30 Days</button>
    <button class="tab-btn window-btn" data-days="999">Full Season</button>
  </div>
  <input id="searchInput" class="search-box" type="text" placeholder="Search team (e.g. Arsenal, Real Madrid)..." />
</div>

<div class="container">
  <main>
    <section id="topPicksPanel" class="top-picks-section"></section>
    <div id="matchesContainer"></div>
  </main>

  <aside class="betslip">
    <div class="betslip-header">
      <span>MODEL SLIP &amp; CALCULATOR</span>
      <span id="slipCount" class="slip-count">0</span>
    </div>
    <div id="slipBody" class="betslip-body">
      <div class="empty-slip">Click any recommended star pick or probability pill to calculate combined win probability &amp; fair odds.</div>
    </div>
    <div class="betslip-footer">
      <div class="calc-row"><span>Combined Win Prob:</span><strong id="combProb">—</strong></div>
      <div class="calc-row"><span>Combined Fair Odds:</span><strong id="combOdds">—</strong></div>
      <div class="stake-row">
        <span style="font-size:0.82rem; color:var(--text-secondary);">Stake (ZAR):</span>
        <input id="stakeInput" class="stake-input" type="number" min="1" value="100" />
      </div>
      <div class="calc-row"><span>Fair Expected Return:</span><strong id="estReturn" style="color:var(--bw-green-bright);">R 0.00</strong></div>
      <div class="slip-actions">
        <button id="copySlipBtn" class="btn-copy">Copy Picks</button>
        <button id="clearSlipBtn" class="btn-clear">Clear Slip</button>
      </div>
    </div>
  </aside>
</div>

<script>
const MATCHES = {data_json};
const CRESTS = {crests_json};
const UPDATE_LOGS = {logs_json};
const SQUADS = {squads_json};

let selectedLeague = "ALL";
let maxDays = 14;
let highSuretyOnly = false;
let searchQuery = "";
const betSlip = new Map();

if (UPDATE_LOGS.length > 0) {{
  const banner = document.getElementById("lineupBanner");
  banner.style.display = "block";
  banner.innerHTML = "<strong>Active Lineup Adjustments Applied (" + UPDATE_LOGS.length + "):</strong> " + UPDATE_LOGS.slice(0, 5).join(" &nbsp;|&nbsp; ") + (UPDATE_LOGS.length > 5 ? " ..." : "");
}}

function makeFallbackBadge(team) {{
  const abbr = team.replace(/[^A-Za-z ]/g, "").split(" ").map(w => w[0]).join("").slice(0, 3).toUpperCase();
  let hash = 0;
  for (let i = 0; i < team.length; i++) hash = team.charCodeAt(i) + ((hash << 5) - hash);
  const hue = Math.abs(hash) % 360;
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 48 48">
    <path d="M24 3 L42 10 V24 C42 35 34 42 24 45 C14 42 6 35 6 24 V10 Z" fill="hsl(${{hue}}, 55%, 38%)" stroke="#ffffff" stroke-width="2.5"/>
    <text x="24" y="29" font-family="Arial,sans-serif" font-size="13" font-weight="bold" fill="#ffffff" text-anchor="middle">${{abbr}}</text>
  </svg>`;
  return "data:image/svg+xml;utf8," + encodeURIComponent(svg);
}}

function crestImg(team, cls = "crest") {{
  const url = CRESTS[team] || makeFallbackBadge(team);
  return `<img class="${{cls}}" src="${{url}}" data-team="${{team}}" alt="${{team}}" onerror="this.onerror=null;this.src=makeFallbackBadge(this.dataset.team);" />`;
}}

function fairOdds(p) {{ return p > 0.005 ? (1.0 / p).toFixed(2) : "99.00"; }}
function pct(p) {{ return (p * 100).toFixed(1) + "%"; }}

function toggleSelection(pickKey, matchLabel, marketLabel, prob) {{
  if (betSlip.has(pickKey)) {{
    betSlip.delete(pickKey);
  }} else {{
    betSlip.set(pickKey, {{ pickKey, matchLabel, marketLabel, prob }});
  }}
  renderAll();
  renderSlip();
}}

function pillHtml(matchId, matchLabel, marketCode, label, prob, recCode = "") {{
  const key = `${{matchId}}::${{marketCode}}`;
  const isSelected = betSlip.has(key) ? "selected" : "";
  const isRec = marketCode === recCode ? "recommended" : "";
  const star = marketCode === recCode ? "★ " : "";
  const safeMatch = matchLabel.replace(/'/g, "\\'");
  const safeLbl = label.replace(/'/g, "\\'");
  return `<div class="odd-pill ${{isSelected}} ${{isRec}}" onclick="toggleSelection('${{key}}', '${{safeMatch}}', '${{safeLbl}}', ${{prob}})">
    <span class="lbl">${{star}}${{label}}</span>
    <span class="prob">${{pct(prob)}}</span>
    <span class="fair">@${{fairOdds(prob)}}</span>
  </div>`;
}}

function toggleDrawer(prefix, id) {{
  const el = document.getElementById(prefix + "-" + id);
  if (el) el.classList.toggle("open");
}}

function renderSquadHtml(team) {{
  const info = SQUADS[team];
  if (!info) {{
    return `<div class="sub-box"><h4>${{team}}</h4><div style="font-size:0.78rem; color:var(--text-muted);">Run <code>python fetch_squads.py</code> to load live squad &amp; injury data.</div></div>`;
  }}
  const unavail = info.unavailable || [];
  const avail = info.available || [];
  const unavailHtml = unavail.length
    ? unavail.map(p => `<span class="p-chip ${{p.status === 'DOUBTFUL' ? 'doubt' : 'out'}}" title="${{p.news || p.status}}">${{p.name}} (${{p.pos}} &bull; ${{p.status}}${{p.news ? ': ' + p.news : ''}})</span>`).join("")
    : `<span style="font-size:0.76rem; color:var(--bw-green-bright);">No injuries or suspensions reported</span>`;

  const availHtml = avail.slice(0, 18).map(p => `<span class="p-chip">${{p.name}} (${{p.pos}})</span>`).join("");

  return `<div class="sub-box">
    <h4><span>${{team}} Squad Status</span><span>${{avail.length}} Fit / ${{unavail.length}} Out</span></h4>
    <div style="font-size:0.72rem; color:#ff8a80; font-weight:700; margin-top:4px;">INJURED / DOUBTFUL / SUSPENDED:</div>
    <div class="player-chip-list">${{unavailHtml}}</div>
    <div style="font-size:0.72rem; color:#80cbc4; font-weight:700; margin-top:10px;">AVAILABLE PLAYERS (FIT):</div>
    <div class="player-chip-list">${{availHtml}}</div>
  </div>`;
}}

function getFilteredMatches() {{
  if (!MATCHES.length) return [];
  const baseDate = new Date(MATCHES[0].date + "T00:00:00");
  return MATCHES.filter(m => {{
    if (selectedLeague !== "ALL" && m.league !== selectedLeague) return false;
    if (highSuretyOnly && m.rec_prob < 0.68) return false;
    const mDate = new Date(m.date + "T00:00:00");
    const diffDays = (mDate - baseDate) / (1000 * 60 * 60 * 24);
    if (diffDays > maxDays) return false;
    if (searchQuery) {{
      const q = searchQuery.toLowerCase();
      const hay = `${{m.home}} ${{m.away}} ${{m.date}} gw${{m.gw}} ${{m.rec_label}}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }}
    return true;
  }});
}}

function renderTopPicks(filtered) {{
  const panel = document.getElementById("topPicksPanel");
  if (!filtered.length) {{
    panel.style.display = "none";
    return;
  }}
  panel.style.display = "block";
  const top6 = [...filtered].sort((a, b) => b.rec_prob - a.rec_prob).slice(0, 6);

  let cardsHtml = top6.map(m => {{
    const key = `${{m.id}}::${{m.rec_code}}`;
    const isAdded = betSlip.has(key);
    const matchLabel = `${{m.home}} vs ${{m.away}}`;
    const safeMatch = matchLabel.replace(/'/g, "\\'");
    const safePick = m.rec_label.replace(/'/g, "\\'");
    const suretyCls = "surety-" + m.rec_surety.replace(/\\s+/g, "-");

    return `<div class="rec-card">
      <div class="rec-card-top">
        <span>${{m.league}} &bull; ${{m.date}}</span>
        <span class="surety-pill ${{suretyCls}}">${{m.rec_surety}}</span>
      </div>
      <div class="rec-teams">${{crestImg(m.home, "crest-sm")}} ${{m.home}} vs ${{crestImg(m.away, "crest-sm")}} ${{m.away}}</div>
      <div class="rec-pick-row">
        <div>
          <div class="rec-pick-name">★ ${{m.rec_label}}</div>
          <div style="font-size:0.72rem; color:var(--text-secondary);">Win Prob: <strong style="color:#fff;">${{pct(m.rec_prob)}}</strong> (Fair @${{fairOdds(m.rec_prob)}})</div>
        </div>
        <button class="rec-add-btn ${{isAdded ? 'added' : ''}}" onclick="toggleSelection('${{key}}', '${{safeMatch}}', '${{safePick}}', ${{m.rec_prob}})">
          ${{isAdded ? 'Added' : '+ Pick'}}
        </button>
      </div>
    </div>`;
  }}).join("");

  panel.innerHTML = `
    <div class="top-picks-header">
      <div class="top-picks-title"><span style="color:var(--gold);">★</span> TOP RECOMMENDED PICKS (HIGHEST MODEL WIN PROBABILITY IN CURRENT FILTER)</div>
      <span style="font-size:0.75rem; color:var(--text-secondary);">Ranked by calibrated win surety</span>
    </div>
    <div class="top-picks-grid">${{cardsHtml}}</div>
  `;
}}

function renderAll() {{
  const filtered = getFilteredMatches();
  renderTopPicks(filtered);

  const container = document.getElementById("matchesContainer");
  if (!filtered.length) {{
    container.innerHTML = `<div class="sub-box" style="text-align:center; padding:30px;">No fixtures match your current filter. Try expanding the date range or turning off <strong>High Surety Only</strong>.</div>`;
    return;
  }}

  let html = "";
  let currentDate = "";

  filtered.forEach(m => {{
    if (m.date !== currentDate) {{
      currentDate = m.date;
      const dObj = new Date(m.date + "T00:00:00");
      const niceDate = dObj.toLocaleDateString("en-GB", {{ weekday: "long", day: "numeric", month: "short", year: "numeric" }});
      html += `<div class="date-header"><span>${{niceDate}}</span><span>RECOMMENDED GUIDANCE &bull; 1X2 &bull; GOALS</span></div>`;
    }}

    const matchLabel = `${{m.home}} vs ${{m.away}}`;
    const suretyCls = "surety-" + m.rec_surety.replace(/\\s+/g, "-");
    const homeInjCount = (SQUADS[m.home]?.unavailable || []).length;
    const awayInjCount = (SQUADS[m.away]?.unavailable || []).length;

    html += `
    <div class="match-card">
      <div class="match-rec-strip">
        <div class="rec-strip-left">
          <span class="rec-star">★ RECOMMENDED:</span>
          <span class="rec-choice">${{m.rec_label}}</span>
          <span class="rec-prob-val">${{pct(m.rec_prob)}} Win Prob</span>
          <span class="surety-pill ${{suretyCls}}">${{m.rec_surety}} SURETY</span>
        </div>
        <div class="rec-reason">${{m.rec_reason}}</div>
      </div>

      <div class="match-main">
        <div>
          <div class="match-meta">
            <span class="league-tag ${{m.league}}">${{m.league}}</span>
            <span>GW ${{m.gw}}</span>
            <span>&bull; ${{m.time || "TBC"}}</span>
          </div>
          <div class="team-row">
            <div class="team-id">${{crestImg(m.home)}}<span class="team-name">${{m.home}}</span></div>
            <span class="xg-tag">xG ${{m.exp_goals_home.toFixed(2)}}</span>
          </div>
          <div class="team-row">
            <div class="team-id">${{crestImg(m.away)}}<span class="team-name">${{m.away}}</span></div>
            <span class="xg-tag">xG ${{m.exp_goals_away.toFixed(2)}}</span>
          </div>
        </div>

        <div>
          <div class="market-col-label">Match Result (1X2)</div>
          <div class="pill-grid-3">
            ${{pillHtml(m.id, matchLabel, "1", "1 (Home)", m.prob_home, m.rec_code)}}
            ${{pillHtml(m.id, matchLabel, "X", "X (Draw)", m.prob_draw, m.rec_code)}}
            ${{pillHtml(m.id, matchLabel, "2", "2 (Away)", m.prob_away, m.rec_code)}}
          </div>
        </div>

        <div>
          <div class="market-col-label">Total Goals (2.5)</div>
          <div class="pill-grid-2">
            ${{pillHtml(m.id, matchLabel, "O25", "Over 2.5", m.prob_over_2_5, m.rec_code)}}
            ${{pillHtml(m.id, matchLabel, "U25", "Under 2.5", m.prob_under_2_5, m.rec_code)}}
          </div>
        </div>

        <div class="action-stack">
          <button class="more-btn" onclick="toggleDrawer('drawer', ${{m.id}})">+ All Markets</button>
          <button class="squad-btn" onclick="toggleDrawer('squad', ${{m.id}})">Squads (${{homeInjCount + awayInjCount}} Out)</button>
        </div>
      </div>

      <div id="squad-${{m.id}}" class="squad-drawer">
        <div class="squad-grid">
          ${{renderSquadHtml(m.home)}}
          ${{renderSquadHtml(m.away)}}
        </div>
      </div>

      <div id="drawer-${{m.id}}" class="markets-drawer">
        <div class="drawer-grid">
          <div class="sub-box">
            <h4>Double Chance</h4>
            <div class="pill-grid-3">
              ${{pillHtml(m.id, matchLabel, "1X", "1X", m.prob_1X, m.rec_code)}}
              ${{pillHtml(m.id, matchLabel, "12", "12", m.prob_12, m.rec_code)}}
              ${{pillHtml(m.id, matchLabel, "X2", "X2", m.prob_X2, m.rec_code)}}
            </div>
          </div>

          <div class="sub-box">
            <h4>Goals &amp; BTTS</h4>
            <div class="pill-grid-2" style="margin-bottom:6px;">
              ${{pillHtml(m.id, matchLabel, "O15", "Over 1.5", m.prob_over_1_5, m.rec_code)}}
              ${{pillHtml(m.id, matchLabel, "O35", "Over 3.5", m.prob_over_3_5, m.rec_code)}}
            </div>
            <div class="pill-grid-2">
              ${{pillHtml(m.id, matchLabel, "BTTS_Y", "BTTS Yes", m.prob_btts_yes, m.rec_code)}}
              ${{pillHtml(m.id, matchLabel, "BTTS_N", "BTTS No", +(1 - m.prob_btts_yes).toFixed(4), m.rec_code)}}
            </div>
          </div>

          <div class="sub-box">
            <h4>Corners (Exp: ${{m.exp_corners.toFixed(1)}})</h4>
            <div class="pill-grid-2">
              ${{pillHtml(m.id, matchLabel, "C_O85", "Over 8.5", m.prob_over_8_5_corners, m.rec_code)}}
              ${{pillHtml(m.id, matchLabel, "C_O95", "Over 9.5", m.prob_over_9_5_corners, m.rec_code)}}
            </div>
          </div>

          <div class="sub-box">
            <h4>Cards &amp; Discipline</h4>
            <div style="font-size:0.78rem; color:var(--text-secondary); margin-bottom:6px; display:flex; justify-content:space-between;">
              <span>Exp Yellows: <strong style="color:#fff;">${{m.exp_yellow_cards.toFixed(1)}}</strong></span>
              <span>Total xG: <strong style="color:#fff;">${{m.exp_goals_total.toFixed(2)}}</strong></span>
            </div>
            <div class="pill-grid-2">
              ${{pillHtml(m.id, matchLabel, "Y_O35", "Over 3.5 Cards", m.prob_over_3_5_cards, m.rec_code)}}
              ${{pillHtml(m.id, matchLabel, "RED_Y", "Red Card Yes", m.prob_red_card, m.rec_code)}}
            </div>
          </div>
        </div>
        <div style="margin-top:10px; font-size:0.78rem; color:var(--text-secondary);">
          <strong style="color:#fff;">Top 3 Most Likely Scorelines:</strong> ${{m.top_3_scorelines}}
        </div>
      </div>
    </div>`;
  }});

  container.innerHTML = html;
}}

function renderSlip() {{
  const slipBody = document.getElementById("slipBody");
  const countEl = document.getElementById("slipCount");
  const combProbEl = document.getElementById("combProb");
  const combOddsEl = document.getElementById("combOdds");
  const estReturnEl = document.getElementById("estReturn");
  const stake = parseFloat(document.getElementById("stakeInput").value) || 0;

  countEl.textContent = betSlip.size;
  if (betSlip.size === 0) {{
    slipBody.innerHTML = `<div class="empty-slip">Click any recommended star pick or probability pill to calculate combined win probability &amp; fair odds.</div>`;
    combProbEl.textContent = "—";
    combOddsEl.textContent = "—";
    estReturnEl.textContent = "R 0.00";
    return;
  }}

  let html = "";
  let totalProb = 1.0;
  betSlip.forEach(item => {{
    totalProb *= item.prob;
    html += `
    <div class="slip-item">
      <span class="si-remove" onclick="toggleSelection('${{item.pickKey}}', '', '', 0)">&times;</span>
      <div class="si-match">${{item.matchLabel}}</div>
      <div class="si-pick"><span>${{item.marketLabel}}</span><span style="color:var(--bw-green-bright);">${{pct(item.prob)}} (@${{fairOdds(item.prob)}})</span></div>
    </div>`;
  }});

  slipBody.innerHTML = html;
  const totalOdds = totalProb > 0 ? (1.0 / totalProb) : 0;
  combProbEl.textContent = (totalProb * 100).toFixed(2) + "%";
  combOddsEl.textContent = totalOdds.toFixed(2);
  estReturnEl.textContent = "R " + (stake * totalOdds).toFixed(2);
}}

document.querySelectorAll(".tab-btn[data-league]").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".tab-btn[data-league]").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    selectedLeague = btn.dataset.league;
    renderAll();
  }});
}});

document.getElementById("highSuretyBtn").addEventListener("click", function() {{
  highSuretyOnly = !highSuretyOnly;
  this.classList.toggle("active", highSuretyOnly);
  renderAll();
}});

document.querySelectorAll(".window-btn").forEach(btn => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll(".window-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    maxDays = parseInt(btn.dataset.days, 10);
    renderAll();
  }});
}});

document.getElementById("searchInput").addEventListener("input", e => {{
  searchQuery = e.target.value.trim();
  renderAll();
}});

document.getElementById("stakeInput").addEventListener("input", renderSlip);

document.getElementById("clearSlipBtn").addEventListener("click", () => {{
  betSlip.clear();
  renderAll();
  renderSlip();
}});

document.getElementById("copySlipBtn").addEventListener("click", () => {{
  if (!betSlip.size) return;
  const lines = ["QuantBet Recommended Selections:"];
  betSlip.forEach(i => lines.push(`- ${{i.matchLabel}}: ${{i.marketLabel}} (${{pct(i.prob)}} | Fair @${{fairOdds(i.prob)}})`));
  navigator.clipboard.writeText(lines.join("\\n"));
  const btn = document.getElementById("copySlipBtn");
  btn.textContent = "Copied!";
  setTimeout(() => btn.textContent = "Copy Picks", 1500);
}});

renderAll();
renderSlip();
</script>
</body>
</html>
"""
    OUTPUT_HTML_PATH.write_text(html, encoding="utf-8")


def generate_predictions():
    ensure_availability_template()

    bundle = joblib.load(MODEL_PATH)
    feature_cols = bundle["feature_cols"]
    scaler = bundle["scaler"]
    m = bundle["models"]
    meta = bundle["meta"]

    df = pd.read_csv(UPCOMING_FEAT_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df["league_is_epl"] = (df["league"] == "EPL").astype(float)
    df = df.sort_values(["date", "league", "home"]).reset_index(drop=True)

    df, update_logs = apply_player_availability(df)
    if update_logs:
        print(f"Applied {len(update_logs)} active player injury/suspension adjustments.")

    X = df[feature_cols]
    X_s = scaler.transform(X)

    p_1x2_meta = meta["1x2"].predict_proba(
        stack_multiclass(m["glm_1x2"].predict_proba(X_s), m["nn_1x2"].predict_proba(X_s), m["lgb_1x2"].predict_proba(X))
    )
    p_1x2_lgb = m["lgb_1x2"].predict_proba(X)
    probs_1x2 = 0.50 * p_1x2_meta + 0.50 * p_1x2_lgb

    lam_h = np.clip(0.30 * m["glm_hg"].predict(X_s) + 0.30 * m["nn_hg"].predict(X_s) + 0.40 * m["lgb_hg"].predict(X), 0.15, 5.5)
    lam_a = np.clip(0.30 * m["glm_ag"].predict(X_s) + 0.30 * m["nn_ag"].predict(X_s) + 0.40 * m["lgb_ag"].predict(X), 0.15, 5.5)
    pois_o15, pois_o25, pois_o35, pois_btts, top_scores = compute_all_goal_markets(lam_h, lam_a)

    raw_o25 = meta["o25"].predict_proba(
        stack_binary(m["glm_o25"].predict_proba(X_s)[:, 1], m["nn_o25"].predict_proba(X_s)[:, 1], m["lgb_o25"].predict_proba(X)[:, 1])
    )[:, 1]
    prob_o25 = 0.60 * meta["iso_o25"].predict(raw_o25) + 0.40 * pois_o25

    raw_btts = meta["btts"].predict_proba(
        stack_binary(m["glm_btts"].predict_proba(X_s)[:, 1], m["nn_btts"].predict_proba(X_s)[:, 1], m["lgb_btts"].predict_proba(X)[:, 1])
    )[:, 1]
    prob_btts = 0.60 * meta["iso_btts"].predict(raw_btts) + 0.40 * pois_btts

    exp_corners = 0.30 * m["glm_corners"].predict(X_s) + 0.30 * m["nn_corners"].predict(X_s) + 0.40 * m["lgb_corners"].predict(X)
    prob_over_8_5_corners = 1.0 - poisson.cdf(8, np.clip(exp_corners, 2.0, 20.0))
    prob_over_9_5_corners = 1.0 - poisson.cdf(9, np.clip(exp_corners, 2.0, 20.0))

    exp_yellow = 0.30 * m["glm_yellow"].predict(X_s) + 0.30 * m["nn_yellow"].predict(X_s) + 0.40 * m["lgb_yellow"].predict(X)
    prob_over_3_5_cards = 1.0 - poisson.cdf(3, np.clip(exp_yellow, 0.5, 12.0))

    prob_red = meta["red"].predict_proba(
        stack_binary(m["glm_red"].predict_proba(X_s)[:, 1], m["nn_red"].predict_proba(X_s)[:, 1], m["lgb_red"].predict_proba(X)[:, 1])
    )[:, 1]

    out = pd.DataFrame({
        "id": np.arange(1, len(df) + 1),
        "league": df["league"],
        "gw": df["gw"].fillna(0).astype(int),
        "date": df["date"].dt.strftime("%Y-%m-%d"),
        "time": df["time"].fillna("TBC").astype(str),
        "home": df["home"],
        "away": df["away"],
        "prob_home": np.round(probs_1x2[:, 0], 4),
        "prob_draw": np.round(probs_1x2[:, 1], 4),
        "prob_away": np.round(probs_1x2[:, 2], 4),
        "prob_1X": np.round(probs_1x2[:, 0] + probs_1x2[:, 1], 4),
        "prob_12": np.round(probs_1x2[:, 0] + probs_1x2[:, 2], 4),
        "prob_X2": np.round(probs_1x2[:, 1] + probs_1x2[:, 2], 4),
        "exp_goals_home": np.round(lam_h, 2),
        "exp_goals_away": np.round(lam_a, 2),
        "exp_goals_total": np.round(lam_h + lam_a, 2),
        "prob_over_1_5": np.round(pois_o15, 4),
        "prob_over_2_5": np.round(prob_o25, 4),
        "prob_under_2_5": np.round(1.0 - prob_o25, 4),
        "prob_over_3_5": np.round(pois_o35, 4),
        "prob_btts_yes": np.round(prob_btts, 4),
        "top_3_scorelines": top_scores,
        "exp_corners": np.round(exp_corners, 2),
        "prob_over_8_5_corners": np.round(prob_over_8_5_corners, 4),
        "prob_over_9_5_corners": np.round(prob_over_9_5_corners, 4),
        "exp_yellow_cards": np.round(exp_yellow, 2),
        "prob_over_3_5_cards": np.round(prob_over_3_5_cards, 4),
        "prob_red_card": np.round(prob_red, 4),
    })

    # Attach best recommended option, win probability, surety tier, and stat rationale to every match
    recs = [
        select_best_recommendation(row, float(df.loc[idx, "elo_diff"]))
        for idx, row in out.iterrows()
    ]
    out["rec_code"] = [r[0] for r in recs]
    out["rec_label"] = [r[1] for r in recs]
    out["rec_prob"] = [r[2] for r in recs]
    out["rec_surety"] = [r[3] for r in recs]
    out["rec_reason"] = [r[4] for r in recs]

    out.to_csv(OUTPUT_PRED_PATH, index=False)

    squads_data = {}
    if SQUAD_JSON_PATH.exists():
        squads_data = json.loads(SQUAD_JSON_PATH.read_text(encoding="utf-8"))

    generated_ts = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")
    build_betway_dashboard(out.to_dict(orient="records"), update_logs, squads_data, generated_ts)

    print(f"Saved CSV predictions  -> {OUTPUT_PRED_PATH}")
    print(f"Launching Web Dashboard -> {OUTPUT_HTML_PATH.resolve()}")
    webbrowser.open(OUTPUT_HTML_PATH.resolve().as_uri())


if __name__ == "__main__":
    generate_predictions()