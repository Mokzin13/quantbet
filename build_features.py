from pathlib import Path
import numpy as np
import pandas as pd

PROCESSED_DIR = Path("data/processed")
COMPLETED_PATH = PROCESSED_DIR / "all_matches_combined.csv"
UPCOMING_PATH = PROCESSED_DIR / "upcoming_fixtures_2627.csv"

# Elo & Bayesian smoothing hyperparameters
ELO_BASE = 1500.0
ELO_PROMOTED_PRIOR = 1410.0
ELO_HOME_ADV = 55.0
ELO_K = 20.0
SEASON_REVERSION = 0.25

PRIOR_WEIGHT_STD = 5.0    # Smoothing weight for goals, shots, corners, fouls, yellows
PRIOR_WEIGHT_RARE = 10.0  # Stronger smoothing weight for rare events (red cards)


def load_data():
    completed = pd.read_csv(COMPLETED_PATH)
    upcoming = pd.read_csv(UPCOMING_PATH)
    completed["date"] = pd.to_datetime(completed["date"])
    upcoming["date"] = pd.to_datetime(upcoming["date"])

    num_cols = [
        "ft_home", "ft_away", "ht_home", "ht_away",
        "home_shots", "away_shots", "home_target", "away_target",
        "home_fouls", "away_fouls", "home_corners", "away_corners",
        "home_yellow", "away_yellow", "home_red", "away_red",
    ]
    for col in num_cols:
        completed[col] = pd.to_numeric(completed[col], errors="coerce").astype("float64")

    completed = completed.sort_values(["date", "league", "home"]).reset_index(drop=True)
    upcoming = upcoming.sort_values(["date", "league", "home"]).reset_index(drop=True)
    return completed, upcoming


def compute_elo_and_priors(completed: pd.DataFrame, upcoming: pd.DataFrame):
    """Computes sequential Elo ratings and rolling league baselines with zero leakage."""
    hist_clubs_by_league = {}
    for lg, grp in completed.loc[completed["is_current_season"] == 0].groupby("league"):
        hist_clubs_by_league[lg] = set(grp["home"]) | set(grp["away"])

    elo = {}
    last_season = {}
    league_stats = {}  # Tracks rolling league priors per league

    elo_rows = []
    for idx, row in completed.iterrows():
        lg = row["league"]
        ssn = str(row["season"])
        h, a = row["home"], row["away"]

        # Seasonal mean reversion at start of each new season
        if last_season.get(lg) != ssn:
            for team in list(elo.keys()):
                if team.startswith(f"{lg}::"):
                    elo[team] = ELO_BASE + (1.0 - SEASON_REVERSION) * (elo[team] - ELO_BASE)
            last_season[lg] = ssn

        h_key, a_key = f"{lg}::{h}", f"{lg}::{a}"
        if h_key not in elo:
            elo[h_key] = ELO_BASE if h in hist_clubs_by_league.get(lg, set()) else ELO_PROMOTED_PRIOR
        if a_key not in elo:
            elo[a_key] = ELO_BASE if a in hist_clubs_by_league.get(lg, set()) else ELO_PROMOTED_PRIOR

        h_elo, a_elo = elo[h_key], elo[a_key]
        exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + ELO_HOME_ADV)) / 400.0))

        # League baseline priors before this match
        st = league_stats.setdefault(lg, {
            "n": 0, "hg": 1.50, "ag": 1.15, "hs": 13.0, "as": 10.5,
            "hst": 4.6, "ast": 3.7, "hc": 5.6, "ac": 4.5,
            "hf": 11.5, "af": 12.0, "hy": 1.7, "ay": 2.0,
            "hr": 0.08, "ar": 0.10, "ppg": 1.37,
        })

        elo_rows.append({
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": (h_elo + ELO_HOME_ADV) - a_elo,
            "elo_win_prob_home": exp_h,
            "lg_prior_hg": st["hg"],
            "lg_prior_ag": st["ag"],
            "lg_prior_goals": 0.5 * (st["hg"] + st["ag"]),
            "lg_prior_shots": 0.5 * (st["hs"] + st["as"]),
            "lg_prior_sot": 0.5 * (st["hst"] + st["ast"]),
            "lg_prior_corners": 0.5 * (st["hc"] + st["ac"]),
            "lg_prior_fouls": 0.5 * (st["hf"] + st["af"]),
            "lg_prior_yellow": 0.5 * (st["hy"] + st["ay"]),
            "lg_prior_red": 0.5 * (st["hr"] + st["ar"]),
            "lg_prior_ppg": st["ppg"],
        })

        # Update Elo after match result
        if pd.notna(row["ft_home"]) and pd.notna(row["ft_away"]):
            if row["ft_home"] > row["ft_away"]:
                actual_h = 1.0
            elif row["ft_home"] == row["ft_away"]:
                actual_h = 0.5
            else:
                actual_h = 0.0

            goal_diff = abs(row["ft_home"] - row["ft_away"])
            mov_mult = np.log(goal_diff + 1.0) * (2.2 / ((abs(h_elo - a_elo) * 0.001) + 2.2))
            delta = ELO_K * max(1.0, mov_mult) * (actual_h - exp_h)
            elo[h_key] = h_elo + delta
            elo[a_key] = a_elo - delta

            # Exponential moving average update for league priors (alpha = 0.005)
            alpha = 0.005
            pairs = [
                ("hg", row["ft_home"]), ("ag", row["ft_away"]),
                ("hs", row["home_shots"]), ("as", row["away_shots"]),
                ("hst", row["home_target"]), ("ast", row["away_target"]),
                ("hc", row["home_corners"]), ("ac", row["away_corners"]),
                ("hf", row["home_fouls"]), ("af", row["away_fouls"]),
                ("hy", row["home_yellow"]), ("ay", row["away_yellow"]),
                ("hr", row["home_red"]), ("ar", row["away_red"]),
            ]
            for key, val in pairs:
                if pd.notna(val):
                    st[key] = (1.0 - alpha) * st[key] + alpha * float(val)

    elo_df = pd.DataFrame(elo_rows)

    # Project latest Elo & league priors onto upcoming fixtures
    up_rows = []
    for _, row in upcoming.iterrows():
        lg = row["league"]
        h, a = row["home"], row["away"]
        h_elo = elo.get(f"{lg}::{h}", ELO_PROMOTED_PRIOR)
        a_elo = elo.get(f"{lg}::{a}", ELO_PROMOTED_PRIOR)
        exp_h = 1.0 / (1.0 + 10.0 ** ((a_elo - (h_elo + ELO_HOME_ADV)) / 400.0))
        st = league_stats[lg]
        up_rows.append({
            "home_elo": h_elo,
            "away_elo": a_elo,
            "elo_diff": (h_elo + ELO_HOME_ADV) - a_elo,
            "elo_win_prob_home": exp_h,
            "lg_prior_hg": st["hg"],
            "lg_prior_ag": st["ag"],
            "lg_prior_goals": 0.5 * (st["hg"] + st["ag"]),
            "lg_prior_shots": 0.5 * (st["hs"] + st["as"]),
            "lg_prior_sot": 0.5 * (st["hst"] + st["ast"]),
            "lg_prior_corners": 0.5 * (st["hc"] + st["ac"]),
            "lg_prior_fouls": 0.5 * (st["hf"] + st["af"]),
            "lg_prior_yellow": 0.5 * (st["hy"] + st["ay"]),
            "lg_prior_red": 0.5 * (st["hr"] + st["ar"]),
            "lg_prior_ppg": st["ppg"],
        })

    return elo_df, pd.DataFrame(up_rows)


def build_team_rolling_features(completed: pd.DataFrame, priors_df: pd.DataFrame):
    """Builds team-level rolling means, standard deviations, and current snapshots."""
    df = pd.concat([completed.reset_index(drop=True), priors_df.reset_index(drop=True)], axis=1)
    df["match_idx"] = np.arange(len(df))

    # Long format: 2 rows per match (one per team)
    home_view = pd.DataFrame({
        "match_idx": df["match_idx"],
        "league": df["league"],
        "date": df["date"],
        "team": df["home"],
        "is_home": 1,
        "gf": df["ft_home"],
        "ga": df["ft_away"],
        "sf": df["home_shots"],
        "sa": df["away_shots"],
        "sotf": df["home_target"],
        "sota": df["away_target"],
        "cf": df["home_corners"],
        "ca": df["away_corners"],
        "ff": df["home_fouls"],
        "fa": df["away_fouls"],
        "yf": df["home_yellow"],
        "ya": df["away_yellow"],
        "rf": df["home_red"],
        "ra": df["away_red"],
        "pts": np.where(df["ft_home"] > df["ft_away"], 3.0, np.where(df["ft_home"] == df["ft_away"], 1.0, 0.0)),
        "prior_goals": df["lg_prior_goals"],
        "prior_venue_gf": df["lg_prior_hg"],
        "prior_venue_ga": df["lg_prior_ag"],
        "prior_shots": df["lg_prior_shots"],
        "prior_sot": df["lg_prior_sot"],
        "prior_corners": df["lg_prior_corners"],
        "prior_fouls": df["lg_prior_fouls"],
        "prior_yellow": df["lg_prior_yellow"],
        "prior_red": df["lg_prior_red"],
        "prior_ppg": df["lg_prior_ppg"],
    })

    away_view = pd.DataFrame({
        "match_idx": df["match_idx"],
        "league": df["league"],
        "date": df["date"],
        "team": df["away"],
        "is_home": 0,
        "gf": df["ft_away"],
        "ga": df["ft_home"],
        "sf": df["away_shots"],
        "sa": df["home_shots"],
        "sotf": df["away_target"],
        "sota": df["home_target"],
        "cf": df["away_corners"],
        "ca": df["home_corners"],
        "ff": df["away_fouls"],
        "fa": df["home_fouls"],
        "yf": df["away_yellow"],
        "ya": df["home_yellow"],
        "rf": df["away_red"],
        "ra": df["home_red"],
        "pts": np.where(df["ft_away"] > df["ft_home"], 3.0, np.where(df["ft_away"] == df["ft_home"], 1.0, 0.0)),
        "prior_goals": df["lg_prior_goals"],
        "prior_venue_gf": df["lg_prior_ag"],
        "prior_venue_ga": df["lg_prior_hg"],
        "prior_shots": df["lg_prior_shots"],
        "prior_sot": df["lg_prior_sot"],
        "prior_corners": df["lg_prior_corners"],
        "prior_fouls": df["lg_prior_fouls"],
        "prior_yellow": df["lg_prior_yellow"],
        "prior_red": df["lg_prior_red"],
        "prior_ppg": df["lg_prior_ppg"],
    })

    long_df = pd.concat([home_view, away_view], ignore_index=True)
    long_df = long_df.sort_values(["league", "team", "date", "match_idx"]).reset_index(drop=True)

    metrics = [
        ("gf", "prior_goals", PRIOR_WEIGHT_STD),
        ("ga", "prior_goals", PRIOR_WEIGHT_STD),
        ("sf", "prior_shots", PRIOR_WEIGHT_STD),
        ("sa", "prior_shots", PRIOR_WEIGHT_STD),
        ("sotf", "prior_sot", PRIOR_WEIGHT_STD),
        ("sota", "prior_sot", PRIOR_WEIGHT_STD),
        ("cf", "prior_corners", PRIOR_WEIGHT_STD),
        ("ca", "prior_corners", PRIOR_WEIGHT_STD),
        ("ff", "prior_fouls", PRIOR_WEIGHT_STD),
        ("yf", "prior_yellow", PRIOR_WEIGHT_STD),
        ("ya", "prior_yellow", PRIOR_WEIGHT_STD),
        ("rf", "prior_red", PRIOR_WEIGHT_RARE),
        ("pts", "prior_ppg", PRIOR_WEIGHT_STD),
    ]

    grp = long_df.groupby(["league", "team"], group_keys=False)

    # Rest days since previous match
    prev_date = grp["date"].shift(1)
    long_df["rest_days"] = (long_df["date"] - prev_date).dt.days.fillna(7.0).clip(upper=14.0)

    # Pre-match rolling stats (shifted by 1 so current match never leaks)
    for col, prior_col, k_weight in metrics:
        shifted = grp[col].shift(1)
        for win in (5, 15):
            roll_sum = shifted.groupby([long_df["league"], long_df["team"]]).transform(
                lambda s: s.rolling(win, min_periods=1).sum()
            )
            roll_cnt = shifted.groupby([long_df["league"], long_df["team"]]).transform(
                lambda s: s.rolling(win, min_periods=1).count()
            )
            # Bayesian smoothed mean
            long_df[f"{col}_r{win}"] = (roll_sum.fillna(0.0) + k_weight * long_df[prior_col]) / (roll_cnt + k_weight)

        # Rolling 10-match standard deviation (volatility) for key markets
        if col in ("gf", "ga", "cf", "yf"):
            roll_std = shifted.groupby([long_df["league"], long_df["team"]]).transform(
                lambda s: s.rolling(10, min_periods=2).std()
            )
            default_std = 1.15 if col in ("gf", "ga") else (2.4 if col == "cf" else 1.25)
            long_df[f"{col}_std10"] = roll_std.fillna(default_std)

    # Venue-specific rolling 10-match attack & defense (Home-only / Away-only)
    v_grp = long_df.groupby(["league", "team", "is_home"], group_keys=False)
    for col, prior_col in [("gf", "prior_venue_gf"), ("ga", "prior_venue_ga")]:
        v_shifted = v_grp[col].shift(1)
        v_sum = v_shifted.groupby([long_df["league"], long_df["team"], long_df["is_home"]]).transform(
            lambda s: s.rolling(10, min_periods=1).sum()
        )
        v_cnt = v_shifted.groupby([long_df["league"], long_df["team"], long_df["is_home"]]).transform(
            lambda s: s.rolling(10, min_periods=1).count()
        )
        long_df[f"{col}_venue_r10"] = (v_sum.fillna(0.0) + PRIOR_WEIGHT_STD * long_df[prior_col]) / (v_cnt + PRIOR_WEIGHT_STD)

    # Shot conversion & accuracy ratios
    long_df["shot_acc_r5"] = long_df["sotf_r5"] / long_df["sf_r5"].clip(lower=1.0)
    long_df["goal_conv_r5"] = long_df["gf_r5"] / long_df["sotf_r5"].clip(lower=0.5)

    # Extract latest post-match state per (league, team) for upcoming fixtures
    latest_snapshots = {}
    for (lg, team), t_df in long_df.groupby(["league", "team"]):
        last = t_df.iloc[-1]
        snap = {"last_date": last["date"]}
        # Recompute unshifted rolling window including the latest completed match
        for col, prior_col, k_weight in metrics:
            for win in (5, 15):
                tail = t_df[col].dropna().tail(win)
                snap[f"{col}_r{win}"] = (tail.sum() + k_weight * last[prior_col]) / (len(tail) + k_weight)
            if col in ("gf", "ga", "cf", "yf"):
                tail10 = t_df[col].dropna().tail(10)
                default_std = 1.15 if col in ("gf", "ga") else (2.4 if col == "cf" else 1.25)
                snap[f"{col}_std10"] = float(tail10.std()) if len(tail10) >= 2 else default_std

        for venue_flag, venue_name in [(1, "home"), (0, "away")]:
            vt = t_df.loc[t_df["is_home"] == venue_flag]
            for col, prior_key in [("gf", "prior_venue_gf"), ("ga", "prior_venue_ga")]:
                tail_v = vt[col].dropna().tail(10)
                p_val = last[prior_key] if len(vt) > 0 else last["prior_goals"]
                snap[f"{col}_{venue_name}_r10"] = (tail_v.sum() + PRIOR_WEIGHT_STD * p_val) / (len(tail_v) + PRIOR_WEIGHT_STD)

        snap["shot_acc_r5"] = snap["sotf_r5"] / max(snap["sf_r5"], 1.0)
        snap["goal_conv_r5"] = snap["gf_r5"] / max(snap["sotf_r5"], 0.5)
        latest_snapshots[(lg, team)] = snap

    return long_df, latest_snapshots


def add_h2h_and_referee(completed: pd.DataFrame, upcoming: pd.DataFrame):
    """Computes strictly pre-match head-to-head and referee card tendencies."""
    h2h_history = {}
    ref_history = {}

    def get_h2h_feats(lg, h, a):
        pair = tuple(sorted([h, a]))
        past = h2h_history.get((lg, pair), [])[-5:]
        if not past:
            return 0.45, 2.60, 3.80
        h_wins = sum(1 for r in past if r["winner"] == h)
        avg_goals = np.mean([r["goals"] for r in past])
        avg_cards = np.mean([r["cards"] for r in past])
        # Shrink toward neutral prior when fewer than 5 H2H games exist
        w = len(past)
        return (
            (w * (h_wins / w) + 2.0 * 0.45) / (w + 2.0),
            (w * avg_goals + 2.0 * 2.60) / (w + 2.0),
            (w * avg_cards + 2.0 * 3.80) / (w + 2.0),
        )

    def get_ref_feats(lg, ref):
        if pd.isna(ref) or str(ref).strip() == "":
            return 3.70, 0.18
        past = ref_history.get((lg, str(ref).strip()), [])[-30:]
        if not past:
            return 3.70, 0.18
        w = len(past)
        return (
            (w * np.mean([r["yellow"] for r in past]) + 5.0 * 3.70) / (w + 5.0),
            (w * np.mean([r["red"] for r in past]) + 10.0 * 0.18) / (w + 10.0),
        )

    comp_rows = []
    for _, row in completed.iterrows():
        lg, h, a, ref = row["league"], row["home"], row["away"], row["referee"]
        h2h_hw, h2h_g, h2h_c = get_h2h_feats(lg, h, a)
        ref_y, ref_r = get_ref_feats(lg, ref)
        comp_rows.append({
            "h2h_home_win_rate": h2h_hw,
            "h2h_avg_goals": h2h_g,
            "h2h_avg_cards": h2h_c,
            "ref_avg_yellow": ref_y,
            "ref_avg_red": ref_r,
        })

        # Update histories after match
        if pd.notna(row["ft_home"]) and pd.notna(row["ft_away"]):
            pair = tuple(sorted([h, a]))
            winner = h if row["ft_home"] > row["ft_away"] else (a if row["ft_away"] > row["ft_home"] else "Draw")
            tot_g = float(row["ft_home"] + row["ft_away"])
            tot_c = float(np.nan_to_num(row["home_yellow"]) + np.nan_to_num(row["away_yellow"]))
            h2h_history.setdefault((lg, pair), []).append({"winner": winner, "goals": tot_g, "cards": tot_c})

            if pd.notna(ref) and str(ref).strip() != "":
                tot_r = float(np.nan_to_num(row["home_red"]) + np.nan_to_num(row["away_red"]))
                ref_history.setdefault((lg, str(ref).strip()), []).append({"yellow": tot_c, "red": tot_r})

    up_rows = []
    for _, row in upcoming.iterrows():
        lg, h, a, ref = row["league"], row["home"], row["away"], row["referee"]
        h2h_hw, h2h_g, h2h_c = get_h2h_feats(lg, h, a)
        ref_y, ref_r = get_ref_feats(lg, ref)
        up_rows.append({
            "h2h_home_win_rate": h2h_hw,
            "h2h_avg_goals": h2h_g,
            "h2h_avg_cards": h2h_c,
            "ref_avg_yellow": ref_y,
            "ref_avg_red": ref_r,
        })

    return pd.DataFrame(comp_rows), pd.DataFrame(up_rows)


def assemble_feature_table(base_df, elo_df, team_feats_df, ctx_df, is_training: bool):
    out = pd.concat([
        base_df[["league", "season", "is_current_season", "gw", "date", "time", "home", "away"]].reset_index(drop=True),
        elo_df.reset_index(drop=True),
        team_feats_df.reset_index(drop=True),
        ctx_df.reset_index(drop=True),
    ], axis=1)

    # Analytical Poisson attack/defense multipliers & expected goals (lambda)
    out["home_attack_str"] = out["home_gf_venue_r10"] / out["lg_prior_hg"].clip(lower=0.5)
    out["home_defense_str"] = out["home_ga_venue_r10"] / out["lg_prior_ag"].clip(lower=0.5)
    out["away_attack_str"] = out["away_gf_venue_r10"] / out["lg_prior_ag"].clip(lower=0.5)
    out["away_defense_str"] = out["away_ga_venue_r10"] / out["lg_prior_hg"].clip(lower=0.5)

    out["poisson_lambda_home"] = out["home_attack_str"] * out["away_defense_str"] * out["lg_prior_hg"]
    out["poisson_lambda_away"] = out["away_attack_str"] * out["home_defense_str"] * out["lg_prior_ag"]
    out["poisson_total_goals"] = out["poisson_lambda_home"] + out["poisson_lambda_away"]

    # Relative form & pressure differentials
    out["ppg_diff_r5"] = out["home_pts_r5"] - out["away_pts_r5"]
    out["ppg_diff_r15"] = out["home_pts_r15"] - out["away_pts_r15"]
    out["sot_diff_r5"] = (out["home_sotf_r5"] - out["home_sota_r5"]) - (out["away_sotf_r5"] - out["away_sota_r5"])
    out["expected_corners_total"] = 0.5 * (
        (out["home_cf_r5"] + out["away_ca_r5"]) + (out["away_cf_r5"] + out["home_ca_r5"])
    )
    out["expected_yellow_total"] = 0.5 * (
        (out["home_yf_r5"] + out["away_ya_r5"]) + (out["away_yf_r5"] + out["home_ya_r5"])
    )
    out["expected_red_prob"] = 1.0 - np.exp(-(out["home_rf_r15"] + out["away_rf_r15"]))
    out["rest_diff"] = out["home_rest_days"] - out["away_rest_days"]

    # Drop helper prior columns
    drop_priors = [c for c in out.columns if c.startswith("lg_prior_")]
    out = out.drop(columns=drop_priors)

    if is_training:
        out["target_result"] = np.where(
            base_df["ft_home"] > base_df["ft_away"], 0,
            np.where(base_df["ft_home"] == base_df["ft_away"], 1, 2)
        )
        out["target_home_goals"] = base_df["ft_home"]
        out["target_away_goals"] = base_df["ft_away"]
        out["target_total_goals"] = base_df["ft_home"] + base_df["ft_away"]
        out["target_over_2_5"] = (out["target_total_goals"] >= 3).astype(int)
        out["target_btts"] = ((base_df["ft_home"] >= 1) & (base_df["ft_away"] >= 1)).astype(int)
        out["target_total_corners"] = base_df["home_corners"] + base_df["away_corners"]
        out["target_total_yellow"] = base_df["home_yellow"] + base_df["away_yellow"]
        out["target_has_red"] = ((base_df["home_red"].fillna(0) + base_df["away_red"].fillna(0)) >= 1).astype(int)

    return out


# Execute full feature engineering pipeline
completed, upcoming = load_data()
elo_comp, elo_up = compute_elo_and_priors(completed, upcoming)
long_df, latest_snaps = build_team_rolling_features(completed, elo_comp)
ctx_comp, ctx_up = add_h2h_and_referee(completed, upcoming)

# Pivot home/away team rolling features back to match rows
feat_cols = [
    "rest_days", "gf_r5", "gf_r15", "ga_r5", "ga_r15",
    "sf_r5", "sf_r15", "sa_r5", "sa_r15", "sotf_r5", "sotf_r15", "sota_r5", "sota_r15",
    "cf_r5", "cf_r15", "ca_r5", "ca_r15", "ff_r5", "ff_r15",
    "yf_r5", "yf_r15", "ya_r5", "ya_r15", "rf_r5", "rf_r15",
    "pts_r5", "pts_r15", "gf_std10", "ga_std10", "cf_std10", "yf_std10",
    "gf_venue_r10", "ga_venue_r10", "shot_acc_r5", "goal_conv_r5",
]

home_feats = long_df.loc[long_df["is_home"] == 1].sort_values("match_idx")[feat_cols].add_prefix("home_").reset_index(drop=True)
away_feats = long_df.loc[long_df["is_home"] == 0].sort_values("match_idx")[feat_cols].add_prefix("away_").reset_index(drop=True)
comp_team_feats = pd.concat([home_feats, away_feats], axis=1)

# Map latest team snapshots onto upcoming 2026/27 fixtures
up_team_rows = []
for _, row in upcoming.iterrows():
    lg, h, a, dt = row["league"], row["home"], row["away"], row["date"]
    hs = latest_snaps[(lg, h)]
    as_ = latest_snaps[(lg, a)]
    r = {}
    r["home_rest_days"] = float(np.clip((dt - hs["last_date"]).days, 1, 14))
    r["away_rest_days"] = float(np.clip((dt - as_["last_date"]).days, 1, 14))
    for c in feat_cols:
        if c == "rest_days":
            continue
        if c == "gf_venue_r10":
            r["home_gf_venue_r10"] = hs["gf_home_r10"]
            r["away_gf_venue_r10"] = as_["gf_away_r10"]
        elif c == "ga_venue_r10":
            r["home_ga_venue_r10"] = hs["ga_home_r10"]
            r["away_ga_venue_r10"] = as_["ga_away_r10"]
        else:
            r[f"home_{c}"] = hs[c]
            r[f"away_{c}"] = as_[c]
    up_team_rows.append(r)

up_team_feats = pd.DataFrame(up_team_rows)

train_df = assemble_feature_table(completed, elo_comp, comp_team_feats, ctx_comp, is_training=True)
upcoming_df = assemble_feature_table(upcoming, elo_up, up_team_feats, ctx_up, is_training=False)

train_df.to_csv(PROCESSED_DIR / "features_training.csv", index=False)
upcoming_df.to_csv(PROCESSED_DIR / "features_upcoming.csv", index=False)

feature_cols = [c for c in upcoming_df.columns if c not in ["league", "season", "is_current_season", "gw", "date", "time", "home", "away"]]
null_train = int(train_df[feature_cols].isna().sum().sum())
null_up = int(upcoming_df[feature_cols].isna().sum().sum())

print("=== Feature Engineering Complete ===")
print(f"Engineered features per match: {len(feature_cols)}")
print(f"Training matrix shape:         {train_df.shape} -> data/processed/features_training.csv")
print(f"Upcoming matrix shape:         {upcoming_df.shape} -> data/processed/features_upcoming.csv")
print(f"Missing feature values:        train={null_train}, upcoming={null_up}")