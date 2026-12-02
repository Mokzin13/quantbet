import os
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import poisson
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, mean_absolute_error
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

PROCESSED_DIR = Path("data/processed")
MODEL_DIR = Path("models")
os.makedirs(MODEL_DIR, exist_ok=True)

META_COLS = ["league", "season", "is_current_season", "gw", "date", "time", "home", "away"]
TARGET_COLS = [
    "target_result", "target_home_goals", "target_away_goals", "target_total_goals",
    "target_over_2_5", "target_btts", "target_total_corners", "target_total_yellow",
    "target_has_red",
]


def load_training_matrix():
    df = pd.read_csv(PROCESSED_DIR / "features_training.csv", dtype={"season": str}, low_memory=False)
    df["date"] = pd.to_datetime(df["date"])
    df["league_is_epl"] = (df["league"] == "EPL").astype(float)
    df = df.sort_values(["date", "league", "home"]).reset_index(drop=True)
    feature_cols = [c for c in df.columns if c not in META_COLS + TARGET_COLS]
    return df, feature_cols


def stack_multiclass_features(p_glm: np.ndarray, p_nn: np.ndarray, p_lgb: np.ndarray) -> np.ndarray:
    """Builds log-probability matrix from all 3 model families for Bayesian log-odds pooling."""
    eps = 1e-6
    return np.hstack([
        np.log(np.clip(p_glm, eps, 1.0 - eps)),
        np.log(np.clip(p_nn, eps, 1.0 - eps)),
        np.log(np.clip(p_lgb, eps, 1.0 - eps)),
    ])


def stack_binary_features(p_glm: np.ndarray, p_nn: np.ndarray, p_lgb: np.ndarray) -> np.ndarray:
    """Converts binary probabilities from all 3 model families to log-odds (logits)."""
    eps = 1e-6
    def to_logit(p):
        p_c = np.clip(p, eps, 1.0 - eps)
        return np.log(p_c / (1.0 - p_c)).reshape(-1, 1)
    return np.hstack([to_logit(p_glm), to_logit(p_nn), to_logit(p_lgb)])


def poisson_goal_markets(lam_h: np.ndarray, lam_a: np.ndarray, max_goals: int = 8):
    """Derives Over 2.5 and BTTS probabilities from bivariate Poisson goal distributions."""
    n = len(lam_h)
    over_2_5 = np.zeros(n)
    btts = np.zeros(n)
    goals = np.arange(max_goals + 1)
    for i in range(n):
        pmf_h = poisson.pmf(goals, max(lam_h[i], 0.05))
        pmf_a = poisson.pmf(goals, max(lam_a[i], 0.05))
        grid = np.outer(pmf_h, pmf_a)
        grid /= grid.sum()
        for hg in range(max_goals + 1):
            for ag in range(max_goals + 1):
                if hg + ag >= 3:
                    over_2_5[i] += grid[hg, ag]
                if hg >= 1 and ag >= 1:
                    btts[i] += grid[hg, ag]
    return over_2_5, btts


def build_models(iter_map=None):
    """Instantiates the 3 model pillars: Statistical GLM, Neural Network (MLP), and LightGBM."""
    iter_map = iter_map or {}

    lgb_cls = dict(
        n_estimators=iter_map.get("1x2", 1200),
        learning_rate=0.02,
        num_leaves=15,
        max_depth=4,
        min_child_samples=60,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=2.0,
        reg_lambda=5.0,
        random_state=42,
        verbose=-1,
    )

    nn_cls = dict(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=2.0,               # Strong L2 weight decay to suppress sports noise
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
    )

    nn_reg = dict(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=2.5,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
    )

    models = {
        # Pillar 1: Statistical Generalized Linear Models (L2 covariance regularization)
        "glm_1x2": LogisticRegression(C=0.05, max_iter=1000),
        "glm_hg": PoissonRegressor(alpha=1.0, max_iter=500),
        "glm_ag": PoissonRegressor(alpha=1.0, max_iter=500),
        "glm_o25": LogisticRegression(C=0.05, max_iter=1000),
        "glm_btts": LogisticRegression(C=0.05, max_iter=1000),
        "glm_corners": PoissonRegressor(alpha=1.0, max_iter=500),
        "glm_yellow": PoissonRegressor(alpha=1.0, max_iter=500),
        "glm_red": LogisticRegression(C=0.02, max_iter=1000),

        # Pillar 2: Neural Networks (Multi-Layer Perceptrons on Z-score standardized features)
        "nn_1x2": MLPClassifier(**nn_cls),
        "nn_hg": MLPRegressor(**nn_reg),
        "nn_ag": MLPRegressor(**nn_reg),
        "nn_o25": MLPClassifier(**nn_cls),
        "nn_btts": MLPClassifier(**nn_cls),
        "nn_corners": MLPRegressor(**nn_reg),
        "nn_yellow": MLPRegressor(**nn_reg),
        "nn_red": MLPClassifier(**{**nn_cls, "hidden_layer_sizes": (32, 16), "alpha": 4.0}),

        # Pillar 3: Regularized LightGBM (Gradient Boosted Trees)
        "lgb_1x2": lgb.LGBMClassifier(objective="multiclass", num_class=3, **{**lgb_cls, "n_estimators": iter_map.get("1x2", 1200)}),
        "lgb_hg": lgb.LGBMRegressor(objective="poisson", **{**lgb_cls, "n_estimators": iter_map.get("hg", 1200)}),
        "lgb_ag": lgb.LGBMRegressor(objective="poisson", **{**lgb_cls, "n_estimators": iter_map.get("ag", 1200)}),
        "lgb_o25": lgb.LGBMClassifier(objective="binary", **{**lgb_cls, "n_estimators": iter_map.get("o25", 1200)}),
        "lgb_btts": lgb.LGBMClassifier(objective="binary", **{**lgb_cls, "n_estimators": iter_map.get("btts", 1200)}),
        "lgb_corners": lgb.LGBMRegressor(objective="poisson", **{**lgb_cls, "n_estimators": iter_map.get("corners", 1200)}),
        "lgb_yellow": lgb.LGBMRegressor(objective="poisson", **{**lgb_cls, "n_estimators": iter_map.get("yellow", 1200)}),
        "lgb_red": lgb.LGBMClassifier(
            objective="binary",
            n_estimators=iter_map.get("red", 800),
            learning_rate=0.015,
            num_leaves=7,
            max_depth=3,
            min_child_samples=100,
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.70,
            reg_alpha=5.0,
            reg_lambda=10.0,
            random_state=42,
            verbose=-1,
        ),
    }
    return models


def train_and_evaluate():
    df, feature_cols = load_training_matrix()

    # Date-based chronological split (uses 100% of all 14,699 matches without skipping any season)
    train_mask = df["date"] < "2024-07-01"
    cal_mask = (df["date"] >= "2024-07-01") & (df["date"] < "2026-07-01")
    test_mask = df["date"] >= "2026-07-01"

    X_tr, X_cal, X_te = df.loc[train_mask, feature_cols], df.loc[cal_mask, feature_cols], df.loc[test_mask, feature_cols]
    print(f"Chronological Split -> Train: {len(X_tr)} | Calibration (24/25-25/26): {len(X_cal)} | Holdout Test (26/27): {len(X_te)}\n")

    # Fit Z-score StandardScaler strictly on training data for GLM & Neural Network pillars
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_cal_s = scaler.transform(X_cal)
    X_te_s = scaler.transform(X_te)

    m = build_models()
    best_iters = {}

    # ---------------------------------------------------------
    # 1. 1X2 Match Outcome (GLM + Neural Net + LightGBM -> Bayesian Meta-Learner)
    # ---------------------------------------------------------
    y_tr_1x2 = df.loc[train_mask, "target_result"].astype(int).values
    y_cal_1x2 = df.loc[cal_mask, "target_result"].astype(int).values
    y_te_1x2 = df.loc[test_mask, "target_result"].astype(int).values

    m["glm_1x2"].fit(X_tr_s, y_tr_1x2)
    m["nn_1x2"].fit(X_tr_s, y_tr_1x2)
    m["lgb_1x2"].fit(X_tr, y_tr_1x2, eval_set=[(X_cal, y_cal_1x2)], callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iters["1x2"] = max(m["lgb_1x2"].best_iteration_, 80)

    # Individual pillar test scores for comparison
    p_te_glm = m["glm_1x2"].predict_proba(X_te_s)
    p_te_nn = m["nn_1x2"].predict_proba(X_te_s)
    p_te_lgb = m["lgb_1x2"].predict_proba(X_te)

    # Fit Bayesian log-odds combiner on calibration set
    meta_cal_1x2 = stack_multiclass_features(
        m["glm_1x2"].predict_proba(X_cal_s),
        m["nn_1x2"].predict_proba(X_cal_s),
        m["lgb_1x2"].predict_proba(X_cal),
    )
    meta_1x2 = LogisticRegression(C=0.5, max_iter=500)
    meta_1x2.fit(meta_cal_1x2, y_cal_1x2)

    ens_te_1x2 = meta_1x2.predict_proba(stack_multiclass_features(p_te_glm, p_te_nn, p_te_lgb))
    print(f"[1X2 Pillars]    GLM Acc: {accuracy_score(y_te_1x2, p_te_glm.argmax(1)):.1%} | Neural Net Acc: {accuracy_score(y_te_1x2, p_te_nn.argmax(1)):.1%} | LightGBM Acc: {accuracy_score(y_te_1x2, p_te_lgb.argmax(1)):.1%}")
    print(f"[1X2 Ensemble]   2026/27 Accuracy: {accuracy_score(y_te_1x2, ens_te_1x2.argmax(1)):.1%} | Log-Loss: {log_loss(y_te_1x2, ens_te_1x2):.4f} | Multiclass Brier: {np.mean(np.sum((ens_te_1x2 - np.eye(3)[y_te_1x2]) ** 2, axis=1)):.4f}\n")

    # ---------------------------------------------------------
    # 2. Expected Goals (Poisson GLM + Neural Net + LightGBM) + Over 2.5 & BTTS
    # ---------------------------------------------------------
    y_tr_hg, y_cal_hg = df.loc[train_mask, "target_home_goals"].values, df.loc[cal_mask, "target_home_goals"].values
    y_tr_ag, y_cal_ag = df.loc[train_mask, "target_away_goals"].values, df.loc[cal_mask, "target_away_goals"].values

    m["glm_hg"].fit(X_tr_s, y_tr_hg)
    m["nn_hg"].fit(X_tr_s, y_tr_hg)
    m["lgb_hg"].fit(X_tr, y_tr_hg, eval_set=[(X_cal, y_cal_hg)], callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iters["hg"] = max(m["lgb_hg"].best_iteration_, 80)

    m["glm_ag"].fit(X_tr_s, y_tr_ag)
    m["nn_ag"].fit(X_tr_s, y_tr_ag)
    m["lgb_ag"].fit(X_tr, y_tr_ag, eval_set=[(X_cal, y_cal_ag)], callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iters["ag"] = max(m["lgb_ag"].best_iteration_, 80)

    # Blended expected goals (lambda_H, lambda_A)
    lam_h_te = np.clip(0.30 * m["glm_hg"].predict(X_te_s) + 0.30 * m["nn_hg"].predict(X_te_s) + 0.40 * m["lgb_hg"].predict(X_te), 0.1, 6.0)
    lam_a_te = np.clip(0.30 * m["glm_ag"].predict(X_te_s) + 0.30 * m["nn_ag"].predict(X_te_s) + 0.40 * m["lgb_ag"].predict(X_te), 0.1, 6.0)
    pois_o25_te, pois_btts_te = poisson_goal_markets(lam_h_te, lam_a_te)

    # Over 2.5 & BTTS classifiers (3 pillars + isotonic calibration)
    for key, target_col in [("o25", "target_over_2_5"), ("btts", "target_btts")]:
        y_tr_b = df.loc[train_mask, target_col].astype(int).values
        y_cal_b = df.loc[cal_mask, target_col].astype(int).values

        m[f"glm_{key}"].fit(X_tr_s, y_tr_b)
        m[f"nn_{key}"].fit(X_tr_s, y_tr_b)
        m[f"lgb_{key}"].fit(X_tr, y_tr_b, eval_set=[(X_cal, y_cal_b)], callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iters[key] = max(m[f"lgb_{key}"].best_iteration_, 80)

    meta_cal_o25 = stack_binary_features(
        m["glm_o25"].predict_proba(X_cal_s)[:, 1],
        m["nn_o25"].predict_proba(X_cal_s)[:, 1],
        m["lgb_o25"].predict_proba(X_cal)[:, 1],
    )
    meta_o25 = LogisticRegression(C=0.5)
    meta_o25.fit(meta_cal_o25, df.loc[cal_mask, "target_over_2_5"].astype(int).values)
    iso_o25 = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(meta_o25.predict_proba(meta_cal_o25)[:, 1], df.loc[cal_mask, "target_over_2_5"].values)

    raw_te_o25 = meta_o25.predict_proba(stack_binary_features(
        m["glm_o25"].predict_proba(X_te_s)[:, 1],
        m["nn_o25"].predict_proba(X_te_s)[:, 1],
        m["lgb_o25"].predict_proba(X_te)[:, 1],
    ))[:, 1]
    ens_te_o25 = 0.60 * iso_o25.predict(raw_te_o25) + 0.40 * pois_o25_te

    meta_cal_btts = stack_binary_features(
        m["glm_btts"].predict_proba(X_cal_s)[:, 1],
        m["nn_btts"].predict_proba(X_cal_s)[:, 1],
        m["lgb_btts"].predict_proba(X_cal)[:, 1],
    )
    meta_btts = LogisticRegression(C=0.5)
    meta_btts.fit(meta_cal_btts, df.loc[cal_mask, "target_btts"].astype(int).values)
    iso_btts = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(meta_btts.predict_proba(meta_cal_btts)[:, 1], df.loc[cal_mask, "target_btts"].values)

    raw_te_btts = meta_btts.predict_proba(stack_binary_features(
        m["glm_btts"].predict_proba(X_te_s)[:, 1],
        m["nn_btts"].predict_proba(X_te_s)[:, 1],
        m["lgb_btts"].predict_proba(X_te)[:, 1],
    ))[:, 1]
    ens_te_btts = 0.60 * iso_btts.predict(raw_te_btts) + 0.40 * pois_btts_te

    y_te_o25 = df.loc[test_mask, "target_over_2_5"].astype(int).values
    y_te_btts = df.loc[test_mask, "target_btts"].astype(int).values
    print(f"[Over/Under 2.5] 2026/27 Accuracy: {accuracy_score(y_te_o25, ens_te_o25 >= 0.5):.1%} | Brier Score: {brier_score_loss(y_te_o25, ens_te_o25):.4f}")
    print(f"[BTTS Yes/No]    2026/27 Accuracy: {accuracy_score(y_te_btts, ens_te_btts >= 0.5):.1%} | Brier Score: {brier_score_loss(y_te_btts, ens_te_btts):.4f}")

    # ---------------------------------------------------------
    # 3. Total Corners & Total Yellow Cards (3-Pillar Count Ensemble)
    # ---------------------------------------------------------
    for key, target_col, label in [
        ("corners", "target_total_corners", "Total Corners"),
        ("yellow", "target_total_yellow", "Yellow Cards"),
    ]:
        v_tr = train_mask & df[target_col].notna()
        v_cal = cal_mask & df[target_col].notna()
        v_te = test_mask & df[target_col].notna()

        X_tr_v, X_cal_v, X_te_v = df.loc[v_tr, feature_cols], df.loc[v_cal, feature_cols], df.loc[v_te, feature_cols]
        X_tr_vs, X_cal_vs, X_te_vs = scaler.transform(X_tr_v), scaler.transform(X_cal_v), scaler.transform(X_te_v)
        y_tr_v, y_cal_v, y_te_v = df.loc[v_tr, target_col].values, df.loc[v_cal, target_col].values, df.loc[v_te, target_col].values

        m[f"glm_{key}"].fit(X_tr_vs, y_tr_v)
        m[f"nn_{key}"].fit(X_tr_vs, y_tr_v)
        m[f"lgb_{key}"].fit(X_tr_v, y_tr_v, eval_set=[(X_cal_v, y_cal_v)], callbacks=[lgb.early_stopping(50, verbose=False)])
        best_iters[key] = max(m[f"lgb_{key}"].best_iteration_, 80)

        pred_te = (
            0.30 * m[f"glm_{key}"].predict(X_te_vs)
            + 0.30 * m[f"nn_{key}"].predict(X_te_vs)
            + 0.40 * m[f"lgb_{key}"].predict(X_te_v)
        )
        print(f"[{label:<14}] 2026/27 Mean Abs Error: {mean_absolute_error(y_te_v, pred_te):.2f}")

    # ---------------------------------------------------------
    # 4. Red Card in Match (3-Pillar Rare-Event Ensemble)
    # ---------------------------------------------------------
    y_tr_r = df.loc[train_mask, "target_has_red"].astype(int).values
    y_cal_r = df.loc[cal_mask, "target_has_red"].astype(int).values
    y_te_r = df.loc[test_mask, "target_has_red"].astype(int).values

    m["glm_red"].fit(X_tr_s, y_tr_r)
    m["nn_red"].fit(X_tr_s, y_tr_r)
    m["lgb_red"].fit(X_tr, y_tr_r, eval_set=[(X_cal, y_cal_r)], callbacks=[lgb.early_stopping(50, verbose=False)])
    best_iters["red"] = max(m["lgb_red"].best_iteration_, 60)

    meta_cal_red = stack_binary_features(
        m["glm_red"].predict_proba(X_cal_s)[:, 1],
        m["nn_red"].predict_proba(X_cal_s)[:, 1],
        m["lgb_red"].predict_proba(X_cal)[:, 1],
    )
    meta_red = LogisticRegression(C=0.2)
    meta_red.fit(meta_cal_red, y_cal_r)

    ens_te_red = meta_red.predict_proba(stack_binary_features(
        m["glm_red"].predict_proba(X_te_s)[:, 1],
        m["nn_red"].predict_proba(X_te_s)[:, 1],
        m["lgb_red"].predict_proba(X_te)[:, 1],
    ))[:, 1]
    print(f"[Red Card Prob]  2026/27 Brier Score: {brier_score_loss(y_te_r, ens_te_red):.4f} (Base rate: {y_te_r.mean():.1%})")

    # ---------------------------------------------------------
    # 5. Refit All 3 Model Pillars on 100% of Completed Matches (14,699 rows)
    # ---------------------------------------------------------
    print("\nRefitting GLM + Neural Network + LightGBM on all 14,699 completed matches...")
    full_scaler = StandardScaler()
    X_all = df[feature_cols]
    X_all_s = full_scaler.fit_transform(X_all)

    prod = build_models(best_iters)

    prod["glm_1x2"].fit(X_all_s, df["target_result"].astype(int).values)
    prod["nn_1x2"].fit(X_all_s, df["target_result"].astype(int).values)
    prod["lgb_1x2"].fit(X_all, df["target_result"].astype(int).values)

    prod["glm_hg"].fit(X_all_s, df["target_home_goals"].values)
    prod["nn_hg"].fit(X_all_s, df["target_home_goals"].values)
    prod["lgb_hg"].fit(X_all, df["target_home_goals"].values)

    prod["glm_ag"].fit(X_all_s, df["target_away_goals"].values)
    prod["nn_ag"].fit(X_all_s, df["target_away_goals"].values)
    prod["lgb_ag"].fit(X_all, df["target_away_goals"].values)

    for key, target_col in [("o25", "target_over_2_5"), ("btts", "target_btts"), ("red", "target_has_red")]:
        y_all_b = df[target_col].astype(int).values
        prod[f"glm_{key}"].fit(X_all_s, y_all_b)
        prod[f"nn_{key}"].fit(X_all_s, y_all_b)
        prod[f"lgb_{key}"].fit(X_all, y_all_b)

    for key, target_col in [("corners", "target_total_corners"), ("yellow", "target_total_yellow")]:
        v_all = df[target_col].notna()
        prod[f"glm_{key}"].fit(full_scaler.transform(df.loc[v_all, feature_cols]), df.loc[v_all, target_col].values)
        prod[f"nn_{key}"].fit(full_scaler.transform(df.loc[v_all, feature_cols]), df.loc[v_all, target_col].values)
        prod[f"lgb_{key}"].fit(df.loc[v_all, feature_cols], df.loc[v_all, target_col].values)

    bundle = {
        "feature_cols": feature_cols,
        "scaler": full_scaler,
        "models": prod,
        "meta": {
            "1x2": meta_1x2,
            "o25": meta_o25,
            "iso_o25": iso_o25,
            "btts": meta_btts,
            "iso_btts": iso_btts,
            "red": meta_red,
        },
    }

    out_path = MODEL_DIR / "betting_models.joblib"
    joblib.dump(bundle, out_path)
    print(f"Saved 3-pillar hybrid bundle -> {out_path}")


if __name__ == "__main__":
    train_and_evaluate()