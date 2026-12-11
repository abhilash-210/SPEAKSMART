from typing import Any, Dict, List
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import statsmodels.api as sm
import statsmodels.formula.api as smf

from app.config import BARS_DIMENSIONS, STUDY_GROUPS


def _compute_icc_2_1(y_human: np.ndarray, y_ai: np.ndarray) -> float:
    """Two-way random effects, single-measure absolute agreement ICC(2,1)."""
    n = len(y_human)
    if n < 2:
        return 0.0
    ratings = np.column_stack([y_human, y_ai]).astype(np.float64)
    k = 2
    grand_mean = np.mean(ratings)
    row_means = np.mean(ratings, axis=1)
    col_means = np.mean(ratings, axis=0)

    ss_total = np.sum((ratings - grand_mean) ** 2)
    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_err = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1)) if n > 1 else 0.0

    denom = ms_rows + (k - 1) * ms_err + (k * (ms_cols - ms_err) / n)
    if abs(denom) < 1e-9:
        return 1.0 if np.allclose(y_human, y_ai) else 0.0
    return float(np.clip((ms_rows - ms_err) / denom, -1.0, 1.0))


def compute_human_ai_agreement(ratings_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Gap 2 Solution: Compute MAE, RMSE, R², Spearman rho, ICC(2,1),
    and Bland-Altman bias & 95% limits of agreement between blinded human raters and AI.
    """
    if not ratings_rows:
        return {
            "total_paired_ratings": 0,
            "dimensions": {},
            "note": "No blinded human ratings submitted yet. Use the Blinded Human Validation tab to add ratings.",
        }

    dim_metrics: Dict[str, Any] = {}
    for dim in BARS_DIMENSIONS:
        y_h, y_a = [], []
        for row in ratings_rows:
            hs = row.get("human_scores", {})
            ais = row.get("ai_scores", {})
            if dim in hs and dim in ais:
                y_h.append(float(hs[dim]))
                y_a.append(float(ais[dim]))

        if not y_h:
            continue

        yh = np.array(y_h, dtype=np.float64)
        ya = np.array(y_a, dtype=np.float64)
        mae = float(mean_absolute_error(yh, ya))
        rmse = float(np.sqrt(mean_squared_error(yh, ya)))
        r2 = float(r2_score(yh, ya)) if len(yh) >= 2 and np.std(yh) > 1e-9 else None

        if len(yh) >= 2 and np.std(yh) > 1e-9 and np.std(ya) > 1e-9:
            rho, p_val = spearmanr(yh, ya)
            rho = float(rho) if not np.isnan(rho) else None
            p_val = float(p_val) if not np.isnan(p_val) else None
        else:
            rho, p_val = None, None

        icc = _compute_icc_2_1(yh, ya) if len(yh) >= 2 else None

        diffs = ya - yh  # AI minus Human
        mean_bias = float(np.mean(diffs))
        sd_diff = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else 0.0
        loa_upper = mean_bias + 1.96 * sd_diff
        loa_lower = mean_bias - 1.96 * sd_diff

        dim_metrics[dim] = {
            "n_pairs": len(yh),
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 3) if r2 is not None else None,
            "spearman_rho": round(rho, 3) if rho is not None else None,
            "spearman_p": round(p_val, 4) if p_val is not None else None,
            "icc_2_1": round(icc, 3) if icc is not None else None,
            "bland_altman_bias": round(mean_bias, 3),
            "bland_altman_loa_lower": round(loa_lower, 3),
            "bland_altman_loa_upper": round(loa_upper, 3),
        }

    return {
        "total_paired_ratings": len(ratings_rows),
        "dimensions": dim_metrics,
        "note": "Computed live from blinded independent human ratings vs. SPEAKSMART XGBoost predictions.",
    }


def compute_itt_pilot_summary(
    participants: List[Dict[str, Any]], sessions: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Gap 1 & Gap 3 Solution:
    - Transparent Intention-to-Treat (ITT) participant flow (never excludes failed/withdrawn cases)
    - Group-wise baseline vs. post-test means across practiced and unfamiliar topics
    - Baseline-adjusted ANCOVA when sufficient paired pre+post records exist across >= 2 groups
    """
    group_flow: Dict[str, Dict[str, Any]] = {
        g: {
            "enrolled": 0,
            "withdrawn": 0,
            "completed_sessions": 0,
            "failed_sessions": 0,
            "pretest_mean": None,
            "posttest_mean": None,
            "pre_to_post_gain": None,
            "practiced_post_mean": None,
            "unfamiliar_post_mean": None,
        }
        for g in STUDY_GROUPS
    }

    for p in participants:
        g = p.get("study_group", "full_speaksmart")
        if g not in group_flow:
            continue
        group_flow[g]["enrolled"] += 1
        if p.get("status") == "withdrawn":
            group_flow[g]["withdrawn"] += 1

    # Gather pre/post Overall Ratings per participant
    pre_scores: Dict[str, List[float]] = {g: [] for g in STUDY_GROUPS}
    post_scores: Dict[str, List[float]] = {g: [] for g in STUDY_GROUPS}
    practiced_post: Dict[str, List[float]] = {g: [] for g in STUDY_GROUPS}
    unfamiliar_post: Dict[str, List[float]] = {g: [] for g in STUDY_GROUPS}

    participant_pre: Dict[str, float] = {}
    participant_post: Dict[str, Dict[str, Any]] = {}

    for s in sessions:
        g = s.get("study_group", "full_speaksmart")
        if g not in group_flow:
            continue
        if s.get("status") == "completed":
            group_flow[g]["completed_sessions"] += 1
            overall = s.get("scores", {}).get("Overall Rating")
            if overall is not None:
                overall = float(overall)
                pid = s["participant_id"]
                phase = s.get("session_phase", "practice")
                ttype = s.get("topic_type", "practiced")
                if phase == "pretest":
                    pre_scores[g].append(overall)
                    participant_pre[pid] = overall
                elif phase == "posttest":
                    post_scores[g].append(overall)
                    participant_post[pid] = {"post": overall, "group": g}
                    if ttype == "practiced":
                        practiced_post[g].append(overall)
                    else:
                        unfamiliar_post[g].append(overall)
        else:
            group_flow[g]["failed_sessions"] += 1

    for g in STUDY_GROUPS:
        if pre_scores[g]:
            group_flow[g]["pretest_mean"] = round(float(np.mean(pre_scores[g])), 2)
        if post_scores[g]:
            group_flow[g]["posttest_mean"] = round(float(np.mean(post_scores[g])), 2)
        if group_flow[g]["pretest_mean"] is not None and group_flow[g]["posttest_mean"] is not None:
            group_flow[g]["pre_to_post_gain"] = round(
                group_flow[g]["posttest_mean"] - group_flow[g]["pretest_mean"], 2
            )
        if practiced_post[g]:
            group_flow[g]["practiced_post_mean"] = round(float(np.mean(practiced_post[g])), 2)
        if unfamiliar_post[g]:
            group_flow[g]["unfamiliar_post_mean"] = round(float(np.mean(unfamiliar_post[g])), 2)

    # Baseline-adjusted ANCOVA (posttest ~ pretest + C(study_group))
    paired_rows = []
    for pid, pre_val in participant_pre.items():
        if pid in participant_post:
            paired_rows.append(
                {
                    "participant_id": pid,
                    "pretest": pre_val,
                    "posttest": participant_post[pid]["post"],
                    "study_group": participant_post[pid]["group"],
                }
            )

    ancova_summary: Dict[str, Any] = {
        "available": False,
        "paired_participants": len(paired_rows),
        "message": "Record at least 6 paired pre-test & post-test participants across 2+ study groups to run baseline-adjusted ANCOVA.",
    }

    if len(paired_rows) >= 6:
        df = pd.DataFrame(paired_rows)
        if df["study_group"].nunique() >= 2:
            try:
                model = smf.ols("posttest ~ pretest + C(study_group)", data=df).fit()
                table = sm.stats.anova_lm(model, typ=2)
                f_val = float(table.loc["C(study_group)", "F"])
                p_val = float(table.loc["C(study_group)", "PR(>F)"])
                ancova_summary = {
                    "available": True,
                    "paired_participants": len(paired_rows),
                    "group_f_stat": round(f_val, 3) if not np.isnan(f_val) else None,
                    "group_p_value": round(p_val, 4) if not np.isnan(p_val) else None,
                    "r_squared": round(float(model.rsquared), 3),
                    "message": "Baseline-adjusted ANCOVA completed on ITT paired sample.",
                }
            except Exception as exc:
                ancova_summary["message"] = f"ANCOVA pending more variance across groups ({exc})."

    total_enrolled = len(participants)
    total_withdrawn = sum(g["withdrawn"] for g in group_flow.values())
    total_completed = sum(g["completed_sessions"] for g in group_flow.values())
    total_failed_validations = sum(
        1 for s in sessions if s.get("status") == "failed_validation"
    )
    attrition_rate = round(100.0 * total_withdrawn / total_enrolled, 1) if total_enrolled > 0 else 0.0

    return {
        "total_randomized_participants": total_enrolled,
        "total_logged_sessions": len(sessions),
        "total_completed_sessions": total_completed,
        "total_failed_validations": total_failed_validations,
        "total_withdrawn_participants": total_withdrawn,
        "attrition_rate": attrition_rate,
        "itt_policy": "All randomized participants and upload outcomes (completed, failed, withdrawn) are retained transparently.",
        "groups": group_flow,
        "ancova": ancova_summary,
    }
