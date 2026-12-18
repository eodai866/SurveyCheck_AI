
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest

from data_validator import validate_dataset


# ==================================================
# SurveyCheck AI
# Machine Learning Anomaly Detection Engine
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

RANDOM_STATE = 42

MIN_GROUP_SIZE = 30

AI_COLUMNS = [
    "Row_Number",
    "Respondent_ID",
    "Customer_Group",
    "Anomaly_Score",
    "Review_Priority",
    "Potential_Indicators",
    "Recommendation"
]


def detect_anomalies(
    data,
    contamination=0.05
):

    if not 0 < contamination <= 0.5:
        raise ValueError(
            "Contamination must be between 0 and 0.5."
        )

    df = data.copy().reset_index(drop=True)

    # Identify definite questionnaire errors
    validation_issues = validate_dataset(df)

    high_error_rows = set(
        validation_issues.loc[
            validation_issues["Severity"] == "High",
            "Row_Number"
        ]
    )

    # Convert required variables to numeric
    variables = [
        "Customer",
        "Satisfaction",
        "Service_Quality",
        "Value_for_Money",
        "Recommend",
        "Interview_Duration"
    ]

    numeric = df[variables].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Exclude records containing definite
    # questionnaire validation errors
    eligible = pd.Series(
        [
            i + 1 not in high_error_rows
            for i in df.index
        ],
        index=df.index
    )

    eligible &= (
        numeric["Interview_Duration"].notna()
        & np.isfinite(
            numeric["Interview_Duration"]
        )
        & (
            numeric["Interview_Duration"] > 0
        )
    )

    anomalies = []

    group_summary = []

    # Analyze customers and non-customers
    # separately to respect skip logic
    for group_code, group_name in [
        (1, "Current Customer"),
        (2, "Non-Customer")
    ]:

        group_mask = (
            eligible
            & (numeric["Customer"] == group_code)
        )

        group = numeric.loc[group_mask].copy()

        # ------------------------------------------
        # Feature engineering
        # ------------------------------------------

        features = pd.DataFrame(
            index=group.index
        )

        features["Log_Duration"] = np.log1p(
            group["Interview_Duration"]
        )

        if group_code == 1:

            ratings = [
                "Satisfaction",
                "Service_Quality",
                "Value_for_Money"
            ]

            for variable in ratings:

                features[variable] = (
                    group[variable]
                )

            features["Recommend"] = (
                group["Recommend"]
            )

            features["Rating_Variation"] = (
                group[ratings].std(
                    axis=1,
                    ddof=0
                )
            )

            # Normalize satisfaction and
            # recommendation to the same scale
            satisfaction_scaled = (
                group["Satisfaction"] - 1
            ) / 4

            recommendation_scaled = (
                group["Recommend"] / 10
            )

            features[
                "Satisfaction_Recommendation_Gap"
            ] = (
                satisfaction_scaled
                - recommendation_scaled
            ).abs()

            features[
                "Satisfaction_Service_Gap"
            ] = (
                group["Satisfaction"]
                - group["Service_Quality"]
            ).abs()

            features[
                "Satisfaction_Value_Gap"
            ] = (
                group["Satisfaction"]
                - group["Value_for_Money"]
            ).abs()

        # Remove incomplete or non-finite features
        features = features.replace(
            [np.inf, -np.inf],
            np.nan
        ).dropna()

        # Avoid fitting a model to very small groups
        if len(features) < MIN_GROUP_SIZE:

            group_summary.append({
                "Customer_Group": group_name,
                "Records_Analyzed": 0,
                "Records_Skipped": len(group),
                "AI_Anomalies": 0,
                "Status": "Insufficient records"
            })

            continue

        # ------------------------------------------
        # Train Isolation Forest
        # ------------------------------------------

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        predictions = model.fit_predict(
            features
        )

        # Higher values indicate more unusual
        # observations
        anomaly_scores = -model.score_samples(
            features
        )

        prediction_series = pd.Series(
            predictions,
            index=features.index
        )

        score_series = pd.Series(
            anomaly_scores,
            index=features.index
        )

        flagged_rows = prediction_series[
            prediction_series == -1
        ].index

        # ------------------------------------------
        # Generate descriptive review indicators
        # ------------------------------------------

        duration_q1 = group[
            "Interview_Duration"
        ].quantile(0.25)

        duration_q3 = group[
            "Interview_Duration"
        ].quantile(0.75)

        duration_iqr = (
            duration_q3 - duration_q1
        )

        lower_duration = max(
            0,
            duration_q1 - 1.5 * duration_iqr
        )

        upper_duration = (
            duration_q3 + 1.5 * duration_iqr
        )

        for row in flagged_rows:

            indicators = []

            duration = numeric.at[
                row,
                "Interview_Duration"
            ]

            if duration < lower_duration:

                indicators.append(
                    "Short interview relative "
                    "to respondent group"
                )

            elif duration > upper_duration:

                indicators.append(
                    "Long interview relative "
                    "to respondent group"
                )

            if group_code == 1:

                rating_values = numeric.loc[
                    row,
                    [
                        "Satisfaction",
                        "Service_Quality",
                        "Value_for_Money"
                    ]
                ]

                if rating_values.nunique() == 1:

                    indicators.append(
                        "Identical satisfaction ratings"
                    )

                recommendation_gap = features.at[
                    row,
                    "Satisfaction_Recommendation_Gap"
                ]

                if recommendation_gap >= 0.75:

                    indicators.append(
                        "Large satisfaction and "
                        "recommendation gap"
                    )

                service_gap = features.at[
                    row,
                    "Satisfaction_Service_Gap"
                ]

                value_gap = features.at[
                    row,
                    "Satisfaction_Value_Gap"
                ]

                if service_gap >= 3:

                    indicators.append(
                        "Large satisfaction and "
                        "service quality gap"
                    )

                if value_gap >= 3:

                    indicators.append(
                        "Large satisfaction and "
                        "value-for-money gap"
                    )

            if not indicators:

                indicators.append(
                    "Unusual combination of "
                    "survey features"
                )

            anomalies.append({
                "Row_Number": int(row) + 1,
                "Respondent_ID":
                    df.at[row, "Respondent_ID"],
                "Customer_Group": group_name,
                "Anomaly_Score": round(
                    float(score_series.loc[row]),
                    6
                ),
                "Review_Priority": "Review Required",
                "Potential_Indicators":
                    "; ".join(indicators),
                "Recommendation":
                    "Review the original interview "
                    "and respondent context. "
                    "Do not automatically delete "
                    "or modify the record."
            })

        group_summary.append({
            "Customer_Group": group_name,
            "Records_Analyzed": len(features),
            "Records_Skipped":
                len(group) - len(features),
            "AI_Anomalies": len(flagged_rows),
            "Status": "Completed"
        })

    anomaly_df = pd.DataFrame(
        anomalies,
        columns=AI_COLUMNS
    )

    if not anomaly_df.empty:

        anomaly_df = anomaly_df.sort_values(
            "Anomaly_Score",
            ascending=False
        ).reset_index(drop=True)

    group_summary_df = pd.DataFrame(
        group_summary
    )

    total_analyzed = int(
        group_summary_df[
            "Records_Analyzed"
        ].sum()
    )

    summary = {
        "Total_Records": len(df),
        "Excluded_High_Error_Records":
            len(high_error_rows),
        "Records_Analyzed_By_AI":
            total_analyzed,
        "Records_Not_Analyzed":
            len(df) - total_analyzed,
        "AI_Anomalies": len(anomaly_df),
        "AI_Anomaly_Rate": round(
            len(anomaly_df)
            / total_analyzed * 100,
            2
        ) if total_analyzed else 0,
        "Contamination_Setting":
            contamination
    }

    return (
        anomaly_df,
        summary,
        group_summary_df
    )


# ==================================================
# Run standalone AI detection test
# ==================================================

if __name__ == "__main__":

    input_file = (
        BASE_DIR
        / "data"
        / "synthetic_survey.csv"
    )

    output_dir = BASE_DIR / "reports"

    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_file)

    anomalies, summary, groups = (
        detect_anomalies(
            df,
            contamination=0.05
        )
    )

    print("=" * 65)

    print(
        "SURVEYCHECK AI - "
        "MACHINE LEARNING ANOMALY DETECTION"
    )

    print("=" * 65)

    print("\nAI detection summary:")

    for key, value in summary.items():

        print(f"{key}: {value}")

    print("\nAnalysis by respondent group:")

    print(
        groups.to_string(index=False)
    )

    print("\nTop 10 AI anomalies:")

    if anomalies.empty:

        print("No AI anomalies detected.")

    else:

        display_columns = [
            "Row_Number",
            "Respondent_ID",
            "Customer_Group",
            "Anomaly_Score",
            "Potential_Indicators"
        ]

        print(
            anomalies[display_columns]
            .head(10)
            .to_string(index=False)
        )

    # Export AI results
    anomalies.to_csv(
        output_dir / "ai_anomaly_results.csv",
        index=False
    )

    pd.DataFrame([summary]).to_csv(
        output_dir / "ai_anomaly_summary.csv",
        index=False
    )

    groups.to_csv(
        output_dir / "ai_group_summary.csv",
        index=False
    )

    print("\nAI reports saved to:")

    print(output_dir)

    print(
        "\nAI anomaly detection "
        "completed successfully."
    )

    print("=" * 65)
