
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# SurveyCheck AI
# Data Validation and Consistency Checking Engine
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

REQUIRED_COLUMNS = [
    "Respondent_ID",
    "Age",
    "Gender",
    "Customer",
    "Satisfaction",
    "Service_Quality",
    "Value_for_Money",
    "Recommend",
    "Complaint",
    "Complaint_Resolved",
    "Interview_Duration"
]

ISSUE_COLUMNS = [
    "Row_Number",
    "Respondent_ID",
    "Rule_ID",
    "Variable",
    "Issue_Type",
    "Category",
    "Severity",
    "Observed_Value",
    "Description",
    "Recommendation"
]


def validate_dataset(data):

    # Preserve the original dataset
    df = data.copy().reset_index(drop=True)

    # Treat empty strings as missing values
    df = df.replace(r"^\s*$", np.nan, regex=True)

    issues = []

    # Check required columns
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    # Convert survey variables to numeric values
    numeric = {
        col: pd.to_numeric(
            df[col], errors="coerce"
        )
        for col in REQUIRED_COLUMNS
        if col != "Respondent_ID"
    }

    def add_issue(
        row,
        rule_id,
        variable,
        issue_type,
        category,
        severity,
        description,
        recommendation
    ):

        # Support single-variable and
        # multiple-variable consistency checks
        variables = variable.split(" | ")

        if len(variables) == 1:
            observed_value = df.at[row, variable]
        else:
            observed_value = "; ".join(
                f"{v}={df.at[row, v]}"
                for v in variables
            )

        issues.append({
            "Row_Number": int(row) + 1,
            "Respondent_ID":
                df.at[row, "Respondent_ID"],
            "Rule_ID": rule_id,
            "Variable": variable,
            "Issue_Type": issue_type,
            "Category": category,
            "Severity": severity,
            "Observed_Value": observed_value,
            "Description": description,
            "Recommendation": recommendation
        })

    def check_codes(variable, valid_codes, rule_id):

        mask = (
            df[variable].notna()
            & ~numeric[variable].isin(valid_codes)
        )

        for row in df.index[mask]:

            add_issue(
                row,
                rule_id,
                variable,
                "Invalid response code",
                "Validity",
                "High",
                f"{variable} contains an invalid code.",
                "Verify the response against "
                "the questionnaire codebook."
            )

    # ==================================================
    # R01: Missing mandatory responses
    # ==================================================

    mandatory_columns = [
        "Respondent_ID",
        "Age",
        "Gender",
        "Customer",
        "Interview_Duration"
    ]

    for variable in mandatory_columns:

        for row in df.index[df[variable].isna()]:

            add_issue(
                row,
                "R01",
                variable,
                "Missing mandatory response",
                "Completeness",
                "High",
                f"{variable} is required.",
                "Review the original survey response."
            )

    # ==================================================
    # R02: Duplicate respondent IDs
    # ==================================================

    duplicate_mask = (
        df["Respondent_ID"].notna()
        & df["Respondent_ID"].duplicated(keep=False)
    )

    for row in df.index[duplicate_mask]:

        add_issue(
            row,
            "R02",
            "Respondent_ID",
            "Duplicate respondent ID",
            "Uniqueness",
            "High",
            "Respondent ID appears more than once.",
            "Investigate all matching records before "
            "making any changes."
        )

    # ==================================================
    # R03: Invalid age
    # ==================================================

    age = numeric["Age"]

    invalid_age = (
        df["Age"].notna()
        & (
            age.isna()
            | ~age.between(18, 80)
            | (age % 1 != 0)
        )
    )

    for row in df.index[invalid_age]:

        add_issue(
            row,
            "R03",
            "Age",
            "Invalid age",
            "Validity",
            "High",
            "Age must be a whole number "
            "between 18 and 80.",
            "Verify age using the original response."
        )

    # ==================================================
    # R04-R10: Response code validation
    # ==================================================

    check_codes("Gender", [1, 2, 3, 4], "R04")

    check_codes("Customer", [1, 2], "R05")

    check_codes("Satisfaction", range(1, 6), "R06")

    check_codes("Service_Quality", range(1, 6), "R07")

    check_codes("Value_for_Money", range(1, 6), "R08")

    check_codes("Recommend", range(0, 11), "R09")

    check_codes("Complaint", [1, 2], "R10")

    check_codes("Complaint_Resolved", [1, 2], "R10")

    # ==================================================
    # R11: Customer skip-logic violations
    # ==================================================

    customer_questions = [
        "Satisfaction",
        "Service_Quality",
        "Value_for_Money",
        "Recommend",
        "Complaint",
        "Complaint_Resolved"
    ]

    for variable in customer_questions:

        mask = (
            (numeric["Customer"] == 2)
            & df[variable].notna()
        )

        for row in df.index[mask]:

            add_issue(
                row,
                "R11",
                variable,
                "Customer skip-logic violation",
                "Skip Logic",
                "High",
                "Non-customers should not answer "
                "customer-only questions.",
                "Review the questionnaire routing "
                "and original response."
            )

    # ==================================================
    # R12: Complaint skip-logic violations
    # ==================================================

    complaint_skip_mask = (
        (numeric["Customer"] == 1)
        & (numeric["Complaint"] == 2)
        & df["Complaint_Resolved"].notna()
    )

    for row in df.index[complaint_skip_mask]:

        add_issue(
            row,
            "R12",
            "Complaint_Resolved",
            "Complaint skip-logic violation",
            "Skip Logic",
            "High",
            "Complaint resolution was answered "
            "by a respondent without a complaint.",
            "Verify the complaint routing logic."
        )

    # ==================================================
    # R13: Missing conditional responses
    # ==================================================

    required_customer_questions = [
        "Satisfaction",
        "Service_Quality",
        "Value_for_Money",
        "Recommend",
        "Complaint"
    ]

    for variable in required_customer_questions:

        mask = (
            (numeric["Customer"] == 1)
            & df[variable].isna()
        )

        for row in df.index[mask]:

            add_issue(
                row,
                "R13",
                variable,
                "Missing conditional response",
                "Completeness",
                "High",
                "This question is required "
                "for current customers.",
                "Review the original interview."
            )

    missing_resolution = (
        (numeric["Customer"] == 1)
        & (numeric["Complaint"] == 1)
        & df["Complaint_Resolved"].isna()
    )

    for row in df.index[missing_resolution]:

        add_issue(
            row,
            "R13",
            "Complaint_Resolved",
            "Missing conditional response",
            "Completeness",
            "High",
            "Complaint resolution is required "
            "when a complaint was reported.",
            "Verify the missing response."
        )

    # ==================================================
    # R14: Invalid interview duration
    # ==================================================

    duration = numeric["Interview_Duration"]

    invalid_duration = (
        df["Interview_Duration"].notna()
        & (
            duration.isna()
            | ~np.isfinite(duration)
            | (duration <= 0)
        )
    )

    for row in df.index[invalid_duration]:

        add_issue(
            row,
            "R14",
            "Interview_Duration",
            "Invalid interview duration",
            "Validity",
            "High",
            "Interview duration must be "
            "a positive finite number.",
            "Verify the interview timestamp."
        )

    # ==================================================
    # R15: Unusual interview duration
    # ==================================================

    unusual_duration = (
        duration.notna()
        & np.isfinite(duration)
        & (duration > 0)
        & (
            (duration < 120)
            | (duration > 1800)
        )
    )

    for row in df.index[unusual_duration]:

        add_issue(
            row,
            "R15",
            "Interview_Duration",
            "Unusual interview duration",
            "Behavioral Quality",
            "Medium",
            "Interview duration is outside "
            "the prototype review range "
            "of 120-1800 seconds.",
            "Review the interview circumstances. "
            "Do not automatically reject the record."
        )

    # ==================================================
    # CONSISTENCY CHECKS
    # ==================================================

    customer = numeric["Customer"] == 1

    satisfaction = numeric["Satisfaction"]
    service = numeric["Service_Quality"]
    value = numeric["Value_for_Money"]
    recommend = numeric["Recommend"]

    # ==================================================
    # R16: High satisfaction and low recommendation
    # ==================================================

    mask = (
        customer
        & (satisfaction == 5)
        & (recommend == 0)
    )

    for row in df.index[mask]:

        add_issue(
            row,
            "R16",
            "Satisfaction | Recommend",
            "High satisfaction and low recommendation",
            "Consistency",
            "Medium",
            "Maximum satisfaction was reported "
            "alongside minimum recommendation.",
            "Review the responses for context. "
            "The combination may be legitimate."
        )

    # ==================================================
    # R17: Low satisfaction and high recommendation
    # ==================================================

    mask = (
        customer
        & (satisfaction == 1)
        & (recommend == 10)
    )

    for row in df.index[mask]:

        add_issue(
            row,
            "R17",
            "Satisfaction | Recommend",
            "Low satisfaction and high recommendation",
            "Consistency",
            "Medium",
            "Minimum satisfaction was reported "
            "alongside maximum recommendation.",
            "Investigate the response combination "
            "before making any changes."
        )

    # ==================================================
    # R18: High satisfaction and poor service ratings
    # ==================================================

    mask = (
        customer
        & (satisfaction == 5)
        & (service == 1)
        & (value == 1)
    )

    for row in df.index[mask]:

        add_issue(
            row,
            "R18",
            "Satisfaction | Service_Quality | Value_for_Money",
            "High satisfaction and poor service ratings",
            "Consistency",
            "Medium",
            "Maximum overall satisfaction was "
            "reported despite minimum service "
            "quality and value-for-money ratings.",
            "Review the interview for possible "
            "response inconsistency."
        )

    # ==================================================
    # R19: Low satisfaction and excellent service ratings
    # ==================================================

    mask = (
        customer
        & (satisfaction == 1)
        & (service == 5)
        & (value == 5)
    )

    for row in df.index[mask]:

        add_issue(
            row,
            "R19",
            "Satisfaction | Service_Quality | Value_for_Money",
            "Low satisfaction and excellent service ratings",
            "Consistency",
            "Medium",
            "Minimum overall satisfaction was "
            "reported despite maximum service "
            "quality and value-for-money ratings.",
            "Review the respondent's overall "
            "experience and interview context."
        )

    # ==================================================
    # R20: Potential careless responding
    # ==================================================

    mask = (
        customer
        & satisfaction.isin(range(1, 6))
        & (satisfaction == service)
        & (service == value)
        & (duration > 0)
        & (duration < 120)
    )

    for row in df.index[mask]:

        add_issue(
            row,
            "R20",
            "Satisfaction | Service_Quality | "
            "Value_for_Money | Interview_Duration",
            "Potential careless responding",
            "Behavioral Quality",
            "Medium",
            "Identical ratings were combined "
            "with an unusually short interview.",
            "Review the interview carefully. "
            "Identical ratings alone do not "
            "prove careless responding."
        )

    return pd.DataFrame(
        issues,
        columns=ISSUE_COLUMNS
    )


# ==================================================
# Summarize validation results
# ==================================================

def summarize_results(data, issues):

    total_records = len(data)

    flagged_records = issues["Row_Number"].nunique()

    high_issues = issues[
        issues["Severity"] == "High"
    ]

    medium_issues = issues[
        issues["Severity"] == "Medium"
    ]

    error_records = high_issues["Row_Number"].nunique()

    warning_records = medium_issues["Row_Number"].nunique()

    warning_only_records = len(
        set(medium_issues["Row_Number"])
        - set(high_issues["Row_Number"])
    )

    clean_records = total_records - flagged_records

    pass_rate = (
        clean_records / total_records * 100
        if total_records > 0
        else 0
    )

    return {
        "Total_Records": total_records,
        "Flagged_Records": flagged_records,
        "Clean_Records": clean_records,
        "Records_With_Errors": error_records,
        "Records_With_Warnings": warning_records,
        "Warning_Only_Records": warning_only_records,
        "Total_Issues": len(issues),
        "Record_Pass_Rate": round(pass_rate, 2),
        "High_Severity_Issues": len(high_issues),
        "Medium_Severity_Issues": len(medium_issues),
        "Consistency_Warnings": int(
            (issues["Category"] == "Consistency").sum()
        ),
        "Behavioral_Warnings": int(
            (
                issues["Category"] == "Behavioral Quality"
            ).sum()
        )
    }


# ==================================================
# Run standalone validation test
# ==================================================

if __name__ == "__main__":

    input_file = (
        BASE_DIR / "data" / "synthetic_survey.csv"
    )

    output_dir = BASE_DIR / "reports"
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_file)

    issues = validate_dataset(df)

    summary = summarize_results(df, issues)

    print("=" * 65)
    print("SURVEYCHECK AI - DATA VALIDATION RESULTS")
    print("=" * 65)

    print("\nValidation summary:")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nDetected issues by category:")

    print(
        issues["Category"]
        .value_counts()
        .to_string()
    )

    print("\nDetected issues by type:")

    print(
        issues["Issue_Type"]
        .value_counts()
        .to_string()
    )

    print("\nDetected issues by rule:")

    print(
        issues["Rule_ID"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Export complete validation report
    output_file = (
        output_dir / "validation_results.csv"
    )

    issues.to_csv(output_file, index=False)

    # Export consistency warnings separately
    consistency_issues = issues[
        issues["Category"] == "Consistency"
    ]

    consistency_issues.to_csv(
        output_dir / "consistency_results.csv",
        index=False
    )

    # Export behavioral warnings separately
    behavioral_issues = issues[
        issues["Category"] == "Behavioral Quality"
    ]

    behavioral_issues.to_csv(
        output_dir / "behavioral_results.csv",
        index=False
    )

    # Export summary
    pd.DataFrame([summary]).to_csv(
        output_dir / "validation_summary.csv",
        index=False
    )

    print("\nReports saved to:")
    print(output_dir)

    # ==================================================
    # Test the clean reference dataset
    # ==================================================

    clean_reference = pd.read_csv(
        BASE_DIR
        / "data"
        / "clean_reference_survey.csv"
    )

    clean_issues = validate_dataset(clean_reference)

    print("\nClean reference dataset test:")

    print(
        "High-severity errors:",
        int(
            (clean_issues["Severity"] == "High").sum()
        )
    )

    print(
        "Medium-severity warnings:",
        int(
            (clean_issues["Severity"] == "Medium").sum()
        )
    )

    print("\nValidation completed successfully.")
    print("=" * 65)
