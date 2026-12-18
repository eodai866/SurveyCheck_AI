
from pathlib import Path
from io import BytesIO

import pandas as pd
import plotly.express as px
import plotly.io as pio
from openpyxl.styles import Font, PatternFill, Border, Side, Alignment

pio.templates.default = "plotly_white"
import streamlit as st

from data_validator import (
    validate_dataset,
    summarize_results,
    REQUIRED_COLUMNS
)

from ai_engine import detect_anomalies


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="SurveyCheck AI",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# APPLICATION STYLING
# ==================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.3);
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def load_dataset(uploaded_file):

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):

        return pd.read_csv(
            uploaded_file,
            dtype={"Respondent_ID": str}
        )

    elif filename.endswith(".xlsx"):

        return pd.read_excel(
            uploaded_file,
            dtype={"Respondent_ID": str}
        )

    else:

        raise ValueError(
            "Please upload a CSV or XLSX file."
        )


def to_csv(dataframe):

    return dataframe.to_csv(
        index=False
    ).encode("utf-8")


def create_excel_report(
    summary,
    issues,
    anomalies,
    groups,
    record_status
):

    output = BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        pd.DataFrame([summary]).to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

        issues.to_excel(
            writer,
            sheet_name="Validation Findings",
            index=False
        )

        issues[
            issues["Category"] == "Consistency"
        ].to_excel(
            writer,
            sheet_name="Consistency",
            index=False
        )

        issues[
            issues["Category"] == "Behavioral Quality"
        ].to_excel(
            writer,
            sheet_name="Behavioral Warnings",
            index=False
        )

        anomalies.to_excel(
            writer,
            sheet_name="AI Anomalies",
            index=False
        )

        groups.to_excel(
            writer,
            sheet_name="AI Group Summary",
            index=False
        )

        record_status.to_excel(
            writer,
            sheet_name="Record Status",
            index=False
        )

        # Additional sheet: records flagged exclusively by AI.
        anomalies.loc[anomalies["Row_Number"].isin(
            record_status.loc[
                record_status["AI_Anomaly"] &
                ~record_status["Validation_Error"] &
                ~record_status["Validation_Warning"], "Row_Number"
            ]
        )].to_excel(writer, sheet_name="AI Only Findings", index=False)

        thin = Side(style="thin", color="DCE4ED")
        for worksheet in writer.sheets.values():
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            headers = {cell.column: cell.value for cell in worksheet[1]}
            for cell in worksheet[1]:
                cell.fill = PatternFill("solid", fgColor="16324F")
                cell.font = Font(bold=True, color="FFFFFF")
                cell.alignment = Alignment(wrap_text=True, vertical="center")
            worksheet.row_dimensions[1].height = 32
            for row in worksheet.iter_rows(min_row=2):
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
                    cell.border = Border(bottom=thin)
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                    if cell.row % 2 == 0:
                        cell.fill = PatternFill("solid", fgColor="F1F5F9")
                    header = headers.get(cell.column)
                    if header in ("Severity", "Review_Status"):
                        colors = {"High": "FECACA", "Medium": "FEF3C7",
                                  "Validation Error": "FECACA", "Review Required": "FEF3C7",
                                  "No Flags": "DCFCE7"}
                        if cell.value in colors:
                            cell.fill = PatternFill("solid", fgColor=colors[cell.value])
                    if header in ("Record_Pass_Rate", "Combined_No_Flag_Rate", "AI_Anomaly_Rate") and isinstance(cell.value, (int, float)):
                        cell.number_format = '0.00"%"'
                    if header == "Anomaly_Score":
                        cell.number_format = "0.000000"
            for column in worksheet.columns:
                length = max(len(str(cell.value if cell.value is not None else "")) for cell in column)
                worksheet.column_dimensions[column[0].column_letter].width = min(max(length + 3, 14), 55)

    return output.getvalue()


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("📊 SurveyCheck AI")

    st.caption(
        "Intelligent Survey Data Quality Assistant"
    )

    st.divider()

    st.header("Analysis Settings")

    sensitivity = st.slider(
        "AI anomaly sensitivity (%)",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        help=(
            "Controls the expected proportion "
            "of observations flagged by the "
            "Isolation Forest model."
        )
    )

    enable_ai = st.checkbox(
        "Enable AI anomaly detection",
        value=True
    )

    st.divider()

    st.subheader("Privacy and Safety")

    st.info(
        "For this course demonstration, use synthetic data only. "
        "Do not upload confidential or "
        "personally identifiable records."
    )

    st.caption(
        "AI findings are review indicators, "
        "not proof of incorrect responses."
    )

    st.divider()

    st.caption(
        "Developed by Emmanuel Odai"
    )

    st.caption(
        "Applied Machine Intelligence"
    )

    st.caption(
        "Northeastern University"
    )




# ==================================================
# MAIN HEADER
# ==================================================

st.html("""
<div style="background: linear-gradient(120deg, #16324F, #2563EB);
            padding: 30px;
            border-radius: 14px;
            margin-bottom: 20px;">

    <h1 style="color: #FFFFFF;
               margin: 0;
               font-size: 38px;">
        SurveyCheck AI
    </h1>

    <h3 style="color: #E2E8F0;
               margin-top: 10px;
               font-weight: 400;
               font-size: 24px;">
        Intelligent Survey Data Quality and Validation Assistant
    </h3>

    <p style="color: #FFFFFF;
              font-size: 15px;
              margin-bottom: 0;">
        Rule-Based Validation |
        Consistency Checking |
        Machine Learning Anomaly Detection
    </p>

</div>
""")

st.write(
    "A hybrid data-quality solution designed "
    "for research analysts, data processing "
    "officers, and quality control teams."
)

st.divider()



# ==================================================
# DATA INPUT
# ==================================================

st.header("1. Select Your Survey Dataset")

data_source = st.radio(
    "Choose a data source",
    [
        "Use demonstration dataset",
        "Upload my own dataset"
    ],
    horizontal=True
)

df = None

if data_source == "Use demonstration dataset":

    sample_path = (
        BASE_DIR
        / "data"
        / "synthetic_survey.csv"
    )

    if sample_path.exists():

        df = pd.read_csv(
            sample_path,
            dtype={"Respondent_ID": str}
        )

        st.success(
            "Synthetic demonstration dataset loaded."
        )

    else:

        st.error(
            "Demonstration dataset was not found. "
            "Run generate_sample_data.py first."
        )

else:

    uploaded_file = st.file_uploader(
        "Upload survey data",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            df = load_dataset(uploaded_file)

            st.success(
                f"{uploaded_file.name} "
                "loaded successfully."
            )

        except Exception as error:

            st.error(
                f"Unable to load dataset: {error}"
            )


# ==================================================
# QUESTIONNAIRE SCHEMA
# ==================================================

with st.expander(
    "View supported questionnaire structure"
):

    schema = pd.DataFrame({
        "Variable": REQUIRED_COLUMNS,
        "Expected Values": [
            "Unique respondent identifier",
            "Whole number: 18–80",
            "Codes: 1, 2, 3, 4",
            "1 = Yes; 2 = No",
            "Rating: 1–5",
            "Rating: 1–5",
            "Rating: 1–5",
            "Score: 0–10",
            "1 = Yes; 2 = No",
            "1 = Yes; 2 = No",
            "Positive duration in seconds"
        ]
    })

    st.dataframe(
        schema,
        width="stretch",
        hide_index=True
    )

    st.write(
        "Customer-only questions must be blank "
        "for non-customers. Complaint resolution "
        "is required only when a customer "
        "reports a complaint."
    )

    template = pd.DataFrame(
        columns=REQUIRED_COLUMNS
    )

    st.download_button(
        "Download CSV template",
        data=to_csv(template),
        file_name="survey_template.csv",
        mime="text/csv"
    )


if df is None:

    st.info(
        "Select a dataset to begin the analysis."
    )

    st.stop()


# ==================================================
# INPUT VALIDATION
# ==================================================

if df.empty:

    st.warning(
        "The dataset does not contain any records."
    )

    st.stop()


missing_columns = [
    col for col in REQUIRED_COLUMNS
    if col not in df.columns
]

if missing_columns:

    st.error(
        "The dataset is missing required columns: "
        + ", ".join(missing_columns)
    )

    st.stop()


# ==================================================
# DATA PREVIEW
# ==================================================

col1, col2 = st.columns(2)

col1.metric(
    "Survey records",
    len(df)
)

col2.metric(
    "Survey variables",
    len(df.columns)
)

with st.expander("Preview survey dataset"):

    st.dataframe(
        df.head(20),
        width="stretch",
        hide_index=True
    )


# ==================================================
# RUN ANALYSIS
# ==================================================

st.header("2. Run Data Quality Analysis")

# Reset results when data or settings change
import hashlib

data_signature = hashlib.sha256(
    df.to_csv(index=False).encode("utf-8")
).hexdigest()

analysis_key = (
    data_signature,
    sensitivity,
    enable_ai
)

if st.session_state.get(
    "analysis_key"
) != analysis_key:

    st.session_state.pop(
        "analysis_results",
        None
    )

    st.session_state[
        "analysis_key"
    ] = analysis_key


if st.button(
    "Run SurveyCheck AI Analysis",
    type="primary",
    width="stretch"
):

    try:

        with st.spinner(
            "Analyzing survey data..."
        ):

            issues = validate_dataset(df)

            rule_summary = summarize_results(
                df,
                issues
            )

            if enable_ai:

                anomalies, ai_summary, groups = (
                    detect_anomalies(
                        df,
                        contamination=(
                            sensitivity / 100
                        )
                    )
                )

            else:

                anomalies = pd.DataFrame(
                    columns=[
                        "Row_Number",
                        "Respondent_ID",
                        "Customer_Group",
                        "Anomaly_Score",
                        "Review_Priority",
                        "Potential_Indicators",
                        "Recommendation"
                    ]
                )

                ai_summary = {
                    "Records_Analyzed_By_AI": 0,
                    "AI_Anomalies": 0,
                    "AI_Anomaly_Rate": 0
                }

                groups = pd.DataFrame()

            st.session_state[
                "analysis_results"
            ] = (
                issues,
                rule_summary,
                anomalies,
                ai_summary,
                groups
            )

        st.success(
            "Survey data analysis completed."
        )

    except Exception as error:

        st.session_state.pop(
            "analysis_results",
            None
        )

        st.error(
            f"Analysis could not be completed: "
            f"{error}"
        )


if "analysis_results" not in st.session_state:

    st.info(
        "Click Run SurveyCheck AI Analysis "
        "to view the results."
    )

    st.stop()


(
    issues,
    rule_summary,
    anomalies,
    ai_summary,
    groups
) = st.session_state["analysis_results"]


# ==================================================
# COMBINED RESULTS
# ==================================================

rule_rows = set(
    issues["Row_Number"]
)

ai_rows = set(
    anomalies["Row_Number"]
)

error_rows = set(
    issues.loc[
        issues["Severity"] == "High",
        "Row_Number"
    ]
)

warning_rows = set(
    issues.loc[
        issues["Severity"] == "Medium",
        "Row_Number"
    ]
)

combined_rows = rule_rows | ai_rows

overlap_rows = rule_rows & ai_rows

ai_only_rows = ai_rows - rule_rows

rule_only_rows = rule_rows - ai_rows

total_records = len(df)

combined_pass_rate = (
    (total_records - len(combined_rows))
    / total_records * 100
)


record_status = pd.DataFrame({

    "Row_Number": range(
        1,
        total_records + 1
    ),

    "Respondent_ID": df[
        "Respondent_ID"
    ].to_numpy()

})

record_status["Validation_Error"] = (
    record_status["Row_Number"]
    .isin(error_rows)
)

record_status["Validation_Warning"] = (
    record_status["Row_Number"]
    .isin(warning_rows)
)

record_status["AI_Anomaly"] = (
    record_status["Row_Number"]
    .isin(ai_rows)
)


def assign_status(row):

    if row["Validation_Error"]:

        return "Validation Error"

    elif (
        row["Validation_Warning"]
        or row["AI_Anomaly"]
    ):

        return "Review Required"

    return "No Flags"


record_status["Review_Status"] = (
    record_status.apply(
        assign_status,
        axis=1
    )
)


combined_summary = {

    **rule_summary,

    "AI_Enabled": enable_ai,

    "AI_Records_Analyzed": ai_summary[
        "Records_Analyzed_By_AI"
    ],

    "AI_Anomalies": len(ai_rows),

    "Rule_AI_Overlap": len(overlap_rows),

    "AI_Only_Flags": len(ai_only_rows),

    "Rule_Only_Flags": len(rule_only_rows),

    "Combined_Flagged_Records":
        len(combined_rows),

    "Combined_No_Flag_Rate":
        round(combined_pass_rate, 2)

}


# ==================================================
# DASHBOARD
# ==================================================

st.divider()

st.header("3. Survey Data Quality Dashboard")


c1, c2, c3, c4, c5 = st.columns(5)

c1.metric(
    "Total Records",
    total_records
)

c2.metric(
    "Error Records",
    len(error_rows)
)

c3.metric(
    "Warnings",
    len(warning_rows)
)

c4.metric(
    "AI Flags",
    len(ai_rows)
)

c5.metric(
    "No-Flag Rate",
    f"{combined_pass_rate:.1f}%"
)

st.caption(
    "Records may trigger multiple findings. "
    "The no-flag rate is not a measure "
    "of detection accuracy."
)


# ==================================================
# DASHBOARD TABS
# ==================================================

(
    overview_tab,
    errors_tab,
    consistency_tab,
    behavior_tab,
    ai_tab,
    records_tab,
    report_tab
) = st.tabs([

    "Overview",
    "Validation Errors",
    "Consistency",
    "Behavioral Quality",
    "AI Anomalies",
    "Record Review",
    "Download Reports"

])


# ==================================================
# OVERVIEW TAB
# ==================================================

with overview_tab:

    st.subheader("Overall Data Quality")

    left, right = st.columns(2)

    with left:

        status_counts = (
            record_status["Review_Status"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Records")
        )

        fig = px.pie(
            status_counts,
            names="Status",
            values="Records",
            hole=0.5,
            title="Record Review Status",
            color="Status",
            color_discrete_map={
                "No Flags": "#2E8B57",
                "Validation Error": "#DC3545",
                "Review Required": "#E5A000"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch",
            theme=None
        )

    with right:

        if not issues.empty:

            category_counts = (
                issues["Category"]
                .value_counts()
                .rename_axis("Category")
                .reset_index(name="Findings")
            )

            fig = px.bar(
                category_counts,
                x="Findings",
                y="Category",
                orientation="h",
                title="Findings by Quality Dimension"
            )

            fig.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            st.plotly_chart(
                fig,
                width="stretch",
            theme=None
            )

        else:

            st.success(
                "No rule-based findings detected."
            )

    st.subheader(
        "Rule-Based and AI Detection Comparison"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Rule-Based Only",
        len(rule_only_rows)
    )

    b.metric(
        "Detected by Both",
        len(overlap_rows)
    )

    c.metric(
        "AI Only",
        len(ai_only_rows)
    )

    st.subheader("Additional records identified exclusively by AI")
    st.dataframe(anomalies[anomalies["Row_Number"].isin(ai_only_rows)], width="stretch", hide_index=True)
    st.caption("These flags indicate unusual patterns, not confirmed errors.")

    st.info(
        f"A total of {len(combined_rows)} unique "
        "records require review across both "
        "detection methods."
    )


# ==================================================
# VALIDATION ERRORS TAB
# ==================================================

with errors_tab:

    st.subheader("Questionnaire Validation Errors")

    high_issues = issues[
        issues["Severity"] == "High"
    ]

    st.metric(
        "High-Severity Findings",
        len(high_issues)
    )

    if high_issues.empty:

        st.success(
            "No high-severity errors detected."
        )

    else:

        selected_categories = st.multiselect(
            "Filter error categories",
            options=sorted(
                high_issues["Category"].unique()
            ),
            default=sorted(
                high_issues["Category"].unique()
            )
        )

        filtered_errors = high_issues[
            high_issues["Category"].isin(
                selected_categories
            )
        ]

        st.dataframe(
            filtered_errors,
            width="stretch",
            hide_index=True
        )


# ==================================================
# CONSISTENCY TAB
# ==================================================

with consistency_tab:

    st.subheader(
        "Cross-Question Consistency Analysis"
    )

    consistency = issues[
        issues["Category"] == "Consistency"
    ]

    st.metric(
        "Consistency Warnings",
        len(consistency)
    )

    st.warning(
        "Potentially inconsistent opinions "
        "are not automatically classified "
        "as incorrect responses."
    )

    if not consistency.empty:

        consistency_counts = (
            consistency["Issue_Type"]
            .value_counts()
            .rename_axis("Issue")
            .reset_index(name="Count")
        )

        fig = px.bar(
            consistency_counts,
            x="Count",
            y="Issue",
            orientation="h",
            title="Consistency Warning Types"
        )

        st.plotly_chart(
            fig,
            width="stretch",
            theme=None
        )

        st.dataframe(
            consistency,
            width="stretch",
            hide_index=True
        )

    else:

        st.success(
            "No consistency warnings detected."
        )


# ==================================================
# BEHAVIORAL QUALITY TAB
# ==================================================

with behavior_tab:

    st.subheader("Behavioral Quality Analysis")

    behavioral = issues[
        issues["Category"] == "Behavioral Quality"
    ]

    st.metric(
        "Behavioral Warnings",
        len(behavioral)
    )

    st.write(
        "Screening for unusually short or long "
        "interviews and identical ratings "
        "combined with short interview durations."
    )

    durations = pd.to_numeric(
        df["Interview_Duration"],
        errors="coerce"
    )

    durations = durations[
        durations.between(0, float("inf"),
                          inclusive="neither")
    ]

    if not durations.empty:

        fig = px.histogram(
            x=durations,
            nbins=40,
            title="Interview Duration Distribution",
            labels={
                "x": "Duration in seconds"
            }
        )

        st.plotly_chart(
            fig,
            width="stretch",
            theme=None
        )

    st.dataframe(
        behavioral,
        width="stretch",
        hide_index=True
    )


# ==================================================
# AI ANOMALIES TAB
# ==================================================

with ai_tab:

    st.subheader(
        "AI-Powered Anomaly Detection"
    )

    if not enable_ai:

        st.info(
            "AI anomaly detection is disabled."
        )

    else:

        st.write(
            "Algorithm: Isolation Forest "
            "(Unsupervised Machine Learning)"
        )

        x1, x2, x3 = st.columns(3)

        x1.metric(
            "Records Analyzed",
            ai_summary[
                "Records_Analyzed_By_AI"
            ]
        )

        x2.metric(
            "AI Anomalies",
            ai_summary["AI_Anomalies"]
        )

        x3.metric(
            "AI Anomaly Rate",
            f"{ai_summary['AI_Anomaly_Rate']:.2f}%"
        )

        st.dataframe(
            groups,
            width="stretch",
            hide_index=True
        )

        st.caption(
            "Anomaly scores are not probabilities "
            "of error or fraud. Compare scores "
            "primarily within respondent groups."
        )

        if not anomalies.empty:

            selected_group = st.selectbox(
                "Select respondent group",
                ["All Groups"] + sorted(
                    anomalies[
                        "Customer_Group"
                    ].unique().tolist()
                )
            )

            if selected_group == "All Groups":

                displayed_anomalies = anomalies

            else:

                displayed_anomalies = anomalies[
                    anomalies["Customer_Group"]
                    == selected_group
                ]

            st.dataframe(
                displayed_anomalies,
                width="stretch",
                hide_index=True
            )

            if selected_group != "All Groups":

                top_anomalies = (
                    displayed_anomalies
                    .nlargest(10, "Anomaly_Score")
                )

                fig = px.bar(
                    top_anomalies,
                    x="Respondent_ID",
                    y="Anomaly_Score",
                    title="Top AI Anomalies in Group"
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
            theme=None
                )

        else:

            st.info(
                "No AI anomalies were flagged. "
                "Check the group analysis status "
                "to confirm sufficient records."
            )


# ==================================================
# RECORD REVIEW TAB
# ==================================================

with records_tab:

    st.subheader("Individual Record Review")

    selected_status = st.selectbox(
        "Filter by review status",
        [
            "All Records",
            "Validation Error",
            "Review Required",
            "No Flags"
        ]
    )

    if selected_status == "All Records":

        displayed_records = record_status

    else:

        displayed_records = record_status[
            record_status["Review_Status"]
            == selected_status
        ]

    st.dataframe(
        displayed_records,
        width="stretch",
        hide_index=True
    )

    st.divider()

    st.subheader("Inspect a Survey Record")

    selected_row = st.number_input(
        "Enter record row number",
        min_value=1,
        max_value=total_records,
        value=1,
        step=1
    )

    st.dataframe(
        df.iloc[[selected_row - 1]],
        width="stretch",
        hide_index=True
    )

    individual_issues = issues[
        issues["Row_Number"] == selected_row
    ]

    individual_anomalies = anomalies[
        anomalies["Row_Number"] == selected_row
    ]

    st.write("Rule-based findings")

    if individual_issues.empty:

        st.info(
            "No rule-based findings for this record."
        )

    else:

        st.dataframe(
            individual_issues,
            width="stretch",
            hide_index=True
        )

    st.write("AI findings")
    if not enable_ai:
        st.caption("AI analysis disabled.")
    elif selected_row in error_rows:
        st.caption("Excluded from AI analysis due to validation errors.")
    elif selected_row in ai_rows:
        st.caption("Flagged by AI for human review.")
    else:
        st.caption("No AI flag; individual analysis eligibility is not confirmed here.")

    if individual_anomalies.empty:

        st.info(
            "No AI anomaly flag for this record. "
            "The record may not have been "
            "eligible for AI analysis."
        )

    else:

        st.dataframe(
            individual_anomalies,
            width="stretch",
            hide_index=True
        )


# ==================================================
# REPORT DOWNLOAD TAB
# ==================================================

with report_tab:

    st.subheader("Download Data Quality Reports")

    st.write(
        "Export the findings for further "
        "investigation and data cleaning."
    )

    excel_report = create_excel_report(
        combined_summary,
        issues,
        anomalies,
        groups,
        record_status
    )

    st.download_button(
        label="Download Complete Excel Report",
        data=excel_report,
        file_name="SurveyCheck_AI_Report.xlsx",
        mime=(
            "application/vnd.openxmlformats-"
            "officedocument.spreadsheetml.sheet"
        ),
        type="primary"
    )

    st.caption(
        "The Excel workbook includes the summary, "
        "validation findings, consistency warnings, "
        "behavioral warnings, AI anomalies, "
        "AI group summary, record status and AI-only findings."
    )


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "SurveyCheck AI | Developed by Emmanuel Odai | "
    "Northeastern University"
)

st.caption(
    "This prototype supports human data-quality "
    "review. It does not automatically modify, "
    "delete, or reject survey responses."
)
