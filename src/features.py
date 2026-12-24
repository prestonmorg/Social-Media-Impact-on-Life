"""Shared feature, target, and schema definitions for Social-Media-Impact-on-Life."""

TARGET_COL = "Overall_Impact"
DROP_COLS = ["Student_ID"]

TARGET_MAP: dict[str, int] = {
    "Beneficial": 0,
    "Neutral": 1,
    "Negative": 2,
}
TARGET_NAMES: list[str] = ["Beneficial", "Neutral", "Negative"]

NUM_COLS: list[str] = [
    "Age",
    "Daily_Usage_Hours",
    "Weekend_Extra_Hours",
    "Sleep_Duration_Hours",
    "Sleep_Quality_Score",
    "Perceived_Stress_Score",
    "Mental_Health_Index",
    "Academic_Performance_GPA",
    "Late_Night_Usage",
]

CAT_COLS: list[str] = [
    "Gender",
    "Academic_Level",
    "Primary_Platform",
    "Device_Type",
    "Social_Comparison_Frequency",
]

FEATURE_COLS: list[str] = NUM_COLS + CAT_COLS
