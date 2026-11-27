from pathlib import Path

SEED = 42
TEST_SIZE = 0.20
N_FOLDS = 5

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ARTIFACT_DIR = ROOT / "artifacts"

COLS = dict(
    job_title="Job_Title",
    salary="Average_Salary",
    experience="Years_Experience",
    education="Education_Level",
    ai_exposure="AI_Exposure_Index",
    tech_growth="Tech_Growth_Factor",
    skills=[
        "Skill_1", "Skill_2", "Skill_3", "Skill_4", "Skill_5",
        "Skill_6", "Skill_7", "Skill_8", "Skill_9", "Skill_10",
    ],
    target="Automation_Probability_2030",
    risk_category="Risk_Category",
)
TAB_FEATURES = [
    COLS["salary"],
    COLS["experience"],
    COLS["education"],
    COLS["ai_exposure"],
    COLS["tech_growth"],
]

EDUCATION_ORDER = ["High School", "Bachelor's", "Master's", "PhD"]
