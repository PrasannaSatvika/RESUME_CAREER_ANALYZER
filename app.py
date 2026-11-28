import textwrap
import base64
import calendar
import json
import joblib
import pandas as pd
from datetime import date
from pathlib import Path
import re
from src.resume_parser import extract_resume_text
import streamlit as st
import sqlite3
import hashlib
import hmac
import os
import requests
import html as html_lib

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="CareerMind AI",
    page_icon="💜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# SESSION STATE
# =========================================================
defaults = {
    "resume_text": "",
    "resume_name": "",
    "skills": [],
    "predicted_career_domain": "",
    "career_model_error": "",
    "gap_role": "Full Stack Developer",
    "roadmap_role": "Full Stack Developer",
    "completed_tasks": [],
    "nav_page": "Dashboard",
    "show_ai_message": False,
    "chat_history": [],
    "authenticated": False,
}

for key, value in defaults.items():
  if key not in st.session_state:
    st.session_state[key] = value

if "pending_nav_page" in st.session_state:
  st.session_state.nav_page = st.session_state.pop("pending_nav_page")


def go_to_page(target):
  st.session_state.pending_nav_page = target


def get_base64_image(image_path):
  p = Path(image_path)
  if p.exists():
    return base64.b64encode(p.read_bytes()).decode()
  return None


hero_b64 = get_base64_image("assets/hero_student.png")

# =========================================================
# SKILL DATABASE AND CAREER ROLES
# =========================================================
SKILL_DATABASE = [
    "python",
    "java",
    "c",
    "c++",
    "javascript",
    "html",
    "css",
    "react",
    "node.js",
    "sql",
    "aws",
    "cloud computing",
    "linux",
    "docker",
    "git",
    "machine learning",
    "pandas",
    "numpy",
    "scikit-learn",
    "power bi",
    "data analysis",
    "cybersecurity",
    "networking",
    "flask",
    "rest api",
    "problem solving",
    "communication",
    "teamwork",
    "leadership",
    "mongodb",
    "express.js",
    "typescript",
    "bootstrap",
    "data structures",
    "oop",
    "excel",
]

ROLE_SKILLS = {
    "Full Stack Developer": [
        "html",
        "css",
        "javascript",
        "react",
        "node.js",
        "sql",
        "git",
    ],
    "Python Developer": [
        "python",
        "sql",
        "git",
        "problem solving",
        "flask",
        "rest api",
    ],
    "Data Analyst": [
        "python",
        "sql",
        "pandas",
        "numpy",
        "power bi",
        "data analysis",
    ],
    "Machine Learning Engineer": [
        "python",
        "machine learning",
        "pandas",
        "numpy",
        "scikit-learn",
        "sql",
    ],
    "Cloud Engineer": [
        "aws",
        "cloud computing",
        "linux",
        "docker",
        "python",
        "git",
    ],
    "Java Developer": ["java", "sql", "git", "problem solving", "rest api"],
    "Cybersecurity Analyst": [
        "cybersecurity",
        "linux",
        "python",
        "networking",
        "problem solving",
    ],
}


# =========================================================
# HELPER FUNCTIONS
# =========================================================
def extract_skills(text):
  text_lower = text.lower()
  found = []

  for skill in SKILL_DATABASE:
    pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
    if re.search(pattern, text_lower):
      found.append(skill)

  if "github" in text_lower and "git" not in found:
    found.append("git")

  if "database management" in text_lower and "sql" not in found:
    found.append("sql")

  return sorted(set(found))


def calculate_resume_score(text, skills):
  text_lower = text.lower()

  sections = {
      "Contact Information": any(
          word in text_lower for word in ["email", "phone", "linkedin"]
      ),
      "Education": any(
          word in text_lower
          for word in ["education", "b.tech", "degree", "university"]
      ),
      "Skills": any(
          word in text_lower for word in ["skills", "technical skills"]
      ),
      "Projects": "project" in text_lower,
      "Experience": any(
          word in text_lower for word in ["experience", "internship"]
      ),
      "Certifications": any(
          word in text_lower for word in ["certification", "certificate"]
      ),
  }

  score = sum(15 for present in sections.values() if present)
  score += min(len(skills) * 2, 10)

  return min(score, 100)


def recommend_roles(skills):
  results = []

  for role, required in ROLE_SKILLS.items():
    matched = [skill for skill in required if skill in skills]
    missing = [skill for skill in required if skill not in skills]

    percentage = round(len(matched) / len(required) * 100)

    results.append({
        "role": role,
        "percentage": percentage,
        "matched": matched,
        "missing": missing,
    })

  return sorted(results, key=lambda item: item["percentage"], reverse=True)



@st.cache_resource
def load_career_model():
  model_path = Path(__file__).resolve().parent / "models" / "best_career_model.joblib"
  if not model_path.exists():
    raise FileNotFoundError("models/best_career_model.joblib not found.")
  return joblib.load(model_path)


def predict_career_domain(resume_text):
  model = load_career_model()
  return str(model.predict([resume_text])[0])


def create_report():
  skills = st.session_state.skills
  roles = recommend_roles(skills)
  score = calculate_resume_score(st.session_state.resume_text, skills)

  predicted_domain = st.session_state.get(
      "predicted_career_domain", ""
  ) or "Not available"

  model_accuracy = "Not available"
  comparison_path = Path("data/results/model_comparison.csv")

  if comparison_path.exists():
    try:
      comparison_df = pd.read_csv(comparison_path)
      svm_row = comparison_df[
          comparison_df["Model"] == "Support Vector Machine"
      ]
      if not svm_row.empty:
        model_accuracy = f"{float(svm_row.iloc[0]['Accuracy']) * 100:.2f}%"
    except Exception:
      pass

  top_role = roles[0] if roles else None

  report = f"""
CAREERMIND AI - RESUME ANALYSIS REPORT
======================================

REPORT OVERVIEW
---------------
Resume: {st.session_state.resume_name}
Generated Date: {date.today().strftime("%d %B %Y")}
Resume Score: {score}/100

AI CAREER PREDICTION
--------------------
Predicted Career Domain: {predicted_domain}
SVM Model Test Accuracy: {model_accuracy}

Note: Model accuracy represents performance on the test dataset.
It is not a confidence score for this individual resume.

IDENTIFIED SKILLS
-----------------
{", ".join(skills) if skills else "No skills identified"}

SKILL GAP SUMMARY
-----------------
"""

  if top_role:
    report += (
        f"Top Matching Career: {top_role['role']}"
        f" ({top_role['percentage']}%)\n"
        f"Skills to Develop: "
        f"{', '.join(top_role['missing']) if top_role['missing'] else 'None'}\n"
    )
  else:
    report += "No career recommendations available.\n"

  report += "\nCAREER RECOMMENDATIONS\n----------------------\n"

  for item in roles:
    report += (
        f"\n{item['role']}: {item['percentage']}%"
        f"\nMatched: {', '.join(item['matched']) or 'None'}"
        f"\nMissing: {', '.join(item['missing']) or 'None'}\n"
    )

  report += "\n======================================\nGenerated by CareerMind AI"
  return report



# =========================================================
# GEMINI AI ASSISTANT HELPERS
# =========================================================
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")


def get_gemini_api_key():
  key = ""
  try:
    key = st.secrets.get("GEMINI_API_KEY", "")
  except Exception:
    key = ""
  return (key or os.environ.get("GEMINI_API_KEY", "")).strip()


def build_gemini_system_prompt():
  skills = st.session_state.get("skills", [])
  domain = st.session_state.get("predicted_career_domain", "")
  top_roles = ""
  if skills:
    top_roles = ", ".join(
        f"{r['role']} ({r['percentage']}%)" for r in recommend_roles(skills)[:3]
    )

  return (
      "You are CareerMind AI's career assistant for students and early-career "
      "professionals. Give practical, friendly, concise career guidance: "
      "career paths, skills to learn, learning plans, resume tips and interview "
      "preparation. If the user writes in Telugu, reply in Telugu. Do not "
      "invent job-placement guarantees.\n\n"
      "User context from the app:\n"
      f"- Skills found in resume: {', '.join(skills) if skills else 'not analyzed yet'}\n"
      f"- ML-predicted career domain: {domain or 'not available'}\n"
      f"- Top role matches: {top_roles or 'not available'}"
  )


def ask_gemini(history):
  """history: list of {"role": "user"|"assistant", "content": str}"""
  api_key = get_gemini_api_key()
  if not api_key:
    raise RuntimeError("GEMINI_API_KEY is not configured.")

  contents = [
      {
          "role": "user" if m["role"] == "user" else "model",
          "parts": [{"text": m["content"]}],
      }
      for m in history
  ]

  response = requests.post(
      f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
      headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
      json={
          "system_instruction": {"parts": [{"text": build_gemini_system_prompt()}]},
          "contents": contents,
      },
      timeout=60,
  )

  if response.status_code != 200:
    try:
      detail = response.json().get("error", {}).get("message", response.text)
    except Exception:
      detail = response.text
    raise RuntimeError(f"Gemini API error {response.status_code}: {detail}")

  data = response.json()
  try:
    parts = data["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts).strip() or "No response received."
  except (KeyError, IndexError):
    raise RuntimeError("Gemini returned no answer (the response may have been blocked).")


SKILL_CATEGORIES = {
    "💻 Programming": ["python", "java", "c", "c++", "javascript", "typescript", "oop", "data structures"],
    "🌐 Web Development": ["html", "css", "react", "node.js", "express.js", "bootstrap", "flask", "rest api"],
    "📊 Data & ML": ["machine learning", "pandas", "numpy", "scikit-learn", "power bi", "data analysis", "excel", "sql", "mongodb"],
    "☁️ Cloud & Security": ["aws", "cloud computing", "linux", "docker", "git", "cybersecurity", "networking"],
    "🤝 Soft Skills": ["problem solving", "communication", "teamwork", "leadership"],
}

# =========================================================
# CUSTOM CSS (EXACT LAYOUT & AVATAR OVERLAP)
# =========================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #F5F4FC 0%, #EEF1FB 50%, #F7F2FC 100%);
    color: #302B49;
}

/* Hide default Streamlit top bar & collapse arrow */
#MainMenu {visibility: hidden;}
header {visibility: hidden;}
footer {visibility: hidden;}
[data-testid="stSidebarCollapseButton"] {display: none;}

.block-container {
    padding-top: 1.1rem !important;
    padding-bottom: 0.8rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 100% !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F6F4FD 0%, #EFEBF9 100%);
    border-right: 1px solid #E5E0F5;
    min-width: 235px !important;
    max-width: 235px !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding: 1.1rem 0.9rem;
}

.brand-box {
    text-align: center;
    margin-bottom: 10px;
}

.brand-icon {
    width: 44px;
    height: 44px;
    margin: 0 auto 6px auto;
    background: linear-gradient(135deg, #6A48F5, #9878FF);
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
    box-shadow: 0 6px 14px rgba(106, 72, 245, 0.25);
}

.brand {
    color: #2B234A;
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    line-height: 1.1;
}

.brand-sub {
    color: #8A82A3;
    font-size: 10.5px;
    margin-top: 2px;
}

.sidebar-label {
    color: #9B93B1;
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 1.2px;
    margin: 14px 0 6px 6px;
}

/* Sidebar Radio Styled as Rounded Purple Pills */
div[role="radiogroup"] > label {
    background: transparent !important;
    padding: 8px 14px !important;
    border-radius: 22px !important;
    margin-bottom: 3px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    color: #4D456B !important;
    transition: all 0.2s ease;
}

div[role="radiogroup"] > label:hover {
    background: #E7E1FA !important;
    color: #5D3FD3 !important;
}

div[role="radiogroup"] > label[data-checked="true"] {
    background: linear-gradient(90deg, #6842FF 0%, #8459FF 100%) !important;
    color: #FFFFFF !important;
    box-shadow: 0 5px 14px rgba(104, 66, 255, 0.28) !important;
}

div[role="radiogroup"] > label[data-checked="true"] p {
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

div[role="radiogroup"] label > div:first-child {
    display: none !important;
}

.workspace-card {
    background: linear-gradient(160deg, #F1ECFF 0%, #E1D6FF 100%);
    border: 1px solid #DCD0FA;
    border-radius: 16px;
    padding: 13px;
    margin-top: 12px;
    overflow: hidden;
}

.workspace-title {
    color: #362B5E;
    font-size: 12.5px;
    font-weight: 800;
}

.workspace-description {
    color: #6B618A;
    font-size: 10px;
    line-height: 1.4;
    margin-top: 4px;
    margin-bottom: 14px;
}

.profile-card {
    background: white;
    border: 1px solid #E6E1F2;
    border-radius: 14px;
    padding: 9px 11px;
    margin-top: 10px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.profile-name {
    color: #2B234A;
    font-size: 11.5px;
    font-weight: 800;
}

.profile-description {
    color: #9189A6;
    font-size: 9.5px;
}

/* Search Input Styling */
div[data-testid="stTextInput"] input {
    background: #FFFFFF !important;
    border-radius: 22px !important;
    border: 1px solid #E9E5F5 !important;
    padding: 7px 16px !important;
    font-size: 12px !important;
    box-shadow: 0 3px 10px rgba(104, 66, 255, 0.04) !important;
}

.greeting {
    color: #231D3D;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    font-weight: 800;
    margin-top: 6px;
    margin-bottom: 1px;
}

.greeting-sub {
    color: #827B99;
    font-size: 11.5px;
    margin-bottom: 12px;
}

/* Hero Banner with Overlapping 3D Avatar */
.hero-wrapper {
    position: relative;
    margin-top: 4px;
    margin-bottom: 14px;
}

.hero {
    background: linear-gradient(120deg, #ECE5FF 0%, #E5E8FF 56%, #F3E5FF 100%);
    border: 1px solid rgba(255, 255, 255, 0.85);
    border-radius: 20px;
    padding: 20px 24px;
    min-height: 195px;
    display: flex;
    align-items: center;
    box-shadow: 0 8px 22px rgba(104, 66, 255, 0.06);
}

.hero-left-content {
    max-width: 55%;
    z-index: 2;
}

.hero-tag {
    display: inline-block;
    background: rgba(104, 66, 255, 0.1);
    color: #5E43D6;
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 1px;
    padding: 4px 10px;
    border-radius: 12px;
    margin-bottom: 9px;
}

.hero-title {
    color: #251D44;
    font-family: 'Manrope', sans-serif;
    font-size: 23px;
    line-height: 1.24;
    font-weight: 800;
    margin-bottom: 7px;
}

.hero-description {
    color: #5E567A;
    font-size: 11.5px;
    line-height: 1.5;
    margin-bottom: 12px;
}

.hero-avatar-overlay {
    position: absolute;
    right: 8px;
    bottom: -4px;
    width: 44%;
    display: flex;
    justify-content: flex-end;
    align-items: flex-end;
    z-index: 3;
    pointer-events: none;
}

.hero-avatar-overlay img {
    width: 255px;
    max-width: 100%;
    height: auto;
    object-fit: contain;
    mix-blend-mode: multiply;
    filter: drop-shadow(0 8px 16px rgba(55, 38, 115, 0.14));
}

.section-title {
    color: #251D44;
    font-family: 'Manrope', sans-serif;
    font-size: 15px;
    font-weight: 800;
    margin: 10px 0 2px 0;
}

.section-subtitle {
    color: #88819E;
    font-size: 11px;
    margin-bottom: 10px;
}

/* 4 Overview Metric Cards */
.metric-card {
    border-radius: 16px;
    padding: 13px 13px;
    min-height: 112px;
    position: relative;
    border: 1px solid rgba(255,255,255,0.9);
    box-shadow: 0 5px 15px rgba(36, 28, 72, 0.035);
}

.metric-purple { background: linear-gradient(135deg, #F3EFFF 0%, #E8E0FF 100%); }
.metric-pink   { background: linear-gradient(135deg, #FFF3EE 0%, #FFE5D9 100%); }
.metric-yellow { background: linear-gradient(135deg, #F1FBF4 0%, #DFF6E7 100%); }
.metric-blue   { background: linear-gradient(135deg, #EEF6FF 0%, #DCEEFF 100%); }

.metric-icon {
    font-size: 17px;
    margin-bottom: 5px;
}

.metric-label {
    color: #6E6787;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.5px;
}

.metric-value {
    color: #251D44;
    font-family: 'Manrope', sans-serif;
    font-size: 19px;
    font-weight: 800;
    margin-top: 2px;
}

.metric-note {
    color: #7F7896;
    font-size: 10px;
    margin-top: 2px;
}

.metric-circle-arrow {
    position: absolute;
    right: 11px;
    bottom: 11px;
    width: 22px;
    height: 22px;
    border-radius: 50%;
    color: white;
    font-size: 11px;
    font-weight: 800;
    display: flex;
    align-items: center;
    justify-content: center;
}

/* Explore Your Tools Horizontal Cards */
.tool-card {
    background: white;
    border: 1px solid #ECE9F5;
    border-radius: 16px;
    padding: 12px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 4px 12px rgba(66, 51, 110, 0.03);
    margin-bottom: 6px;
}

.tool-left {
    display: flex;
    align-items: center;
    gap: 11px;
}

.tool-icon {
    border-radius: 12px;
    width: 40px;
    height: 40px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    flex-shrink: 0;
}

.tool-title {
    color: #251D44;
    font-size: 12.5px;
    font-weight: 800;
    margin-bottom: 2px;
}

.tool-description {
    color: #827B99;
    font-size: 10px;
    line-height: 1.35;
}

.tool-circle-btn {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: linear-gradient(135deg, #6842FF 0%, #8459FF 100%);
    color: white;
    font-size: 11px;
    font-weight: bold;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

/* Right Panel Widgets */
.widget-card {
    background: white;
    border: 1px solid #EAE7F3;
    border-radius: 18px;
    padding: 14px 15px;
    margin-bottom: 12px;
    box-shadow: 0 6px 18px rgba(66, 51, 110, 0.035);
}

.widget-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
}

.widget-title {
    color: #251D44;
    font-family: 'Manrope', sans-serif;
    font-size: 13.5px;
    font-weight: 800;
}

.widget-link {
    color: #6842FF;
    font-size: 10.5px;
    font-weight: 700;
}

.calendar-grid {
    display: grid;
    grid-template-columns: repeat(7, 1fr);
    gap: 2px;
    text-align: center;
}

.calendar-day {
    color: #9A93B0;
    font-size: 9.5px;
    font-weight: 700;
    padding: 4px 0;
}

.calendar-date {
    color: #463F63;
    font-size: 10.5px;
    font-weight: 600;
    padding: 5px 0;
    border-radius: 50%;
}

.calendar-today {
    background: linear-gradient(135deg, #6842FF, #8459FF);
    color: white;
    font-weight: 800;
    box-shadow: 0 3px 8px rgba(104, 66, 255, 0.35);
}

.suggested-note {
    background: #F3EFFF;
    color: #5D43C6;
    border-radius: 10px;
    padding: 7px 10px;
    margin-top: 10px;
    font-size: 10.5px;
    font-weight: 700;
}

.insight-item {
    border-radius: 12px;
    padding: 9px 11px;
    margin-top: 7px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.insight-title {
    color: #251D44;
    font-size: 11px;
    font-weight: 800;
}

.insight-description {
    color: #6B6485;
    font-size: 9.5px;
    line-height: 1.35;
    margin-top: 2px;
}

.tagline {
    background: linear-gradient(90deg, rgba(236,229,255,0.65) 0%, rgba(243,229,255,0.9) 50%, rgba(236,229,255,0.65) 100%);
    border-radius: 14px;
    text-align: center;
    color: #6842FF;
    font-size: 11.5px;
    font-weight: 800;
    padding: 8px;
    margin-top: 8px;
    letter-spacing: 0.3px;
}

/* Primary Purple Pill Buttons */
div.stButton > button {
    border-radius: 20px !important;
    border: none !important;
    background: linear-gradient(90deg, #6842FF 0%, #8459FF 100%) !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    font-size: 11.5px !important;
    padding: 0.35rem 1rem !important;
    box-shadow: 0 4px 12px rgba(104, 66, 255, 0.22) !important;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #5832F0 0%, #7449F0 100%) !important;
    color: #FFFFFF !important;
}

.stProgress > div > div > div > div {
    background-color: #6842FF;
}

.footer {
    text-align: center;
    color: #9A93B0;
    font-size: 10px;
    padding: 12px 0 4px 0;
}
/* Profile page */
button[data-baseweb="tab"] p { font-weight: 700 !important; font-size: 13px !important; }

.pf-hero {
    background: linear-gradient(120deg, #6842FF 0%, #8B5CF6 60%, #A78BFA 100%);
    border-radius: 22px;
    padding: 22px 26px;
    display: flex;
    align-items: center;
    gap: 22px;
    color: #FFFFFF;
    box-shadow: 0 10px 26px rgba(104, 66, 255, 0.22);
    margin-bottom: 14px;
}

.pf-avatar-img, .pf-avatar-initial {
    width: 92px;
    height: 92px;
    border-radius: 50%;
    flex-shrink: 0;
    border: 4px solid rgba(255, 255, 255, 0.85);
}

.pf-avatar-img { object-fit: cover; }

.pf-avatar-initial {
    background: rgba(255, 255, 255, 0.2);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 38px;
    font-weight: 800;
}

.pf-name { font-family: 'Manrope', sans-serif; font-size: 24px; font-weight: 800; line-height: 1.2; }
.pf-headline { font-size: 13px; opacity: 0.92; margin-top: 2px; }
.pf-meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.pf-meta span { background: rgba(255, 255, 255, 0.18); border-radius: 14px; padding: 4px 11px; font-size: 11px; font-weight: 600; }
.pf-bar { height: 7px; background: rgba(255, 255, 255, 0.25); border-radius: 6px; margin-top: 12px; max-width: 320px; }
.pf-bar > div { height: 100%; background: #FFFFFF; border-radius: 6px; }
.pf-bar-label { font-size: 10.5px; margin-top: 4px; opacity: 0.92; font-weight: 600; }

.pf-card { background: #FFFFFF; border: 1px solid #ECE9F5; border-radius: 16px; padding: 14px 18px; margin-bottom: 12px; box-shadow: 0 4px 12px rgba(66, 51, 110, 0.03); }
.pf-card-title { font-weight: 800; font-size: 13.5px; color: #251D44; margin-bottom: 8px; }
.pf-row { display: flex; justify-content: space-between; gap: 12px; padding: 8px 0; border-bottom: 1px solid #F1EEF9; font-size: 12.5px; }
.pf-row:last-child { border-bottom: none; }
.pf-label { color: #8A82A3; font-weight: 600; }
.pf-value { color: #251D44; font-weight: 700; text-align: right; word-break: break-word; }
.pf-value a { color: #6842FF; text-decoration: none; }
.pf-muted { color: #B3ACC6; font-weight: 500; }
.pf-about { color: #4D456B; font-size: 13px; line-height: 1.6; }
.pf-chip { display: inline-block; background: #F1ECFF; color: #5D43C6; border-radius: 14px; padding: 4px 11px; margin: 3px 4px 3px 0; font-size: 11.5px; font-weight: 700; }
</style>
""",
    unsafe_allow_html=True,
)


# =========================================================
# CAREERMIND AI - USER AUTHENTICATION
# =========================================================
DB_PATH = Path(__file__).resolve().parent / "careermind_users.db"
PASSWORD_ITERATIONS = 310000

def init_auth_database():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                salt TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        columns = [
            row[1] for row in conn.execute("PRAGMA table_info(users)")
        ]
        if "avatar" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN avatar BLOB")
        if "resume_text" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN resume_text TEXT DEFAULT ''")
        if "resume_name" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN resume_name TEXT DEFAULT ''")
        if "skills_json" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN skills_json TEXT DEFAULT '[]'")
        if "predicted_career_domain" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN predicted_career_domain TEXT DEFAULT ''")
        for profile_column in (
            "phone", "location", "headline", "education",
            "bio", "linkedin", "github", "target_role",
        ):
            if profile_column not in columns:
                conn.execute(
                    f"ALTER TABLE users ADD COLUMN {profile_column} TEXT DEFAULT ''"
                )

def make_password_hash(password, salt=None):
    if salt is None:
        salt = os.urandom(16).hex()

    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PASSWORD_ITERATIONS,
    ).hex()

    return salt, password_hash

def save_user_resume():
    email = st.session_state.get("user_email", "")
    if not email:
        return

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            UPDATE users
            SET resume_text = ?, resume_name = ?,
                skills_json = ?, predicted_career_domain = ?
            WHERE email = ?
            """,
            (
                st.session_state.get("resume_text", ""),
                st.session_state.get("resume_name", ""),
                json.dumps(st.session_state.get("skills", [])),
                st.session_state.get("predicted_career_domain", ""),
                email,
            ),
        )


def load_user_resume(email):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute(
            """
            SELECT resume_text, resume_name, skills_json,
                   predicted_career_domain
            FROM users WHERE email = ?
            """,
            (email,),
        ).fetchone()

    if row:
        st.session_state.resume_text = row[0] or ""
        st.session_state.resume_name = row[1] or ""
        st.session_state.skills = json.loads(row[2] or "[]")
        st.session_state.predicted_career_domain = row[3] or ""

PROFILE_FIELDS = [
    "phone", "location", "headline", "education",
    "bio", "linkedin", "github", "target_role",
]


def get_profile():
  email = st.session_state.get("user_email", "")
  if st.session_state.get("_profile_email") != email or "profile_data" not in st.session_state:
    with sqlite3.connect(DB_PATH) as conn:
      row = conn.execute(
          f"SELECT {', '.join(PROFILE_FIELDS)}, created_at FROM users WHERE email = ?",
          (email,),
      ).fetchone()
    data = {k: "" for k in PROFILE_FIELDS}
    data["created_at"] = ""
    if row:
      for index, key in enumerate(PROFILE_FIELDS):
        data[key] = row[index] or ""
      data["created_at"] = str(row[-1] or "")
    st.session_state.profile_data = data
    st.session_state._profile_email = email
  return st.session_state.profile_data


def save_profile(changes):
  email = st.session_state.get("user_email", "")
  data = {**get_profile(), **changes}
  with sqlite3.connect(DB_PATH) as conn:
    conn.execute(
        "UPDATE users SET " + ", ".join(f"{k} = ?" for k in PROFILE_FIELDS)
        + " WHERE email = ?",
        [data.get(k, "") for k in PROFILE_FIELDS] + [email],
    )
  st.session_state.profile_data = data


def save_user_name(new_name):
  email = st.session_state.get("user_email", "")
  with sqlite3.connect(DB_PATH) as conn:
    conn.execute("UPDATE users SET name = ? WHERE email = ?", (new_name, email))
  st.session_state.user_name = new_name


def change_user_password(current_password, new_password):
  email = st.session_state.get("user_email", "")
  with sqlite3.connect(DB_PATH) as conn:
    row = conn.execute(
        "SELECT salt, password_hash FROM users WHERE email = ?", (email,)
    ).fetchone()
    if not row:
      return False
    _, entered_hash = make_password_hash(current_password, row[0])
    if not hmac.compare_digest(entered_hash, row[1]):
      return False
    salt, new_hash = make_password_hash(new_password)
    conn.execute(
        "UPDATE users SET salt = ?, password_hash = ? WHERE email = ?",
        (salt, new_hash, email),
    )
  return True


def profile_completeness():
  profile = get_profile()
  checks = [
      bool(st.session_state.get("user_name")),
      bool(st.session_state.get("profile_photo")),
      bool(st.session_state.get("resume_text")),
  ] + [bool(profile.get(k)) for k in PROFILE_FIELDS]
  return round(sum(checks) / len(checks) * 100)


def normalize_url(value):
  value = (value or "").strip()
  if value and not value.lower().startswith(("http://", "https://")):
    value = "https://" + value
  return value


init_auth_database()

if not st.session_state.get("authenticated", False):

    st.markdown(
        """
        <div style="text-align:center;padding:55px 10px 20px;">
            <div style="font-size:42px;">🚀</div>
            <h1 style="color:#6842FF;">CareerMind AI</h1>
            <p style="color:#827B99;font-size:16px;">
                Your career, reimagined.
            </p>
            <p style="color:#827B99;">
                Sign in or create an account to continue.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, center, right = st.columns([1, 1.5, 1])

    with center:
        login_tab, signup_tab = st.tabs(["Login", "Create Account"])

        with login_tab:
            with st.form("login_form"):
                login_email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email",
                ).strip().lower()

                login_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                )

                login_submit = st.form_submit_button(
                    "Login",
                    use_container_width=True,
                )

            if login_submit:
                with sqlite3.connect(DB_PATH) as conn:
                    user = conn.execute(
                        "SELECT name, salt, password_hash, avatar FROM users WHERE email = ?",
                        (login_email,),
                    ).fetchone()

                if user:
                    _, entered_hash = make_password_hash(
                        login_password, user[1]
                    )

                    if hmac.compare_digest(entered_hash, user[2]):
                        st.session_state.authenticated = True
                        st.session_state.user_name = user[0]
                        st.session_state.user_email = login_email
                        st.session_state.profile_photo = user[3]
                        load_user_resume(login_email)
                        st.session_state.nav_page = "Dashboard"
                        st.success("Login successful!")
                        st.rerun()
                    else:
                        st.error("Incorrect email or password.")
                else:
                    st.error("Account not found. Please create an account.")

        with signup_tab:
            with st.form("signup_form"):
                signup_name = st.text_input(
                    "Full Name",
                    placeholder="Enter your name",
                ).strip()

                signup_email = st.text_input(
                    "Email Address",
                    placeholder="Enter your email",
                ).strip().lower()

                signup_password = st.text_input(
                    "Create Password",
                    type="password",
                    placeholder="Minimum 8 characters",
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter password",
                )

                signup_submit = st.form_submit_button(
                    "Create Account",
                    use_container_width=True,
                )

            if signup_submit:
                if not signup_name or not signup_email:
                    st.error("Please enter your name and email.")
                elif "@" not in signup_email or "." not in signup_email:
                    st.error("Please enter a valid email address.")
                elif len(signup_password) < 8:
                    st.error("Password must contain at least 8 characters.")
                elif signup_password != confirm_password:
                    st.error("Passwords do not match.")
                else:
                    salt, password_hash = make_password_hash(signup_password)

                    try:
                        with sqlite3.connect(DB_PATH) as conn:
                            conn.execute(
                                """
                                INSERT INTO users
                                (name, email, salt, password_hash)
                                VALUES (?, ?, ?, ?)
                                """,
                                (
                                    signup_name,
                                    signup_email,
                                    salt,
                                    password_hash,
                                ),
                            )

                        st.session_state.authenticated = True
                        st.session_state.user_name = signup_name
                        st.session_state.user_email = signup_email
                        st.session_state.profile_photo = None
                        st.session_state.resume_text = ""
                        st.session_state.resume_name = ""
                        st.session_state.skills = []
                        st.session_state.predicted_career_domain = ""
                        st.session_state.nav_page = "Dashboard"
                        st.success("Account created successfully!")
                        st.rerun()

                    except sqlite3.IntegrityError:
                        st.error("This email is already registered. Please login.")

    st.stop()

# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:

  st.markdown(
      """
        <div class="brand-box">
            <div class="brand-icon">🚀</div>
            <div class="brand">CareerMind AI</div>
            <div class="brand-sub">Your career, reimagined.</div>
        </div>
    """,
      unsafe_allow_html=True,
  )

  st.markdown('<div class="sidebar-label">MAIN MENU</div>', unsafe_allow_html=True)

  pages = [
      "Dashboard",
      "Resume Analyzer",
      "Skills Overview",
      "Career Recommendations",
      "Skill Gap Analysis",
      "Learning Roadmap",
      "Ask Gemini",
      "Model Comparison",
      "Reports",
      "My Profile",
  ]

  st.radio("Navigation", pages, key="nav_page", label_visibility="collapsed")

  st.markdown(
      """
    <div class="workspace-card">
        <div class="workspace-title">✨ Career Journey</div>
        <div class="workspace-description">
            Your personal AI-powered space to discover,
            develop, and achieve your career goals.
        </div>
        <svg viewBox="0 0 200 48" style="width:100%; height:42px; display:block; margin-bottom:-13px;">
            <path d="M0,40 Q70,36 95,24 T175,14 L200,14 L200,48 L0,48 Z" fill="#C9BAFF" opacity="0.45"/>
            <path d="M12,48 C58,42 80,28 165,16" stroke="#FFFFFF" stroke-width="9" fill="none" stroke-linecap="round"/>
            <path d="M12,48 C58,42 80,28 165,16" stroke="#8358FF" stroke-width="1.5" stroke-dasharray="4,4" fill="none"/>
            <text x="162" y="16" font-size="13">🚩</text>
        </svg>
    </div>
    """,
      unsafe_allow_html=True,
  )

  mini_avatar = (
      f'<img src="data:image/png;base64,{hero_b64}" style="width:30px;'
      ' height:30px; border-radius:50%; object-fit:cover; border:2px solid'
      ' #8358FF;">'
      if hero_b64
      else '<div style="font-size:22px;">👩🏻‍🎓</div>'
  )

  side_profile = get_profile()
  side_name = html_lib.escape(st.session_state.get("user_name", "User"))
  side_headline = html_lib.escape(
      (side_profile.get("headline") or "Student workspace")[:30]
  )

  st.markdown(
      f"""
    <div class="profile-card">
        <div style="display:flex;gap:9px;align-items:center;">
            {mini_avatar}
            <div>
                <div class="profile-name">{side_name}</div>
                <div class="profile-description">{side_headline}</div>
            </div>
        </div>
        <div style="color:#827B99; font-size:12px;">⌄</div>
    </div>
    """,
      unsafe_allow_html=True,
  )

  st.markdown(f"**Signed in as:** {st.session_state.get('user_name', 'User')}")

  if st.button("Logout", key="logout_btn", use_container_width=True):
    for key in list(st.session_state.keys()):
      del st.session_state[key]
    st.rerun()

  st.markdown(
      '<div class="footer">CareerMind AI • 2026</div>', unsafe_allow_html=True
  )


page = st.session_state.nav_page


# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":

  # MAIN SPLIT: LEFT DASHBOARD (2.35) + RIGHT PLANNER/INSIGHTS (1)
  main_column, right_column = st.columns([2.35, 1], gap="medium")

  with main_column:
    # SEARCH BAR
    search_text = st.text_input(
        "Search",
        placeholder="🔍  Search careers, skills...",
        label_visibility="collapsed",
        key="dashboard_search",
    )

    if search_text:
      search_matches = [
          role for role in ROLE_SKILLS if search_text.lower() in role.lower()
      ]
      if search_matches:
        st.caption("Matching careers: " + ", ".join(search_matches))
      else:
        st.caption(
            "Search for a career such as Python Developer or Data Analyst."
        )

    # GREETING
    st.markdown(
        '<div class="greeting">Good day! ✨</div>', unsafe_allow_html=True
    )
    st.markdown(
        '<div class="greeting-sub">Let’s make your next career move a great'
        " one.</div>",
        unsafe_allow_html=True,
    )

    # HERO BANNER WITH OVERLAPPING 3D GIRL AVATAR
    avatar_html = (
        f'<img src="data:image/png;base64,{hero_b64}" alt="Career Explorer">'
        if hero_b64
        else '<div style="font-size:90px; padding:15px;">👩🏻‍💻🎯</div>'
    )

    st.markdown(
        f"""
        <div class="hero-wrapper">
            <div class="hero">
                <div class="hero-left-content">
                    <div class="hero-tag">YOUR PERSONAL CAREER COMPANION</div>
                    <div class="hero-title">
                        Discover your potential.<br>
                        Design your future. 🌷
                    </div>
                    <div class="hero-description">
                        Your skills tell a story. Let AI help you understand your strengths,
                        find exciting career opportunities and plan your next steps.
                    </div>
                </div>
                <div class="hero-avatar-overlay">
                    {avatar_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Start Exploring →", key="hero_explore"):
      go_to_page("Resume Analyzer")
      st.rerun()

    # DASHBOARD VALUES (EXACT LOGIC PRESERVED)
    has_resume = bool(st.session_state.resume_text)
    skills = st.session_state.skills
    career_matches = len(recommend_roles(skills)) if skills else "—"

    learning_count = "—"
    if skills:
      learning_count = len([
          skill
          for skill in ROLE_SKILLS["Full Stack Developer"]
          if skill not in skills
      ])

    resume_status = "Analyzed" if has_resume else "Pending"
    skills_display = len(skills) if skills else "—"

    # CAREER OVERVIEW
    st.markdown(
        '<div class="section-title">📊 Your Career Overview</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Your activity will appear here as you'
        " use the platform.</div>",
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(4, gap="small")

    metrics = [
        ("📄", "RESUME STATUS", resume_status,
         "Resume analyzed" if has_resume else "Upload your resume",
         "metric-purple", "#7B57FF", "Resume Analyzer"),
        ("🎯", "CAREER MATCHES", career_matches,
         "Discover suitable roles", "metric-pink", "#FB8C46",
         "Career Recommendations"),
        ("⚡", "SKILLS FOUND", skills_display,
         "Skills from your resume", "metric-yellow", "#22C55E",
         "Skills Overview"),
        ("📘", "LEARNING PLAN", learning_count,
         "Your learning roadmap", "metric-blue", "#3B82F6",
         "Learning Roadmap"),
    ]

    metric_columns = st.columns(4, gap="small")

    for col, item in zip(metric_columns, metrics):
      with col:
        st.markdown(
            f"""
            <div class="metric-card {item[4]}">
                <div class="metric-icon">{item[0]}</div>
                <div class="metric-label">{item[1]}</div>
                <div class="metric-value">{item[2]}</div>
                <div class="metric-note">{item[3]}</div>
                <div class="metric-circle-arrow" style="background:{item[5]};">→</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open →", key=f"metric_{item[1]}", use_container_width=True):
          go_to_page(item[6])
          st.rerun()

    # EXPLORE YOUR TOOLS (2x2 GRID)
    st.markdown(
        '<div class="section-title" style="margin-top:14px;">🚀 Explore Your'
        " Tools</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-subtitle">Everything you need to move forward in'
        " your career journey.</div>",
        unsafe_allow_html=True,
    )

    tool_data = [
        (
            "🔍",
            "#EFEAFF",
            "Resume Analyzer",
            "Understand your resume, extract skills and discover areas to"
            " improve.",
            "Resume Analyzer",
        ),
        (
            "🧭",
            "#EEF2FF",
            "Explore Careers",
            "Find career paths that align with your skills and interests.",
            "Career Recommendations",
        ),
        (
            "📶",
            "#EAF4FF",
            "Skill Gap Analysis",
            "Identify missing skills and discover what to learn next.",
            "Skill Gap Analysis",
        ),
        (
            "🎓",
            "#FFF4E5",
            "Learning Roadmap",
            "Build a personalized learning plan for your dream career.",
            "Learning Roadmap",
        ),
    ]

    row_one = st.columns(2, gap="small")
    for col, item in zip(row_one, tool_data[:2]):
      with col:
        st.markdown(
            f"""
                <div class="tool-card">
                    <div class="tool-left">
                        <div class="tool-icon" style="background:{item[1]};">{item[0]}</div>
                        <div>
                            <div class="tool-title">{item[2]}</div>
                            <div class="tool-description">{item[3]}</div>
                        </div>
                    </div>
                    <div class="tool-circle-btn">→</div>
                </div>
                """,
            unsafe_allow_html=True,
        )
        if st.button(
            f"Open {item[2]}", key=f"tool_{item[2]}", use_container_width=True
        ):
          go_to_page(item[4])
          st.rerun()

    row_two = st.columns(2, gap="small")
    for col, item in zip(row_two, tool_data[2:]):
      with col:
        st.markdown(
            f"""
                <div class="tool-card">
                    <div class="tool-left">
                        <div class="tool-icon" style="background:{item[1]};">{item[0]}</div>
                        <div>
                            <div class="tool-title">{item[2]}</div>
                            <div class="tool-description">{item[3]}</div>
                        </div>
                    </div>
                    <div class="tool-circle-btn">→</div>
                </div>
                """,
            unsafe_allow_html=True,
        )
        if st.button(
            f"Open {item[2]}", key=f"tool_{item[2]}", use_container_width=True
        ):
          go_to_page(item[4])
          st.rerun()

  # RIGHT COLUMN (TOP BAR + CAREER PLANNER + QUICK INSIGHTS)
  with right_column:

    top_ai, top_bell, top_profile = st.columns(
        [1.8, 0.55, 0.9], vertical_alignment="center"
    )

    with top_ai:
      if st.button("✦ Ask Gemini", use_container_width=True):
        go_to_page("Ask Gemini")
        st.rerun()

    with top_bell:
      st.markdown(
          "<div style='position:relative; background:white; width:32px;"
          " height:32px; border-radius:50%; display:flex; align-items:center;"
          " justify-content:center; border:1px solid #ECE9FA; font-size:14px;"
          " margin:auto;'>🔔<span style='position:absolute; top:5px; right:6px;"
          " width:6px; height:6px; background:#EF4444;"
          " border-radius:50%;'></span></div>",
          unsafe_allow_html=True,
      )

    with top_profile:
      user_name = st.session_state.get("user_name", "User")
      user_email = st.session_state.get("user_email", "")
      profile_photo = st.session_state.get("profile_photo")
      user_initial = user_name.strip()[:1].upper() if user_name.strip() else "U"

      photo_col, menu_col = st.columns([1, 1.3], vertical_alignment="center")

      with photo_col:
        if profile_photo:
          st.image(profile_photo, width=42)
        else:
          st.markdown(
              f"""<div style="width:38px;height:38px;border-radius:50%;
              background:linear-gradient(135deg,#6842FF,#A78BFA);
              color:white;display:flex;align-items:center;
              justify-content:center;font-size:17px;font-weight:800;
              margin:auto;">{user_initial}</div>""",
              unsafe_allow_html=True,
          )

      with menu_col:
        with st.popover("Profile"):
          st.markdown(f"### {user_name}")
          st.caption(user_email)
          popover_pct = profile_completeness()
          st.progress(popover_pct / 100)
          st.caption(f"Profile {popover_pct}% complete")

          if st.button("👤 View My Profile", key="popover_view_profile", use_container_width=True):
            go_to_page("My Profile")
            st.rerun()

          if st.button("Logout", key="top_profile_logout", use_container_width=True):
            for key in list(st.session_state.keys()):
              del st.session_state[key]
            st.rerun()

    # CAREER PLANNER CALENDAR
    today = date.today()
    st.session_state.setdefault("calendar_month_offset", 0)

    month_index = (
        today.year * 12 + today.month - 1
        + st.session_state.calendar_month_offset
    )
    calendar_year = month_index // 12
    calendar_month = month_index % 12 + 1

    calendar_date = date(calendar_year, calendar_month, 1)
    calendar.setfirstweekday(calendar.SUNDAY)
    month_days = calendar.monthcalendar(calendar_year, calendar_month)

    st.markdown(
        """
        <div class="widget-card" style="margin-top:8px;">
            <div class="widget-header">
                <span class="widget-title">📅 Career Planner</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    prev_col, month_col, next_col, view_col = st.columns(
        [0.5, 2.5, 0.5, 1.3]
    )

    with prev_col:
        if st.button("‹", key="calendar_previous"):
            st.session_state.calendar_month_offset -= 1
            st.rerun()

    with month_col:
        st.markdown(
            f"<div style='text-align:center;padding-top:8px;font-weight:800;'>"
            f"{calendar_date.strftime('%B %Y')}</div>",
            unsafe_allow_html=True,
        )

    with next_col:
        if st.button("›", key="calendar_next"):
            st.session_state.calendar_month_offset += 1
            st.rerun()

    with view_col:
        if st.button("View All →", key="planner_view_all"):
            go_to_page("Learning Roadmap")
            st.rerun()

    calendar_html = """
    <div class="widget-card">
        <div class="calendar-grid">
    """

    for day_name in ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]:
        calendar_html += f'<div class="calendar-day">{day_name}</div>'

    for week in month_days:
        for day_number in week:
            if day_number == 0:
                calendar_html += '<div class="calendar-date"></div>'
            elif (
                calendar_year == today.year
                and calendar_month == today.month
                and day_number == today.day
            ):
                calendar_html += (
                    f'<div class="calendar-date calendar-today">{day_number}</div>'
                )
            else:
                calendar_html += (
                    f'<div class="calendar-date">{day_number}</div>'
                )

    calendar_html += "</div></div>"

    st.markdown(calendar_html, unsafe_allow_html=True)

    if st.button("✨ Upload your resume", key="planner_upload_resume"):
        go_to_page("Resume Analyzer")
        st.rerun()

    # QUICK INSIGHTS
    current_insight_skills = st.session_state.get("skills", [])
    predicted_domain = st.session_state.get("predicted_career_domain")

    insight_role = st.session_state.get(
        "roadmap_role", next(iter(ROLE_SKILLS))
    )

    role_skills = ROLE_SKILLS.get(insight_role, [])
    missing_insight_skills = [
        skill for skill in role_skills
        if skill not in current_insight_skills
    ]

    total_tasks = len(missing_insight_skills)
    completed_tasks = sum(
        1 for skill in missing_insight_skills
        if f"{insight_role}_{skill}" in st.session_state.completed_tasks
    )

    if predicted_domain:
      career_title = "Your Career Direction"
      career_description = f"Your resume analysis predicts: {predicted_domain}."
    else:
      career_title = "Discover Your Career"
      career_description = "Upload your resume to discover your AI-predicted career domain."

    if current_insight_skills:
      if missing_insight_skills:
        skill_preview = ", ".join(
            skill.title() for skill in missing_insight_skills[:3]
        )
        skill_description = (
            f"Focus on {skill_preview} to strengthen your {insight_role} profile."
        )
        if len(missing_insight_skills) > 3:
          skill_description += f" + {len(missing_insight_skills) - 3} more skills."
      else:
        skill_description = (
            f"You have all the listed skills for {insight_role}. Explore another career goal!"
        )
    else:
      skill_description = "Analyze your resume to discover the skills you can improve."

    if total_tasks:
      progress_description = (
          f"{completed_tasks} of {total_tasks} learning tasks completed "
          f"for {insight_role}."
      )
    elif current_insight_skills:
      progress_description = "Your selected career path has no remaining skill gaps."
    else:
      progress_description = "Your learning progress will appear here after resume analysis."

    st.html(
        textwrap.dedent(f"""
        <div class="widget-card" style="margin-bottom:8px;">
            <div class="widget-header">
                <span class="widget-title">💡 Quick Insights</span>
                <span class="widget-link">Live Updates</span>
            </div>

            <div class="insight-item" style="background:linear-gradient(90deg, #E8FBF0 0%, #F2FDF6 100%);">
                <div style="display:flex; align-items:center; gap:9px;">
                    <span style="font-size:17px;">🚀</span>
                    <div>
                        <div class="insight-title">{career_title}</div>
                        <div class="insight-description">{career_description}</div>
                    </div>
                </div>
                <span style="color:#827B99; font-weight:bold;">›</span>
            </div>

            <div class="insight-item" style="background:linear-gradient(90deg, #FFF3E8 0%, #FFF9F2 100%);">
                <div style="display:flex; align-items:center; gap:9px;">
                    <span style="font-size:17px;">🔥</span>
                    <div>
                        <div class="insight-title">Skills to Improve</div>
                        <div class="insight-description">{skill_description}</div>
                    </div>
                </div>
                <span style="color:#827B99; font-weight:bold;">›</span>
            </div>

            <div class="insight-item" style="background:linear-gradient(90deg, #F1ECFF 0%, #F8F5FF 100%);">
                <div style="display:flex; align-items:center; gap:9px;">
                    <span style="font-size:17px;">🏆</span>
                    <div>
                        <div class="insight-title">Learning Progress</div>
                        <div class="insight-description">{progress_description}</div>
                    </div>
                </div>
                <span style="color:#827B99; font-weight:bold;">›</span>
            </div>
        </div>
        """),
    )

    st.markdown("**Explore your insights:**")
    insight_col1, insight_col2, insight_col3 = st.columns(3)

    with insight_col1:
      if st.button("Explore Career", key="quick_career_btn", use_container_width=True):
        go_to_page("Career Recommendations" if st.session_state.get("skills") else "Resume Analyzer")
        st.rerun()

    with insight_col2:
      if st.button("Improve Skills", key="quick_skills_btn", use_container_width=True):
        go_to_page("Skill Gap Analysis")
        st.rerun()

    with insight_col3:
      if st.button("Continue Learning", key="quick_learning_btn", use_container_width=True):
        go_to_page("Learning Roadmap")
        st.rerun()
    if st.button(
        "View All Insights →",
        use_container_width=True,
        key="insight_view_all",
    ):
      go_to_page("Reports")
      st.rerun()
# BOTTOM TAGLINE
  st.markdown(
      '<div class="tagline">✨ &nbsp; Dream Big &nbsp;•&nbsp; Learn More'
      " &nbsp;•&nbsp; Achieve More</div>",
      unsafe_allow_html=True,
  )


# =========================================================
# RESUME ANALYZER
# =========================================================
elif page == "Resume Analyzer":

  st.title("📄 Resume Analyzer")
  st.caption("Upload your resume and discover your professional strengths.")

  uploaded_file = st.file_uploader(
      "Upload your resume", type=["pdf", "docx"]
  )

  if uploaded_file is not None:
    if st.button("Analyze My Resume ✨", type="primary"):
      try:
        with st.spinner("Analyzing your resume..."):
          extracted_text = extract_resume_text(uploaded_file)

          if not extracted_text:
            st.error("No readable text found in this document.")
          else:
            st.session_state.resume_text = extracted_text
            st.session_state.resume_name = uploaded_file.name
            st.session_state.skills = extract_skills(extracted_text)
            try:
              st.session_state.predicted_career_domain = predict_career_domain(extracted_text)
              st.session_state.career_model_error = ""
            except Exception as model_error:
              st.session_state.predicted_career_domain = ""
              st.session_state.career_model_error = str(model_error)

            save_user_resume()

            st.success("Resume analyzed successfully!")

      except Exception as error:
        st.error(f"Unable to analyze resume: {error}")

  if st.session_state.resume_text:

    skills = st.session_state.skills

    score = calculate_resume_score(st.session_state.resume_text, skills)

    st.subheader("Analysis Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Resume Score", f"{score}/100")
    c2.metric("Skills Found", len(skills))
    c3.metric("Characters Extracted", len(st.session_state.resume_text))

    st.progress(score / 100)

    st.subheader("Identified Skills")

    if skills:
      st.write(", ".join(skill.title() for skill in skills))
    else:
      st.info("No matching skills found.")

    if st.session_state.predicted_career_domain:
      st.subheader("Predicted Career Domain")
      st.success(st.session_state.predicted_career_domain)
      st.caption("SVM prediction based on the full extracted resume text. This is a career-domain estimate, not a job-placement prediction.")
    elif st.session_state.career_model_error:
      st.warning(f"Career prediction unavailable: {st.session_state.career_model_error}")

    with st.expander("View Extracted Resume Text"):
      st.text(st.session_state.resume_text)

    st.caption(
        "This is a basic section-coverage score, not an official ATS score."
    )


# =========================================================
# CAREER RECOMMENDATIONS
# =========================================================
elif page == "Career Recommendations":

  st.title("🎯 Career Recommendations")
  st.caption(
      "Explore career paths based on the skills identified in your resume."
  )

  if not st.session_state.skills:
    st.info("Please upload your resume in Resume Analyzer first.")

  else:
    if st.session_state.predicted_career_domain:
      st.info(f"ML-predicted career domain: **{st.session_state.predicted_career_domain}**")
    results = recommend_roles(st.session_state.skills)

    for index, item in enumerate(results, start=1):

      with st.container(border=True):

        st.subheader(f"{index}. {item['role']}")

        st.progress(item["percentage"] / 100)

        st.markdown(f"**Skill match: {item['percentage']}%**")

        st.markdown("**Matched skills:**")

        st.write(
            ", ".join(item["matched"])
            if item["matched"]
            else "No matched skills yet"
        )

        st.markdown("**Skills to improve:**")

        st.write(
            ", ".join(item["missing"])
            if item["missing"]
            else "You have all listed skills!"
        )

    st.caption(
        "These recommendations are rule-based and use skill overlap. "
        "They are not predictions from a trained ML model."
    )


# =========================================================
# SKILL GAP ANALYSIS
# =========================================================
elif page == "Skill Gap Analysis":

  st.title("🧩 Skill Gap Analysis")

  st.caption(
      "Compare your current skills with your target career requirements."
  )

  selected_role = st.selectbox(
      "Choose your target career", list(ROLE_SKILLS.keys()), key="gap_role"
  )

  required_skills = ROLE_SKILLS[selected_role]
  current_skills = st.session_state.skills

  matched = [skill for skill in required_skills if skill in current_skills]

  missing = [skill for skill in required_skills if skill not in current_skills]

  if not current_skills:
    st.info("Upload your resume first to see your skill gaps.")

  else:
    percentage = round(len(matched) / len(required_skills) * 100)

    st.metric("Your Skill Match", f"{percentage}%")
    st.progress(percentage / 100)

    col1, col2 = st.columns(2)

    with col1:
      with st.container(border=True):
        st.subheader("✅ Skills You Have")

        if matched:
          for skill in matched:
            st.write(f"🟢 {skill.title()}")
        else:
          st.write("No matched skills yet.")

    with col2:
      with st.container(border=True):
        st.subheader("🎯 Skills to Learn")

        if missing:
          for skill in missing:
            st.write(f"🔸 {skill.title()}")
        else:
          st.write("You have all listed skills!")


# =========================================================
# LEARNING ROADMAP
# =========================================================
elif page == "Learning Roadmap":

  st.title("🗺️ Learning Roadmap")
  st.caption("Turn your skill gaps into a practical learning journey.")

  selected_role = st.selectbox(
      "Select your career goal", list(ROLE_SKILLS.keys()), key="roadmap_role"
  )

  current_skills = st.session_state.skills

  missing = [
      skill for skill in ROLE_SKILLS[selected_role] if skill not in current_skills
  ]

  learning_resources = {
      "python": "Practice Python fundamentals and build small projects.",
      "sql": "Learn SQL queries, joins and database concepts.",
      "git": "Learn Git and GitHub version control.",
      "html": "Study HTML structure and semantic elements.",
      "css": "Practice CSS layouts, Flexbox and Grid.",
      "javascript": "Learn JavaScript fundamentals and DOM manipulation.",
      "react": "Build interactive projects using React.",
      "node.js": "Learn backend development with Node.js.",
      "aws": "Explore AWS cloud services and deployment.",
      "cloud computing": "Understand cloud concepts and services.",
      "linux": "Practice Linux commands and shell basics.",
      "docker": "Learn containers and Docker fundamentals.",
      "pandas": "Practice data manipulation using Pandas.",
      "numpy": "Learn numerical computing using NumPy.",
      "machine learning": "Study ML algorithms and practical projects.",
      "scikit-learn": "Practice model building using Scikit-learn.",
      "power bi": "Create dashboards and reports in Power BI.",
      "data analysis": "Practice cleaning and analyzing datasets.",
      "cybersecurity": "Learn security fundamentals and safe labs.",
      "networking": "Study networking concepts and protocols.",
      "flask": "Build Python web applications using Flask.",
      "rest api": "Learn REST API design and integration.",
      "problem solving": "Practice coding problems regularly.",
      "java": "Study Java programming and OOP.",
  }

  if not current_skills:
    st.info("Upload your resume first to get a personalized roadmap.")

  elif not missing:
    st.success("Excellent! You already have all the listed skills for this career path.")
    st.balloons()

  else:
    st.subheader("Your Personalized Learning Tasks")
    st.write(f"Career Goal: **{selected_role}**")

    total = len(missing)
    completed = 0

    for skill in missing:
      task_key = f"{selected_role}_{skill}"
      checked = task_key in st.session_state.completed_tasks

      with st.container(border=True):
        is_checked = st.checkbox(
            f"Learn {skill.title()}",
            value=checked,
            key=f"roadmap_{task_key}"
        )

        if is_checked:
          if task_key not in st.session_state.completed_tasks:
            st.session_state.completed_tasks.append(task_key)
        else:
          if task_key in st.session_state.completed_tasks:
            st.session_state.completed_tasks.remove(task_key)

        if is_checked:
          completed += 1

        st.caption(
            learning_resources.get(
                skill,
                f"Study {skill.title()} and complete a practical mini project."
            )
        )

    remaining = total - completed
    percentage = int((completed / total) * 100) if total else 100

    st.divider()
    st.subheader("Your Learning Progress")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Skills", total)
    col2.metric("Completed", completed)
    col3.metric("Remaining", remaining)

    st.progress(percentage / 100)
    st.write(f"**{percentage}% completed**")

    if completed == total:
      st.success("🎉 Congratulations! You completed all your learning tasks.")
    elif completed > 0:
      st.info(f"Great progress! Complete the remaining {remaining} skills to reach your goal.")
    else:
      st.info("Start learning your first skill and track your progress here.")
# =========================================================
# SKILLS OVERVIEW
# =========================================================
elif page == "Skills Overview":

  st.title("⚡ Skills Overview")
  st.caption("All the skills identified from your resume, grouped by area.")

  skills = st.session_state.skills

  if not skills:
    st.info("Please upload and analyze your resume first to see your skills.")
    if st.button("Go to Resume Analyzer →", key="skills_go_resume"):
      go_to_page("Resume Analyzer")
      st.rerun()

  else:
    score = calculate_resume_score(st.session_state.resume_text, skills)

    c1, c2, c3 = st.columns(3)
    c1.metric("Skills Found", len(skills))
    c2.metric("Resume Score", f"{score}/100")
    c3.metric("Skill Areas Covered", sum(
        1 for items in SKILL_CATEGORIES.values()
        if any(s in skills for s in items)
    ))

    st.subheader("Your Skills by Area")
    categorized = set()
    for category, items in SKILL_CATEGORIES.items():
      found = [s for s in items if s in skills]
      categorized.update(found)
      with st.container(border=True):
        st.markdown(f"**{category}**  ·  {len(found)}/{len(items)}")
        st.progress(len(found) / len(items))
        st.write(
            ", ".join(s.title() for s in found) if found
            else "No skills found in this area yet."
        )

    others = [s for s in skills if s not in categorized]
    if others:
      with st.container(border=True):
        st.markdown("**🔹 Other**")
        st.write(", ".join(s.title() for s in others))

    st.subheader("How your skills fit each career")
    for item in recommend_roles(skills)[:3]:
      st.write(f"**{item['role']}** — {item['percentage']}% match")
      st.progress(item["percentage"] / 100)

    b1, b2 = st.columns(2)
    with b1:
      if st.button("See Skill Gaps →", key="skills_go_gap", use_container_width=True):
        go_to_page("Skill Gap Analysis")
        st.rerun()
    with b2:
      if st.button("Start Learning →", key="skills_go_learn", use_container_width=True):
        go_to_page("Learning Roadmap")
        st.rerun()


# =========================================================
# ASK GEMINI (AI ASSISTANT)
# =========================================================
elif page == "Ask Gemini":

  st.title("✦ Ask Gemini")
  st.caption("Your AI career assistant. Ask about careers, skills, resumes and learning plans.")

  if not get_gemini_api_key():
    st.warning("Gemini API key is not configured yet.")
    st.markdown(
        "**Setup (one time):**\n"
        "1. Get a free key from [Google AI Studio](https://aistudio.google.com/apikey).\n"
        "2. Create the file `.streamlit/secrets.toml` in your project folder "
        "with the line below.\n"
        "3. Restart Streamlit."
    )
    st.code('GEMINI_API_KEY = "paste-your-key-here"', language="toml")
    st.caption("Do not commit this file to GitHub. Add `.streamlit/secrets.toml` to .gitignore.")

  else:
    history = st.session_state.chat_history

    if not history:
      st.markdown("**Try asking:**")
      suggestions = [
          "Which career suits my skills?",
          "Make me a 30-day learning plan",
          "How can I improve my resume?",
      ]
      cols = st.columns(len(suggestions))
      for col, text in zip(cols, suggestions):
        if col.button(text, key=f"suggest_{text}", use_container_width=True):
          st.session_state.pending_question = text
          st.rerun()

    for message in history:
      with st.chat_message(message["role"]):
        st.markdown(message["content"])

    question = st.chat_input("Ask Gemini about your career...")
    question = st.session_state.pop("pending_question", None) or question

    if question:
      history.append({"role": "user", "content": question})
      with st.chat_message("user"):
        st.markdown(question)

      with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
          try:
            answer = ask_gemini(history)
          except requests.exceptions.RequestException:
            answer = "Could not reach Gemini. Please check your internet connection and try again."
          except Exception as error:
            answer = f"⚠️ {error}"
        st.markdown(answer)
      history.append({"role": "assistant", "content": answer})

    if history and st.button("🗑️ Clear chat", key="clear_chat"):
      st.session_state.chat_history = []
      st.rerun()


# =========================================================
# MY PROFILE
# =========================================================
elif page == "My Profile":

  esc = html_lib.escape
  profile = get_profile()
  user_name = st.session_state.get("user_name", "User")
  user_email = st.session_state.get("user_email", "")
  profile_photo = st.session_state.get("profile_photo")
  skills = st.session_state.get("skills", [])
  completeness = profile_completeness()

  if st.session_state.pop("profile_flash", None):
    st.success("Profile updated successfully.")

  if profile_photo:
    photo_b64 = base64.b64encode(profile_photo).decode()
    avatar_html = f'<img class="pf-avatar-img" src="data:image/png;base64,{photo_b64}">'
  else:
    initial = esc(user_name.strip()[:1].upper() or "U")
    avatar_html = f'<div class="pf-avatar-initial">{initial}</div>'

  meta_chips = [f"✉️ {esc(user_email)}"]
  if profile.get("location"):
    meta_chips.append(f"📍 {esc(profile['location'])}")
  if profile.get("phone"):
    meta_chips.append(f"📞 {esc(profile['phone'])}")
  if st.session_state.get("predicted_career_domain"):
    meta_chips.append(f"🎯 {esc(st.session_state.predicted_career_domain)}")
  meta_html = "".join(f"<span>{chip}</span>" for chip in meta_chips)
  headline_text = esc(profile.get("headline") or "Add a professional headline in Edit Profile")

  st.markdown(
      f'<div class="pf-hero">{avatar_html}<div style="flex:1;">'
      f'<div class="pf-name">{esc(user_name)}</div>'
      f'<div class="pf-headline">{headline_text}</div>'
      f'<div class="pf-meta">{meta_html}</div>'
      f'<div class="pf-bar"><div style="width:{completeness}%;"></div></div>'
      f'<div class="pf-bar-label">Profile {completeness}% complete</div>'
      f'</div></div>',
      unsafe_allow_html=True,
  )

  tab_overview, tab_edit, tab_skills, tab_goals, tab_security = st.tabs(
      ["📋 Overview", "✏️ Edit Profile", "🛠️ Skills & Resume",
       "🎯 Career Goals", "🔒 Security"]
  )

  def pf_row(label, value, link=False):
    if not value:
      shown = '<span class="pf-muted">Not added</span>'
    elif link:
      shown = f'<a href="{esc(value)}" target="_blank">{esc(value)}</a>'
    else:
      shown = esc(value)
    return f'<div class="pf-row"><span class="pf-label">{label}</span><span class="pf-value">{shown}</span></div>'

  # ---------------- OVERVIEW ----------------
  with tab_overview:
    resume_score = (
        f"{calculate_resume_score(st.session_state.resume_text, skills)}/100"
        if st.session_state.get("resume_text") else "—"
    )
    target_role_now = profile.get("target_role", "")
    done_tasks = 0
    total_tasks_now = 0
    if target_role_now in ROLE_SKILLS:
      gaps = [s for s in ROLE_SKILLS[target_role_now] if s not in skills]
      total_tasks_now = len(gaps)
      done_tasks = sum(
          1 for s in gaps
          if f"{target_role_now}_{s}" in st.session_state.completed_tasks
      )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Profile Complete", f"{completeness}%")
    m2.metric("Skills Found", len(skills) if skills else "—")
    m3.metric("Resume Score", resume_score)
    m4.metric("Learning Tasks", f"{done_tasks}/{total_tasks_now}" if total_tasks_now else "—")

    left, right = st.columns(2)
    with left:
      about = esc(profile.get("bio", "")) or '<span class="pf-muted">Tell recruiters about yourself in Edit Profile.</span>'
      st.markdown(
          f'<div class="pf-card"><div class="pf-card-title">👤 About Me</div>'
          f'<div class="pf-about">{about}</div></div>',
          unsafe_allow_html=True,
      )
      st.markdown(
          '<div class="pf-card"><div class="pf-card-title">🔗 Links</div>'
          + pf_row("LinkedIn", profile.get("linkedin", ""), link=True)
          + pf_row("GitHub", profile.get("github", ""), link=True)
          + "</div>",
          unsafe_allow_html=True,
      )
    with right:
      member_since = (profile.get("created_at") or "")[:10]
      st.markdown(
          '<div class="pf-card"><div class="pf-card-title">📇 Personal Details</div>'
          + pf_row("Full name", user_name)
          + pf_row("Email", user_email)
          + pf_row("Phone", profile.get("phone", ""))
          + pf_row("Location", profile.get("location", ""))
          + pf_row("Education", profile.get("education", ""))
          + pf_row("Target role", profile.get("target_role", ""))
          + pf_row("Member since", member_since)
          + "</div>",
          unsafe_allow_html=True,
      )

  # ---------------- EDIT PROFILE ----------------
  with tab_edit:
    st.markdown("##### Profile Photo")
    photo_col, upload_col = st.columns([1, 4], vertical_alignment="center")
    with photo_col:
      if profile_photo:
        st.image(profile_photo, width=90)
      else:
        st.markdown(avatar_html, unsafe_allow_html=True)
    with upload_col:
      uploaded_avatar = st.file_uploader(
          "Upload a new photo (PNG or JPG)",
          type=["png", "jpg", "jpeg"],
          key="profile_photo_upload",
      )
      pb1, pb2 = st.columns(2)
      with pb1:
        if st.button("Save Photo", key="save_profile_photo", use_container_width=True):
          if uploaded_avatar is not None:
            avatar_bytes = uploaded_avatar.getvalue()
            with sqlite3.connect(DB_PATH) as conn:
              conn.execute(
                  "UPDATE users SET avatar = ? WHERE email = ?",
                  (sqlite3.Binary(avatar_bytes), user_email),
              )
            st.session_state.profile_photo = avatar_bytes
            st.session_state.profile_flash = True
            st.rerun()
          else:
            st.warning("Please choose a photo first.")
      with pb2:
        if st.button("Remove Photo", key="remove_profile_photo", use_container_width=True):
          with sqlite3.connect(DB_PATH) as conn:
            conn.execute("UPDATE users SET avatar = NULL WHERE email = ?", (user_email,))
          st.session_state.profile_photo = None
          st.session_state.profile_flash = True
          st.rerun()

    st.divider()
    st.markdown("##### Personal Information")
    with st.form("edit_profile_form"):
      f1, f2 = st.columns(2)
      new_name = f1.text_input("Full Name", value=user_name)
      headline = f2.text_input(
          "Professional Headline", value=profile.get("headline", ""),
          placeholder="e.g. B.Tech CSE Student | Aspiring Data Analyst",
      )
      phone = f1.text_input("Phone", value=profile.get("phone", ""), placeholder="+91 98765 43210")
      location = f2.text_input("Location", value=profile.get("location", ""), placeholder="City, State")
      education = st.text_input(
          "Education", value=profile.get("education", ""),
          placeholder="e.g. B.Tech CSE, XYZ University (2022 – 2026)",
      )
      bio = st.text_area(
          "About Me", value=profile.get("bio", ""), max_chars=400, height=110,
          placeholder="A short introduction about your goals and strengths.",
      )
      l1, l2 = st.columns(2)
      linkedin = l1.text_input("LinkedIn URL", value=profile.get("linkedin", ""), placeholder="linkedin.com/in/yourname")
      github = l2.text_input("GitHub URL", value=profile.get("github", ""), placeholder="github.com/yourname")
      saved = st.form_submit_button("💾 Save Changes", use_container_width=True)

    if saved:
      if not new_name.strip():
        st.error("Full name cannot be empty.")
      elif phone.strip() and not re.fullmatch(r"[+\d][\d\s\-()]{6,19}", phone.strip()):
        st.error("Please enter a valid phone number.")
      else:
        save_user_name(new_name.strip())
        save_profile({
            "headline": headline.strip(),
            "phone": phone.strip(),
            "location": location.strip(),
            "education": education.strip(),
            "bio": bio.strip(),
            "linkedin": normalize_url(linkedin),
            "github": normalize_url(github),
        })
        st.session_state.profile_flash = True
        st.rerun()

  # ---------------- SKILLS & RESUME ----------------
  with tab_skills:
    if not st.session_state.get("resume_text"):
      st.info("No resume analyzed yet. Upload your resume to see your skills here.")
      if st.button("Go to Resume Analyzer →", key="profile_go_resume"):
        go_to_page("Resume Analyzer")
        st.rerun()
    else:
      st.markdown(
          '<div class="pf-card"><div class="pf-card-title">📄 Resume</div>'
          + pf_row("File", st.session_state.get("resume_name", ""))
          + pf_row("Predicted career domain", st.session_state.get("predicted_career_domain", ""))
          + pf_row("Skills identified", str(len(skills)))
          + "</div>",
          unsafe_allow_html=True,
      )
      for category, items in SKILL_CATEGORIES.items():
        found = [s for s in items if s in skills]
        if found:
          chips = "".join(f'<span class="pf-chip">{esc(s.title())}</span>' for s in found)
          st.markdown(
              f'<div class="pf-card"><div class="pf-card-title">{category}</div>{chips}</div>',
              unsafe_allow_html=True,
          )
      b1, b2 = st.columns(2)
      with b1:
        if st.button("Update Resume →", key="profile_update_resume", use_container_width=True):
          go_to_page("Resume Analyzer")
          st.rerun()
      with b2:
        if st.button("View Skills Overview →", key="profile_view_skills", use_container_width=True):
          go_to_page("Skills Overview")
          st.rerun()

  # ---------------- CAREER GOALS ----------------
  with tab_goals:
    role_options = list(ROLE_SKILLS.keys())
    current_target = profile.get("target_role", "")
    chosen_role = st.selectbox(
        "Your target career",
        role_options,
        index=role_options.index(current_target) if current_target in role_options else 0,
        key="profile_target_role",
    )
    if st.button("💾 Save Career Goal", key="profile_save_goal"):
      save_profile({"target_role": chosen_role})
      st.session_state.profile_flash = True
      st.rerun()

    if current_target in ROLE_SKILLS:
      required = ROLE_SKILLS[current_target]
      matched_skills = [s for s in required if s in skills]
      missing_skills = [s for s in required if s not in skills]
      match_pct = round(len(matched_skills) / len(required) * 100)

      st.markdown(f"##### Progress towards **{current_target}**")
      if skills:
        st.progress(match_pct / 100)
        st.caption(f"{match_pct}% skill match")
        g1, g2 = st.columns(2)
        with g1:
          chips = "".join(f'<span class="pf-chip">{esc(s.title())}</span>' for s in matched_skills) or '<span class="pf-muted">None yet</span>'
          st.markdown(f'<div class="pf-card"><div class="pf-card-title">✅ Skills you have</div>{chips}</div>', unsafe_allow_html=True)
        with g2:
          chips = "".join(f'<span class="pf-chip">{esc(s.title())}</span>' for s in missing_skills) or '<span class="pf-muted">You have them all!</span>'
          st.markdown(f'<div class="pf-card"><div class="pf-card-title">🎯 Skills to learn</div>{chips}</div>', unsafe_allow_html=True)
      else:
        st.info("Analyze your resume to see how your skills match this goal.")

      gb1, gb2 = st.columns(2)
      with gb1:
        if st.button("Skill Gap Analysis →", key="profile_go_gap", use_container_width=True):
          go_to_page("Skill Gap Analysis")
          st.rerun()
      with gb2:
        if st.button("Learning Roadmap →", key="profile_go_roadmap", use_container_width=True):
          go_to_page("Learning Roadmap")
          st.rerun()
    else:
      st.info("Choose a target career and save it to track your progress.")

  # ---------------- SECURITY ----------------
  with tab_security:
    st.markdown("##### Change Password")
    with st.form("change_password_form", clear_on_submit=True):
      current_pw = st.text_input("Current password", type="password")
      new_pw = st.text_input("New password", type="password", placeholder="Minimum 8 characters")
      confirm_pw = st.text_input("Confirm new password", type="password")
      pw_submit = st.form_submit_button("Update Password", use_container_width=True)

    if pw_submit:
      if not current_pw or not new_pw:
        st.error("Please fill in all the fields.")
      elif len(new_pw) < 8:
        st.error("New password must contain at least 8 characters.")
      elif new_pw != confirm_pw:
        st.error("New passwords do not match.")
      elif change_user_password(current_pw, new_pw):
        st.success("Password updated successfully.")
      else:
        st.error("Current password is incorrect.")

    st.divider()
    if st.button("Logout", key="profile_logout", use_container_width=True):
      for key in list(st.session_state.keys()):
        del st.session_state[key]
      st.rerun()


# =========================================================
# MODEL COMPARISON
# =========================================================
elif page == "Model Comparison":

  st.title("🤖 Model Comparison")
  st.caption(
      "Compare the performance of machine-learning models trained "
      "to classify career domains."
  )

  results_dir = Path("data/results")
  comparison_path = results_dir / "model_comparison.csv"
  summary_path = results_dir / "training_summary.json"

  if not comparison_path.exists() or not summary_path.exists():
    st.warning("Model evaluation files were not found.")
    st.write("Run the following command in your project terminal:")
    st.code("python -m src.model_training", language="powershell")

  else:
    try:
      comparison_df = pd.read_csv(comparison_path)
      with summary_path.open("r", encoding="utf-8") as summary_file:
        training_summary = json.load(summary_file)

      required_columns = [
          "Model",
          "Accuracy",
          "Precision",
          "Recall",
          "F1-Score",
          "Weighted F1-Score",
      ]

      missing_columns = [
          column for column in required_columns
          if column not in comparison_df.columns
      ]

      if missing_columns:
        st.error(
            "The model comparison CSV is missing these columns: "
            + ", ".join(missing_columns)
        )
      elif comparison_df.empty:
        st.warning("The model comparison file does not contain any results.")
      else:
        comparison_df = comparison_df.sort_values(
            by="Accuracy", ascending=False
        ).reset_index(drop=True)

        best_model_name = training_summary.get(
            "best_model", comparison_df.iloc[0]["Model"]
        )
        best_model_rows = comparison_df[
            comparison_df["Model"] == best_model_name
        ]

        if best_model_rows.empty:
          best_model_rows = comparison_df.iloc[[0]]

        best_model = best_model_rows.iloc[0]

        st.subheader("Best Performing Model")
        st.success(f"Best Model: {best_model_name}")

        metric_columns = st.columns(5)
        metric_columns[0].metric(
            "Accuracy", f"{best_model['Accuracy'] * 100:.2f}%"
        )
        metric_columns[1].metric(
            "Precision", f"{best_model['Precision'] * 100:.2f}%"
        )
        metric_columns[2].metric(
            "Recall", f"{best_model['Recall'] * 100:.2f}%"
        )
        metric_columns[3].metric(
            "F1-Score", f"{best_model['F1-Score'] * 100:.2f}%"
        )
        metric_columns[4].metric(
            "Weighted F1", f"{best_model['Weighted F1-Score'] * 100:.2f}%"
        )

        st.divider()
        st.subheader("Model Performance Comparison")
        st.caption(
            "All values below are calculated from the saved test-set evaluation."
        )

        display_df = comparison_df.copy()
        for column in required_columns[1:]:
          display_df[column] = (display_df[column] * 100).round(2)

        st.dataframe(
            display_df.rename(columns={
                "Accuracy": "Accuracy (%)",
                "Precision": "Precision (%)",
                "Recall": "Recall (%)",
                "F1-Score": "F1-Score (%)",
                "Weighted F1-Score": "Weighted F1 (%)",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Accuracy by Model")
        accuracy_chart = comparison_df.set_index("Model")[["Accuracy"]].copy()
        accuracy_chart["Accuracy"] = accuracy_chart["Accuracy"] * 100
        st.bar_chart(accuracy_chart, y="Accuracy")

        st.divider()
        st.subheader("Training Dataset Details")

        detail_columns = st.columns(4)
        total_records = training_summary.get("total_records", "N/A")
        training_records = training_summary.get("training_records", "N/A")
        testing_records = training_summary.get("testing_records", "N/A")

        detail_columns[0].metric(
            "Total Records",
            f"{total_records:,}" if isinstance(total_records, int) else total_records
        )
        detail_columns[1].metric(
            "Training Records",
            f"{training_records:,}" if isinstance(training_records, int) else training_records
        )
        detail_columns[2].metric(
            "Testing Records",
            f"{testing_records:,}" if isinstance(testing_records, int) else testing_records
        )
        detail_columns[3].metric(
            "Career Domains", training_summary.get("career_domains", "N/A")
        )

        st.write(
            "**Target column:**",
            training_summary.get("target_column", "N/A")
        )
        st.write(
            "**Evaluation method:**",
            training_summary.get("evaluation_method", "N/A")
        )
        st.write(
            "**Random state:**",
            training_summary.get("random_state", "N/A")
        )

        st.subheader("Models Evaluated")
        model_descriptions = {
            "Logistic Regression":
                "A linear classification model used as a baseline.",
            "Decision Tree":
                "A tree-based model that learns decision rules from the data.",
            "Random Forest":
                "An ensemble model that combines multiple decision trees.",
            "Support Vector Machine":
                "A classification model that separates classes using decision boundaries.",
        }

        for _, row in comparison_df.iterrows():
          model_name = row["Model"]
          with st.container(border=True):
            st.markdown(f"**{model_name}**")
            st.write(
                model_descriptions.get(
                    model_name, "A machine-learning classification model."
                )
            )
            st.progress(float(row["Accuracy"]))
            st.caption(f"Test accuracy: {row['Accuracy'] * 100:.2f}%")

        st.info(
            "The model predicts the career-domain label (Field) from "
            "career-related text columns in the dataset. Evaluation uses a "
            "stratified 80/20 train-test split. The dataset contains curated "
            "career-path records; these scores do not measure job-placement "
            "success and do not guarantee the same accuracy on real-world resumes."
        )

    except Exception as error:
      st.error(f"Unable to load model evaluation results: {error}")
      st.caption(
          "Check that results/model_comparison.csv and "
          "results/training_summary.json are present and valid."
      )


# =========================================================
# REPORTS
# =========================================================
elif page == "Reports":

  st.title("📊 Reports")

  st.caption("View and download your resume analysis summary.")

  if not st.session_state.resume_text:

    st.info("Analyze your resume first to generate a report.")

  else:

    score = calculate_resume_score(
        st.session_state.resume_text, st.session_state.skills
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Resume Score", f"{score}/100")
    col2.metric("Skills Identified", len(st.session_state.skills))
    col3.metric("Career Paths", len(ROLE_SKILLS))

    st.subheader("Resume Summary")

    st.write(f"**File:** {st.session_state.resume_name}")

    st.write(
        "**Identified skills:**",
        (
            ", ".join(st.session_state.skills)
            if st.session_state.skills
            else "None"
        ),
    )

    st.download_button(
        "⬇️ Download Analysis Report",
        data=create_report(),
        file_name="CareerMind_AI_Report.txt",
        mime="text/plain",
        use_container_width=True,
    )


# =========================================================
# FOOTER
# =========================================================
if page != "Dashboard":
  st.markdown(
      '<div class="footer">✨ Dream Big • Learn More • Achieve More</div>',
      unsafe_allow_html=True,
  )



