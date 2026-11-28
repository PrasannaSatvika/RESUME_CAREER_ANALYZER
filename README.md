# CareerMind AI
## AI Resume Analyzer and Career Recommendation System

CareerMind AI is an AI-powered application that analyzes resumes, identifies skills, predicts career domains, recommends suitable career paths, and provides skill-gap analysis and personalized learning roadmaps.

## Features
- User registration and login
- Resume upload (PDF and DOCX)
- Resume text extraction and skill identification
- ML-based career domain prediction
- Career recommendations
- Skill gap analysis
- Personalized learning roadmap
- ML model comparison
- Downloadable analysis report

## Application Screenshots

### Dashboard
![Dashboard](project_screenshots/dashboard.png)

### Resume Analyzer
![Resume Analyzer](project_screenshots/resume_analyzer.png)

### Model Comparison
![Model Comparison](project_screenshots/model_comparison.png)

### Learning Roadmap
![Learning Roadmap](project_screenshots/Learning%20Roadmap.png)

### Login and Registration
![Login and Registration](project_screenshots/login%20create%20page.png)

### User Profile
![User Profile](project_screenshots/my%20profile.png)

### Ask Gemini
![Ask Gemini](project_screenshots/ask%20gemini.png)

## Machine Learning

The project compares four classification algorithms:

| Model | Accuracy |
|---|---:|
| Support Vector Machine (SVM) | 95.71% |
| Logistic Regression | 90.99% |
| Random Forest | 87.12% |
| Decision Tree | 66.95% |

SVM is selected based on the evaluated test accuracy.

## Dataset
- 1,161 records
- 28 career domains
- 80:20 train-test split
- Random state: 42

## Technology Stack
- Python
- Streamlit
- Scikit-learn
- Pandas and NumPy
- SQLite
- PyMuPDF
- python-docx
- Plotly

## Run Locally

1. Clone the repository:
   `git clone https://github.com/PrasannaSatvika/RESUME_CAREER_ANALYZER.git`

2. Navigate to the project:
   `cd RESUME_CAREER_ANALYZER`

3. Create a virtual environment:
   `python -m venv .venv`

4. Activate the environment (Windows):
   `.\.venv\Scripts\Activate.ps1`

5. Install dependencies:
   `pip install -r requirements.txt`

6. Run the application:
   `streamlit run app.py`

## Project Structure
- `app.py` - Main Streamlit application
- `src/` - Resume processing, ML and recommendation modules
- `data/` - Dataset and model evaluation results
- `models/` - Trained machine learning models
- `assets/` - Application assets
- `project_screenshots/` - Application screenshots

## Note
This application provides career guidance based on resume content. Predictions and recommendations are informational and are not guarantees of employment.
