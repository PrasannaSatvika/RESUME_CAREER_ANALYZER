# CareerMind AI
## AI Resume Analyzer and Career Recommendation System

CareerMind AI is an AI-powered application that analyzes resumes, identifies skills, predicts career domains, recommends suitable career paths, and provides skill-gap analysis and learning roadmaps.

### Features
- User registration and login
- Resume upload (PDF and DOCX)
- Resume text extraction and skill identification
- ML-based career domain prediction
- Career recommendations
- Skill gap analysis
- Personalized learning roadmap
- ML model comparison
- Downloadable analysis report

### Machine Learning
The project compares four classification algorithms:

| Model | Accuracy |
|---|---:|
| Support Vector Machine (SVM) | 95.71% |
| Logistic Regression | 90.99% |
| Random Forest | 87.12% |
| Decision Tree | 66.95% |

SVM is the selected model based on the evaluated accuracy.

### Dataset
- 1,161 records
- 28 career domains
- 80:20 train-test split
- Random state: 42

### Technology Stack
- Python
- Streamlit
- Scikit-learn
- Pandas and NumPy
- SQLite
- PyMuPDF
- python-docx
- Plotly

### Run Locally

1. Clone the repository:
   `git clone https://github.com/PrasannaSatvika/RESUME_CAREER_ANALYZER.git`

2. Navigate to the project:
   `cd RESUME_CAREER_ANALYZER`

3. Create and activate a virtual environment:
   `python -m venv .venv`

4. Install dependencies:
   `pip install -r requirements.txt`

5. Run the application:
   `streamlit run app.py`

### Project Structure
- `app.py` - Main Streamlit application
- `src/` - Resume processing, ML and recommendation modules
- `data/` - Dataset and model evaluation results
- `models/` - Trained machine learning models
- `assets/` - Application assets
- `pages/` - Additional application pages

### Note
This application provides career guidance based on resume content. Predictions and recommendations are informational and are not guarantees of employment.
