# AI Resume Category Classifier 📄🤖

This project is an end-to-end machine learning pipeline that classifies resumes into different **job categories/domains** based on their content.

## ✨ Features

- Extracts text from **PDF resumes**
- Cleans and preprocesses resume text
- Uses **TF-IDF** + numerical features:
  - Experience years
  - Education level
  - Technical terms count
  - Resume length & word count
- Trains multiple ML models (Random Forest, Naive Bayes, Logistic Regression)
- Saves the **best model + preprocessing** as `resume_parser_pipeline.joblib`
- Streamlit UI to:
  - Upload a resume (PDF)
  - View predicted category
  - See confidence scores and extracted text preview

## 🧠 Tech Stack

- Python
- scikit-learn, NumPy, pandas
- TF-IDF (sklearn)
- pdfplumber, PyMuPDF
- Streamlit

## 🚀 Run Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
