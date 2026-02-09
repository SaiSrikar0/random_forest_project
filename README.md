# Random Forest ML Project Pipeline

Streamlit app that walks through a full Random Forest workflow: data loading, preprocessing, EDA, feature engineering, training, prediction, and evaluation.

## Live App
- https://random-forest-proj.streamlit.app/

## Screenshot
![App Screenshot](image.png)

## Project Structure
- app.py: Streamlit application
- data/raw/RF datasets.csv: input dataset
- data/cleaned/: optional cleaned outputs
- saved_models/: model artifacts

## Setup
1. Create and activate a Python environment.
2. Install dependencies:
   - pip install -r requirements.txt

## Run
- streamlit run app.py

## Notes
- The app expects the dataset at data/raw/RF datasets.csv.
- Target variable is selected in the UI.
