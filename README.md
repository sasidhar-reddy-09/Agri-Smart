# Agri-Smart 🌾

An ML-based Crop Recommendation System that helps farmers identify the most suitable crop based on soil and environmental conditions.

## Features
- Predicts the best crop using Nitrogen, Phosphorus, Potassium, Temperature, Humidity, pH, and Rainfall
- Trains 4 ML models: Random Forest, Decision Tree, KNN, Logistic Regression
- Interactive Streamlit dashboard with data visualizations and model metrics

## Project Structure
```
AgriSmart/
├── dataset/Crop_recommendation.csv
├── models/trained_model.pkl
├── notebooks/model_training.ipynb
├── app.py
├── generate_dataset.py
├── train_model.py
└── requirements.txt
```

## Setup & Run
```bash
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
streamlit run app.py
```

## Technologies
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit · Joblib

## Model Performance
| Model | Accuracy |
|---|---|
| Random Forest | 99.32% |
| Logistic Regression | 97.27% |
| KNN | 96.82% |
| Decision Tree | 96.36% |
