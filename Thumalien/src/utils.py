import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

def load_data(path):
    df = pd.read_csv(path)
    df = df[df['cleaned_tweet'].str.split().str.len() > 3]  # Suppression des très courts
    return df

def save_model(model, vectorizer, model_path, vect_path):
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vect_path)

def load_model(model_path, vect_path):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vect_path)
    return model, vectorizer
