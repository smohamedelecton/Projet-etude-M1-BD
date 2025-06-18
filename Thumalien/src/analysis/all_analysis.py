import pandas as pd
from suspect_account import account_credibility
from interactions_account import account_interaction
from trends_analysis import analyze_covid_fake_trends

csv_path = "../../outputs/bluesky_emotion_classifier_fakenews.csv"

# Lecture en sautant les lignes mal formées
df = pd.read_csv(csv_path, engine='python', quotechar='"', on_bad_lines='skip')


# Nettoyer les colonnes covid_trend_comment en double
cols_to_drop = [col for col in df.columns if col.startswith("covid_trend_comment") and col != "covid_trend_comment"]
if cols_to_drop:
    df = df.drop(columns=cols_to_drop)
    print(f"Colonnes en double supprimées : {cols_to_drop}")

df = account_credibility(df)
df = account_interaction(df)

df_trends = analyze_covid_fake_trends(df)
# Supprimer colonne existante pour éviter conflit merge
if "covid_trend_comment" in df.columns:
    df = df.drop(columns=["covid_trend_comment"])

df = df.merge(df_trends, on="tweet", how="left")


df.to_csv(csv_path, index=False)
print(f"Analyse des comptes suspects ajoutée à : {csv_path}")


