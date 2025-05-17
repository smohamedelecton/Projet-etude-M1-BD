import pandas as pd

#Charger les deux fichiers nettoyés et filtrés sur le COVID
df1 = pd.read_csv("data/covid_filtered_cleaned_tweets.csv")  # Contient labels + texte nettoyé + 3_label_majority_answer
df2 = pd.read_csv("data/covid_features_Cleaned.csv")   # Contient features classiques + tweet nettoyé

#Normaliser les tweets pour la jointure
df1['tweet_clean'] = df1['tweet'].str.lower().str.strip()
df2['tweet_clean'] = df2['tweet'].str.lower().str.strip()

#Fusion sur le tweet nettoyé 
df_merged = pd.merge(df1, df2, on='tweet_clean', suffixes=('_model', '_features'))

#Supprimer les colonnes redondantes si besoin
df_merged.drop(columns=['tweet_features', 'tweet_model'], errors='ignore', inplace=True)

#Vérification finale
print(f"Nombre de tweets fusionnés : {len(df_merged)}")
print("Colonnes disponibles :", df_merged.columns.tolist())

#=Sauvegarde
df_merged.to_csv("Merged_COVID_Tweets.csv", index=False)
print("Fichier fusionné sauvegardé sous : Merged_COVID_Tweets.csv")

