import pandas as pd

# Charger les deux fichiers nettoyés et filtrés sur le COVID
df1 = pd.read_csv("../../../outputs/covid_filtered_cleaned_tweets.csv")  # Contient labels + texte nettoyé 
df2 = pd.read_csv("../../../outputs/covid_filtered_cleaned_features.csv")  # Contient features classiques + tweet nettoyé

# Normaliser les tweets pour la jointure
df1['tweet_clean'] = df1['tweet'].str.lower().str.strip()
df2['tweet_clean'] = df2['tweet'].str.lower().str.strip()

# Fusion sur le tweet normalisé avec suffixes clairs
df_merged = pd.merge(df1, df2, on='tweet_clean', suffixes=('_model', '_features'))

# On garde la version nettoyée de df2
if 'cleaned_tweet_features' in df_merged.columns:
    df_merged.rename(columns={'cleaned_tweet_features': 'cleaned_tweet'}, inplace=True)

# Suppression des colonnes redondantes si elles existent
cols_to_drop = ['tweet_model', 'tweet_features', 'cleaned_tweet_model']
df_merged.drop(columns=[col for col in cols_to_drop if col in df_merged.columns], inplace=True)

# Harmonisation des colonnes de classification (on garde celles du modèle heuristique)
df_merged.rename(columns={
    'statement_model': 'statement',
    'BinaryNumTarget_model': 'BinaryNumTarget',
    'category_model': 'category'
}, inplace=True)

# Suppression des anciennes colonnes venant de df2 si elles existent
df_merged.drop(columns=['statement_features', 'BinaryNumTarget_features', 'category_features'], errors='ignore', inplace=True)

# Suppression des doublons post-fusion
df_merged.drop_duplicates(subset=['tweet_clean'], inplace=True)
df_merged.reset_index(drop=True, inplace=True)

# Vérification finale
print(f"Nombre de tweets fusionnés : {len(df_merged)}")
print("Colonnes disponibles :", df_merged.columns.tolist())

# Sauvegarde
df_merged.to_csv("../../../outputs/Merged_COVID_Tweets.csv", index=False)
print("Fichier fusionné sauvegardé sous : Merged_COVID_Tweets.csv")



