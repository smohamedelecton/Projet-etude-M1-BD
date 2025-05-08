import pandas as pd

# Charger les fichiers CSV
df_true = pd.read_csv("True.csv")
df_fake = pd.read_csv("Fake.csv")

# Définir les sujets à exclure
sujets_exclus = ['politics', 'politicsNews']

# Filtrer les articles non politiques
df_true_filtered = df_true[~df_true['subject'].isin(sujets_exclus)]
df_fake_filtered = df_fake[~df_fake['subject'].isin(sujets_exclus)]

# Ajouter une colonne 'label' pour indiquer la véracité
df_true_filtered.loc[:, 'label'] = 1  # 1 pour vrai
df_fake_filtered.loc[:, 'label'] = 0  # 0 pour faux

# Combiner les deux DataFrames
df_combined = pd.concat([df_true_filtered, df_fake_filtered])

df_combined['text'] = df_combined['title'] + " " + df_combined['text']
df_combined.drop(['title'], axis=1, inplace=True)

df_combined.dropna(inplace=True)
df_combined.drop_duplicates(inplace=True)

# Réinitialiser les index pour les remettres en ordre après le nettoyage
df_combined.reset_index(drop=True, inplace=True)

# Enregistrer le DataFrame combiné dans un nouveau fichier CSV
df_combined.to_csv("fake_news_filtered.csv", index=False)
