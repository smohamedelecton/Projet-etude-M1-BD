
import pandas as pd

# Charger le fichier CSV
df = pd.read_csv('results_COVID-19.csv')

# Nettoyer le texte des posts
df['text'] = df['text'].str.replace('\n', ' ').str.replace('\r', ' ').str.strip()

# Supprimer les colonnes inutiles, mais garder l'auteur
columns_to_drop = ['replyCount', 'repostCount', 'quoteCount', 'author_avatar', 'cid', 'author_displayName', 'likeCount', 'indexedAt']  
df = df.drop(columns=columns_to_drop)

# Supprimer les lignes qui n'ont pas de valeurs dans 'text' ou 'author_handle'
df = df.dropna(subset=['text', 'author_handle'])

# Supprimer les doublons, on utilise uri dans la ligne car cela permet d'dentifier les posts de manière unique
df = df.drop_duplicates(subset=['uri'])

df['post_createdAt'] = pd.to_datetime(df['post_createdAt'], errors='coerce')
df['post_createdAt'] = df['post_createdAt'].fillna(pd.NaT)

df = df.dropna(subset=['post_createdAt'])

# Convertir le champ `post_createdAt` en datetime 
df['post_createdAt'] = pd.to_datetime(df['post_createdAt'], errors='coerce').dt.date

# Renommer la colonne 'post_createdAt' en 'date'
df.rename(columns={'post_createdAt': 'date'}, inplace=True)

# Sauvegarder le DataFrame nettoyé dans un nouveau fichier CSV
df.to_csv('results_COVID-19_filtered.csv', index=False)

print("Fichier CSV nettoyé avec les informations de l'auteur sauvegardé sous 'results_COVID-19_cleaned_with_author.csv'")
