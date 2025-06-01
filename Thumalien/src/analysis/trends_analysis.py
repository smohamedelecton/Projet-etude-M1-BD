import re
import pandas as pd

def analyze_covid_fake_trends(df, n_top=10):
    df_fake = df[df["predicted_category"] == "Fake news"].copy()
    
    # Filtrer tweets contenant des mots covid dans cleaned_tweet (optionnel)
    covid_mask = df_fake["cleaned_tweet"].str.contains(r"\bcovid\b|\bcovid-19\b", case=False, regex=True)
    df_fake_covid = df_fake[covid_mask].copy()

    # Extraire hashtags covid depuis la colonne tweet non nettoyée
    df_fake_covid["hashtags"] = df_fake_covid["tweet"].str.findall(
        r"#(covid|coronavirus|covid19|pandemic|omicron)", flags=re.IGNORECASE
    )

    all_ht = df_fake_covid.explode("hashtags")["hashtags"].dropna().str.lower()
    ht_counts = all_ht.value_counts()
    ht_props = (ht_counts / len(df_fake_covid) * 100).round(1)

    trend_col = []
    for row_hashtags in df_fake_covid["hashtags"]:
        if not row_hashtags:
            trend_col.append("Aucun hashtag détecté")
            continue

        messages = []
        for ht in row_hashtags:
            ht_lower = ht.lower()
            pct = ht_props.get(ht_lower, 0.0)
            messages.append(f"Hashtag #{ht_lower} présent dans {pct}% des tweets analysés.")
        trend_col.append(" | ".join(messages))

    df_fake_covid["covid_trend_comment"] = trend_col

    return df_fake_covid[["tweet", "covid_trend_comment"]]






