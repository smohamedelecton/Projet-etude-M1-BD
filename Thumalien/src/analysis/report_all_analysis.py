from pathlib import Path
import pandas as pd

def extract_numeric_from_percent(series: pd.Series) -> pd.Series:
 
    return (
        series
        .astype(str)
        .str.extract(r'([\d\.]+)')
        .astype(float)
    )

def main():
    # 1. Localisation du CSV (on part du dossier Thumalien/src/analysis/)
    BASE_DIR = Path(__file__).parents[2]   # remonte jusqu’à Thumalien/
    csv_path = BASE_DIR / "outputs" / "bluesky_emotion_classifier_fakenews.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Impossible de trouver le fichier : {csv_path}")

    # 2. Lecture tolérante du CSV
    df = pd.read_csv(
        csv_path,
        sep=",",
        engine="python",
        on_bad_lines="skip"
    )

    # 3. Extraction des scores numériques
    #    - fiability_score (en %)
    #    - source_match (en %)
    df['fiability_score_num'] = extract_numeric_from_percent(df['fiability_score(%)'])
    df['source_match_num']    = extract_numeric_from_percent(df['source_match_score(%)'])

    # 4. Création du rapport synthétique pour chaque tweet
    #    On va stocker un texte résumé dans une nouvelle colonne 'report'
    reports = []
    for idx, row in df.iterrows():
        fiab = row['fiability_score_num']
        cat  = row['predicted_category']
        src  = row['source_match_num']

        # Formattage des pourcentages sans décimales (ou avec une décimale si vous préférez)
        fiab_str = f"{fiab:.1f}%" if not pd.isna(fiab) else "N/A"
        src_str   = f"{src:.1f}%" if not pd.isna(src) else "N/A"

        # Construction du texte de rapport
        report_text = (
            f"Tweet n°{idx + 1} :\n"
            f"• Fiabilité globale : {fiab_str}\n"
            f"• Catégorie        : {cat}\n"
            f"• Correspondance avec sources fiables : {src_str}\n"
        )
        reports.append(report_text)

    # On ajoute la colonne 'report' au DataFrame
    df['report'] = reports

    # 5. Exporter les rapports dans un fichier texte (un tweet = un bloc de texte)
    report_txt_path = BASE_DIR / "outputs" / "rapport_synthetique_tweets.txt"
    with report_txt_path.open(mode='w', encoding='utf-8') as f:
        for text in reports:
            f.write(text + "\n" + ("-" * 40) + "\n")

    # 6. (Optionnel) Enregistrer le DataFrame enrichi dans un nouveau CSV
    output_csv = BASE_DIR / "outputs" / "bluesky_final_version.csv"
    df.to_csv(output_csv, index=False, encoding='utf-8')

    print(f"Rapports synthétiques générés dans : {report_txt_path}")
    print(f"DataFrame enrichi enregistré dans : {output_csv}")

if __name__ == "__main__":
    main()