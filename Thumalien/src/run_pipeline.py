import subprocess
from pathlib import Path

# Chemin vers le dossier contenant tes scripts
BASE_DIR = Path(__file__).parent 

# Liste des scripts à exécuter dans l'ordre
scripts = [
    BASE_DIR / "data_collection" / "scrape_api.py",
    BASE_DIR / "clean_data" / "bluesky" / "clean_bluesky_post.py",
    BASE_DIR / "clean_data" / "training_data" / "clean_truth_model_data.py",
    BASE_DIR / "clean_data" / "training_data" / "clean_truth_ml_techniques_data.py",
    BASE_DIR / "clean_data" / "training_data" / "fusion.py",
    BASE_DIR / "train_models" / "train_fake_news_prediction.py",
    BASE_DIR / "train_models" / "train_classifier.py",
    BASE_DIR / "apply_model_bluesky" / "apply_model_fakenews.py",
    BASE_DIR / "apply_model_bluesky" / "apply_model_classifier.py",
    BASE_DIR / "apply_model_bluesky" / "fiability_score.py",
    BASE_DIR / "apply_model_bluesky" / "emotions_analysis.py",
    BASE_DIR / "analysis" / "all_analysis.py",
    BASE_DIR / "analysis" / "compares_reliable_sources.py",
    BASE_DIR / "analysis" / "report_all_analysis.py",
    BASE_DIR / "visualisations" / "visualisations.py",
    BASE_DIR / "database" / "post_database.py"
]

def run_pipeline():
    for script in scripts:
        print(f"\nExécution de : {script.name}")
        result = subprocess.run(
            ["python", str(script)],
            capture_output=True,
            text=True,
            cwd=script.parent  # <-- IMPORTANT : exécuter dans le dossier du script
        )
        
        print(result.stdout)
        if result.returncode != 0:
            print("Erreur détectée :")
            print(result.stderr)
            break
        else:
            print("Terminé.")

if __name__ == "__main__":
    run_pipeline()
