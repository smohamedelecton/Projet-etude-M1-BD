# Fake News Detection Pipeline

## Présentation

Ce projet propose un pipeline complet de détection de fake news à partir de publications issues de la plateforme **Bluesky**.
Il combine des techniques de NLP, de classification supervisée et d’analyse de fiabilité pour :

- identifier les publications douteuses,
- analyser leur contenu émotionnel,
- et évaluer leur proximité avec des sources vérifiées.

Projet académique réalisé en équipe dans le cadre du Mastère Big Data & IA.

---

## Fonctionnalités principales

- Classification automatique des publications (`Fake news` / `Information vérifiée` / `Opinion personnelle`)
- Analyse émotionnelle des publications avec un modèle Transformers
- Comparaison avec des sources fiables (TruthSeeker) par similarité cosinus
- Visualisations de tendances et de comportements suspects
- Score de fiabilité des comptes et des publications
- Pipeline automatisé de bout en bout

---

## Résultats

- **Classification binaire** (régression logistique, TF-IDF) : AUC de 0,99 et Average Precision de 0,98
- Au seuil optimisé de 0,58 : précision et rappel d’environ 0,92 sur la classe « Information vérifiée », avec seulement 27 fake news non détectées sur 1 311
- **Classification à 3 classes** (Random Forest) : 96 % des fake news reconnues, mais seulement 13 % des opinions personnelles, une classe rare et hétérogène

---

## Structure du projet

```
.
├── data_collection/
├── clean_data/
├── train_models/
├── apply_model_bluesky/
├── analysis/
├── visualisations/
├── database/
├── main_pipeline.py
└── README.md
```

---

## Installation

```bash
git clone https://github.com/smohamedelecton/Projet-etude-M1-BD.git
cd Projet-etude-M1-BD
pip install -r requirements.txt
```

Les identifiants Bluesky se configurent avec des variables d’environnement :

```bash
export BSKY_USERNAME="votre_identifiant"
export BSKY_PASSWORD="votre_mot_de_passe"
```

---

## Exécution du pipeline

Lancer le pipeline complet :

```bash
python main_pipeline.py
```

---

## Données

| Fichier | Description |
|---|---|
| `bluesky_final_version.csv` | Résultats complets avec prédictions, émotions et scores |
| `Merged_COVID_Tweets.csv` | Données d’entraînement et de validation issues de TruthSeeker |
| `visualisations/` | Graphiques |

---

## Problèmes connus

- Attention aux chemins relatifs pour les fichiers d’entrée et de sortie.
- Vérifier que les données sont bien présentes dans les bons dossiers (`outputs`, `data`, etc.).
- L’erreur la plus fréquente vient d’un chemin de fichier mal spécifié dans un script.

---

## Limites

- Les classes « Opinion personnelle » et « Satire » sont créées par mots-clés, puis fusionnées.
- Des publications portant sur la même affirmation peuvent se retrouver à la fois dans l’entraînement et dans le test, ce qui peut rendre les scores optimistes. Une séparation par affirmation (`GroupShuffleSplit`) serait plus rigoureuse.
- Le seuil de décision a été choisi sur le jeu de test, et devrait l’être sur un jeu de validation.

---

## Perspectives

- Interface graphique utilisateur (en développement)
- Ajout de modèles plus performants (RoBERTa, BERT fine-tuné)
- Intégration d’un dashboard interactif pour la visualisation en temps réel

# Auteurs

Projet réalisé dans le cadre d’un mastère Big Data & IA — 2025.

- Shamcya Mohamed Electon
  Contact : [shamcya.mohamed-electon@supdevinci-edu.fr]

- Sarah Achour
  Contact : [sarah.achour@supdevinci-edu.fr]

- Antoine Jeanney
  Contact : [antoine.jeanney@supdevinci-edu.fr]
