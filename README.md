# Fake News Detection Pipeline

## Présentation

Ce projet propose un pipeline complet de détection de fake news à partir de tweets issus de la plateforme **Bluesky**.  
Il combine des techniques de NLP, de classification supervisée et d’analyse de fiabilité pour :

- identifier les publications douteuses,
- analyser leur contenu émotionnel,
- et évaluer leur proximité avec des sources vérifiées.

---

## Fonctionnalités principales

- Classification automatique des tweets (`Fake News` / `information vérifiée` / `Opinion personnelle`)
- Analyse émotionnelle des publications
- Comparaison avec des sources fiables (TruthSeeker)
- Visualisations de tendances et comportements suspects
- Score de fiabilité des comptes et publications
- Pipeline automatisé de bout en bout

---

## Structure du projet

- .
- ├── data_collection/
- ├── clean_data/
- ├── train_models/
- ├── apply_model_bluesky/
- ├── analysis/
- ├── visualisations/
- ├── database/
- ├── main_pipeline.py
- └── README.md

## Installation

- git clone https://github.com/smohamedelecton/Projet-etude-M1-BD.git
- cd nom-du-projet
- pip install -r requirements.txt

## Exécution du pipeline

Lancer le pipeline automatiquement :

python main_pipeline.py

## Données

Fichier Description

- bluesky_final_version.csv Résultats complets avec prédictions, émotions, scores
- Merged_COVID_Tweets.csv Données d’entraînement/validation issues de TruthSeeker
- visualisations/ Graphiques

# Problèmes connus

- Attention aux chemins relatifs pour les fichiers d’entrée et sortie.

- Vérifier que les données sont bien présentes dans les bons dossiers (outputs, data, etc.).

- L’erreur la plus fréquente vient d’un chemin de fichier mal spécifié dans un script.

## Perspectives

- Interface graphique utilisateur (en développement)

- Ajout de modèles plus performants (RoBERTa, BERT finetuné)

- Intégration d’un dashboard interactif pour la visualisation en temps réel

# Auteurs

Projet réalisé dans le cadre d’un mastère Big Data & IA — 2025.

- Shamcya Mohamed Electon
  Contact : [shamcya.mohamed-electon@supdevinci-edu.fr]

- Sarah Achour
  Contact : [sarah.achour@supdevinci-edu.fr]

- Antoine Jeanney
  Contact : [antoine.jeanney@supdevinci-edu.fr]
