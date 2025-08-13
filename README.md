# 🏠 Projet de Prédiction de Prix Immobiliers – Un Cas Pratique MLOps

Bienvenue dans le projet **House Price Predictor** ! Ce dépôt représente un cas d'utilisation MLOps de bout en bout, conçu pour démontrer la construction et l'opérationnalisation de pipelines d'apprentissage automatique. Il a été restructuré et amélioré pour servir de portfolio professionnel, mettant en valeur les meilleures pratiques en ingénierie ML.

## 🎯 Objectifs du Projet

L'objectif principal de ce projet est de prédire les prix des maisons en utilisant un ensemble de données immobilières. Au-delà de la prédiction, ce projet met l'accent sur :

*   **Ingénierie des Caractéristiques (Feature Engineering)** : Création de nouvelles variables pertinentes à partir des données brutes.
*   **Expérimentation et Suivi de Modèles** : Utilisation de MLflow pour suivre les expériences, les métriques et les artefacts des modèles.
*   **Déploiement d'API** : Exposition du modèle via une API FastAPI pour des prédictions en temps réel.
*   **Application Web Interactive** : Une application Streamlit pour une interface utilisateur conviviale.
*   **Tests Robustes** : Implémentation de tests unitaires et d'intégration avec Pytest pour garantir la qualité du code.
*   **Automatisation CI/CD** : (Future amélioration) Mise en place de pipelines CI/CD pour l'intégration et le déploiement continus.

## 🚀 Caractéristiques Clés

*   **Nettoyage et Traitement des Données** : Scripts pour charger, nettoyer et prétraiter les données immobilières.
*   **Création de Caractéristiques Avancées** : Génération de caractéristiques telles que l'âge de la maison, le prix par pied carré et le ratio chambres/salles de bain.
*   **Comparaison de Modèles** : Entraînement et évaluation de plusieurs modèles de régression (Linear Regression, Random Forest, Gradient Boosting, XGBoost).
*   **Suivi d'Expériences MLflow** : Enregistrement automatique des paramètres, métriques et modèles pour une reproductibilité totale.
*   **API de Prédiction FastAPI** : Une API RESTful pour servir les prédictions de prix immobiliers.
*   **Interface Utilisateur Streamlit** : Une application web simple pour interagir avec le modèle de prédiction.
*   **Suite de Tests Pytest** : Des tests complets pour valider chaque composant du pipeline ML.

## 🛠️ Technologies Utilisées

*   **Python** : Langage de programmation principal.
*   **Pandas, NumPy** : Manipulation et analyse de données.
*   **Scikit-learn, XGBoost** : Construction et entraînement de modèles d'apprentissage automatique.
*   **MLflow** : Gestion du cycle de vie de l'apprentissage automatique (suivi d'expériences, gestion de modèles).
*   **FastAPI** : Construction d'API web performantes.
*   **Streamlit** : Création d'applications web interactives pour le ML.
*   **Pytest** : Framework de test Python.
*   **Docker, Docker Compose** : Conteneurisation et orchestration des services (MLflow, FastAPI, Streamlit).
*   **YAML** : Fichiers de configuration.

## 📂 Structure du Projet

```
.
├── configs/                # Fichiers de configuration YAML pour les modèles
├── data/                   # Données brutes et traitées
│   ├── processed/
│   └── raw/
├── deployment/             # Configurations de déploiement (MLflow, Kubernetes)
│   ├── kubernetes/
│   └── mlflow/
├── models/                 # Modèles entraînés et préprocesseurs
│   └── trained/
├── notebooks_py/           # Notebooks Jupyter convertis en scripts Python (.py)
│   ├── 00_data_engineering.py
│   ├── 01_exploratory_data_analysis.py
│   ├── 02_feature_engineering.py
│   └── 03_experimentation.py
├── src/                    # Code source de l'application
│   ├── api/                # API FastAPI pour l'inférence
│   │   ├── inference.py
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── utils.py
│   ├── data/               # Scripts de nettoyage et de traitement des données
│   │   └── run_processing.py
│   ├── features/           # Pipeline d'ingénierie des caractéristiques
│   │   └── engineer.py
│   └── models/             # Entraînement et évaluation des modèles
│       └── train_model.py
├── streamlit_app/          # Application web Streamlit
│   ├── app.py
│   ├── README.md
│   ├── requirements.txt
│   └── .streamlit/
├── tests/                  # Tests unitaires et d'intégration Pytest
│   ├── __init__.py
│   ├── test_api.py
│   ├── test_data.py
│   ├── test_features.py
│   └── test_models.py
├── .gitignore
├── LICENSE
├── README.md               # Ce fichier
└── requirements.txt        # Dépendances Python
```

## ⚙️ Installation et Configuration

1.  **Cloner le dépôt :**
    ```bash
    git clone https://github.com/votre-utilisateur/house-price-predictor.git
    cd house-price-predictor
    ```

2.  **Créer un environnement virtuel et installer les dépendances :**
    Il est recommandé d'utiliser `uv` pour une gestion rapide des environnements et des paquets.
    ```bash
    uv venv --python python3.11
    source .venv/bin/activate
    uv pip install -r requirements.txt
    ```
    Si `uv` n'est pas disponible, utilisez `python -m venv .venv` et `pip install -r requirements.txt`.

3.  **Configuration de MLflow (Optionnel mais Recommandé) :**
    Pour suivre les expériences et gérer les modèles, lancez un serveur MLflow local avec Docker Compose :
    ```bash
    cd deployment/mlflow
    docker compose -f mlflow-docker-compose.yml up -d
    cd ../.. # Revenir à la racine du projet
    ```
    Accédez à l'interface utilisateur de MLflow à l'adresse [http://localhost:5555](http://localhost:5555).

## 🚀 Guide d'Utilisation

### 1. Traitement des Données

Nettoyez et prétraitez l'ensemble de données brut :
```bash
python src/data/run_processing.py --input data/raw/house_data.csv --output data/processed/cleaned_house_data.csv
```

### 2. Ingénierie des Caractéristiques

Appliquez des transformations et générez de nouvelles caractéristiques. Un préprocesseur sera également sauvegardé.
```bash
python src/features/engineer.py --input data/processed/cleaned_house_data.csv --output data/processed/featured_house_data.csv --preprocessor models/trained/preprocessor.pkl
```

### 3. Entraînement et Expérimentation du Modèle

Entraînez le modèle et enregistrez toutes les informations pertinentes dans MLflow. Le modèle entraîné sera également sauvegardé localement.
```bash
python src/models/train_model.py --config configs/model_config.yaml --data data/processed/featured_house_data.csv --models-dir models --mlflow-tracking-uri http://localhost:5555
```
*Note : Le fichier `model_config.yaml` est généré par le notebook `03_experimentation.py` après avoir identifié le meilleur modèle. Vous pouvez exécuter ce script Python pour générer le fichier de configuration initial.*

### 4. Lancement de l'API FastAPI et de l'Application Streamlit

Pour lancer l'API et l'application Streamlit, vous pouvez utiliser Docker Compose. Assurez-vous d'avoir Docker Desktop ou Podman Desktop en cours d'exécution.

1.  **Construire les images Docker :**
    ```bash
    docker build -t fastapi-app -f src/api/Dockerfile .
    docker build -t streamlit-app -f streamlit_app/Dockerfile .
    ```
    *Note : Les `Dockerfile`s pour FastAPI et Streamlit ne sont pas fournis dans le matériel initial. Vous devrez les créer. Un exemple de `Dockerfile` pour FastAPI pourrait ressembler à ceci (à placer dans `src/api/Dockerfile`):*
    ```dockerfile
    # src/api/Dockerfile
    FROM python:3.11-slim-buster
    WORKDIR /app
    COPY requirements.txt .
    RUN pip install --no-cache-dir -r requirements.txt
    COPY . .
    CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
    ```
    *Et pour Streamlit (à placer dans `streamlit_app/Dockerfile`):*
    ```dockerfile
    # streamlit_app/Dockerfile
    FROM python:3.11-slim-buster
    WORKDIR /app
    COPY requirements.txt .
    RUN pip install --no-cache-dir -r requirements.txt
    COPY . .
    EXPOSE 8501
    ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
    ```

2.  **Lancer les services avec Docker Compose :**
    Créez un fichier `docker-compose.yaml` à la racine du projet :
    ```yaml
    # docker-compose.yaml
    version: '3.8'

    services:
      fastapi:
        build:
          context: ./src/api
          dockerfile: Dockerfile
        ports:
          - "8000:8000"
        volumes:
          - ./models:/app/models # Mount models for inference
        environment:
          - MODEL_PATH=/app/models/trained/house_price_model.pkl
          - PREPROCESSOR_PATH=/app/models/trained/preprocessor.pkl

      streamlit:
        build:
          context: ./streamlit_app
          dockerfile: Dockerfile
        ports:
          - "8501:8501"
        environment:
          - API_URL=http://fastapi:8000 # Link to FastAPI service
        depends_on:
          - fastapi
    ```
    Ensuite, lancez :
    ```bash
    docker compose up -d
    ```

    *   Accédez à l'API FastAPI à l'adresse [http://localhost:8000/docs](http://localhost:8000/docs) pour la documentation Swagger UI.
    *   Accédez à l'application Streamlit à l'adresse [http://localhost:8501](http://localhost:8501).

## ✅ Exécution des Tests

Pour exécuter la suite de tests Pytest, assurez-vous d'être à la racine du projet et que votre environnement virtuel est activé :
```bash
pytest tests/
```
Vous devriez voir un rapport détaillé des tests réussis et échoués.

## 🧑‍💻 Guide d'Onboarding pour Nouveaux Développeurs

1.  **Comprendre le Flux MLOps :** Familiarisez-vous avec les étapes du pipeline (traitement des données, ingénierie des caractéristiques, entraînement du modèle, déploiement).
2.  **Explorer le Code Source (`src/`) :** Chaque sous-dossier (`data`, `features`, `models`, `api`) contient des scripts Python bien commentés.
3.  **Examiner les Notebooks Convertis (`notebooks_py/`) :** Ces scripts fournissent une vue pas à pas du développement initial et de l'exploration.
4.  **Exécuter les Tests :** Lancez `pytest tests/` pour vous assurer que tout fonctionne comme prévu et pour comprendre les fonctionnalités testées.
5.  **Expérimenter avec MLflow :** Lancez le serveur MLflow et explorez les expériences enregistrées après l'entraînement du modèle.
6.  **Comprendre les Dockerfiles et Docker Compose :** Ces fichiers sont essentiels pour le déploiement et l'orchestration des services.

## 🌟 Points Forts de mon Expertise

Ce projet démontre ma capacité à :

*   **Concevoir et implémenter des pipelines ML de bout en bout.**
*   **Appliquer des principes d'ingénierie logicielle (modularité, tests) aux projets ML.**
*   **Utiliser des outils MLOps standard de l'industrie (MLflow, Docker, FastAPI, Streamlit).**
*   **Transformer des prototypes de notebooks en code de production robuste.**
*   **Écrire du code propre, maintenable et bien documenté.**
*   **Déployer des modèles d'apprentissage automatique en tant que services.**

## 📈 Améliorations Futures Possibles

*   **Intégration CI/CD** : Mettre en place des pipelines GitHub Actions (ou GitLab CI/CD, Jenkins) pour automatiser les tests, la construction d'images Docker et le déploiement.
*   **Surveillance de Modèle** : Intégrer des outils de surveillance pour suivre la performance du modèle en production (dérive des données, dérive du modèle).
*   **Déploiement sur Kubernetes** : Utiliser les configurations Kubernetes fournies dans `deployment/kubernetes` pour un déploiement à l'échelle.
*   **Optimisation des Hyperparamètres** : Utiliser des frameworks d'optimisation comme Optuna ou Hyperopt pour une recherche plus avancée des hyperparamètres.
*   **Enrichissement des Données** : Explorer des sources de données supplémentaires pour améliorer la précision du modèle.
*   **Interface Utilisateur Améliorée** : Développer une interface utilisateur plus sophistiquée pour l'application Streamlit.

---

**Développé avec passion par [Votre Nom/Pseudo]**