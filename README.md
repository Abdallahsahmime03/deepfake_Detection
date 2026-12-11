# Détection d'images faciales Deepfake par apprentissage profond

Projet ENISO – 3ᵉ année Génie Informatique Appliquée.
Classification binaire **Real / Fake** d'images de visages avec un CNN (Keras),
comparaison avec un modèle pré-entraîné (EfficientNetB0), évaluation complète,
Grad-CAM et application web.

## Structure

```
Deepfake-Detection/
├── config.py                      configuration (chemins, tailles d'image, backend Keras)
├── requirements.txt
├── dataset/
│   ├── real/                      50 360 visages authentiques (Celeb-DF v2, 256×256)
│   ├── fake/                      50 671 visages deepfake
│   └── splits.csv                 découpage train/val/test généré
├── preprocessing/
│   ├── split_dataset.py           découpage 70/15/15 par identité (sans fuite de données)
│   ├── data_pipeline.py           chargement, redimensionnement, data augmentation
│   └── face_detection.py          validation du fichier, détection et extraction du visage (OpenCV)
├── training/
│   ├── models.py                  CNN personnalisé + EfficientNetB0 (transfer learning)
│   ├── train.py                   entraînement (BCE, Dropout, EarlyStopping, ReduceLROnPlateau)
│   ├── evaluate.py                métriques, matrice de confusion, ROC, Grad-CAM
│   ├── gradcam.py                 Grad-CAM
│   └── results/<run>/             courbes, métriques et figures
├── models/trained_model/          modèles entraînés (cnn.keras, efficientnet.keras)
├── notebooks/
│   ├── train_cnn_colab.ipynb      entraînement du CNN sur Google Colab
│   └── build_notebook.py          génère le notebook
└── webapp/
    ├── app.py                     application Flask : / (analyse d'image) et /network (interface du réseau)
    ├── detector.py                pipeline d'inférence (validation → visage → score → Grad-CAM)
    ├── templates/index.html
    └── static/network.html, training_log.json
```

## Installation

```powershell
cd Deepfake-Detection
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
```

> **Pourquoi Keras + backend PyTorch ?** TensorFlow ne supporte plus le GPU sous Windows natif.
> Keras 3 est multi-backend : le code est du Keras pur et tourne sur GPU via PyTorch en local.
> Le même code fonctionne avec TensorFlow (c'est le cas sur Google Colab).

## Utilisation (depuis `Deepfake-Detection/`)

```powershell
.venv\Scripts\python preprocessing\split_dataset.py            # 1. découpage train/val/test
.venv\Scripts\python training\train.py --model cnn             # 2a. CNN personnalisé (ou sur Colab)
.venv\Scripts\python training\train.py --model efficientnet    # 2b. EfficientNetB0
.venv\Scripts\python training\evaluate.py --model cnn          # 3. évaluation sur le test
.venv\Scripts\python webapp\app.py --model cnn                 # 4. http://127.0.0.1:5000 (+ /network)
```

## Entraînement sur Google Colab

1. Compresser le dossier `dataset/` en `dataset.zip` (ou reprendre l'`archive.zip` d'origine)
   et le déposer dans Google Drive, dossier `MyDrive/Deepfake-Detection/`.
2. Ouvrir `notebooks/train_cnn_colab.ipynb` dans Colab (Fichier → Importer un notebook).
3. Exécution → Modifier le type d'exécution → **GPU T4**, puis **Tout exécuter**.
4. Les sorties sont écrites dans `MyDrive/Deepfake-Detection/` avec la même arborescence que
   le projet ; les copier aux mêmes emplacements en local :
   - `models/trained_model/cnn.keras`
   - `webapp/static/training_log.json`
   - `training/results/cnn_colab/`

Pour un essai rapide, définir `MAX_PER_CLASS = 5000` dans la cellule des hyperparamètres.

## Interface graphique du réseau (`/network`)

`.venv\Scripts\python webapp\app.py` puis http://127.0.0.1:5000/network (ou ouvrir directement
`webapp/static/network.html` et utiliser « Charger un journal… »). La page lit `training_log.json` et présente :

1. l'architecture (schéma cliquable, détail de chaque couche et de son rôle) ;
2. la relecture de l'entraînement époque par époque (▶, curseur, flèches ←/→, espace) :
   loss par batch, loss / accuracy / AUC train vs validation ;
3. ce que voit le réseau : cartes d'activation de chaque bloc, filtres de la 1ʳᵉ couche,
   distribution des poids comparée à l'initialisation ;
4. l'évolution des prédictions sur 8 images témoins ;
5. les résultats sur le test : métriques, matrice de confusion, ROC, Grad-CAM.

Le `training_log.json` fourni est une démonstration (6 époques sur 10 000 images, en local) ;
il est remplacé par celui produit par Colab.

## Découpage des données (point important)

Le découpage de l'archive d'origine (`Train/Val/Test`) était fait **au niveau des images** :
toutes les vidéos du Test apparaissaient aussi dans le Train (3427/3427 vidéos fake,
886/886 vidéos real). Les scores obtenus dessus seraient artificiellement élevés. Les images
sont donc regroupées dans `dataset/real` et `dataset/fake`, puis redécoupées.

Conformément au cahier des charges, `split_dataset.py` refait un découpage **par identité** :
toutes les images d'une même célébrité (vidéos réelles + vidéos fake où elle est la cible)
et chaque vidéo YouTube vont dans un seul ensemble. Aucune vidéo source ni identité cible
n'est partagée entre train, validation et test.

## Résultats

Voir `training/results/<run>/` (`metrics_test.json`, `learning_curves.png`,
`confusion_matrix.png`, `roc_curve.png`, `gradcam_examples.png`).
Les métriques sont données au niveau image et au niveau vidéo (moyenne des scores des images).


## Limites

- Le système fournit une estimation algorithmique, pas une preuve définitive.
- Entraîné sur Celeb-DF uniquement : la généralisation à d'autres méthodes de
  génération (GAN, diffusion, FaceForensics++…) n'est pas garantie.
- Le détecteur de visage Haar (OpenCV) échoue sur les visages de profil ou très petits ;
  la case « image déjà recadrée » permet d'analyser directement un visage extrait.
