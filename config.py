import os

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENTO = "cancer-de-mama"
NOME_MODELO = "classificador-cancer"
METRICA = "f1"
SEMENTE = 42

TIPOS_CONFIAVEIS = ["sklearn.tree._tree.Tree"]
