import json

import mlflow
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import EXPERIMENTO, TRACKING_URI
from dados import carregar

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENTO)

X_treino, X_teste, y_treino, y_teste = carregar()
params = {"C": 1.0, "max_iter": 500}

with mlflow.start_run(run_name="regressao-logistica-base") as run:
    modelo = make_pipeline(StandardScaler(), LogisticRegression(**params))
    modelo.fit(X_treino, y_treino)

    pred = modelo.predict(X_teste)
    prob = modelo.predict_proba(X_teste)[:, 1]
    metricas = {
        "accuracy": accuracy_score(y_teste, pred),
        "f1": f1_score(y_teste, pred),
        "roc_auc": roc_auc_score(y_teste, prob),
    }

    mlflow.log_params(params)
    mlflow.log_metrics(metricas)
    mlflow.set_tag("autor", "eu")
    mlflow.log_dict({"colunas": list(X_treino.columns)}, "features.json")
    mlflow.sklearn.log_model(
        modelo,
        name="modelo",
        signature=infer_signature(X_teste, pred),
        input_example=X_teste.head(3),
    )

    print("run_id:", run.info.run_id)
    print(json.dumps(metricas, indent=2))
