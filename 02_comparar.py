import mlflow
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import EXPERIMENTO, METRICA, SEMENTE, TIPOS_CONFIAVEIS, TRACKING_URI
from dados import carregar

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENTO)

X_treino, X_teste, y_treino, y_teste = carregar()

CANDIDATOS = [
    ("logistica", LogisticRegression, {"C": 0.1, "max_iter": 500}),
    ("logistica", LogisticRegression, {"C": 10.0, "max_iter": 500}),
    ("floresta", RandomForestClassifier, {"n_estimators": 100, "max_depth": 4, "random_state": SEMENTE}),
    ("floresta", RandomForestClassifier, {"n_estimators": 300, "max_depth": None, "random_state": SEMENTE}),
    ("boosting", GradientBoostingClassifier, {"n_estimators": 100, "learning_rate": 0.1, "random_state": SEMENTE}),
]

for nome, Classe, params in CANDIDATOS:
    with mlflow.start_run(run_name=f"{nome}-{'-'.join(str(v) for v in params.values())}"):
        modelo = make_pipeline(StandardScaler(), Classe(**params)).fit(X_treino, y_treino)
        pred = modelo.predict(X_teste)
        prob = modelo.predict_proba(X_teste)[:, 1]
        mlflow.set_tag("algoritmo", nome)
        mlflow.log_params(params)
        mlflow.log_metrics({
            "accuracy": accuracy_score(y_teste, pred),
            "f1": f1_score(y_teste, pred),
            "roc_auc": roc_auc_score(y_teste, prob),
        })
        mlflow.sklearn.log_model(
            modelo, name="modelo", signature=infer_signature(X_teste, pred),
            skops_trusted_types=TIPOS_CONFIAVEIS,
        )

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENTO],
    order_by=[f"metrics.{METRICA} DESC"],
)
colunas = ["tags.mlflow.runName", "metrics.accuracy", "metrics.f1", "metrics.roc_auc"]
print(runs[colunas].round(4).to_string(index=False))
print("\nMelhor run:", runs.iloc[0]["run_id"])
