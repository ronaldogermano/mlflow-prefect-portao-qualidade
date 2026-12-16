import argparse

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from prefect import flow, get_run_logger, task
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import EXPERIMENTO, NOME_MODELO, SEMENTE, TIPOS_CONFIAVEIS, TRACKING_URI
from dados import carregar

ALGORITMOS = {
    "logistica": (LogisticRegression, {"C": 1.0, "max_iter": 500}),
    "floresta": (RandomForestClassifier, {"n_estimators": 200, "max_depth": 6, "random_state": SEMENTE}),
    "boosting": (GradientBoostingClassifier, {"n_estimators": 150, "learning_rate": 0.1, "random_state": SEMENTE}),
}


@task(retries=2, retry_delay_seconds=5)
def carregar_dados():
    return carregar()


@task
def treinar(algoritmo, X_treino, y_treino, X_teste, y_teste):
    Classe, params = ALGORITMOS[algoritmo]
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=f"prefect-{algoritmo}"):
        modelo = make_pipeline(StandardScaler(), Classe(**params)).fit(X_treino, y_treino)
        pred = modelo.predict(X_teste)
        f1 = f1_score(y_teste, pred)
        mlflow.set_tags({"algoritmo": algoritmo, "origem": "prefect"})
        mlflow.log_params(params)
        mlflow.log_metric("f1", f1)
        info = mlflow.sklearn.log_model(
            modelo, name="modelo", signature=infer_signature(X_teste, pred),
            skops_trusted_types=TIPOS_CONFIAVEIS,
        )
        return info.model_uri, f1


@task
def avaliar_champion(X_teste, y_teste):
    mlflow.set_tracking_uri(TRACKING_URI)
    try:
        champion = mlflow.pyfunc.load_model(f"models:/{NOME_MODELO}@champion")
    except MlflowException:
        return None
    return f1_score(y_teste, champion.predict(X_teste))


@task
def portao_de_qualidade(f1_candidato, f1_champion, piso, margem):
    logger = get_run_logger()
    motivos = []
    if f1_candidato < piso:
        motivos.append(f"f1 {f1_candidato:.4f} abaixo do piso {piso}")
    if f1_champion is not None and f1_candidato < f1_champion + margem:
        motivos.append(f"f1 {f1_candidato:.4f} não supera o champion ({f1_champion:.4f}) + margem {margem}")
    aprovado = not motivos
    logger.info("Portão de qualidade: %s %s", "APROVADO" if aprovado else "REPROVADO", motivos or "")
    return aprovado, motivos


@task
def promover(uri_modelo, f1):
    client = MlflowClient(TRACKING_URI)
    try:
        antigo = client.get_model_version_by_alias(NOME_MODELO, "champion")
        client.set_registered_model_alias(NOME_MODELO, "anterior", antigo.version)
    except MlflowException:
        pass
    mlflow.set_tracking_uri(TRACKING_URI)
    versao = mlflow.register_model(uri_modelo, NOME_MODELO)
    client.set_registered_model_alias(NOME_MODELO, "champion", versao.version)
    client.set_model_version_tag(NOME_MODELO, versao.version, "portao", "aprovado")
    get_run_logger().info("Versão %s promovida a @champion (f1=%.4f)", versao.version, f1)
    return versao.version


@task
def rejeitar(uri_modelo, motivos):
    client = MlflowClient(TRACKING_URI)
    mlflow.set_tracking_uri(TRACKING_URI)
    versao = mlflow.register_model(uri_modelo, NOME_MODELO)
    client.set_registered_model_alias(NOME_MODELO, "challenger", versao.version)
    client.set_model_version_tag(NOME_MODELO, versao.version, "portao", "reprovado")
    client.set_model_version_tag(NOME_MODELO, versao.version, "motivo", "; ".join(motivos))
    get_run_logger().warning("Versão %s reprovada, produção mantida: %s", versao.version, motivos)
    return versao.version


@flow(name="treino-com-portao-de-qualidade", log_prints=True)
def pipeline(algoritmo: str = "boosting", piso: float = 0.95, margem: float = 0.0):
    X_treino, X_teste, y_treino, y_teste = carregar_dados()
    uri_modelo, f1 = treinar(algoritmo, X_treino, y_treino, X_teste, y_teste)
    f1_champion = avaliar_champion(X_teste, y_teste)
    aprovado, motivos = portao_de_qualidade(f1, f1_champion, piso, margem)
    if aprovado:
        versao = promover(uri_modelo, f1)
    else:
        versao = rejeitar(uri_modelo, motivos)
    return {"aprovado": aprovado, "versao": versao, "f1": f1, "f1_champion": f1_champion}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--algoritmo", choices=ALGORITMOS, default="boosting")
    p.add_argument("--piso", type=float, default=0.95)
    p.add_argument("--margem", type=float, default=0.0)
    p.add_argument("--agendar", action="store_true", help="servir como deployment diário (Ctrl+C para parar)")
    a = p.parse_args()
    if a.agendar:
        pipeline.serve(
            name="treino-diario",
            cron="0 6 * * *",
            parameters={"algoritmo": a.algoritmo, "piso": a.piso, "margem": a.margem},
        )
    else:
        print(pipeline(a.algoritmo, a.piso, a.margem))
