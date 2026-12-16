import mlflow
from mlflow import MlflowClient

from config import EXPERIMENTO, METRICA, NOME_MODELO, TRACKING_URI

mlflow.set_tracking_uri(TRACKING_URI)
client = MlflowClient()

melhor = mlflow.search_runs(
    experiment_names=[EXPERIMENTO],
    order_by=[f"metrics.{METRICA} DESC"],
    max_results=1,
).iloc[0]
print(f"Melhor run {melhor.run_id} com {METRICA}={melhor[f'metrics.{METRICA}']:.4f}")

versao = mlflow.register_model(f"runs:/{melhor.run_id}/modelo", NOME_MODELO)
client.set_registered_model_alias(NOME_MODELO, "champion", versao.version)
client.set_model_version_tag(NOME_MODELO, versao.version, "validado_por", "etapa-3")
client.update_model_version(
    NOME_MODELO, versao.version,
    description=f"Melhor run do experimento por {METRICA}.",
)

print(f"{NOME_MODELO} versão {versao.version} agora é @champion")

modelo = mlflow.pyfunc.load_model(f"models:/{NOME_MODELO}@champion")
print("Carregado de models:/%s@champion" % NOME_MODELO, "->", modelo.metadata.run_id)
