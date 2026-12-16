import requests

from dados import carregar

_, X_teste, _, y_teste = carregar()
amostra = X_teste.head(5)

resposta = requests.post(
    "http://127.0.0.1:5001/invocations",
    json={"dataframe_split": amostra.to_dict(orient="split")},
    timeout=30,
)
resposta.raise_for_status()
print("Previsões:", resposta.json()["predictions"])
print("Real:     ", y_teste.head(5).tolist())
