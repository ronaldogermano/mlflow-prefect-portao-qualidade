# Exercício: MLflow + Prefect

**Objetivo:** rastrear, comparar, versionar e servir modelos de Machine Learning com o MLflow.
No fim, colocar o treino sob a orquestração do Prefect, com uma regra de qualidade
que decide se o modelo novo entra em produção.

**Problema:** classificar tumores de mama como malignos ou benignos (dataset
`breast_cancer`, que já vem no scikit-learn). A métrica principal é o **F1**.

Testado com Python 3.13, MLflow 3.18.1, Prefect 3.9.8 e scikit-learn 1.10.

---

## 0. Preparar o ambiente

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Suba o servidor do MLflow em um terminal separado e deixe aberto
(o banco SQLite é necessário para o Model Registry):

```bash
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

Abra http://127.0.0.1:5000. Em todo terminal novo, aponte para ele:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000   # Windows: set MLFLOW_TRACKING_URI=...
```

| Arquivo | Para que serve |
|---|---|
| `config.py` | endereço do servidor, nome do experimento e do modelo |
| `dados.py` | carrega e divide os dados (sempre a mesma divisão) |
| `01_rastrear.py` … `05_fluxo_prefect.py` | uma etapa cada |

---

## 1. Rastrear

```bash
python 01_rastrear.py
```

O script treina uma regressão logística e registra, num **run**: parâmetros,
métricas (accuracy, f1, roc_auc), uma tag, um artefato (`features.json`) e o modelo
com assinatura e exemplo de entrada.

**Na UI:** abra o experimento `cancer-de-mama` e clique no run. Ache cada uma das 5 coisas registradas.

**Tarefa:** mude `C` para `0.01`, rode de novo e veja os dois runs lado a lado.

**Pergunta:** para que serve a *assinatura* do modelo? O que acontece se alguém mandar uma coluna faltando?

---

## 2. Comparar

```bash
python 02_comparar.py
```

Treina 5 combinações (logística, random forest, gradient boosting) e imprime a
tabela ordenada por F1, usando `mlflow.search_runs`.

**Na UI:** selecione todos os runs, clique em **Compare** e use o gráfico de
coordenadas paralelas e o scatter `f1 x roc_auc`.

**Tarefas:**
1. Acrescente um candidato novo em `CANDIDATOS` (ex.: `SVC(probability=True)`).
2. Filtre na UI só os runs com `tags.algoritmo = "floresta"`.
3. Faça a mesma filtragem em código: `mlflow.search_runs(filter_string="tags.algoritmo = 'floresta'")`.

**Pergunta:** o modelo mais complexo ganhou? Por que isso pode acontecer num dataset pequeno?

> Nota: modelos de árvore precisam de `skops_trusted_types` no `log_model`
> (veja `config.py`). O MLflow 3 salva no formato *skops*, que é mais seguro que
> pickle e só carrega tipos que você declarou como confiáveis.

---

## 3. Versionar

```bash
python 03_versionar.py
```

Pega o melhor run, registra como **versão 1** do modelo `classificador-cancer` no
Model Registry e dá a ela o alias **`@champion`** (= produção). Depois carrega o
modelo por `models:/classificador-cancer@champion`.

**Na UI:** aba **Models**. Veja versão, alias, tags e a ligação com o run de origem.

**Pergunta:** por que quem consome o modelo deve usar o alias e não o número da versão?

---

## 4. Servir

Em outro terminal (com `MLFLOW_TRACKING_URI` exportado):

```bash
mlflow models serve -m "models:/classificador-cancer@champion" -p 5001 --env-manager local
```

E teste:

```bash
python 04_testar_api.py
# Previsões: [1, 0, 1, 1, 0]
# Real:      [1, 0, 1, 1, 0]
```

Ou com curl:

```bash
curl -X POST http://127.0.0.1:5001/invocations -H "Content-Type: application/json" \
  -d '{"dataframe_split": {"columns": [...30 colunas...], "data": [[...]]}}'
```

**Tarefa:** mande uma requisição sem uma das colunas e leia o erro (é a assinatura trabalhando).

**Extra:** `mlflow models build-docker -m "models:/classificador-cancer@champion" -n classificador`
gera uma imagem Docker com o mesmo servidor.

---

## 5. Orquestrar com Prefect + portão de qualidade

```bash
python 05_fluxo_prefect.py
```

O fluxo `treino-com-portao-de-qualidade` tem estas tasks:

```
carregar_dados ─► treinar ─► avaliar_champion ─► portao_de_qualidade ─┬─► promover  (vira @champion; o antigo vira @anterior)
                 (run no MLflow)  (mesmos dados)                       └─► rejeitar  (vira @challenger; produção intocada)
```

**Regra de qualidade** (as duas precisam passar):

1. **Piso absoluto:** `f1_candidato >= piso` (padrão 0.95)
2. **Sem regressão:** `f1_candidato >= f1_champion + margem` (padrão 0.0)

O champion é reavaliado nos **mesmos dados de teste** que o candidato, em vez de
confiar na métrica antiga guardada no run. Versões reprovadas também são
registradas, com a tag `motivo`, para ficar o histórico.

Experimente:

```bash
python 05_fluxo_prefect.py                                   # boosting: F1 0.967 < champion 0.989 → REPROVADO
python 05_fluxo_prefect.py --algoritmo logistica --margem -0.001   # empata dentro da margem → APROVADO
python 05_fluxo_prefect.py --algoritmo floresta --piso 0.99  # cai no piso → REPROVADO
```

Para ver os runs do Prefect na UI dele:

```bash
prefect server start          # http://127.0.0.1:4200
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api   # em outro terminal
```

Para **agendar** (roda todo dia às 6h até você parar com Ctrl+C):

```bash
python 05_fluxo_prefect.py --agendar
```

**Depois de rodar**, confira na aba Models do MLflow: os aliases `@champion`,
`@anterior` e `@challenger` e as tags `portao`/`motivo` em cada versão.
O servidor da etapa 4 passa a servir a nova champion quando é reiniciado.

**Tarefas:**
1. Acrescente uma terceira regra: `roc_auc >= 0.98` (precisa registrar a métrica em `treinar`).
2. Escreva um *rollback*: um script que move `@champion` de volta para a versão de `@anterior`.
3. Adicione `retries` na task `treinar` e simule uma falha (`raise` aleatório) para ver o Prefect tentando de novo.
4. Faça o fluxo receber os hiperparâmetros como parâmetro e rode pela UI do Prefect com valores diferentes.

---

## Gabarito das perguntas

- **Assinatura:** descreve colunas e tipos de entrada/saída. O servidor valida a
  requisição e recusa entrada fora do formato, em vez de dar uma previsão errada em silêncio.
- **Modelo complexo:** com ~570 amostras e dados quase linearmente separáveis, a
  logística ganha; árvores tendem a sobreajustar.
- **Alias:** a produção aponta sempre para `@champion`. Promover ou fazer rollback é
  só mover o alias, sem mudar código nem configuração de quem consome.
