# MLflow + Prefect: do experimento à produção com portão de qualidade

Projeto prático de MLOps: rastrear, comparar, versionar e servir modelos de Machine
Learning com o **MLflow**, e orquestrar o treino com o **Prefect**, usando uma
**regra de qualidade** que decide sozinha se o modelo novo entra em produção.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![MLflow](https://img.shields.io/badge/MLflow-3.18.1-0194E2)
![Prefect](https://img.shields.io/badge/Prefect-3.9.8-070E10)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E)

## Sumário

- [Problema](#problema)
- [Arquitetura](#arquitetura)
- [Resultados](#resultados)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como rodar (Ubuntu / WSL)](#como-rodar-ubuntu--wsl)
- [Etapas](#etapas)
- [Portão de qualidade](#portão-de-qualidade)
- [Prints](#prints)
- [Aprendizados](#aprendizados)

## Problema

Classificar tumores de mama como **malignos ou benignos** com o dataset
`breast_cancer` do scikit-learn (569 amostras, 30 atributos numéricos). O dataset
já vem na biblioteca, então não é preciso baixar nada. A métrica principal é o
**F1**, sempre medida no mesmo conjunto de teste (25% dos dados, semente 42).

## Arquitetura

```mermaid
flowchart LR
    subgraph Prefect["Fluxo Prefect: treino-com-portao-de-qualidade"]
        A[Carregar dados] --> B[Treinar]
        B --> C[Avaliar champion<br/>nos mesmos dados]
        C --> D{Portão de<br/>qualidade}
        D -- aprovado --> E[Promover<br/>vira @champion]
        D -- reprovado --> F[Rejeitar<br/>vira @challenger]
    end

    B -. run: params, métricas, modelo .-> T[(MLflow Tracking)]
    E --> R[(MLflow Model Registry)]
    F --> R
    R -- models:/classificador-cancer@champion --> S[API REST<br/>mlflow models serve :5001]
```

- **MLflow Tracking** guarda cada treino (parâmetros, métricas, artefatos e o modelo).
- **MLflow Model Registry** versiona os modelos e marca a produção com o alias `@champion`.
- **MLflow Serving** expõe o `@champion` como API REST.
- **Prefect** encadeia as etapas, faz retentativas e pode agendar o treino.

## Resultados

Comparação dos modelos (etapa 2), ordenada por F1:

| Modelo | F1 | Accuracy | ROC AUC |
|---|---|---|---|
| Regressão logística, C = 1,0 | **0,9889** | 0,986 | 0,9977 |
| Regressão logística, C = 0,1 | 0,9834 | 0,979 | 0,9971 |
| Regressão logística, C = 10 | 0,9780 | 0,972 | 0,9945 |
| Gradient boosting, 100 árvores | 0,9674 | 0,958 | 0,9925 |
| Random forest, 300 árvores | 0,9670 | 0,958 | 0,9949 |
| Random forest, 100 árvores, prof. 4 | 0,9670 | 0,958 | 0,9933 |

Execuções do fluxo Prefect (etapa 5):

| Comando | F1 candidato | F1 champion | Resultado |
|---|---|---|---|
| `python 05_fluxo_prefect.py` (boosting) | 0,9674 | 0,9889 | Reprovado, vira `@challenger` |
| `--algoritmo logistica --margem -0.001` | 0,9889 | 0,9889 | **Aprovado**, vira `@champion` (v3) |
| `--algoritmo floresta --piso 0.99` | 0,9670 | 0,9889 | Reprovado (piso e regressão) |

A API respondeu `POST /invocations` com `200 OK` e acertou as 5 amostras de teste enviadas.

## Estrutura do repositório

```
.
├── config.py              # servidor MLflow, nome do experimento e do modelo
├── dados.py               # carrega e divide os dados (sempre igual)
├── 01_rastrear.py         # etapa 1: rastrear um treino
├── 02_comparar.py         # etapa 2: comparar vários modelos
├── 03_versionar.py        # etapa 3: registrar o melhor e marcar @champion
├── 04_testar_api.py       # etapa 4: testar a API REST do modelo
├── 05_fluxo_prefect.py    # etapa 5: fluxo Prefect com portão de qualidade
├── requirements.txt
└── docs/
    ├── ROTEIRO.md         # roteiro do exercício, com tarefas e perguntas
    └── prints/            # capturas de tela da execução
```

## Como rodar (Ubuntu / WSL)

Pré-requisitos: Python 3.11 ou mais novo e `git`.

```bash
git clone https://github.com/ronaldogermano/mlflow-prefect-portao-qualidade.git
cd mlflow-prefect-portao-qualidade

sudo apt install -y python3-venv     # se ainda não tiver
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Terminal 1: servidor do MLflow** (deixe aberto; UI em http://127.0.0.1:5000)

```bash
source .venv/bin/activate
mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000
```

**Terminal 2: etapas**

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000

python 01_rastrear.py
python 02_comparar.py
python 03_versionar.py
```

**Terminal 3: API do modelo**

```bash
source .venv/bin/activate
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
mlflow models serve -m "models:/classificador-cancer@champion" -p 5001 --env-manager local
```

De volta ao terminal 2:

```bash
python 04_testar_api.py
python 05_fluxo_prefect.py
python 05_fluxo_prefect.py --algoritmo logistica --margem -0.001
python 05_fluxo_prefect.py --algoritmo floresta --piso 0.99
```

> No WSL, as URLs `http://127.0.0.1:5000` e `:5001` abrem normalmente no navegador do Windows.

## Etapas

| # | Etapa | O que acontece |
|---|---|---|
| 1 | Rastrear | Um treino registra parâmetros, métricas, tag, artefato e o modelo com assinatura |
| 2 | Comparar | 5 configurações (logística, random forest, boosting) e consulta com `search_runs` |
| 3 | Versionar | O melhor run vira versão no Model Registry com alias `@champion` |
| 4 | Servir | `mlflow models serve` expõe o `@champion` como API REST |
| 5 | Orquestrar | Fluxo Prefect treina, compara com o champion e promove ou rejeita |

O passo a passo completo, com tarefas e perguntas respondidas, está em [docs/ROTEIRO.md](docs/ROTEIRO.md).

## Portão de qualidade

O candidato só entra em produção se passar nas duas regras:

1. **Piso absoluto:** `F1 do candidato ≥ piso` (padrão `0.95`)
2. **Sem regressão:** `F1 do candidato ≥ F1 do champion + margem` (padrão `0.0`)

Detalhes de projeto:

- O champion é **reavaliado nos mesmos dados de teste** do candidato, em vez de se
  confiar na métrica antiga do run, para a comparação ser justa.
- Aprovado: a versão nova recebe `@champion` e a antiga fica como `@anterior` (rollback em um comando).
- Reprovado: a versão é registrada mesmo assim como `@challenger`, com as tags
  `portao=reprovado` e `motivo`, e a produção não muda.
- Para agendar o treino diário às 6h: `python 05_fluxo_prefect.py --agendar`.

## Prints

| | |
|---|---|
| ![Run rastreado](docs/prints/01-run-rastreado.png) | ![Comparação](docs/prints/02-comparacao.png) |
| ![Model Registry](docs/prints/04-registry.png) | ![API](docs/prints/05-api.png) |
| ![Reprovado](docs/prints/06-reprovado.png) | ![Aprovado](docs/prints/07-aprovado.png) |

Lista completa dos prints em [docs/prints/README.md](docs/prints/README.md).

## Aprendizados

- O modelo mais simples venceu: com poucos dados e classes quase linearmente
  separáveis, a regressão logística superou florestas e boosting.
- Usar alias (`@champion`) em vez de número de versão desacopla quem consome o
  modelo de qual versão está em produção.
- A decisão de promover um modelo deve vir de uma regra explícita e automática,
  avaliada nos mesmos dados, e não de uma escolha manual.
- No MLflow 3, modelos de árvore do scikit-learn precisam de
  `skops_trusted_types=["sklearn.tree._tree.Tree"]` ao serem salvos.

## Autor

Ronaldo. Projeto de estudo de MLOps.
