# Monitor de Risco de AVC 🧠

Aplicação de Machine Learning de ponta a ponta para **triagem de risco de AVC**, construída seguindo a lógica do projeto de referência [`ml_fastapi_for_churn`](https://github.com/chiarorosa/ml_fastapi_for_churn):

**Dataset → preparação dos dados → treinamento → avaliação → modelo treinado → API → aplicação que utiliza a predição**

> ⚠️ Ferramenta de triagem para fins acadêmicos. **Não substitui avaliação médica.**

![Tela do Monitor de Risco de AVC](screenshot.png)

## Proposta em resumo

| | |
|---|---|
| **Dataset** | Stroke Prediction Dataset (Kaggle): 5.110 pacientes, 10 características, 4,9% com AVC |
| **Problema de classificação** | Prever se um paciente tem perfil de risco de AVC (`stroke`: 1 ou 0) a partir de dados simples de consulta |
| **Aplicação** | Ferramenta de triagem para profissionais de saúde: informa a faixa de risco, os fatores que pesaram e a conduta a seguir, para priorizar quem precisa de avaliação médica |

**O produto completo, não só o algoritmo.** O modelo é uma peça entre várias. Cada uma resolve uma parte do problema real:

| Componente | Papel no produto | Arquivo |
|---|---|---|
| Dados e preparação | Tratar ausentes, codificar categorias, separar treino e teste de forma reproduzível | `train_model.py` |
| Modelo | Calcular um score de risco a partir das características do paciente | `stroke_model.pkl` |
| Avaliação e metadados | Escolher a métrica certa (recall, não acurácia), os limiares das faixas e registrar versão e métricas | `train_model.py`, `model_meta.json` |
| Regra de negócio | Transformar o score em faixa (ALTO / MODERADO / BAIXO) e em uma conduta clínica | `app.py` |
| Explicação | Mostrar os principais fatores de cada resultado, para o profissional confiar e agir | `app.py` |
| API | Validar entradas, servir a predição para qualquer sistema (página, prontuário, app) | `app.py` |
| Interface | Formulário rápido para uso durante o atendimento, resultado com cor, aviso e histórico | `index.html` |
| Qualidade | Testes automatizados da API | `tests/test_api.py` |
| Ética e limites | Deixar claro que é triagem e não diagnóstico, priorizar não perder casos | interface e este README |

---

## Respostas às perguntas da atividade

### Qual dataset foi escolhido e qual problema ele representa?

O [**Stroke Prediction Dataset**](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (Kaggle), em `data/healthcare-dataset-stroke-data.csv`. Ele tem 5.110 pacientes com 10 características clínicas e demográficas e um rótulo que indica se o paciente teve AVC. Só 249 pacientes (**4,9%**) tiveram AVC, então o dataset é fortemente desbalanceado. Há 201 valores ausentes de IMC e 1.544 pacientes com tabagismo "Unknown".

Ele representa o problema de **identificar, a partir de dados simples de consulta, quais pessoas têm perfil de alto risco de AVC**, para que sejam acompanhadas antes que o AVC aconteça. É um problema de **classificação supervisionada binária**: o modelo aprende com pacientes já rotulados e, para um paciente novo, prevê se ele tem ou não perfil de risco.

### Qual é a variável-alvo (target) que será prevista?

A coluna **`stroke`**, que indica se o paciente teve AVC. Além da classe, o modelo devolve um **score de risco** entre 0 e 1, que a aplicação usa para definir a faixa de risco.

### Quais são as classes possíveis?

- **1: teve AVC** (perfil de risco): 249 pacientes, 4,9%.
- **0: não teve AVC**: 4.861 pacientes, 95,1%.

Na aplicação, o score é convertido em três faixas: **ALTO** (score ≥ 0,7), **MODERADO** (0,3 a 0,7) e **BAIXO** (< 0,3). O desbalanceamento é a principal dificuldade: um modelo que sempre responde "0" acerta 95% e não encontra nenhum caso.

### Quais informações serão utilizadas como entrada do modelo?

Dez características do paciente, todas fáceis de obter numa consulta:

| Entrada | Tipo | Exemplo |
|---|---|---|
| Idade (`age`) | numérica | 67 |
| Sexo (`gender`) | categórica | Male / Female |
| Hipertensão (`hypertension`) | 0/1 | 1 |
| Doença cardíaca (`heart_disease`) | 0/1 | 0 |
| Glicose média (`avg_glucose_level`) | numérica (mg/dL) | 228,7 |
| IMC (`bmi`) | numérica, opcional | 36,6 |
| Tabagismo (`smoking_status`) | categórica | never smoked / formerly smoked / smokes / Unknown |
| Já foi casado(a) (`ever_married`) | categórica | Yes / No |
| Tipo de trabalho (`work_type`) | categórica | Private / Self-employed / Govt_job / children / Never_worked |
| Residência (`Residence_type`) | categórica | Urban / Rural |

O `id` não é usado. **Idade, hipertensão, glicose, doença cardíaca e tabagismo** são as entradas que mais pesam na decisão do modelo.

### Quem utilizaria essa aplicação e com qual finalidade?

- **Profissionais de saúde da atenção básica** (enfermeiros, agentes comunitários, médicos de UBS e clínicas), para decidir quem deve ser encaminhado com prioridade para avaliação médica.
- **Equipes de campanhas de saúde** (mutirões de pressão e glicemia, saúde do trabalhador em empresas), para triar muitas pessoas em pouco tempo e focar o acompanhamento em quem tem mais risco.
- **Gestores de saúde**, de forma agregada, para estimar quantos pacientes de alto risco existem numa região e planejar ações de prevenção.

A finalidade é **prevenção e priorização**, nunca diagnóstico. O paciente não usa a ferramenta sozinho.

### O que a aplicação fará com a classificação produzida pelo modelo?

Transforma a classificação em uma **decisão de triagem**. Para cada paciente, devolve a faixa de risco, os **principais fatores** que levaram a ela e uma **conduta sugerida**:

| Faixa | O que a aplicação faz |
|---|---|
| **ALTO** | Destaca em vermelho e recomenda encaminhamento para avaliação médica prioritária, com checagem de pressão e glicose |
| **MODERADO** | Destaca em âmbar e recomenda orientação sobre os fatores de risco e agendamento de acompanhamento |
| **BAIXO** | Destaca em verde e recomenda manter o acompanhamento de rotina |

Como o erro mais grave é deixar de encaminhar alguém em risco, os limiares **priorizam o recall**: a aplicação prefere gerar alguns alarmes a mais do que perder um caso. A decisão final continua sendo do profissional de saúde.

### Como seria a interface ou experiência de uso dessa solução?

Uma página web simples (`index.html`, imagem no topo deste README), pensada para ser usada durante o atendimento:

1. **Formulário de uma tela** com os 10 campos: sim/não são botões, categorias são listas e o IMC é opcional. Não há texto livre, o que evita erros.
2. O profissional clica em **"Avaliar risco"** e a página chama a API (`POST /api/v1/stroke-risk`).
3. Em menos de um segundo aparece o **resultado**: faixa de risco com cor, barra visual do score, **principais fatores** e **conduta sugerida**.
4. Um **aviso fixo** lembra que é uma ferramenta de triagem e não substitui avaliação médica.
5. Um **histórico da sessão** lista os pacientes avaliados, útil em campanhas com muitos atendimentos.
6. O topo mostra o modelo em uso e suas métricas (de `/api/v1/model-info`), para dar transparência.

Campos fora dos limites (por exemplo, idade 150) são recusados pela API com uma mensagem clara na página. Numa versão futura, a mesma API poderia ser integrada ao prontuário eletrônico, calculando o risco automaticamente.

---

## Fluxo end-to-end

```
CSV Kaggle → train_model.py (preparação + comparação + avaliação) → stroke_model.pkl + model_meta.json
                                                                        ↓
index.html → POST /api/v1/stroke-risk → FastAPI (Pydantic) → predict_proba → faixa + fatores + conduta → tela
```

## Estrutura

```
stroke-risk/
├── data/healthcare-dataset-stroke-data.csv
├── train_model.py      # preparação + comparação de modelos + avaliação + exportação
├── stroke_model.pkl    # Pipeline treinado (preparação + modelo)
├── model_meta.json     # versão, métricas, limiares, coeficientes
├── app.py              # API FastAPI
├── index.html          # interface web
├── tests/test_api.py   # testes da API (pytest)
└── requirements.txt
```

## Como executar

Requer **Python 3.11 ou superior**.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_model.py              # treina, compara modelos e gera os artefatos
uvicorn app:app --reload           # API em http://localhost:8000 (Swagger em /docs)
python -m http.server 8080         # em outro terminal; abrir http://localhost:8080
pytest                             # roda os testes da API
```

> Rode `train_model.py` na sua máquina antes de subir a API: o `.pkl` depende da versão do scikit-learn.

## Preparação dos dados

Tudo dentro de um `Pipeline` do scikit-learn, salvo inteiro no `.pkl`, para que a API aplique exatamente a mesma preparação do treino:

- `"N/A"` lido como nulo; `id` removido; o único paciente com `gender = "Other"` removido.
- Numéricas (`age`, `avg_glucose_level`, `bmi`): `SimpleImputer(median)` + `StandardScaler`.
- Binárias (`hypertension`, `heart_disease`): sem transformação.
- Categóricas: `OneHotEncoder(handle_unknown="ignore")`; "Unknown" em tabagismo vira categoria própria.
- Divisão treino/teste 80/20 **estratificada**.

## Treinamento e avaliação

Comparação com validação cruzada estratificada (5 folds) e avaliação no teste (1.022 pacientes, 50 com AVC):

| Modelo | AUC (cv) | Acurácia | Recall AVC | Precisão AVC |
|---|---|---|---|---|
| Sempre "sem AVC" (baseline) | 0,500 | 95,1% | 0% | – |
| Árvore d=4 (igual à aula) | 0,796 | **95,0%** | **2%** | 33% |
| Árvore d=4 balanceada | 0,780 | 65,3% | 80% | 10% |
| Random Forest balanceada | 0,831 | 91,2% | 20% | 17% |
| **Regressão Logística balanceada** | **0,839** | 73,9% | **80%** | 13,5% |

**Lição principal:** a árvore igual à da aula tem 95% de acurácia, mas encontra só 1 dos 50 pacientes com AVC. Com dados desbalanceados, acurácia engana; por isso as métricas adotadas são **recall**, **ROC-AUC** e **PR-AUC**.

**Modelo final:** Regressão Logística com `class_weight="balanced"`, `C` escolhido por `GridSearchCV` (AUC). No teste: **AUC 0,839, recall 80%** (40 de 50 casos), precisão 12,8%. Depois da avaliação, o modelo é retreinado com todos os dados para gerar o artefato.

**Limiares (faixas de risco):**

| Limiar | Recall | Precisão | Pacientes sinalizados |
|---|---|---|---|
| 0,3 (MODERADO) | 86% | 8,6% | 49% |
| 0,5 | 80% | 12,8% | 30% |
| 0,7 (ALTO) | 64% | 22,5% | 14% |

Precisão baixa é aceitável na triagem: uma consulta extra custa pouco perto de um AVC não prevenido.

## API

### `POST /api/v1/stroke-risk`

```json
{
  "gender": "Male",
  "age": 67,
  "hypertension": 0,
  "heart_disease": 1,
  "ever_married": "Yes",
  "work_type": "Private",
  "residence_type": "Urban",
  "avg_glucose_level": 228.69,
  "bmi": 36.6,
  "smoking_status": "formerly smoked"
}
```

Resposta:

```json
{
  "risk_level": "ALTO",
  "risk_score": 0.8063,
  "main_factors": ["idade", "glicose elevada", "doença cardíaca"],
  "recommended_action": "Encaminhar para avaliação médica prioritária e checar pressão e glicose no atendimento.",
  "disclaimer": "Ferramenta de triagem. Não substitui avaliação médica."
}
```

- Validação com Pydantic: categorias com `Literal` (valor desconhecido → 422), idade 0–120, glicose 40–400, IMC 10–80 e **opcional** (imputado pela mediana).
- `main_factors`: colunas com maior contribuição positiva (`coeficiente × valor`) na Regressão Logística, explicando *por que* o paciente caiu na faixa.

| Faixa | Score | Conduta |
|---|---|---|
| ALTO | ≥ 0,7 | Encaminhar para avaliação médica prioritária |
| MODERADO | 0,3 a 0,7 | Orientar sobre fatores de risco e agendar acompanhamento |
| BAIXO | < 0,3 | Acompanhamento de rotina |

### Outros endpoints

- `GET /health`: status da API e do modelo.
- `GET /api/v1/model-info`: versão, data de treino e métricas (lidos de `model_meta.json`).

## Aplicação web

`index.html` (HTML/CSS/JS puro): formulário com listas e botões sim/não, resultado com faixa colorida, fatores, conduta e aviso, e histórico das avaliações da sessão. Mostra no topo o modelo e as métricas vindos de `/api/v1/model-info`.

## Limitações e ética

- **Não é diagnóstico.** O modelo identifica perfis parecidos com os de quem teve AVC no dataset.
- O `risk_score` vem de um modelo com pesos balanceados, então **não é a probabilidade real de AVC** (seria preciso calibrar, por exemplo com `CalibratedClassifierCV`). Por isso a interface destaca a faixa, não uma porcentagem.
- Dataset pequeno (249 casos positivos) e de origem pouco documentada: sem validação com dados reais, não serve para uso clínico.
- `work_type = children` tem peso positivo por estar ligado à idade baixa (correlação entre variáveis, não fator de risco).
- Falsos negativos são o erro mais grave; por isso os limiares priorizam recall.
- A API não armazena dados dos pacientes.
