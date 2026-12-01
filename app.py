"""
API de triagem de risco de AVC.

Uso: uvicorn app:app --reload
Swagger: http://localhost:8000/docs
"""
import json
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE = Path(__file__).resolve().parent

try:
    model = joblib.load(BASE / "stroke_model.pkl")
    meta = json.loads((BASE / "model_meta.json").read_text(encoding="utf-8"))
except Exception as e:  # sem modelo não há API
    raise RuntimeError(f"Erro ao carregar o modelo. Rode 'python train_model.py' antes. Detalhe: {e}")

LIMIAR_MODERADO = meta["thresholds"]["moderado"]
LIMIAR_ALTO = meta["thresholds"]["alto"]
AVISO = "Ferramenta de triagem. Não substitui avaliação médica."

# Nome amigável de cada coluna original, para explicar a predição
NOMES = {
    "age": "idade",
    "avg_glucose_level": "glicose elevada",
    "bmi": "IMC elevado",
    "hypertension": "hipertensão",
    "heart_disease": "doença cardíaca",
    "smoking_status": "histórico de tabagismo",
    "gender": "sexo",
    "ever_married": "estado civil",
    "work_type": "tipo de trabalho",
    "Residence_type": "tipo de residência",
}
# Fatores que fazem sentido mostrar para um profissional de saúde
FATORES_CLINICOS = {"age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "smoking_status"}

app = FastAPI(
    title="Monitor de Risco de AVC",
    description="Triagem de risco de AVC treinada no Stroke Prediction Dataset (Kaggle). " + AVISO,
    version=meta["model_version"],
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # em produção, restringir à origem da página
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class PatientData(BaseModel):
    gender: Literal["Male", "Female"] = Field(..., examples=["Male"])
    age: float = Field(..., ge=0, le=120, examples=[67], description="Idade em anos")
    hypertension: Literal[0, 1] = Field(..., examples=[0], description="1 se tem hipertensão")
    heart_disease: Literal[0, 1] = Field(..., examples=[1], description="1 se tem doença cardíaca")
    ever_married: Literal["Yes", "No"] = Field(..., examples=["Yes"])
    work_type: Literal["Private", "Self-employed", "Govt_job", "children", "Never_worked"] = Field(..., examples=["Private"])
    residence_type: Literal["Urban", "Rural"] = Field(..., examples=["Urban"])
    avg_glucose_level: float = Field(..., ge=40, le=400, examples=[228.69], description="Glicose média (mg/dL)")
    bmi: Optional[float] = Field(None, ge=10, le=80, examples=[36.6], description="IMC; opcional (imputado se ausente)")
    smoking_status: Literal["never smoked", "formerly smoked", "smokes", "Unknown"] = Field(..., examples=["formerly smoked"])


class StrokeRiskResponse(BaseModel):
    risk_level: Literal["ALTO", "MODERADO", "BAIXO"]
    risk_score: float
    main_factors: list[str]
    recommended_action: str
    disclaimer: str


def para_dataframe(p: PatientData) -> pd.DataFrame:
    linha = p.model_dump()
    linha["Residence_type"] = linha.pop("residence_type")  # nome usado no dataset
    linha["bmi"] = np.nan if linha["bmi"] is None else linha["bmi"]
    return pd.DataFrame([linha])[meta["features"]]


def fatores_principais(X: pd.DataFrame, n: int = 3) -> list[str]:
    """Soma coeficiente x valor transformado por coluna original e devolve as que mais aumentam o risco.

    Para colunas one-hot, a contribuição é medida em relação à média das categorias,
    para não depender de qual categoria serve de referência.
    """
    prep = model.named_steps["preparacao"]
    coefs = model.named_steps["modelo"].coef_[0]
    valores = prep.transform(X)
    valores = valores.toarray()[0] if hasattr(valores, "toarray") else np.asarray(valores)[0]
    contrib: dict[str, float] = {}
    for nome, coef, valor in zip(prep.get_feature_names_out(), coefs, valores):
        bloco, coluna = nome.split("__", 1)
        if bloco == "cat":
            original = next(c for c in meta["features"] if coluna.startswith(c + "_"))
            irmaos = [c for f, c in zip(prep.get_feature_names_out(), coefs) if f.startswith(f"cat__{original}_")]
            efeito = (coef - np.mean(irmaos)) * valor
        else:
            original, efeito = coluna, coef * valor
        contrib[original] = contrib.get(original, 0.0) + float(efeito)
    positivos = sorted(((v, k) for k, v in contrib.items() if v > 0.02 and k in FATORES_CLINICOS), reverse=True)
    return [NOMES[k] for _, k in positivos[:n]]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "model_version": meta["model_version"]}


@app.get("/api/v1/model-info")
def model_info():
    return {k: meta[k] for k in ("model_name", "model_version", "trained_at", "sklearn_version",
                                  "dataset", "n_samples", "positive_rate", "thresholds", "test_metrics")}


@app.post("/api/v1/stroke-risk", response_model=StrokeRiskResponse)
def avaliar_risco(paciente: PatientData):
    X = para_dataframe(paciente)
    try:
        score = float(model.predict_proba(X)[0, 1])
        fatores = fatores_principais(X)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro na inferência: {e}")

    if score >= LIMIAR_ALTO:
        nivel, acao = "ALTO", "Encaminhar para avaliação médica prioritária e checar pressão e glicose no atendimento."
    elif score >= LIMIAR_MODERADO:
        nivel, acao = "MODERADO", "Orientar sobre fatores de risco e agendar acompanhamento."
    else:
        nivel, acao = "BAIXO", "Manter acompanhamento de rotina."

    return StrokeRiskResponse(
        risk_level=nivel,
        risk_score=round(score, 4),
        main_factors=fatores,
        recommended_action=acao,
        disclaimer=AVISO,
    )
