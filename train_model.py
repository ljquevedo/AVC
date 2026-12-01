"""
Treino do modelo de triagem de risco de AVC.

Fluxo: dataset -> preparação -> comparação de modelos -> avaliação -> artefatos
Gera:
  - stroke_model.pkl  : Pipeline completo (preparação + modelo)
  - model_meta.json   : versão, métricas, limiares e dados para explicar a predição

Uso: python train_model.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "healthcare-dataset-stroke-data.csv"
MODEL_PATH = BASE / "stroke_model.pkl"
META_PATH = BASE / "model_meta.json"
RANDOM_STATE = 42

NUMERICAS = ["age", "avg_glucose_level", "bmi"]
BINARIAS = ["hypertension", "heart_disease"]
CATEGORICAS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURES = NUMERICAS + BINARIAS + CATEGORICAS

# Faixas de risco: score >= ALTO -> ALTO; score >= MODERADO -> MODERADO; senão BAIXO
LIMIAR_MODERADO = 0.3
LIMIAR_ALTO = 0.7


def carregar_dados() -> pd.DataFrame:
    print("[1/6] Carregando dataset...")
    df = pd.read_csv(DATA, na_values=["N/A"])
    print(f"      {len(df)} pacientes, {df['stroke'].sum()} com AVC ({df['stroke'].mean():.1%})")
    print(f"      bmi ausente em {df['bmi'].isna().sum()} linhas (será imputado pela mediana)")
    # 'Other' aparece em só 1 paciente: não há o que aprender com ele
    df = df[df["gender"] != "Other"].drop(columns=["id"])
    return df


def criar_preparacao() -> ColumnTransformer:
    numericas = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("padronizar", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numericas, NUMERICAS),
        ("bin", "passthrough", BINARIAS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
    ])


def metricas(y_true, score, limiar=0.5) -> dict:
    pred = (score >= limiar).astype(int)
    return {
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "roc_auc": round(roc_auc_score(y_true, score), 4),
        "pr_auc": round(average_precision_score(y_true, score), 4),
        "recall": round(recall_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def main():
    df = carregar_dados()
    X, y = df[FEATURES], df["stroke"]

    print("[2/6] Separando treino/teste (80/20, estratificado)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    print("[3/6] Comparando modelos (validação cruzada 5 folds, ROC-AUC)...")
    candidatos = {
        "Sempre 'sem AVC' (baseline)": DummyClassifier(strategy="most_frequent"),
        "Árvore d=4 (igual à aula)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=RANDOM_STATE),
        "Árvore d=4 balanceada": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10,
                                                         class_weight="balanced", random_state=RANDOM_STATE),
        "Random Forest balanceada": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                           class_weight="balanced_subsample",
                                                           random_state=RANDOM_STATE, n_jobs=-1),
        "Regressão Logística balanceada": LogisticRegression(max_iter=2000, class_weight="balanced"),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    comparacao = {}
    print(f"      {'modelo':<34}{'AUC cv':>8}{'acur.':>8}{'recall':>8}{'precis.':>9}")
    for nome, modelo in candidatos.items():
        pipe = Pipeline([("preparacao", criar_preparacao()), ("modelo", modelo)])
        auc_cv = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)
        m = metricas(y_test, pipe.predict_proba(X_test)[:, 1])
        m["roc_auc_cv"] = round(auc_cv, 4)
        comparacao[nome] = m
        print(f"      {nome:<34}{auc_cv:>8.3f}{m['accuracy']:>8.1%}{m['recall']:>8.1%}{m['precision']:>9.1%}")
    print("      Obs.: a árvore da aula tem acurácia alta e recall baixíssimo. Acurácia engana aqui.")

    print("[4/6] Ajustando a Regressão Logística (GridSearchCV no parâmetro C)...")
    pipe = Pipeline([
        ("preparacao", criar_preparacao()),
        ("modelo", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    busca = GridSearchCV(pipe, {"modelo__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="roc_auc")
    busca.fit(X_train, y_train)
    modelo_final = busca.best_estimator_
    print(f"      melhor C = {busca.best_params_['modelo__C']}  (AUC cv = {busca.best_score_:.3f})")

    print("[5/6] Avaliando no conjunto de teste...")
    score_teste = modelo_final.predict_proba(X_test)[:, 1]
    final = metricas(y_test, score_teste)
    final["roc_auc_cv"] = round(busca.best_score_, 4)
    tn, fp, fn, tp = np.array(final["confusion_matrix"]).ravel()
    print(f"      AUC {final['roc_auc']:.3f} | recall {final['recall']:.1%} | precisão {final['precision']:.1%}")
    print(f"      Encontrou {tp} de {tp + fn} pacientes com AVC; {fp} alarmes falsos em {tn + fp} sem AVC")
    limiares = {}
    for t in (LIMIAR_MODERADO, 0.5, LIMIAR_ALTO):
        pred = score_teste >= t
        limiares[str(t)] = {
            "recall": round(recall_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, zero_division=0), 4),
            "sinalizados": round(float(pred.mean()), 4),
        }
        print(f"      limiar {t}: recall {limiares[str(t)]['recall']:.1%}, "
              f"precisão {limiares[str(t)]['precision']:.1%}, sinalizados {pred.mean():.1%}")

    # Retreina com todos os dados para o artefato final (métricas acima continuam valendo como estimativa)
    modelo_final.fit(X, y)

    # Informações para a API explicar a predição: coeficiente de cada coluna transformada
    prep = modelo_final.named_steps["preparacao"]
    coefs = dict(zip(prep.get_feature_names_out().tolist(),
                     modelo_final.named_steps["modelo"].coef_[0].round(4).tolist()))

    print("[6/6] Salvando artefatos...")
    joblib.dump(modelo_final, MODEL_PATH)
    meta = {
        "model_name": "Regressão Logística balanceada",
        "model_version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "dataset": "Stroke Prediction Dataset (Kaggle, fedesoriano)",
        "n_samples": int(len(df)),
        "positive_rate": round(float(y.mean()), 4),
        "features": FEATURES,
        "thresholds": {"moderado": LIMIAR_MODERADO, "alto": LIMIAR_ALTO},
        "best_params": busca.best_params_,
        "test_metrics": final,
        "threshold_analysis": limiares,
        "model_comparison": comparacao,
        "coefficients": coefs,
    }
    META_PATH.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"      {MODEL_PATH.name} e {META_PATH.name} salvos.")


if __name__ == "__main__":
    main()
