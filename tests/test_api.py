import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import app  # noqa: E402

client = TestClient(app)

ALTO_RISCO = {
    "gender": "Male", "age": 79, "hypertension": 1, "heart_disease": 1, "ever_married": "Yes",
    "work_type": "Private", "residence_type": "Urban", "avg_glucose_level": 228.7, "bmi": 36.6,
    "smoking_status": "smokes",
}
BAIXO_RISCO = {
    "gender": "Female", "age": 25, "hypertension": 0, "heart_disease": 0, "ever_married": "No",
    "work_type": "Private", "residence_type": "Rural", "avg_glucose_level": 85.0, "bmi": 22.0,
    "smoking_status": "never smoked",
}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_model_info_tem_metricas():
    r = client.get("/api/v1/model-info")
    assert r.status_code == 200
    assert "roc_auc" in r.json()["test_metrics"]


def test_paciente_de_alto_risco():
    r = client.post("/api/v1/stroke-risk", json=ALTO_RISCO)
    assert r.status_code == 200
    corpo = r.json()
    assert corpo["risk_level"] == "ALTO"
    assert "idade" in corpo["main_factors"]
    assert corpo["disclaimer"]


def test_paciente_de_baixo_risco():
    r = client.post("/api/v1/stroke-risk", json=BAIXO_RISCO)
    assert r.status_code == 200
    assert r.json()["risk_level"] == "BAIXO"


def test_score_cresce_com_a_idade():
    jovem = client.post("/api/v1/stroke-risk", json={**BAIXO_RISCO, "age": 30}).json()["risk_score"]
    idoso = client.post("/api/v1/stroke-risk", json={**BAIXO_RISCO, "age": 75}).json()["risk_score"]
    assert idoso > jovem


def test_bmi_opcional():
    sem_bmi = {k: v for k, v in ALTO_RISCO.items() if k != "bmi"}
    assert client.post("/api/v1/stroke-risk", json=sem_bmi).status_code == 200


def test_categoria_invalida_retorna_422():
    r = client.post("/api/v1/stroke-risk", json={**ALTO_RISCO, "smoking_status": "às vezes"})
    assert r.status_code == 422


def test_idade_fora_do_limite_retorna_422():
    r = client.post("/api/v1/stroke-risk", json={**ALTO_RISCO, "age": 150})
    assert r.status_code == 422
