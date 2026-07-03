"""
API de Detección de Anomalías — VIRTUALID

Servicio independiente (no vive dentro del backend de Node). Node lo llama de forma
ASÍNCRONA (fire-and-forget) justo después de crear un registro en `asistencias`,
sin bloquear la respuesta al app móvil. Ver README.md para el snippet de Node.

Endpoints:
  POST /predict/{id_asistencia}   -> corre el modelo sobre ese checkin y guarda el resultado
  GET  /health                    -> healthcheck (útil también para "despertar" Render)
"""

import os
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

import database
import features as feat

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"

API_SECRET_KEY = os.getenv("API_SECRET_KEY", "changeme_shared_secret")

app = FastAPI(title="VIRTUALID - Anomaly Detection API", version="1.0.0")

# Configuración de CORS
origins = [
    "http://localhost:4200",  # Tu frontend local
    "https://tu-dominio-de-produccion.com", # Si ya tienes un dominio para el front
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,       # Lista de orígenes permitidos
    allow_credentials=True,
    allow_methods=["*"],         # Permitir todos los métodos (GET, POST, etc.)
    allow_headers=["*"],         # Permitir todas las cabeceras (incluyendo tu X-API-KEY)
)
# --- Carga del modelo y metadata al arrancar (una sola vez, no en cada request) ---
rf_model = joblib.load(MODEL_DIR / "random_forest_anomalias.joblib")
with open(MODEL_DIR / "features.json") as f:
    FEATURE_ORDER: list[str] = json.load(f)
with open(MODEL_DIR / "metadata.json") as f:
    METADATA: dict = json.load(f)

UMBRAL_DECISION = METADATA.get("umbral_decision", 0.5)
COLD_START_DEFAULTS = METADATA.get("cold_start_defaults", {})


@app.on_event("startup")
def startup():
    database.ensure_anomalias_table()


# --- Auth simple por API key compartida (servicio-a-servicio, llamado solo por Node) ---
def verificar_api_key(x_api_key: Optional[str] = Header(default=None)):
    if x_api_key != API_SECRET_KEY:
        raise HTTPException(status_code=401, detail="API key inválida o ausente")


class PrediccionResponse(BaseModel):
    id_asistencia: int
    id_usuario: int
    id_institucion: int
    es_anomalia: bool
    score: float
    tipo_probable: Optional[str] = None
    explicacion: Optional[str] = None


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {
        "servicio": "VIRTUALID Anomaly Detection API",
        "modelo": METADATA.get("modelo"),
        "metricas_test": METADATA.get("metricas_test"),
    }


@app.post("/predict/{id_asistencia}", response_model=PrediccionResponse)
def predict(id_asistencia: int, _auth=Depends(verificar_api_key)):
    asistencia = database.get_asistencia(id_asistencia)
    if not asistencia:
        raise HTTPException(status_code=404, detail=f"asistencia {id_asistencia} no encontrada")

    id_usuario = asistencia["id_usuario"]
    id_institucion = asistencia["id_institucion"]

    usuario = database.get_usuario(id_usuario)
    if not usuario:
        raise HTTPException(status_code=404, detail=f"usuario {id_usuario} no encontrado")

    institucion_geo = database.get_institucion_geo(id_institucion)
    if not institucion_geo:
        raise HTTPException(
            status_code=422,
            detail=f"institución {id_institucion} no tiene geolocalizacion_config configurada",
        )

    tolerancia = database.get_tolerancia_minutos(id_institucion)

    historial = database.get_historial_usuario(
        id_usuario=id_usuario,
        antes_de=asistencia["fecha_hora"],
        id_actual=id_asistencia,
    )

    current = {
        "fecha_hora": asistencia["fecha_hora"],
        "latitud": asistencia["latitud"],
        "longitud": asistencia["longitud"],
        "minutos_retraso": asistencia["minutos_retraso"],
        "estado": asistencia["estado"],
        "intentos": asistencia.get("intentos", 1),  # columna aún no existe en BD real, ver README
    }

    features_dict = feat.compute_features(
        current=current,
        historial=historial,
        institucion_geo=institucion_geo,
        usuario_fecha_creacion=usuario["fecha_creacion"],
        tolerancia_minutos=tolerancia,
        cold_start_defaults=COLD_START_DEFAULTS,
    )

    vector = np.array([[features_dict[f] for f in FEATURE_ORDER]])
    score = float(rf_model.predict_proba(vector)[0, 1])
    es_anomalia = score >= UMBRAL_DECISION

    tipo_probable = None
    explicacion = None
    if es_anomalia:
        resultado_explicacion = feat.generar_explicacion(features_dict, institucion_geo, tolerancia)
        tipo_probable = resultado_explicacion["tipo_probable"]
        explicacion = resultado_explicacion["explicacion"]

    database.guardar_resultado(
        id_asistencia=id_asistencia,
        id_usuario=id_usuario,
        id_institucion=id_institucion,
        es_anomalia=es_anomalia,
        score=score,
        tipo_probable=tipo_probable,
        explicacion=explicacion,
    )

    return PrediccionResponse(
        id_asistencia=id_asistencia,
        id_usuario=id_usuario,
        id_institucion=id_institucion,
        es_anomalia=es_anomalia,
        score=round(score, 4),
        tipo_probable=tipo_probable,
        explicacion=explicacion,
    )
