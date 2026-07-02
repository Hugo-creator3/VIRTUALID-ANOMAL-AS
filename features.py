"""
Cálculo de las 16 features del modelo de detección de anomalías.

CRÍTICO: esta lógica debe ser exactamente consistente con la usada en
02_comparacion_algoritmos.ipynb al entrenar el modelo. Si cambias algo aquí,
el modelo entrenado deja de ser válido para estos datos (habría que reentrenar).

Todas las features "históricas" (promedios, porcentajes, ventanas de 30) se calculan
usando SOLO registros de asistencia ANTERIORES al que se está evaluando (misma regla
de "sin fuga de datos" aplicada durante el entrenamiento).
"""

from math import radians, sin, cos, sqrt, atan2
from datetime import datetime
import pandas as pd


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distancia en metros entre dos coordenadas GPS."""
    R = 6371000
    phi1, phi2 = radians(lat1), radians(lat2)
    dphi = radians(lat2 - lat1)
    dlambda = radians(lon2 - lon1)
    a = sin(dphi / 2) ** 2 + cos(phi1) * cos(phi2) * sin(dlambda / 2) ** 2
    return 2 * R * atan2(sqrt(a), sqrt(1 - a))


def _es_retraso(minutos_retraso: float, tolerancia: int) -> int:
    return int((minutos_retraso or 0) > tolerancia)


def _es_denegado(estado: str) -> int:
    return int(estado == "denegado")


def _es_presente(estado: str) -> int:
    return int(estado == "presente")


def compute_features(
    current: dict,
    historial: list[dict],
    institucion_geo: dict,
    usuario_fecha_creacion: datetime,
    tolerancia_minutos: int,
    cold_start_defaults: dict,
) -> dict:
    """
    current: dict con las columnas del registro de asistencia que se está evaluando
        (fecha_hora, latitud, longitud, minutos_retraso, estado, intentos)
    historial: lista de dicts con los registros PREVIOS del mismo usuario, cada uno con
        las mismas columnas que 'current', ordenados ascendentemente por fecha_hora
    institucion_geo: dict con latitud, longitud, radio_metros de la institución
    usuario_fecha_creacion: fecha de creación del usuario (para 'antiguedad')
    tolerancia_minutos: minutos de tolerancia configurados por la institución
    cold_start_defaults: valores de respaldo (medianas de entrenamiento) para
        usuarios sin historial suficiente
    """
    fecha_hora = current["fecha_hora"]

    # --- Features directas ---
    hora_decimal = fecha_hora.hour + fecha_hora.minute / 60
    dia_semana = fecha_hora.weekday()
    mes = fecha_hora.month
    minutos_retraso = float(current.get("minutos_retraso") or 0)
    distancia_empresa = haversine_m(
        current["latitud"], current["longitud"],
        institucion_geo["latitud"], institucion_geo["longitud"],
    )
    intentos = int(current.get("intentos") or 1)  # ver nota en README: columna aún no existe en BD real
    antiguedad = max((fecha_hora - usuario_fecha_creacion).days, 0)

    # --- Features históricas (requieren historial previo) ---
    if not historial:
        d = cold_start_defaults
        promedio_retraso_usuario = d["promedio_retraso_usuario"]
        promedio_distancia_usuario = d["promedio_distancia_usuario"]
        porcentaje_asistencia = d["porcentaje_asistencia"]
        porcentaje_retrasos = d["porcentaje_retrasos"]
        porcentaje_denegados = d["porcentaje_denegados"]
        retraso_std = d["retraso_std"]
        intentos_promedio = d["intentos_promedio"]
        retrasos_ultimos_30 = d["retrasos_ultimos_30"]
        distancia_promedio_30 = d["distancia_promedio_30"]
    else:
        h = pd.DataFrame(historial)
        h["distancia_empresa"] = h.apply(
            lambda r: haversine_m(r["latitud"], r["longitud"],
                                   institucion_geo["latitud"], institucion_geo["longitud"]),
            axis=1,
        )
        h["es_retraso"] = h["minutos_retraso"].fillna(0).apply(lambda m: _es_retraso(m, tolerancia_minutos))
        h["es_denegado"] = h["estado"].apply(_es_denegado)
        h["es_presente"] = h["estado"].apply(_es_presente)
        h["intentos"] = h.get("intentos", pd.Series([1] * len(h))).fillna(1)

        promedio_retraso_usuario = float(h["minutos_retraso"].fillna(0).mean())
        promedio_distancia_usuario = float(h["distancia_empresa"].mean())
        porcentaje_asistencia = float(h["es_presente"].mean())
        porcentaje_retrasos = float(h["es_retraso"].mean())
        porcentaje_denegados = float(h["es_denegado"].mean())
        retraso_std = float(h["minutos_retraso"].fillna(0).std()) if len(h) > 1 else cold_start_defaults["retraso_std"]
        intentos_promedio = float(h["intentos"].mean())

        ultimos_30 = h.tail(30)
        retrasos_ultimos_30 = float(ultimos_30["es_retraso"].sum())
        distancia_promedio_30 = float(ultimos_30["distancia_empresa"].mean())

        if pd.isna(retraso_std):
            retraso_std = cold_start_defaults["retraso_std"]

    return {
        "hora_decimal": hora_decimal,
        "dia_semana": dia_semana,
        "mes": mes,
        "minutos_retraso": minutos_retraso,
        "distancia_empresa": distancia_empresa,
        "intentos": intentos,
        "antiguedad": antiguedad,
        "promedio_retraso_usuario": promedio_retraso_usuario,
        "promedio_distancia_usuario": promedio_distancia_usuario,
        "porcentaje_asistencia": porcentaje_asistencia,
        "porcentaje_retrasos": porcentaje_retrasos,
        "porcentaje_denegados": porcentaje_denegados,
        "retrasos_ultimos_30": retrasos_ultimos_30,
        "distancia_promedio_30": distancia_promedio_30,
        "retraso_std": retraso_std,
        "intentos_promedio": intentos_promedio,
    }


def explicar_anomalia(features: dict, institucion_geo: dict, tolerancia_minutos: int) -> str | None:
    """
    Heurística simple y barata para sugerir un 'tipo probable' de anomalía,
    útil para mostrar algo más informativo que solo un score en el panel de Angular.
    No es parte del modelo, es solo una capa de interpretabilidad basada en reglas.
    """
    if features["distancia_empresa"] > institucion_geo["radio_metros"] * 3:
        return "geo_spoofing"
    if features["distancia_empresa"] > institucion_geo["radio_metros"]:
        return "fuera_de_radio"
    if features["hora_decimal"] < 5 or features["hora_decimal"] > 21:
        return "horario_atipico"
    if features["intentos"] >= 4:
        return "intentos_excesivos"
    if features["minutos_retraso"] > tolerancia_minutos * 3:
        return "retraso_severo"
    return "patron_inusual"
