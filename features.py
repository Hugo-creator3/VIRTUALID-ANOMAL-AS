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


def generar_explicacion(features: dict, institucion_geo: dict, tolerancia_minutos: int) -> dict:
    """
    Genera una explicación breve en español de por qué un check-in se considera anómalo,
    basada en cuáles de las 16 features se salen de lo esperado (por reglas, no por el modelo
    en sí — el Random Forest no es directamente interpretable de forma barata, así que esto
    es una capa de interpretabilidad adicional pensada para que el admin entienda el motivo
    sin tener que leer un score).

    Regresa {"tipo_probable": str, "explicacion": str}. Puede combinar varias razones si
    aplica más de una (ej. geo-spoofing Y horario atípico al mismo tiempo).
    """
    razones = []
    tipo_principal = None

    radio = institucion_geo["radio_metros"]
    dist = features["distancia_empresa"]

    if dist > radio * 3:
        razones.append(
            f"Se registró a {dist / 1000:.1f} km de la institución, muy por fuera del radio "
            f"permitido de {radio} m — posible ubicación falsificada."
        )
        tipo_principal = tipo_principal or "geo_spoofing"
    elif dist > radio:
        razones.append(
            f"Se registró a {dist:.0f} m de la institución, fuera del radio permitido de {radio} m."
        )
        tipo_principal = tipo_principal or "fuera_de_radio"

    hora = features["hora_decimal"]
    if hora < 5 or hora > 21:
        hh = int(hora)
        mm = int(round((hora % 1) * 60))
        razones.append(f"El check-in ocurrió a las {hh:02d}:{mm:02d}, un horario muy fuera de lo habitual.")
        tipo_principal = tipo_principal or "horario_atipico"

    intentos = features["intentos"]
    if intentos >= 4:
        razones.append(f"Se registraron {intentos} intentos de check-in, muy por encima de lo normal (1-2).")
        tipo_principal = tipo_principal or "intentos_excesivos"

    retraso = features["minutos_retraso"]
    if retraso > tolerancia_minutos * 3:
        razones.append(
            f"Llegó con {retraso:.0f} minutos de retraso, muy por encima de su promedio "
            f"habitual (~{features['promedio_retraso_usuario']:.0f} min)."
        )
        tipo_principal = tipo_principal or "retraso_severo"

    # Si ninguna regla "dura" aplicó pero el modelo igual lo marcó como anómalo,
    # comparamos contra el propio historial del usuario (desviación tipo z-score)
    if not razones and features["retraso_std"] > 0:
        z = (retraso - features["promedio_retraso_usuario"]) / (features["retraso_std"] + 1e-6)
        if abs(z) > 2.5:
            razones.append(
                "El horario de llegada se desvía significativamente del patrón habitual de este usuario."
            )

    if not razones:
        razones.append(
            "El modelo detectó una combinación inusual de factores (horario, ubicación e historial) "
            "que no coincide con el comportamiento habitual del usuario."
        )
        tipo_principal = tipo_principal or "patron_inusual"

    return {
        "tipo_probable": tipo_principal or "patron_inusual",
        "explicacion": " ".join(razones),
    }
