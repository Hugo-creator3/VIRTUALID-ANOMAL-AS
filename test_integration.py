"""
Prueba de integración local: crea una BD SQLite con el mismo esquema (simplificado)
que tu Postgres real, siembra datos de ejemplo, y prueba la API completa con TestClient.

Esto NO reemplaza probar contra tu Postgres real de Render, pero valida que todo el
flujo (queries, cómputo de features, predicción, guardado) funciona sin errores.
"""
import os
os.environ["DATABASE_URL"] = "sqlite:///./test_integration.db"
os.environ["API_SECRET_KEY"] = "test_secret_123"

if os.path.exists("test_integration.db"):
    os.remove("test_integration.db")

from sqlalchemy import create_engine, text
from datetime import datetime, timedelta

engine = create_engine("sqlite:///./test_integration.db")

with engine.begin() as conn:
    conn.execute(text("""
        CREATE TABLE instituciones (
            id_institucion INTEGER PRIMARY KEY, nombre TEXT
        )
    """))
    conn.execute(text("""
        CREATE TABLE usuarios (
            id_usuario INTEGER PRIMARY KEY, fecha_creacion TIMESTAMP
        )
    """))
    conn.execute(text("""
        CREATE TABLE asistencias (
            id_asistencia INTEGER PRIMARY KEY AUTOINCREMENT,
            id_usuario INTEGER, id_institucion INTEGER, fecha_hora TIMESTAMP,
            latitud REAL, longitud REAL, estado TEXT, minutos_retraso REAL
        )
    """))
    conn.execute(text("""
        CREATE TABLE geolocalizacion_config (
            id_institucion INTEGER PRIMARY KEY, latitud REAL, longitud REAL, radio_metros INTEGER
        )
    """))
    conn.execute(text("""
        CREATE TABLE configuracion_empresa (
            id_institucion INTEGER PRIMARY KEY, tolerancia_minutos INTEGER
        )
    """))

    conn.execute(text("INSERT INTO instituciones VALUES (1, 'Universidad Demo')"))
    conn.execute(text("INSERT INTO geolocalizacion_config VALUES (1, 19.432608, -99.133209, 100)"))
    conn.execute(text("INSERT INTO configuracion_empresa VALUES (1, 10)"))
    conn.execute(text("INSERT INTO usuarios VALUES (1, :f)"), {"f": datetime(2024, 1, 1)})

    # Historial normal: 15 checkins puntuales, cerca de la empresa
    base = datetime(2025, 6, 1, 8, 0)
    for i in range(15):
        conn.execute(text("""
            INSERT INTO asistencias (id_usuario, id_institucion, fecha_hora, latitud, longitud, estado, minutos_retraso)
            VALUES (1, 1, :fh, 19.432610, -99.133210, 'presente', 2)
        """), {"fh": base + timedelta(days=i)})

    # Caso 1: checkin normal (día 16, similar al patrón)
    conn.execute(text("""
        INSERT INTO asistencias (id_usuario, id_institucion, fecha_hora, latitud, longitud, estado, minutos_retraso)
        VALUES (1, 1, :fh, 19.432615, -99.133205, 'presente', 3)
    """), {"fh": base + timedelta(days=16)})

    # Caso 2: checkin sospechoso (geo spoofing, 5km de distancia)
    conn.execute(text("""
        INSERT INTO asistencias (id_usuario, id_institucion, fecha_hora, latitud, longitud, estado, minutos_retraso)
        VALUES (1, 1, :fh, 19.48, -99.09, 'denegado', 2)
    """), {"fh": base + timedelta(days=17)})

print("BD de prueba creada con 17 registros (15 historial + 2 casos de prueba: normal y sospechoso).")

# --- Ahora sí, levantar la app y probar los endpoints ---
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fastapi.testclient import TestClient
from main import app

with TestClient(app) as client:
    r = client.get("/health")
    print("\n/health ->", r.status_code, r.json())

    r = client.get("/")
    print("/ ->", r.status_code, r.json())

    # Sin API key -> debe fallar 401
    r = client.post("/predict/16")
    print("\nSin API key -> status", r.status_code, "(esperado 401)")

    headers = {"X-API-Key": "test_secret_123"}

    r = client.post("/predict/16", headers=headers)
    print("\nCheckin NORMAL (id 16) ->", r.status_code)
    print(r.json())

    r = client.post("/predict/17", headers=headers)
    print("\nCheckin SOSPECHOSO / geo-spoofing (id 17) ->", r.status_code)
    print(r.json())

    r = client.post("/predict/9999", headers=headers)
    print("\nID inexistente -> status", r.status_code, "(esperado 404)")

# Verificar que se guardó en la tabla anomalias_detectadas
with engine.connect() as conn:
    rows = conn.execute(text("SELECT * FROM anomalias_detectadas")).mappings().all()
    print("\nRegistros guardados en anomalias_detectadas:")
    for row in rows:
        print(dict(row))
