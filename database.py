"""
Acceso a datos para la API de anomalías.

Se conecta a LA MISMA base de datos Postgres que usa tu backend de Node (Prisma) —
misma DATABASE_URL. La API es de solo-consulta sobre las tablas existentes
(asistencias, usuarios, instituciones, geolocalizacion_config) y solo escribe
en su propia tabla nueva: anomalias_detectadas.

Si no hay DATABASE_URL configurada (ej. corriendo pruebas locales), cae a un
SQLite local (test.db) para poder probar el flujo completo sin Postgres real.
"""

import os
from datetime import datetime
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./test.db")

# Render/Heroku suelen dar URLs que empiezan con postgres:// ; SQLAlchemy 2.x requiere postgresql://
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

_engine: Engine = create_engine(DATABASE_URL, pool_pre_ping=True)


def _parse_dt(value):
    """Postgres (psycopg2) ya regresa datetime nativo; SQLite regresa string -> lo parseamos.
    Se usa solo en pruebas locales, no afecta el comportamiento en producción (Postgres)."""
    if value is None or isinstance(value, datetime):
        return value
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"No se pudo parsear fecha: {value}")


def get_engine() -> Engine:
    return _engine


def ensure_anomalias_table():
    """
    Crea la tabla anomalias_detectadas si no existe. Se llama al arrancar la API.
    Nota: para producción también puedes agregarla vía tu Prisma schema + migración
    (ver anomalias_detectadas.prisma incluido) — esto es un respaldo idempotente
    por si la API arranca antes de que corras la migración de Prisma.
    """
    es_sqlite = _engine.url.get_backend_name() == "sqlite"
    if es_sqlite:
        ddl = """
            CREATE TABLE IF NOT EXISTS anomalias_detectadas (
                id_anomalia INTEGER PRIMARY KEY AUTOINCREMENT,
                id_asistencia BIGINT UNIQUE NOT NULL,
                id_usuario BIGINT NOT NULL,
                id_institucion BIGINT NOT NULL,
                es_anomalia BOOLEAN NOT NULL,
                score DOUBLE PRECISION NOT NULL,
                tipo_probable TEXT,
                explicacion TEXT,
                fecha_deteccion TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """
    else:
        ddl = """
            CREATE TABLE IF NOT EXISTS anomalias_detectadas (
                id_anomalia BIGSERIAL PRIMARY KEY,
                id_asistencia BIGINT UNIQUE NOT NULL,
                id_usuario BIGINT NOT NULL,
                id_institucion BIGINT NOT NULL,
                es_anomalia BOOLEAN NOT NULL,
                score DOUBLE PRECISION NOT NULL,
                tipo_probable TEXT,
                explicacion TEXT,
                fecha_deteccion TIMESTAMP NOT NULL DEFAULT NOW()
            )
        """
    with _engine.begin() as conn:
        conn.execute(text(ddl))
        # Migración segura para tablas creadas ANTES de agregar 'explicacion'
        # (idempotente: no hace nada si la columna ya existe)
        if not es_sqlite:
            conn.execute(text("ALTER TABLE anomalias_detectadas ADD COLUMN IF NOT EXISTS explicacion TEXT"))


def get_asistencia(id_asistencia: int) -> dict | None:
    with _engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT id_asistencia, id_usuario, id_institucion, fecha_hora,
                       latitud, longitud, estado, minutos_retraso
                FROM asistencias
                WHERE id_asistencia = :id
            """),
            {"id": id_asistencia},
        ).mappings().first()
        if not row:
            return None
        d = dict(row)
        d["fecha_hora"] = _parse_dt(d["fecha_hora"])
        return d


def get_usuario(id_usuario: int) -> dict | None:
    with _engine.connect() as conn:
        row = conn.execute(
            text("SELECT id_usuario, fecha_creacion FROM usuarios WHERE id_usuario = :id"),
            {"id": id_usuario},
        ).mappings().first()
        if not row:
            return None
        d = dict(row)
        d["fecha_creacion"] = _parse_dt(d["fecha_creacion"])
        return d


def get_institucion_geo(id_institucion: int) -> dict | None:
    with _engine.connect() as conn:
        row = conn.execute(
            text("""
                SELECT latitud, longitud, radio_metros
                FROM geolocalizacion_config
                WHERE id_institucion = :id
            """),
            {"id": id_institucion},
        ).mappings().first()
        return dict(row) if row else None


def get_tolerancia_minutos(id_institucion: int) -> int:
    with _engine.connect() as conn:
        row = conn.execute(
            text("SELECT tolerancia_minutos FROM configuracion_empresa WHERE id_institucion = :id"),
            {"id": id_institucion},
        ).mappings().first()
        return row["tolerancia_minutos"] if row else 10


def get_historial_usuario(id_usuario: int, antes_de: datetime, id_actual: int, limite: int = 500) -> list[dict]:
    """
    Registros previos del usuario, estrictamente anteriores al que se está evaluando
    (misma fecha_hora pero id menor también cuenta como "previo", por si hay dos
    checkins en el mismo segundo). Ordenados ascendentemente.
    """
    with _engine.connect() as conn:
        rows = conn.execute(
            text("""
                SELECT fecha_hora, latitud, longitud, estado, minutos_retraso
                FROM asistencias
                WHERE id_usuario = :id_usuario
                  AND (fecha_hora < :antes_de OR (fecha_hora = :antes_de AND id_asistencia < :id_actual))
                ORDER BY fecha_hora ASC
                LIMIT :limite
            """),
            {"id_usuario": id_usuario, "antes_de": antes_de, "id_actual": id_actual, "limite": limite},
        ).mappings().all()
        result = []
        for r in rows:
            d = dict(r)
            d["fecha_hora"] = _parse_dt(d["fecha_hora"])
            result.append(d)
        return result


def guardar_resultado(id_asistencia: int, id_usuario: int, id_institucion: int,
                       es_anomalia: bool, score: float, tipo_probable: str | None,
                       explicacion: str | None = None):
    with _engine.begin() as conn:
        if _engine.url.get_backend_name() == "sqlite":
            conn.execute(text("""
                INSERT INTO anomalias_detectadas
                    (id_asistencia, id_usuario, id_institucion, es_anomalia, score, tipo_probable, explicacion, fecha_deteccion)
                VALUES (:id_asistencia, :id_usuario, :id_institucion, :es_anomalia, :score, :tipo_probable, :explicacion, CURRENT_TIMESTAMP)
                ON CONFLICT (id_asistencia) DO UPDATE SET
                    es_anomalia = excluded.es_anomalia,
                    score = excluded.score,
                    tipo_probable = excluded.tipo_probable,
                    explicacion = excluded.explicacion,
                    fecha_deteccion = CURRENT_TIMESTAMP
            """), {
                "id_asistencia": id_asistencia, "id_usuario": id_usuario, "id_institucion": id_institucion,
                "es_anomalia": es_anomalia, "score": score, "tipo_probable": tipo_probable,
                "explicacion": explicacion,
            })
        else:
            conn.execute(text("""
                INSERT INTO anomalias_detectadas
                    (id_asistencia, id_usuario, id_institucion, es_anomalia, score, tipo_probable, explicacion, fecha_deteccion)
                VALUES (:id_asistencia, :id_usuario, :id_institucion, :es_anomalia, :score, :tipo_probable, :explicacion, NOW())
                ON CONFLICT (id_asistencia) DO UPDATE SET
                    es_anomalia = EXCLUDED.es_anomalia,
                    score = EXCLUDED.score,
                    tipo_probable = EXCLUDED.tipo_probable,
                    explicacion = EXCLUDED.explicacion,
                    fecha_deteccion = NOW()
            """), {
                "id_asistencia": id_asistencia, "id_usuario": id_usuario, "id_institucion": id_institucion,
                "es_anomalia": es_anomalia, "score": score, "tipo_probable": tipo_probable,
                "explicacion": explicacion,
            })
