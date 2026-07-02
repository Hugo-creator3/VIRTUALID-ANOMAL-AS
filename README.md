# VIRTUALID — Anomaly Detection API

Servicio **independiente** en FastAPI (no vive dentro del backend de Node). Expone un
modelo Random Forest entrenado para detectar check-ins anómalos, y guarda cada resultado
en una tabla nueva (`anomalias_detectadas`) en la misma Postgres que usa tu backend.

Ya fue probado de extremo a extremo (`test_integration.py`) simulando tu esquema real:
checkin normal → no anomalía (score bajo), checkin con geo-spoofing → anomalía detectada
correctamente con score alto. Puedes correr `python test_integration.py` tú mismo para verlo.

## 1. Estructura

```
anomaly_api/
├── main.py                      # FastAPI app y endpoints
├── database.py                  # Queries a Postgres (misma BD que Node/Prisma)
├── features.py                  # Cálculo de las 16 features (idéntico al del entrenamiento)
├── model/
│   ├── random_forest_anomalias.joblib
│   ├── scaler.joblib
│   ├── features.json
│   └── metadata.json
├── anomalias_detectadas.prisma  # Modelo Prisma opcional para tu schema.prisma de Node
├── requirements.txt
├── .env.example
└── test_integration.py          # Prueba end-to-end con SQLite (no necesitas Postgres para correrla)
```

## 2. Correr localmente

```bash
cd anomaly_api
python -m venv venv && source venv/bin/activate   # o el equivalente en Windows
pip install -r requirements.txt
cp .env.example .env    # edita DATABASE_URL y API_SECRET_KEY
uvicorn main:app --reload --port 8000
```

Prueba rápida:
```bash
curl -X POST http://localhost:8000/predict/123 -H "X-API-Key: TU_API_SECRET_KEY"
```

Documentación interactiva automática (Swagger): `http://localhost:8000/docs`

## 3. Antes de conectarlo a tu Postgres real

Corre la migración de la tabla nueva. La forma recomendada es agregar el contenido de
`anomalias_detectadas.prisma` a tu `schema.prisma` de Node y correr:

```bash
npx prisma migrate dev --name agregar_anomalias_detectadas
```

(La API también la crea sola al arrancar si no existe, como respaldo — pero es mejor
tenerla versionada en Prisma como el resto de tus tablas, para que Node/Angular puedan
leerla con Prisma normalmente después.)

**Nota sobre la columna `intentos`:** tu tabla `asistencias` actual no la tiene. La API
usa `1` por default mientras tanto (no truena nada), pero ese feature no aportará señal
real hasta que la agregues. Cuando puedas, un cambio mínimo:
```sql
ALTER TABLE asistencias ADD COLUMN intentos INTEGER DEFAULT 1;
```
y que tu app móvil incremente ese contador cuando el usuario reintente el check-in antes
de que se registre exitosamente (o cuentes los intentos fallidos previos en el mismo request).

## 4. Desplegar en Render

1. Sube esta carpeta a un repo (o súbela dentro de tu repo actual, en una subcarpeta).
2. En Render: **New → Web Service**, conecta el repo, selecciona la carpeta `anomaly_api` como root si aplica.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Variables de entorno en Render (Settings → Environment):
   - `DATABASE_URL` → la misma que usa tu backend de Node
   - `API_SECRET_KEY` → un secreto largo generado por ti (`openssl rand -hex 32`), **diferente** al JWT de tus admins — este es solo para Node → API
6. Plan gratuito: el servicio "duerme" tras inactividad y tarda ~30-60s en despertar en el primer request. Por eso el diseño es asíncrono (ver siguiente sección) — el checkin del usuario nunca espera a que esta API responda.

## 5. Integración con Node (llamada asíncrona, sin bloquear al usuario)

En tu controlador de asistencias, **después** de crear el registro y responder al app
móvil, dispara la llamada a la API sin esperarla (fire-and-forget). Ejemplo con `axios`:

```javascript
const axios = require('axios');

const ANOMALY_API_URL = process.env.ANOMALY_API_URL; // ej: https://tu-api.onrender.com
const ANOMALY_API_KEY = process.env.ANOMALY_API_KEY;

function notificarAnomalia(idAsistencia) {
  // No usamos await aquí a propósito: no debe bloquear la respuesta al usuario,
  // y si la API de Render está "dormida" puede tardar hasta 1 minuto en despertar.
  axios.post(
    `${ANOMALY_API_URL}/predict/${idAsistencia}`,
    {},
    { headers: { 'X-API-Key': ANOMALY_API_KEY }, timeout: 90000 }
  ).catch((err) => {
    console.error('Error al llamar a la API de anomalías:', err.message);
    // No afecta al usuario: el checkin ya se guardó y ya se le respondió.
  });
}
```

Y en tu controlador de asistencias (donde sea que crees el registro de check-in):

```javascript
exports.crearAsistencia = async (req, res) => {
  try {
    const asistencia = await prisma.asistencias.create({ data: { /* ... */ } });

    res.json(serializeBigInt(asistencia)); // responde YA al usuario

    notificarAnomalia(Number(asistencia.id_asistencia)); // dispara en segundo plano
  } catch (error) {
    res.status(500).json({ message: error.message });
  }
};
```

Esto asume que el endpoint donde se crea el check-in vive en tu backend de Node (mobile
hace el checkin contra Node, no contra la API de Python directamente) — la API de Python
solo la llama Node, nunca el app móvil.

## 6. Endpoints

| Método | Ruta | Auth | Descripción |
|---|---|---|---|
| GET | `/health` | No | Healthcheck, útil también para mantener el servicio despierto |
| GET | `/` | No | Info del modelo cargado y sus métricas de test |
| POST | `/predict/{id_asistencia}` | `X-API-Key` header | Corre el modelo sobre ese checkin, guarda y regresa el resultado |

Respuesta de `/predict/{id_asistencia}`:
```json
{
  "id_asistencia": 123,
  "id_usuario": 45,
  "id_institucion": 1,
  "es_anomalia": true,
  "score": 0.93,
  "tipo_probable": "geo_spoofing"
}
```

`tipo_probable` es una heurística simple basada en reglas (no parte del modelo) para que
tu panel de Angular pueda mostrar algo más útil que solo un número — valores posibles:
`geo_spoofing`, `fuera_de_radio`, `horario_atipico`, `intentos_excesivos`, `retraso_severo`,
`patron_inusual`, o `null` si no es anomalía.

## 7. Siguiente paso

Con esto ya tienes la API funcionando y guardando resultados en `anomalias_detectadas`.
Lo que falta para la sección "Anomalías" en tiempo real de tu panel de Angular:

1. Un endpoint nuevo en Node (`GET /anomalias`) que lea esa tabla vía Prisma, filtrado por
   `tenantId` como ya haces en `getAsistencias`.
2. En Angular, seguir el mismo patrón que ya usas en `dashboard$`/`usuariosEstadisticas$`
   (`interval` + `switchMap` + `startWith`) para que se refresque solo cada pocos segundos.

Dime cuando quieras seguir con eso y lo armamos.
