# Sistema de Adquisición, Preprocesamiento y Análisis de Incidentes Viales CDMX

> Proyecto académico — IPN · Licenciatura en Ciencia de Datos (LCD2020)
> Unidad de Aprendizaje: **Desarrollo de Aplicaciones para Análisis de Datos** · Semestre IV

---

## Descripción

Sistema modular en Python que adquiere datos de incidentes viales de la CDMX (2022-2024) y
datos de tránsito INFOVIAL (2016-2017), los cruza con condiciones climáticas en tiempo real
vía API REST pública (CONAGUA SMN), los almacena en MongoDB y aplica **K-Means clustering**
para identificar **zonas de riesgo vial**. Los resultados se exponen mediante una API REST
(FastAPI) y se visualizan en un dashboard de una sola página (Vanilla JS + Bootstrap 5 + Leaflet).

Además del clustering, el sistema ofrece un **módulo de análisis predictivo por alcaldía** que
combina el historial de incidentes con el clima actual para estimar la probabilidad de un
incidente, y una **vista general** con los incidentes más comunes de toda la ciudad.

---

## Funcionalidades principales

1. **Pipeline ETL completo** — lee 3 CSVs, los limpia con Pandas/NumPy, los enriquece con el
   clima actual (API CONAGUA) y los carga en MongoDB.
2. **Clustering K-Means configurable** — el usuario elige el número de agrupaciones (**2 a 8**)
   desde la interfaz; el modelo etiqueta cada zona como Alto / Medio / Bajo Riesgo (y "Riesgo
   Nivel N" para clústeres adicionales).
3. **Mapa de zonas de riesgo** — centroides y muestra de incidentes sobre un mapa Leaflet.
4. **Predicción por alcaldía** — el usuario elige su alcaldía y obtiene:
   - la probabilidad de que ocurra un incidente (ajustada por el clima actual),
   - el nivel de riesgo (Alto / Medio / Bajo),
   - el **ranking de incidentes** de su alcaldía, del más común al menos común.
5. **Vista general** — los 3 incidentes más comunes de toda la CDMX.

---

## Stack tecnológico

| Capa | Tecnología |
|------|-----------|
| Backend / API | Python 3.11 · FastAPI · Uvicorn |
| Procesamiento | Pandas · NumPy |
| Base de datos | MongoDB 7.0 · pymongo |
| Machine Learning | scikit-learn (KMeans, StandardScaler, silhouette_score) |
| API del clima | CONAGUA SMN — `GET /tools/GUI/webservices/?method=1` |
| Frontend | HTML5 · CSS3 · Bootstrap 5 · Vanilla JS (async/await · Fetch API) · Leaflet.js |
| Infraestructura | Docker · Docker Compose |

---

## Estructura del proyecto

```
apcd_incidentes/
│
├── database.py          # MongoDBConnection — Patrón Singleton
├── models.py            # dataclasses Python + modelos Pydantic (FastAPI)
├── etl_pipeline.py      # Pipeline ETL completo (Extract → Transform → Load)
├── ml_model.py          # KMeansClusterModel — clustering de zonas de riesgo
├── main.py              # Servidor FastAPI con CORS y endpoints REST
│
├── frontend/
│   ├── index.html       # Dashboard — Bootstrap 5 + Leaflet
│   ├── app.js           # Lógica JS — fetch() async/await + DOM dinámico
│   └── styles.css       # Estilos del dashboard (tema oscuro)
│
├── data/                # ← Coloca aquí los 3 CSVs 
│   ├── inViales_2022_2024.csv
│   ├── 201601_velocidad_limpio.csv
│   └── 201701_clasificacion_limpio.csv
│
├── Dockerfile           # Imagen Python 3.11-slim para la API
├── docker-compose.yml   # Servicios: mongodb + api
├── .dockerignore        # Excluye venv/, data/ y .git/ de la imagen
├── .gitignore           # Excluye venv/, .env y los CSVs del repositorio
├── .env.example         # Plantilla de variables de entorno
├── requirements.txt     # Dependencias Python
└── README.md
```

---

## Datasets

| Archivo | Fuente | Filas | Descripción |
|---------|--------|-------|-------------|
| `inViales_2022_2024.csv` | C4 CDMX | 504,261 | Incidentes viales con lat/lon, tipo, alcaldía, colonia |
| `201601_velocidad_limpio.csv` | INFOVIAL | 255,193 | Velocidad por vialidad, sentido y hora (enero 2016) |
| `201701_clasificacion_limpio.csv` | INFOVIAL | 1,531,153 | Clasificación vehicular C1-C6 por hora (enero 2017) |

> Por defecto el ETL procesa una muestra de **50,000 incidentes** (`SAMPLE_SIZE=50000`).
> Para procesar el dataset completo, pon `SAMPLE_SIZE=0` en el `.env`.

---

## Colecciones MongoDB

| Colección | Documentos aprox. | Contenido |
|-----------|-------------------|-----------|
| `incidentes_limpios` | ~50,000 (según `SAMPLE_SIZE`) | Incidentes preprocesados + datos de clima |
| `patrones_velocidad` | ~624 | Velocidad promedio/min/máx por vialidad × hora |
| `flujo_vehicular` | variable | Flujo agregado por vialidad × hora × tipo de vehículo (clasificación) |
| `incidentes_clusteres` | = incidentes_limpios | Incidentes con `cluster_id` y `zona_riesgo` asignados |
| `clima_actual` | 1 | Snapshot del clima al momento de correr el ETL |
| `modelo_metadata` | 1 | `n_clusters`, silhouette score, inercia, fecha de entrenamiento |

---

## Jerarquía de clases

```
DataSource (ABC)
├── IncidentesSource      # Lee inViales_2022_2024.csv (con validación de columnas)
├── VelocidadSource       # Lee 201601_velocidad_limpio.csv
└── ClasificacionSource   # Lee 201701_clasificacion_limpio.csv (por chunks)

DataCleaner (ABC)
├── IncidentesCleaner     # Nulos, fechas, features derivadas, filtro 2022-2024
└── VelocidadCleaner      # Outliers de sensor, agrega por vialidad × hora

WeatherAPIClient          # GET /tools/GUI/webservices/?method=1 (CONAGUA SMN)
ETLPipeline               # Orquesta: _extract → _transform → _load

MongoDBConnection         # Patrón Singleton — una sola instancia en todo el sistema

KMeansClusterModel        # StandardScaler + KMeans(K configurable 2-8) + silhouette_score
                          # Etiquetas dinámicas: "Alto Riesgo" / "Riesgo Medio" / "Riesgo Bajo"
                          #   y "Riesgo Nivel N" cuando K > 3 (método _etiquetas_para)

models.py
├── @dataclass CondicionClimatica   # Entidad interna del clima
├── @dataclass ClusterInfo          # Resultado de un clúster K-Means
└── Pydantic BaseModel (×6)         # CentroideOut, IncidenteOut, ClimaOut,
                                    # RankingIncidente, PrediccionOut, TopIncidenteOut
```

---

## API REST — Endpoints

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| `POST` | `/api/ejecutar-etl` | Corre el pipeline completo E→T→L |
| `POST` | `/api/entrenar-modelo?n_clusters=K` | Ejecuta K-Means con K agrupaciones (2–8). Si se omite, usa `N_CLUSTERS` del `.env` |
| `GET`  | `/api/resultados?muestra=N` | Centroides + muestra clusterizada (JSON) |
| `GET`  | `/api/alcaldias` | Lista de alcaldías disponibles (para el selector del frontend) |
| `GET`  | `/api/prediccion?alcaldia=...&hora=H` | Probabilidad de incidente + ranking de incidentes de la alcaldía |
| `GET`  | `/api/top-incidentes?limite=N` | Los N incidentes más comunes de CDMX (vista general, default 3) |
| `GET`  | `/api/clima` | Condiciones climáticas actuales de CDMX |
| `GET`  | `/` | Sirve el dashboard (index.html) |
| `GET`  | `/static/...` | Archivos estáticos del frontend (app.js, styles.css) |
| `GET`  | `/docs` | Documentación automática Swagger UI |

### Validaciones
- `n_clusters` está acotado a **[2, 8]**; valores fuera de rango devuelven `422`.
- `/api/prediccion` busca la alcaldía sin distinción de mayúsculas/acentos; si no existe devuelve `404`.

---

## Modelo K-Means — Detalles

**Features usadas:**

| Feature | Tipo | Descripción |
|---------|------|-------------|
| `latitud` | float | Posición geográfica N-S del incidente |
| `longitud` | float | Posición geográfica E-O del incidente |
| `hora_num` | int (0–23) | Hora del día en que ocurrió |
| `temperatura` | float (opcional) | Temperatura al momento (si la API responde) |

**Preprocesamiento:** `StandardScaler` — estandariza cada feature a media=0, desviación=1 para
que lat/lon no domine sobre hora por diferencia de escala numérica.

**Configuración:**
- `init = "k-means++"` — mejor inicialización, evita mínimos locales
- `n_init = 10` — 10 inicializaciones aleatorias, se queda con la mejor
- `max_iter = 300`
- `random_state = 42` — resultados reproducibles
- `n_clusters` — **configurable desde la UI (2–8)**

**Clasificación de riesgo:**
Los clústeres se ordenan por cantidad de incidentes. El más denso recibe **"Alto Riesgo"**, el
siguiente **"Riesgo Medio"**, el tercero **"Riesgo Bajo"**, y los adicionales (cuando K > 3)
reciben **"Riesgo Nivel N"**.

**Métrica de calidad:**
`silhouette_score` ∈ [−1, +1]. Valor > 0.3 indica separación aceptable entre clústeres.

---

## Predicción por alcaldía — Metodología

El endpoint `/api/prediccion` estima qué tan probable es que el próximo incidente de CDMX
ocurra en la alcaldía consultada, combinando los registros históricos con el clima actual:

| Campo | Cálculo |
|-------|---------|
| `probabilidad_global` | incidentes de la alcaldía / incidentes totales de CDMX |
| `probabilidad_hora` | P(incidente esté en la alcaldía \| ocurre a la hora actual), con los registros de esa franja horaria |
| `factor_clima` | ×1.30 si lluvia > 5 mm · ×1.15 si lluvia > 0 · ×1.00 si está seco |
| `probabilidad_ajustada` | `probabilidad_hora × factor_clima`, acotada a [0, 1] |
| `nivel_riesgo` | Alto (≥ 12%) · Medio (≥ 6%) · Bajo (resto) — relativo a la media de las 16 alcaldías |
| `ranking_incidentes` | incidentes de la alcaldía, del **más común (arriba) al menos común (abajo)** con total y % |

Si la hora no se especifica, se usa la hora actual del servidor. El clima se obtiene en vivo de
CONAGUA SMN (con valores representativos por defecto si la API no responde).

---

## Instalación y ejecución

### Opción A — Docker (recomendada)

```bash
# 1. Clonar/descomprimir el proyecto y entrar a la carpeta
cd apcd_incidentes

# 2. Crear la carpeta data y copiar los 3 CSVs
mkdir data
cp /ruta/a/tus/archivos/*.csv data/
# Renombrar si es necesario, p. ej. inViales_2022_2024__1_.csv → inViales_2022_2024.csv

# 3. Crear el archivo de configuración a partir de la plantilla
cp .env.example .env
# Importante: para Docker, MONGO_URI debe apuntar al servicio "mongodb",
# no a "localhost":  MONGO_URI=mongodb://mongodb:27017/

# 4. Levantar todos los servicios con un solo comando
docker compose up --build -d

# La API queda en  http://localhost:8000
# El dashboard en  http://localhost:8000
# MongoDB en       localhost:27017
```

> **Nota:** dentro de la red de Docker, el contenedor de la API no ve `localhost`; debe usar el
> nombre del servicio (`mongodb`). Si cambias el `.env`, recrea el contenedor para que relea las
> variables: `docker compose up -d --force-recreate api`.

### Opción B — Entorno local (sin Docker)

```bash
# Requisito: MongoDB corriendo en localhost:27017
# Instalación: https://www.mongodb.com/try/download/community

# 1. Crear entorno virtual
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar variables de entorno
cp .env.example .env
# Para ejecución local usa:  MONGO_URI=mongodb://localhost:27017/

# 4. Iniciar la API
uvicorn main:app --reload --port 8000
```

---

## Flujo de trabajo

```
Paso 1 — Cargar datos a MongoDB (una sola vez, ~2-10 min según SAMPLE_SIZE)
  Desde la UI:  botón "Ejecutar ETL"
  Por API:      POST http://localhost:8000/api/ejecutar-etl
  Por consola:  python etl_pipeline.py

Paso 2 — Entrenar el modelo K-Means (~30 seg)
  Desde la UI:  ajusta el slider de clústeres (2–8) y pulsa "Re-entrenar modelo"
  Por API:      POST http://localhost:8000/api/entrenar-modelo?n_clusters=5
  Por consola:  python ml_model.py

Paso 3 — Explorar resultados en el dashboard
  Abrir navegador: http://localhost:8000
    · Mapa de zonas de riesgo y tabla de incidentes clusterizados
    · Predicción por alcaldía (elige tu alcaldía → probabilidad + ranking)
    · Vista general: top 3 incidentes de CDMX
```

> Si actualizas el frontend y el navegador muestra una versión vieja, fuerza la recarga con
> **Ctrl + F5**. Los archivos `app.js` y `styles.css` usan un parámetro `?v=` para evitar caché.

---

## Variables de entorno (.env)

```env
# MongoDB
# Usa "mongodb" (nombre del servicio) con docker compose,
# o "localhost" si corres la API fuera de Docker.
MONGO_URI=mongodb://mongodb:27017/
DB_NAME=cdmx_incidentes

# API del Clima — CONAGUA SMN
WEATHER_API_BASE=https://smn.conagua.gob.mx
WEATHER_METHOD=1

# Rutas a los CSVs
DATA_DIR=./data
CSV_INCIDENTES=inViales_2022_2024.csv
CSV_VELOCIDAD=201601_velocidad_limpio.csv
CSV_CLASIFICACION=201701_clasificacion_limpio.csv

# ETL: registros a procesar (0 = todos los ~504 K)
SAMPLE_SIZE=50000

# K-Means: número de clústeres por defecto (la UI permite 2–8)
N_CLUSTERS=3
```

---

## Hallazgos del análisis (dataset completo)

| Hallazgo | Resultado |
|----------|-----------|
| Hora pico de accidentes | 19:00 h (33,836 incidentes) |
| Hora más segura | 04:00 h (6,141 incidentes) |
| Día más peligroso | Sábado (83,303) |
| Alcaldía con más incidentes | Iztapalapa (82,259) |
| Colonia más afectada | Centro, Cuauhtémoc (7,506) |
| Incidente más frecuente | Choque sin lesionados (≈46%) |
| Vialidad más lenta | Av. 503 — 27.4 km/h promedio |
| Vehículo dominante | C1 automóviles (≈63% del flujo) |

> Top 3 de incidentes observado con `SAMPLE_SIZE=50000`:
> **Choque sin lesionados** (46.0%) · **Choque con lesionados** (28.5%) · **Motociclista** (10.3%).

---

## Dependencias

```
fastapi==0.111.0
uvicorn[standard]==0.30.1
pymongo==4.7.3
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
requests==2.32.3
python-dotenv==1.0.1
pydantic==2.7.4
```

---
