"""
main.py — Servidor FastAPI del Sistema de Análisis de Incidentes CDMX.

Endpoints:
  POST /api/ejecutar-etl       → Corre el pipeline ETL
  POST /api/entrenar-modelo    → Corre K-Means y guarda resultados
  GET  /api/resultados         → Devuelve centroides + muestra clusterizada
  GET  /api/clima              → Condiciones climáticas actuales
  GET  /                       → Sirve el frontend (index.html)
"""

import os
import re
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from database import MongoDBConnection
from etl_pipeline import ETLPipeline, WeatherAPIClient
from ml_model import KMeansClusterModel
from models import ClimaOut, PrediccionOut, RankingIncidente, TopIncidenteOut

# Límites de configuración del clustering
MIN_CLUSTERS = 2
MAX_CLUSTERS = 8

load_dotenv()
logger = logging.getLogger(__name__)

# ── Instancias globales ──────────────────────────────────────────────────────
db      = MongoDBConnection()
weather = WeatherAPIClient(
    base_url = os.getenv("WEATHER_API_BASE", "https://smn.conagua.gob.mx"),
    method   = int(os.getenv("WEATHER_METHOD", "1")),
)


# ── Ciclo de vida de la aplicación ───────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Conecta MongoDB al arrancar y lo cierra al detener la app."""
    db.connect()
    logger.info("✅ MongoDB conectado")
    yield
    db.close()
    logger.info("✅ MongoDB desconectado")


# ── App FastAPI ───────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Sistema de Análisis de Incidentes Viales CDMX",
    description = "API REST — IPN Licenciatura en Ciencia de Datos",
    version     = "1.0.0",
    lifespan    = lifespan,
)

# ── CORS — permite que el frontend (otro origen) consuma la API ───────────────
# En producción reemplaza "*" con la URL exacta del frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

# ── Archivos estáticos (frontend) ─────────────────────────────────────────────
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINTS DE CONTROL
# ════════════════════════════════════════════════════════════════════════════

@app.post(
    "/api/ejecutar-etl",
    summary       = "Ejecuta el pipeline ETL completo",
)
async def ejecutar_etl() -> dict:
    """
    Corre el ETL: lee CSVs, limpia con pandas, cruza clima y guarda en MongoDB.
    Puede tardar varios minutos dependiendo del tamaño del dataset.
    """
    data_dir = os.getenv("DATA_DIR", "./data")
    try:
        pipeline = ETLPipeline(
            db                = db,
            weather_client    = weather,
            csv_incidentes    = f"{data_dir}/{os.getenv('CSV_INCIDENTES',    'inViales_2022_2024.csv')}",
            csv_velocidad     = f"{data_dir}/{os.getenv('CSV_VELOCIDAD',     '201601_velocidad_limpio.csv')}",
            csv_clasificacion = f"{data_dir}/{os.getenv('CSV_CLASIFICACION', '201701_clasificacion_limpio.csv')}",
            sample_size       = int(os.getenv("SAMPLE_SIZE", "0")) or None,
        )
        pipeline.run()
        return {"ok": True, "mensaje": "ETL completado. Ejecuta /api/entrenar-modelo para clustering."}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post(
    "/api/entrenar-modelo",
    summary       = "Entrena K-Means y guarda los clústeres",
)
async def entrenar_modelo(
    n_clusters: Optional[int] = Query(
        default     = None,
        ge          = MIN_CLUSTERS,
        le          = MAX_CLUSTERS,
        description = f"Número de clústeres/agrupaciones ({MIN_CLUSTERS}–{MAX_CLUSTERS}). "
                      "Si se omite, usa el valor de N_CLUSTERS en .env.",
    ),
) -> dict:
    """
    Ejecuta el modelo K-Means sobre los datos de MongoDB.
    Requiere haber corrido /api/ejecutar-etl primero.

    El usuario puede elegir cuántas agrupaciones quiere (entre 2 y 8).
    """
    # Resolver y acotar el número de clústeres al rango permitido
    k = n_clusters if n_clusters is not None else int(os.getenv("N_CLUSTERS", "3"))
    k = max(MIN_CLUSTERS, min(MAX_CLUSTERS, k))

    try:
        modelo = KMeansClusterModel(
            db          = db,
            n_clusters  = k,
            random_state= 42,
        )
        clusters = modelo.fit_predict()
        return {
            "ok":         True,
            "n_clusters": k,
            "clusters": [
                {
                    "cluster_id":       c.cluster_id,
                    "zona_riesgo":      c.zona_riesgo,
                    "total_incidentes": c.total_incidentes,
                }
                for c in clusters
            ],
        }
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ════════════════════════════════════════════════════════════════════════════
# ENDPOINTS DE CONSULTA
# ════════════════════════════════════════════════════════════════════════════

@app.get(
    "/api/resultados",
    summary       = "Devuelve centroides K-Means y muestra clusterizada",
    response_class = JSONResponse,
)
async def get_resultados(muestra: int = 500):
    """
    Endpoint principal consumido por el frontend.
    Retorna:
      · centroides: lista de clústeres con zona de riesgo y centroide
      · muestra_incidentes: sample de incidentes con cluster_id asignado
      · stats del modelo
    """
    C   = MongoDBConnection.Collections
    col = db.get_collection(C.CLUSTERES)

    if col.count_documents({}) == 0:
        raise HTTPException(
            status_code = 404,
            detail      = "No hay resultados. Ejecuta ETL y entrena el modelo primero.",
        )

    modelo = KMeansClusterModel(db=db, n_clusters=int(os.getenv("N_CLUSTERS", "3")))
    data   = modelo.get_resultados_json(muestra=muestra)
    return JSONResponse(content=data)


# ── Listado de alcaldías (para poblar el selector del frontend) ───────────────
@app.get(
    "/api/alcaldias",
    summary = "Lista de alcaldías disponibles en los datos",
)
async def get_alcaldias() -> dict:
    C   = MongoDBConnection.Collections
    col = db.get_collection(C.INCIDENTES)
    if col.count_documents({}) == 0:
        raise HTTPException(status_code=404, detail="No hay datos. Ejecuta el ETL primero.")
    alcaldias = sorted(a for a in col.distinct("alcaldia") if a)
    return {"alcaldias": alcaldias}


# ── Predicción de riesgo por alcaldía ─────────────────────────────────────────
@app.get(
    "/api/prediccion",
    summary        = "Probabilidad de incidente en una alcaldía + ranking de incidentes",
    response_model = PrediccionOut,
)
async def get_prediccion(
    alcaldia: str = Query(..., description="Nombre de la alcaldía a consultar"),
    hora:     Optional[int] = Query(
        default=None, ge=0, le=23,
        description="Hora (0-23) a evaluar. Si se omite, usa la hora actual.",
    ),
) -> PrediccionOut:
    """
    Estima la probabilidad de que el próximo incidente de CDMX ocurra en la
    alcaldía consultada, usando los registros históricos y el clima actual.

    Método:
      1. `probabilidad_global` = incidentes de la alcaldía / incidentes totales.
      2. `probabilidad_hora`   = P(incidente esté en la alcaldía | ocurre a la hora
         actual), calculada con los registros históricos de esa franja horaria.
      3. `probabilidad_ajustada` = `probabilidad_hora` × factor de clima
         (la lluvia incrementa el riesgo). Se acota al rango [0, 1].

    Además devuelve el ranking de incidentes de la alcaldía, del más común
    (arriba) al menos común (abajo).
    """
    C   = MongoDBConnection.Collections
    col = db.get_collection(C.INCIDENTES)

    total_cdmx = col.count_documents({})
    if total_cdmx == 0:
        raise HTTPException(status_code=404, detail="No hay datos. Ejecuta el ETL primero.")

    # Match case-insensitive y tolerante a espacios sobrantes
    alc_regex = {"$regex": f"^\\s*{re.escape(alcaldia.strip())}\\s*$", "$options": "i"}
    n_alcaldia = col.count_documents({"alcaldia": alc_regex})
    if n_alcaldia == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No hay registros para la alcaldía '{alcaldia}'.",
        )

    # Nombre canónico tal cual está guardado en la base
    doc_canon = col.find_one({"alcaldia": alc_regex}, {"_id": 0, "alcaldia": 1})
    alcaldia_canon = doc_canon["alcaldia"] if doc_canon else alcaldia

    # ── Probabilidades ────────────────────────────────────────────────────────
    hora_actual = hora if hora is not None else datetime.now().hour

    n_total_hora   = col.count_documents({"hora_num": hora_actual})
    n_alcaldia_hora = col.count_documents({"alcaldia": alc_regex, "hora_num": hora_actual})

    prob_global = n_alcaldia / total_cdmx
    prob_hora   = (n_alcaldia_hora / n_total_hora) if n_total_hora else prob_global

    # ── Factor de clima (la lluvia eleva el riesgo vial) ──────────────────────
    clima = weather.fetch_cdmx()
    prec  = clima.precipitacion or 0.0
    if   prec > 5.0:  factor_clima = 1.30
    elif prec > 0.0:  factor_clima = 1.15
    else:             factor_clima = 1.00

    prob_ajustada = min(1.0, prob_hora * factor_clima)

    # Nivel de riesgo relativo (CDMX tiene 16 alcaldías → media ≈ 0.0625)
    if   prob_ajustada >= 0.12: nivel = "Alto"
    elif prob_ajustada >= 0.06: nivel = "Medio"
    else:                        nivel = "Bajo"

    # ── Ranking de incidentes de la alcaldía (más común → menos común) ────────
    ranking_raw = list(col.aggregate([
        {"$match": {"alcaldia": alc_regex}},
        {"$group": {"_id": "$incidente", "n": {"$sum": 1}}},
        {"$sort":  {"n": -1}},
    ]))
    ranking = [
        RankingIncidente(
            incidente  = r["_id"] or "Sin clasificar",
            total      = r["n"],
            porcentaje = round(r["n"] / n_alcaldia * 100, 2),
        )
        for r in ranking_raw
    ]

    return PrediccionOut(
        alcaldia                  = alcaldia_canon,
        hora_consultada           = hora_actual,
        total_incidentes_alcaldia = n_alcaldia,
        total_incidentes_cdmx     = total_cdmx,
        probabilidad_global       = round(prob_global, 4),
        probabilidad_hora         = round(prob_hora, 4),
        probabilidad_ajustada     = round(prob_ajustada, 4),
        factor_clima              = factor_clima,
        nivel_riesgo              = nivel,
        clima                     = ClimaOut(**clima.to_dict()),
        ranking_incidentes        = ranking,
    )


# ── Vista general: incidentes más comunes de CDMX ─────────────────────────────
@app.get(
    "/api/top-incidentes",
    summary        = "Incidentes más comunes a nivel CDMX (vista general)",
    response_model = List[TopIncidenteOut],
)
async def get_top_incidentes(
    limite: int = Query(default=3, ge=1, le=20, description="Cuántos incidentes devolver"),
) -> List[TopIncidenteOut]:
    """Devuelve los `limite` incidentes más frecuentes de toda la CDMX."""
    C   = MongoDBConnection.Collections
    col = db.get_collection(C.INCIDENTES)

    total = col.count_documents({})
    if total == 0:
        raise HTTPException(status_code=404, detail="No hay datos. Ejecuta el ETL primero.")

    top_raw = list(col.aggregate([
        {"$group": {"_id": "$incidente", "n": {"$sum": 1}}},
        {"$sort":  {"n": -1}},
        {"$limit": limite},
    ]))
    return [
        TopIncidenteOut(
            incidente  = r["_id"] or "Sin clasificar",
            total      = r["n"],
            porcentaje = round(r["n"] / total * 100, 2),
        )
        for r in top_raw
    ]


@app.get(
    "/api/clima",
    summary       = "Condiciones climáticas actuales de CDMX",
    response_model = ClimaOut,
)
async def get_clima() -> ClimaOut:
    """Consulta la API de CONAGUA SMN y retorna el promedio de CDMX."""
    clima = weather.fetch_cdmx()
    return ClimaOut(**clima.to_dict())


# ── Servir el frontend ────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
async def root():
    index_path = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"mensaje": "Coloca index.html en la carpeta frontend/"}
