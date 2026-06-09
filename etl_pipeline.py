"""
etl_pipeline.py — Adquisición, Preprocesamiento y Carga de Datos.

Cubre los siguientes temas del programa LCD2020:
  · 1.5  Programación Orientada a Objetos (clases abstractas, herencia)
  · 2.1  Datos estructurados (lectura de CSV)
  · 2.2  Almacenamiento NoSQL (MongoDB)
  · 2.3  Pandas y NumPy
  · 2.4  Web scraping / API REST (requests)
  · 2.5  Preprocesamiento y limpieza de datos

Prácticas: 1, 2, 3, 4, 7
"""

from __future__ import annotations

import os
import logging
import warnings
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from database import MongoDBConnection
from models import CondicionClimatica

# ── Suprimir aviso de certificado SSL en CONAGUA (entorno académico) ─────────
warnings.filterwarnings("ignore", message="Unverified HTTPS request")

load_dotenv()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# CAPA ABSTRACTA — Interfaz común para fuentes de datos (Patrón Template Method)
# UT I 1.5 POO — Clases abstractas
# ══════════════════════════════════════════════════════════════════════════════

class DataSource(ABC):
    """Contrato que deben cumplir todas las fuentes de datos del sistema."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """Carga y retorna los datos crudos."""

    @abstractmethod
    def validate(self, df: pd.DataFrame) -> bool:
        """Verifica que el DataFrame contiene las columnas mínimas requeridas."""


class DataCleaner(ABC):
    """Contrato de limpieza y transformación de datos (2.5 Preprocesamiento)."""

    @abstractmethod
    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Retorna un DataFrame limpio y listo para almacenar/modelar."""


# ══════════════════════════════════════════════════════════════════════════════
# FUENTES DE DATOS CONCRETAS (UT II 2.1 — Archivos CSV)
# ══════════════════════════════════════════════════════════════════════════════

class IncidentesSource(DataSource):
    """
    Práctica 2: Adquisición de datos desde archivos CSV.
    Lee el dataset de incidentes viales C4 2022-2024.
    """

    COLUMNAS_REQUERIDAS: set = {
        "folio", "fecha_creacion", "hora_creacion",
        "dia_semana", "tipo_incidente_c4", "incidente_c4",
        "alcaldia_catalogo", "colonia_catalogo",
        "latitud", "longitud",
    }

    def __init__(self, filepath: str, nrows: Optional[int] = None):
        self.filepath = filepath
        self.nrows    = nrows

    def load(self) -> pd.DataFrame:
        logger.info(f"[EXTRACT] Incidentes ← {self.filepath}")
        df = pd.read_csv(self.filepath, low_memory=False, nrows=self.nrows)
        if not self.validate(df):
            raise ValueError(f"CSV de incidentes incompleto. Verifica el archivo: {self.filepath}")
        logger.info(f"  → {len(df):,} filas cargadas")
        return df

    def validate(self, df: pd.DataFrame) -> bool:
        faltantes = self.COLUMNAS_REQUERIDAS - set(df.columns)
        if faltantes:
            logger.error(f"Columnas faltantes en incidentes: {faltantes}")
        return len(faltantes) == 0


class VelocidadSource(DataSource):
    """
    Lee el dataset INFOVIAL de velocidades (enero 2016).
    Contiene velocidad por vialidad, sentido y hora.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath

    def load(self) -> pd.DataFrame:
        logger.info(f"[EXTRACT] Velocidad ← {self.filepath}")
        df = pd.read_csv(self.filepath)
        if not self.validate(df):
            raise ValueError(f"CSV de velocidad inválido: {self.filepath}")
        logger.info(f"  → {len(df):,} filas cargadas")
        return df

    def validate(self, df: pd.DataFrame) -> bool:
        required = {"fecha", "vialidad", "velocidad"}
        return required.issubset(df.columns)


class ClasificacionSource(DataSource):
    """
    Lee el dataset INFOVIAL de clasificación vehicular (enero 2017).
    Lectura por chunks para manejar los 1.5 M de registros sin saturar RAM.
    """

    def __init__(self, filepath: str, chunksize: int = 100_000):
        self.filepath  = filepath
        self.chunksize = chunksize

    def load(self) -> pd.DataFrame:
        logger.info(f"[EXTRACT] Clasificación vehicular ← {self.filepath} (chunked)")
        chunks, total = [], 0
        for chunk in pd.read_csv(
            self.filepath,
            chunksize=self.chunksize,
            dtype={"cantidad": "int32"},
        ):
            chunks.append(chunk)
            total += len(chunk)
            logger.info(f"  → {total:,} filas leídas…", )

        df = pd.concat(chunks, ignore_index=True)
        logger.info(f"  → Total: {len(df):,} filas")
        if not self.validate(df):
            raise ValueError(f"CSV de clasificación inválido: {self.filepath}")
        return df

    def validate(self, df: pd.DataFrame) -> bool:
        required = {"fecha", "hora", "tipo_vehiculo", "cantidad"}
        return required.issubset(df.columns)


# ══════════════════════════════════════════════════════════════════════════════
# LIMPIEZA Y TRANSFORMACIÓN CONCRETA (UT II 2.5 Preprocesamiento)
# ══════════════════════════════════════════════════════════════════════════════

class IncidentesCleaner(DataCleaner):
    """
    Limpia el DataFrame de incidentes:
      · Elimina registros con nulos en campos críticos   (2.5.1)
      · Extrae features temporales con pandas/NumPy      (2.5.2)
      · Normaliza nombres de columnas                    (2.5.3)
      · Filtra solo años 2022-2024
      · Genera features derivadas para ML
    """

    HORAS_PICO: frozenset = frozenset(range(7, 10)) | frozenset(range(14, 17)) | frozenset(range(18, 22))
    AÑOS_VALIDOS: frozenset = frozenset([2022, 2023, 2024])

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("[TRANSFORM] Limpiando incidentes…")
        df = df.copy()

        # 1. Eliminar nulos en campos geoespaciales y temporales
        df.dropna(subset=["latitud", "longitud", "fecha_creacion"], inplace=True)

        # 2. Parsear fechas y extraer componentes temporales con pandas
        df["fecha_dt"]  = pd.to_datetime(df["fecha_creacion"], errors="coerce")
        df["hora_num"]  = (
            pd.to_datetime(df["hora_creacion"], format="%H:%M:%S", errors="coerce")
            .dt.hour
        )
        df["mes"]       = df["fecha_dt"].dt.month
        df["año"]       = df["fecha_dt"].dt.year
        df["dia_num"]   = df["fecha_dt"].dt.dayofweek   # 0=Lunes … 6=Domingo

        # 3. Filtrar solo años objetivo
        df = df[df["año"].isin(self.AÑOS_VALIDOS)].copy()

        # 4. Features booleanas derivadas (útiles para ML y visualización)
        df["es_hora_pico"]  = df["hora_num"].isin(self.HORAS_PICO)
        df["es_fin_semana"] = df["dia_semana"].isin(["Sábado", "Domingo"])

        # 5. Normalizar nombres de columnas para coherencia interna
        df.rename(columns={
            "tipo_incidente_c4": "tipo_incidente",
            "incidente_c4":      "incidente",
            "alcaldia_catalogo": "alcaldia",
            "colonia_catalogo":  "colonia",
        }, inplace=True)

        # 6. Seleccionar sólo columnas útiles
        columnas_final = [
            "folio", "fecha_creacion", "hora_num", "dia_semana",
            "mes", "año", "dia_num",
            "tipo_incidente", "incidente",
            "alcaldia", "colonia",
            "latitud", "longitud",
            "es_hora_pico", "es_fin_semana",
        ]
        df = df[columnas_final].copy()

        # 7. Reemplazar NaN remanentes por None (requerido por pymongo)
        df = df.where(pd.notnull(df), None)

        logger.info(f"  → Incidentes limpios: {len(df):,}")
        return df


class VelocidadCleaner(DataCleaner):
    """
    Limpia velocidades INFOVIAL:
      · Filtra outliers de sensor (valores > 200 km/h)
      · Extrae hora numérica del campo datetime
      · Agrega por vialidad + hora → patrón histórico reutilizable
    """

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("[TRANSFORM] Limpiando velocidades…")
        df = df.copy()

        # Filtrar velocidades imposibles (sensores defectuosos)
        df = df[df["velocidad"].between(1, 200)].copy()

        # Extraer hora numérica desde el campo fecha (formato "2016-01-01 08:00")
        df["fecha_dt"] = pd.to_datetime(df["fecha"], errors="coerce")
        df["hora_num"] = df["fecha_dt"].dt.hour
        df.dropna(subset=["hora_num"], inplace=True)

        # Agregar patrón histórico por vialidad + hora (NumPy mean bajo el capó)
        patron = (
            df.groupby(["vialidad", "hora_num"])["velocidad"]
            .agg(vel_prom="mean", vel_min="min", vel_max="max")
            .reset_index()
        )
        patron["vel_prom"] = patron["vel_prom"].round(2)
        logger.info(f"  → {len(patron):,} patrones velocidad (vialidad × hora)")
        return patron


# ══════════════════════════════════════════════════════════════════════════════
# CLIENTE API DEL CLIMA (UT II 2.4 — Web scraping con API-REST)
# Práctica 4: Web scraping con protocolo API-REST
# ══════════════════════════════════════════════════════════════════════════════

class WeatherAPIClient:
    """
    Consume la API pública del clima CONAGUA SMN.
    Endpoint: GET {base_url}/tools/GUI/webservices/?method={method}
    Devuelve condiciones meteorológicas de estaciones de CDMX.
    """

    CDMX_ESTADO_ID: str = "9"

    def __init__(
        self,
        base_url: str,
        method:   int = 1,
        timeout:  int = 10,
    ):
        self.endpoint = f"{base_url.rstrip('/')}/tools/GUI/webservices/"
        self.params   = {"method": method}
        self.timeout  = timeout
        self._cache:  Optional[CondicionClimatica] = None

    def fetch_cdmx(self) -> CondicionClimatica:
        """
        Consulta la API y retorna el promedio de condiciones en CDMX.
        Si la API falla, retorna valores representativos por defecto.
        """
        if self._cache:
            return self._cache

        try:
            logger.info(f"[API CLIMA] GET {self.endpoint} ?method={self.params['method']}")
            resp = requests.get(
                self.endpoint,
                params=self.params,
                timeout=self.timeout,
                verify=False,           # CONAGUA usa certificado autofirmado
            )
            resp.raise_for_status()
            estaciones = resp.json()

            # Filtrar estaciones de CDMX por ID de estado o nombre
            cdmx_ests = [
                e for e in estaciones
                if str(e.get("ides") or e.get("estado_id") or "") == self.CDMX_ESTADO_ID
                or "MEXICO" in str(e.get("nmn") or e.get("desc") or "").upper()
            ]

            logger.info(f"  → {len(cdmx_ests)} estaciones CDMX encontradas")

            # Promediar condiciones con NumPy
            def _mean(key: str) -> Optional[float]:
                vals = [
                    float(e[key]) for e in cdmx_ests
                    if e.get(key) not in (None, "", "N/D")
                ]
                return round(float(np.mean(vals)), 1) if vals else None

            self._cache = CondicionClimatica(
                nombre_estacion = "CDMX — Promedio SMN",
                temperatura     = _mean("tmp"),
                precipitacion   = _mean("prec"),
                viento          = _mean("vels"),
                humedad         = _mean("hr"),
                fecha_consulta  = datetime.now().isoformat(),
            )

        except (requests.RequestException, ValueError) as exc:
            logger.warning(f"API clima no disponible ({exc}). Usando valores por defecto.")
            self._cache = CondicionClimatica(
                nombre_estacion = "CDMX (valores representativos)",
                temperatura     = 18.0,
                precipitacion   = 0.0,
                viento          = 12.0,
                humedad         = 60.0,
                fecha_consulta  = datetime.now().isoformat(),
            )

        return self._cache


# ══════════════════════════════════════════════════════════════════════════════
# PIPELINE ORQUESTADOR (Patrón Facade)
# ══════════════════════════════════════════════════════════════════════════════

class ETLPipeline:
    """
    Orquesta el proceso completo Extract → Transform → Load.

    ┌──────────────┐   ┌───────────────────┐   ┌─────────────┐
    │  CSV (3)     │──►│  Limpieza/Pandas  │──►│  MongoDB    │
    │  API Clima   │   │  Cruce Clima      │   │  (3 cols.)  │
    └──────────────┘   └───────────────────┘   └─────────────┘
    """

    def __init__(
        self,
        db:              MongoDBConnection,
        weather_client:  WeatherAPIClient,
        csv_incidentes:  str,
        csv_velocidad:   str,
        csv_clasificacion: str,
        sample_size:     Optional[int] = None,
    ):
        self.db                = db
        self.weather           = weather_client
        self.csv_incidentes    = csv_incidentes
        self.csv_velocidad     = csv_velocidad
        self.csv_clasificacion = csv_clasificacion
        self.sample_size       = sample_size

    # ── EXTRACT ───────────────────────────────────────────────────────────────
    def _extract(self) -> Dict[str, pd.DataFrame]:
        logger.info("═══ FASE 1: EXTRACT ═══")
        return {
            "incidentes":    IncidentesSource(self.csv_incidentes, self.sample_size).load(),
            "velocidad":     VelocidadSource(self.csv_velocidad).load(),
            "clasificacion": ClasificacionSource(self.csv_clasificacion).load(),
        }

    # ── TRANSFORM ─────────────────────────────────────────────────────────────
    def _transform(
        self,
        raw: Dict[str, pd.DataFrame],
    ) -> Dict[str, pd.DataFrame]:
        logger.info("═══ FASE 2: TRANSFORM ═══")

        # Limpiar incidentes y velocidad con sus respectivos Cleaners
        inc_clean = IncidentesCleaner().clean(raw["incidentes"])
        vel_clean = VelocidadCleaner().clean(raw["velocidad"])

        # Agregar flujo vehicular por vialidad × hora × tipo
        # Agregar flujo vehicular por vialidad × hora × tipo
        # Si ya la trae, borramos 'id' para evitar clones. Si no la trae, la renombramos.
        if "vialidad" in raw["clasificacion"].columns:
            if "id" in raw["clasificacion"].columns:
                raw["clasificacion"].drop(columns=["id"], inplace=True)
        else:
            raw["clasificacion"].rename(columns={"id": "vialidad"}, inplace=True)

        raw["clasificacion"]["hora_num"] = (
            pd.to_datetime(raw["clasificacion"]["hora"], format="%H:%M:%S", errors="coerce")
            .dt.hour
        )
        raw["clasificacion"]["hora_num"] = (
            pd.to_datetime(raw["clasificacion"]["hora"], format="%H:%M:%S", errors="coerce")
            .dt.hour
        )
        flu_agg = (
            raw["clasificacion"]
            .groupby(["vialidad", "hora_num", "tipo_vehiculo"])["cantidad"]
            .sum()
            .reset_index()
        )
        logger.info(f"  → Patrones flujo: {len(flu_agg):,}")

        # Cruzar clima con incidentes (enriquecimiento)
        clima = self.weather.fetch_cdmx()
        inc_clean["temperatura"]   = clima.temperatura
        inc_clean["precipitacion"] = clima.precipitacion
        inc_clean["viento"]        = clima.viento
        inc_clean["fecha_clima"]   = clima.fecha_consulta

        return {
            "incidentes":    inc_clean,
            "velocidad":     vel_clean,
            "clasificacion": flu_agg,
        }

    # ── LOAD ──────────────────────────────────────────────────────────────────
    def _load(self, clean: Dict[str, pd.DataFrame]) -> None:
        logger.info("═══ FASE 3: LOAD → MongoDB ═══")
        C = MongoDBConnection.Collections

        # Cargar incidentes y patrones de velocidad
        for key, col_name in [
            ("incidentes", C.INCIDENTES),
            ("velocidad",  C.VELOCIDAD),
        ]:
            col = self.db.get_collection(col_name)
            col.drop()
            registros = clean[key].to_dict("records")
            if registros:
                col.insert_many(registros, ordered=False)
            logger.info(f"  ✓ '{col_name}': {len(registros):,} documentos")

        # Cargar patrones de flujo vehicular (clasificación)
        col_clas = self.db.get_collection("flujo_vehicular")
        col_clas.drop()
        registros_clas = clean["clasificacion"].to_dict("records")
        if registros_clas:
            col_clas.insert_many(registros_clas, ordered=False)
        logger.info(f"  ✓ 'flujo_vehicular': {len(registros_clas):,} documentos")

        # Guardar snapshot del clima actual
        clima = self.weather.fetch_cdmx()
        clima_col = self.db.get_collection(C.CLIMA)
        clima_col.drop()
        clima_col.insert_one(clima.to_dict())
        logger.info(f"  ✓ '{C.CLIMA}': datos guardados")

    # ── RUN ───────────────────────────────────────────────────────────────────
    def run(self) -> None:
        """Ejecuta el pipeline E→T→L completo."""
        inicio = datetime.now()
        logger.info("══════════════════════════════════════")
        logger.info("  ETL Pipeline — Sistema Incidentes CDMX")
        logger.info("══════════════════════════════════════")

        raw   = self._extract()
        clean = self._transform(raw)
        self._load(clean)

        elapsed = (datetime.now() - inicio).seconds
        logger.info(f"══ ETL finalizado en {elapsed}s ══")


# ══════════════════════════════════════════════════════════════════════════════
# ENTRY POINT — Ejecutar ETL directamente
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    data_dir = os.getenv("DATA_DIR", "./data")

    db = MongoDBConnection()
    db.connect()

    weather = WeatherAPIClient(
        base_url = os.getenv("WEATHER_API_BASE", "https://smn.conagua.gob.mx"),
        method   = int(os.getenv("WEATHER_METHOD", "1")),
    )

    pipeline = ETLPipeline(
        db               = db,
        weather_client   = weather,
        csv_incidentes   = f"{data_dir}/{os.getenv('CSV_INCIDENTES', 'inViales_2022_2024.csv')}",
        csv_velocidad    = f"{data_dir}/{os.getenv('CSV_VELOCIDAD',  '201601_velocidad_limpio.csv')}",
        csv_clasificacion= f"{data_dir}/{os.getenv('CSV_CLASIFICACION', '201701_clasificacion_limpio.csv')}",
        sample_size      = int(os.getenv("SAMPLE_SIZE", "0")) or None,
    )
    pipeline.run()
    db.close()
