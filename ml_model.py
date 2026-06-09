"""
ml_model.py — Modelo de Clustering K-Means para zonas de riesgo vial.

Cubre los siguientes temas del programa LCD2020:
  · 3.2 Aprendizaje no supervisado con scikit-learn — Análisis de grupos
  · Práctica 9: Aprendizaje no supervisado con Scikit-learn

El modelo agrupa los incidentes en N clústeres geográfico-temporales
y clasifica cada zona como: "Alto Riesgo", "Riesgo Medio" o "Riesgo Bajo".
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from database import MongoDBConnection
from models import ClusterInfo

logger = logging.getLogger(__name__)


class KMeansClusterModel:
    """
    Agrupa incidentes viales en zonas de riesgo usando K-Means.

    Flujo:
      1. Carga datos desde MongoDB (incidentes_limpios)
      2. Prepara features: lat, lon, hora_num  (+ clima si está disponible)
      3. Normaliza con StandardScaler
      4. Entrena K-Means con K=N_CLUSTERS
      5. Asigna etiquetas de riesgo según densidad de incidentes
      6. Guarda resultados en MongoDB (incidentes_clusteres)

    Atributos públicos:
        cluster_info (List[ClusterInfo]): metadatos de cada clúster
        silhouette   (float):            métrica de calidad del clustering
    """

    # Etiquetas de riesgo ordenadas de mayor a menor (por densidad)
    ETIQUETAS_RIESGO: List[str] = ["Alto Riesgo", "Riesgo Medio", "Riesgo Bajo"]

    def __init__(
        self,
        db:         MongoDBConnection,
        n_clusters: int  = 3,
        random_state: int = 42,
        max_iter:   int  = 300,
    ):
        self.db           = db
        self.n_clusters   = n_clusters
        self.random_state = random_state
        self.max_iter     = max_iter

        # Componentes de scikit-learn
        self._scaler:  StandardScaler = StandardScaler()
        self._kmeans:  KMeans | None  = None

        # Resultados
        self.cluster_info: List[ClusterInfo]  = []
        self.silhouette:   float              = 0.0

    # ── Carga de datos ─────────────────────────────────────────────────────────
    def _load_from_mongo(self) -> pd.DataFrame:
        """Lee los incidentes preprocesados desde MongoDB."""
        C   = MongoDBConnection.Collections
        col = self.db.get_collection(C.INCIDENTES)
        total = col.count_documents({})
        logger.info(f"[ML] Cargando {total:,} incidentes de MongoDB…")

        cursor = col.find(
            {"latitud": {"$ne": None}, "longitud": {"$ne": None}},
            {
                "_id":          0,
                "folio":        1,
                "latitud":      1,
                "longitud":     1,
                "hora_num":     1,
                "alcaldia":     1,
                "incidente":    1,
                "temperatura":  1,
                "precipitacion":1,
            },
        )
        df = pd.DataFrame(list(cursor))
        logger.info(f"  → {len(df):,} registros cargados")
        return df

    # ── Preparación de features ────────────────────────────────────────────────
    def _prepare_features(self, df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Construye la matriz de features para K-Means.

        Features base:
          · latitud   — posición geográfica N-S
          · longitud  — posición geográfica E-O
          · hora_num  — momento del día (0-23)

        La estandarización con StandardScaler es obligatoria antes de K-Means
        para que ninguna dimensión domine por escala numérica.
        """
        base_features = ["latitud", "longitud", "hora_num"]

        # Agregar temperatura si está disponible y tiene datos
        if "temperatura" in df.columns and df["temperatura"].notna().sum() > 0:
            df["temperatura"] = df["temperatura"].fillna(df["temperatura"].median())
            base_features.append("temperatura")
            logger.info("  → Feature 'temperatura' incluida")

        # Eliminar filas con nulos en features base
        df_clean = df.dropna(subset=["latitud", "longitud", "hora_num"]).copy()
        X = df_clean[base_features].values

        logger.info(f"  → Matriz de features: {X.shape} ({len(base_features)} features)")
        return self._scaler.fit_transform(X), df_clean

    # ── Entrenamiento K-Means ─────────────────────────────────────────────────
    def _train(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Entrena K-Means y retorna las etiquetas de clúster por instancia.

        K-Means minimiza la inercia (suma de distancias al cuadrado al centroide).
        init='k-means++' mejora la inicialización y la convergencia.
        """
        logger.info(f"[ML] Entrenando K-Means (K={self.n_clusters}, max_iter={self.max_iter})…")

        self._kmeans = KMeans(
            n_clusters   = self.n_clusters,
            init         = "k-means++",
            n_init       = 10,           # 10 inicializaciones para evitar mínimos locales
            max_iter     = self.max_iter,
            random_state = self.random_state,
        )
        labels = self._kmeans.fit_predict(X_scaled)

        # Métrica de calidad: Silhouette Score (−1 a +1, mayor = mejor separación)
        if len(set(labels)) > 1:
            self.silhouette = round(float(silhouette_score(X_scaled, labels, sample_size=5000)), 4)
        logger.info(f"  → Inercia: {self._kmeans.inertia_:.2f} | Silhouette: {self.silhouette}")
        return labels

    # ── Clasificación de riesgo ────────────────────────────────────────────────
    def _asignar_riesgo(self, df: pd.DataFrame, labels: np.ndarray) -> Tuple[pd.DataFrame, Dict[int, str]]:
        """
        Asigna etiquetas de riesgo en función de la densidad de cada clúster.

        Criterio: más incidentes → mayor riesgo.
        El clúster con más incidentes recibe "Alto Riesgo", etc.
        """
        df = df.copy()
        df["cluster_id"] = labels

        # Contar incidentes por clúster y ordenar de mayor a menor
        conteo = df["cluster_id"].value_counts().sort_values(ascending=False)

        # Construir etiquetas: si hay más clústeres que ETIQUETAS_RIESGO,
        # generamos "Riesgo Nivel N" en lugar de hacer crash con IndexError.
        etiquetas = self._etiquetas_para(len(conteo))
        mapa_riesgo: Dict[int, str] = {
            cluster_id: etiquetas[i]
            for i, cluster_id in enumerate(conteo.index)
        }
        df["zona_riesgo"] = df["cluster_id"].map(mapa_riesgo)
        return df, mapa_riesgo

    def _etiquetas_para(self, n: int) -> List[str]:
        """Devuelve n etiquetas de riesgo en orden de mayor a menor densidad."""
        if n <= len(self.ETIQUETAS_RIESGO):
            return list(self.ETIQUETAS_RIESGO[:n])
        extra = [f"Riesgo Nivel {i + 1}" for i in range(len(self.ETIQUETAS_RIESGO), n)]
        return list(self.ETIQUETAS_RIESGO) + extra

    # ── Construir metadatos de clústeres ──────────────────────────────────────
    def _build_cluster_info(
        self,
        df:          pd.DataFrame,
        mapa_riesgo: Dict[int, str],
    ) -> List[ClusterInfo]:
        """Calcula los metadatos de cada clúster: centroide, incidente más frecuente, etc."""
        info = []
        for cid in range(self.n_clusters):
            grupo = df[df["cluster_id"] == cid]
            if grupo.empty:
                continue

            inc_frecuente = (
                grupo["incidente"].value_counts().idxmax()
                if "incidente" in grupo.columns else "Sin dato"
            )
            alcaldias_top = (
                grupo["alcaldia"].value_counts().head(3).index.tolist()
                if "alcaldia" in grupo.columns else []
            )

            info.append(ClusterInfo(
                cluster_id          = cid,
                zona_riesgo         = mapa_riesgo[cid],
                centroide_lat       = round(float(grupo["latitud"].mean()),  5),
                centroide_lon       = round(float(grupo["longitud"].mean()), 5),
                total_incidentes    = len(grupo),
                incidente_frecuente = inc_frecuente,
                alcaldias_top       = alcaldias_top,
            ))

        # Ordenar por riesgo (Alto → Medio → Bajo → Nivel N)
        etiquetas = self._etiquetas_para(self.n_clusters)
        orden = {v: i for i, v in enumerate(etiquetas)}
        return sorted(info, key=lambda c: orden.get(c.zona_riesgo, 99))

    # ── Guardar resultados en MongoDB ─────────────────────────────────────────
    def _save_results(self, df: pd.DataFrame) -> None:
        """Persiste los incidentes con su clúster asignado en MongoDB."""
        C   = MongoDBConnection.Collections
        col = self.db.get_collection(C.CLUSTERES)
        col.drop()

        registros = df[[
            "folio", "latitud", "longitud", "hora_num",
            "alcaldia", "incidente", "temperatura", "precipitacion",
            "cluster_id", "zona_riesgo",
        ]].to_dict("records")

        col.insert_many(registros, ordered=False)
        logger.info(f"  ✓ '{C.CLUSTERES}': {len(registros):,} documentos guardados")

        # Guardar también metadata del modelo
        meta_col = self.db.get_collection(C.MODELO_META)
        meta_col.drop()
        meta_col.insert_one({
            "fecha_entrenamiento": datetime.now().isoformat(),
            "n_clusters":          self.n_clusters,
            "silhouette_score":    self.silhouette,
            "inercia":             self._kmeans.inertia_ if self._kmeans else None,
            "total_registros":     len(df),
        })

    # ── Interfaz pública ──────────────────────────────────────────────────────
    def fit_predict(self) -> List[ClusterInfo]:
        """
        Ejecuta el flujo completo: carga → features → K-Means → guardar.
        Retorna la lista de ClusterInfo con los resultados.
        """
        logger.info("══════════════════════════════════")
        logger.info("  K-Means — Clustering de Riesgo")
        logger.info("══════════════════════════════════")

        df_raw = self._load_from_mongo()
        if df_raw.empty:
            raise RuntimeError("No hay datos en MongoDB. Ejecuta primero etl_pipeline.py")

        X_scaled, df_clean = self._prepare_features(df_raw)
        labels             = self._train(X_scaled)
        df_resultado, mapa = self._asignar_riesgo(df_clean, labels)
        self.cluster_info  = self._build_cluster_info(df_resultado, mapa)

        self._save_results(df_resultado)

        for ci in self.cluster_info:
            logger.info(
                f"  Clúster {ci.cluster_id} | {ci.zona_riesgo:12s} | "
                f"{ci.total_incidentes:>7,} inc. | "
                f"({ci.centroide_lat:.4f}, {ci.centroide_lon:.4f})"
            )

        return self.cluster_info

    def get_resultados_json(self, muestra: int = 500) -> dict:
        """
        Consulta MongoDB y retorna los resultados en formato serializable.
        Se llama desde FastAPI sin re-entrenar el modelo.
        """
        C = MongoDBConnection.Collections

        # Metadatos del modelo
        meta = self.db.get_collection(C.MODELO_META).find_one({}, {"_id": 0}) or {}

        # Usar el número de clústeres con que realmente se entrenó el modelo
        # (puede diferir del valor por defecto si el usuario lo cambió en la UI)
        n_clusters = int(meta.get("n_clusters", self.n_clusters))

        # Datos de incidentes clusterizados (muestra aleatoria)
        pipeline = [
            {"$sample": {"size": muestra}},
            {"$project": {
                "_id": 0,
                "folio": 1, "latitud": 1, "longitud": 1,
                "hora_num": 1, "alcaldia": 1, "incidente": 1,
                "temperatura": 1, "precipitacion": 1,
                "cluster_id": 1, "zona_riesgo": 1,
            }},
        ]
        muestra_docs = list(
            self.db.get_collection(C.CLUSTERES).aggregate(pipeline)
        )

        # Agregar centroides desde los documentos clusterizados
        centroides = []
        for cid in range(n_clusters):
            grupo_col = self.db.get_collection(C.CLUSTERES)
            pipeline_centro = [
                {"$match": {"cluster_id": cid}},
                {"$group": {
                    "_id":       "$cluster_id",
                    "zona":      {"$first": "$zona_riesgo"},
                    "lat_mean":  {"$avg": "$latitud"},
                    "lon_mean":  {"$avg": "$longitud"},
                    "total":     {"$sum": 1},
                    "inc_freq":  {"$first": "$incidente"},
                }},
            ]
            res = list(grupo_col.aggregate(pipeline_centro))
            if res:
                r = res[0]
                alcaldias = list(
                    grupo_col.aggregate([
                        {"$match":  {"cluster_id": cid}},
                        {"$group":  {"_id": "$alcaldia", "n": {"$sum": 1}}},
                        {"$sort":   {"n": -1}},
                        {"$limit":  3},
                        {"$project":{"_id": 1}},
                    ])
                )
                centroides.append({
                    "cluster_id":          r["_id"],
                    "zona_riesgo":         r["zona"],
                    "centroide_lat":       round(r["lat_mean"], 5),
                    "centroide_lon":       round(r["lon_mean"], 5),
                    "total_incidentes":    r["total"],
                    "incidente_frecuente": r.get("inc_freq", "Sin dato"),
                    "alcaldias_top":       [a["_id"] for a in alcaldias if a["_id"]],
                })

        return {
            "centroides":         sorted(centroides, key=lambda x: -x["total_incidentes"]),
            "muestra_incidentes": muestra_docs,
            "total_procesados":   meta.get("total_registros", 0),
            "n_clusters":         n_clusters,
            "silhouette_score":   meta.get("silhouette_score", 0),
            "fecha_ejecucion":    meta.get("fecha_entrenamiento", datetime.now().isoformat()),
        }


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    db = MongoDBConnection()
    db.connect()

    modelo = KMeansClusterModel(
        db          = db,
        n_clusters  = int(os.getenv("N_CLUSTERS", "3")),
        random_state= 42,
    )
    modelo.fit_predict()
    db.close()
