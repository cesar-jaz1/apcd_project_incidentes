"""
database.py — Conexión a MongoDB.

Implementa el patrón Singleton para garantizar una única instancia
de cliente durante todo el ciclo de vida de la aplicación.

Tema 2.2.2 — Base de datos NoSQL (programa LCD2020).
"""

import os
import logging
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.collection import Collection
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class MongoDBConnection:
    """
    Gestiona la conexión a MongoDB como Singleton.

    Uso:
        conn = MongoDBConnection()
        conn.connect()
        col  = conn.get_collection("incidentes_limpios")
    """

    # ── Atributos de clase compartidos por TODAS las instancias ──────────
    _instance: "MongoDBConnection | None" = None
    _client:   "MongoClient | None"       = None

    # ── Patrón Singleton ────────────────────────────────────────────────
    def __new__(cls) -> "MongoDBConnection":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    # ── Conexión ─────────────────────────────────────────────────────────
    def connect(
        self,
        uri:     str | None = None,
        db_name: str | None = None,
    ) -> None:
        """Abre la conexión si aún no está abierta."""
        if self._client is None:
            self._uri     = uri     or os.getenv("MONGO_URI",  "mongodb://localhost:27017/")
            self._db_name = db_name or os.getenv("DB_NAME",    "cdmx_incidentes")
            self._client = MongoClient(self._uri, serverSelectionTimeoutMS=5_000)
            # Verificar conexión lanzando un ping
            self._client.admin.command("ping")
            logger.info(f"MongoDB conectado → {self._uri} / {self._db_name}")

    # ── Propiedades de acceso ────────────────────────────────────────────
    @property
    def db(self) -> Database:
        if self._client is None:
            self.connect()
        return self._client[self._db_name]

    def get_collection(self, name: str) -> Collection:
        return self.db[name]

    # ── Cierre ───────────────────────────────────────────────────────────
    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None
            logger.info("MongoDB desconectado")

    # ── Colecciones del sistema (nombres centralizados) ──────────────────
    class Collections:
        INCIDENTES   = "incidentes_limpios"
        VELOCIDAD    = "patrones_velocidad"
        CLUSTERES    = "incidentes_clusteres"
        CLIMA        = "clima_actual"
        MODELO_META  = "modelo_metadata"
