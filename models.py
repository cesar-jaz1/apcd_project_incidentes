"""
models.py — Modelos de datos del sistema.

· dataclasses de Python → representación interna de entidades (UT I 1.5 POO).
· Modelos Pydantic      → validación y serialización JSON para FastAPI.

Tema 1.5 Programación Orientada a Objetos (programa LCD2020).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional, List
from pydantic import BaseModel


# ══════════════════════════════════════════════════════════════════════════════
# DATACLASSES — Entidades internas (Python puro)
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CondicionClimatica:
    """Condiciones meteorológicas de una estación CONAGUA."""
    nombre_estacion: str
    temperatura:     Optional[float] = None
    precipitacion:   Optional[float] = None
    viento:          Optional[float] = None
    humedad:         Optional[float] = None
    fecha_consulta:  str             = ""

    def to_dict(self) -> dict:
        return {
            "nombre_estacion": self.nombre_estacion,
            "temperatura":     self.temperatura,
            "precipitacion":   self.precipitacion,
            "viento":          self.viento,
            "humedad":         self.humedad,
            "fecha_consulta":  self.fecha_consulta,
        }




@dataclass
class ClusterInfo:
    """Resultado de un clúster K-Means."""
    cluster_id:          int
    zona_riesgo:         str               # "Alto Riesgo" | "Riesgo Medio" | "Riesgo Bajo"
    centroide_lat:       float
    centroide_lon:       float
    total_incidentes:    int
    incidente_frecuente: str
    alcaldias_top:       List[str]         = field(default_factory=list)


# ══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELS — Respuestas JSON de FastAPI
# ══════════════════════════════════════════════════════════════════════════════

class CentroideOut(BaseModel):
    """Centroide de un clúster de riesgo — respuesta API."""
    cluster_id:          int
    zona_riesgo:         str
    centroide_lat:       float
    centroide_lon:       float
    total_incidentes:    int
    incidente_frecuente: str
    alcaldias_top:       List[str]


class IncidenteOut(BaseModel):
    """Incidente con su clúster asignado — respuesta API."""
    folio:          str
    alcaldia:       str
    incidente:      str
    hora_num:       int
    latitud:        float
    longitud:       float
    temperatura:    Optional[float]
    precipitacion:  Optional[float]
    cluster_id:     int
    zona_riesgo:    str





class ClimaOut(BaseModel):
    """Datos del clima actual de CDMX."""
    nombre_estacion: str
    temperatura:     Optional[float]
    precipitacion:   Optional[float]
    viento:          Optional[float]
    humedad:         Optional[float]
    fecha_consulta:  str


class RankingIncidente(BaseModel):
    """Un tipo de incidente con su frecuencia dentro de una alcaldía."""
    incidente:  str
    total:      int
    porcentaje: float


class PrediccionOut(BaseModel):
    """
    Predicción de riesgo para una alcaldía.

    Combina la frecuencia histórica de incidentes con el clima actual
    para estimar qué tan probable es que el próximo incidente de CDMX
    ocurra en la alcaldía consultada.
    """
    alcaldia:                  str
    hora_consultada:           int
    total_incidentes_alcaldia: int
    total_incidentes_cdmx:     int
    probabilidad_global:       float          # share histórico de la alcaldía (0-1)
    probabilidad_hora:         float          # condicionado a la hora actual (0-1)
    probabilidad_ajustada:     float          # con factor de clima aplicado (0-1)
    factor_clima:              float
    nivel_riesgo:              str            # "Alto" | "Medio" | "Bajo"
    clima:                     ClimaOut
    ranking_incidentes:        List[RankingIncidente]


class TopIncidenteOut(BaseModel):
    """Incidente más común a nivel CDMX (vista general)."""
    incidente:  str
    total:      int
    porcentaje: float
