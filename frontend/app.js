/**
 * app.js — Frontend del Sistema de Análisis de Incidentes CDMX
 *
 * Temas cubiertos:
 *   · Fetch API con async/await (manejo de promesas asíncronas)
 *   · Manipulación dinámica del DOM
 *   · Manejo de errores con try/catch
 *   · Leaflet.js para visualización geoespacial
 */

"use strict";

// ── Configuración ─────────────────────────────────────────────────────────────
const API_BASE = "http://localhost:8000";

const RIESGO_CONFIG = {
  "Alto Riesgo":  { badge: "badge-alto",  color: "#e53935", icon: "🔴" },
  "Riesgo Medio": { badge: "badge-medio", color: "#fb8c00", icon: "🟡" },
  "Riesgo Bajo":  { badge: "badge-bajo",  color: "#43a047", icon: "🟢" },
};

// ── Leaflet: instancia del mapa ───────────────────────────────────────────────
let leafletMap = null;


// ════════════════════════════════════════════════════════════════════════════
// HELPERS: UI
// ════════════════════════════════════════════════════════════════════════════

function showLoader(msg = "Procesando…") {
  document.getElementById("loader").classList.remove("hidden");
  document.getElementById("loader-msg").textContent = msg;
}

function hideLoader() {
  document.getElementById("loader").classList.add("hidden");
}

function showAlert(msg, type = "danger") {
  const container = document.getElementById("alert-container");
  container.innerHTML = `
    <div class="alert alert-${type} alert-dismissible fade show" role="alert">
      <i class="bi bi-exclamation-triangle me-2"></i>${msg}
      <button type="button" class="btn-close" data-bs-dismiss="alert"></button>
    </div>`;
}

function clearAlert() {
  document.getElementById("alert-container").innerHTML = "";
}

function badgeHTML(zonaRiesgo) {
  const cfg = RIESGO_CONFIG[zonaRiesgo] ?? { badge: "badge-bajo", icon: "⚪" };
  return `<span class="badge ${cfg.badge} rounded-pill px-2">${cfg.icon} ${zonaRiesgo}</span>`;
}


// ════════════════════════════════════════════════════════════════════════════
// HELPERS: Fetch con manejo de errores
// ════════════════════════════════════════════════════════════════════════════

/**
 * Envuelve fetch() con manejo uniforme de errores HTTP y de red.
 * @param {string} url   - Endpoint a consumir
 * @param {object} opts  - Opciones adicionales de fetch (method, body, etc.)
 * @returns {Promise<any>} JSON parseado de la respuesta
 */
async function apiFetch(url, opts = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail ?? `Error ${resp.status}`);
  }
  return resp.json();
}


// ════════════════════════════════════════════════════════════════════════════
// CARGA DEL CLIMA
// ════════════════════════════════════════════════════════════════════════════

async function cargarClima() {
  try {
    const c   = await apiFetch(`${API_BASE}/api/clima`);
    const bar = document.getElementById("clima-content");
    bar.innerHTML = `
      <span class="me-3"><strong>${c.nombre_estacion}</strong></span>
      <span class="me-3">🌡️ <strong>${c.temperatura ?? "—"}°C</strong></span>
      <span class="me-3">💧 ${c.precipitacion ?? "—"} mm</span>
      <span class="me-3">💨 ${c.viento ?? "—"} km/h</span>
      <span style="font-size:11px;opacity:.7;">${c.fecha_consulta?.substring(0, 16) ?? ""}</span>`;
  } catch (e) {
    document.getElementById("clima-content").textContent = `Sin conexión a API clima (${e.message})`;
  }
}


// ════════════════════════════════════════════════════════════════════════════
// CARGA DE RESULTADOS (GET /api/resultados)
// ════════════════════════════════════════════════════════════════════════════

async function cargarResultados() {
  clearAlert();
  showLoader("Cargando resultados del modelo…");

  try {
    // Fetch asíncrono al endpoint principal de FastAPI
    const data = await apiFetch(`${API_BASE}/api/resultados?muestra=500`);
    hideLoader();

    renderStats(data);
    renderCentroides(data.centroides);
    renderTabla(data.muestra_incidentes);
    renderMapa(data.centroides, data.muestra_incidentes);

  } catch (err) {
    hideLoader();
    showAlert(
      `No se pudieron cargar los resultados: <strong>${err.message}</strong>. 
       ¿Ejecutaste el ETL y el modelo?`,
    );
  }
}


// ════════════════════════════════════════════════════════════════════════════
// RENDER: STATS PILLS
// ════════════════════════════════════════════════════════════════════════════

function renderStats(data) {
  document.getElementById("st-total").textContent    = (data.total_procesados ?? 0).toLocaleString("es-MX");
  document.getElementById("st-clusters").textContent = data.n_clusters ?? "—";
  document.getElementById("st-sil").textContent      = data.silhouette_score?.toFixed(3) ?? "—";

  const fecha = data.fecha_ejecucion
    ? new Date(data.fecha_ejecucion).toLocaleString("es-MX", { dateStyle: "short", timeStyle: "short" })
    : "—";
  document.getElementById("st-fecha").textContent = fecha;
}


// ════════════════════════════════════════════════════════════════════════════
// RENDER: TARJETAS DE CENTROIDES
// ════════════════════════════════════════════════════════════════════════════

function renderCentroides(centroides = []) {
  const container = document.getElementById("centroides-row");
  container.innerHTML = "";

  centroides.forEach((c, i) => {
    const cfg  = RIESGO_CONFIG[c.zona_riesgo] ?? { color: "#546e7a", icon: "⚪" };
    const html = `
      <div class="col-md-4">
        <div class="centroid-card">
          <div class="d-flex align-items-center gap-2 mb-2">
            <span class="badge ${RIESGO_CONFIG[c.zona_riesgo]?.badge ?? ""} rounded-pill px-2">
              ${cfg.icon} ${c.zona_riesgo}
            </span>
          </div>
          <div class="centroid-number" style="color:${cfg.color};">
            ${c.total_incidentes.toLocaleString("es-MX")}
          </div>
          <div style="font-size:11px;color:var(--text-muted);">incidentes</div>
          <hr style="border-color:var(--border);" />
          <div style="font-size:12px;">
            <i class="bi bi-geo-alt me-1"></i>
            ${c.centroide_lat.toFixed(4)}, ${c.centroide_lon.toFixed(4)}
          </div>
          <div style="font-size:12px;margin-top:4px;">
            <i class="bi bi-car-front me-1"></i>${c.incidente_frecuente}
          </div>
          <div style="font-size:11px;color:var(--text-muted);margin-top:4px;">
            ${(c.alcaldias_top ?? []).join(" · ")}
          </div>
        </div>
      </div>`;
    container.insertAdjacentHTML("beforeend", html);
  });
}


// ════════════════════════════════════════════════════════════════════════════
// RENDER: TABLA DE INCIDENTES
// ════════════════════════════════════════════════════════════════════════════

function renderTabla(incidentes = []) {
  const tbody = document.getElementById("tbody-incidentes");
  document.getElementById("badge-muestra").textContent = `${incidentes.length} registros`;

  if (!incidentes.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="text-center text-muted py-3">Sin datos</td></tr>`;
    return;
  }

  // Ordenar por cluster_id para visual clarity
  const sorted = [...incidentes].sort((a, b) => a.cluster_id - b.cluster_id);

  tbody.innerHTML = sorted.map(inc => `
    <tr>
      <td>${badgeHTML(inc.zona_riesgo)}</td>
      <td>${inc.alcaldia ?? "—"}</td>
      <td style="max-width:180px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">
        ${inc.incidente ?? "—"}
      </td>
      <td>${String(inc.hora_num ?? "—").padStart(2, "0")}:00</td>
      <td>${inc.temperatura != null ? inc.temperatura + "°C" : "—"}</td>
      <td>${inc.precipitacion != null ? inc.precipitacion + " mm" : "—"}</td>
    </tr>`).join("");
}


// ════════════════════════════════════════════════════════════════════════════
// RENDER: MAPA LEAFLET (centroides + puntos de muestra)
// ════════════════════════════════════════════════════════════════════════════

function renderMapa(centroides = [], muestra = []) {
  // Inicializar mapa solo una vez
  if (!leafletMap) {
    leafletMap = L.map("map").setView([19.43, -99.13], 11);
    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "© OpenStreetMap · © CartoDB",
    }).addTo(leafletMap);
  } else {
    leafletMap.eachLayer(l => { if (!(l instanceof L.TileLayer)) leafletMap.removeLayer(l); });
  }

  // Puntos de muestra (pequeños, semitransparentes)
  muestra.forEach(inc => {
    const cfg = RIESGO_CONFIG[inc.zona_riesgo] ?? { color: "#546e7a" };
    L.circleMarker([inc.latitud, inc.longitud], {
      radius: 3, color: "transparent",
      fillColor: cfg.color, fillOpacity: 0.4,
    })
      .bindTooltip(`${inc.zona_riesgo} · ${inc.incidente ?? ""}`)
      .addTo(leafletMap);
  });

  // Centroides (marcadores grandes con popup)
  centroides.forEach(c => {
    const cfg = RIESGO_CONFIG[c.zona_riesgo] ?? { color: "#546e7a", icon: "⚪" };
    L.circleMarker([c.centroide_lat, c.centroide_lon], {
      radius: 14, color: "#fff", weight: 2,
      fillColor: cfg.color, fillOpacity: 0.9,
    })
      .bindPopup(`
        <b>${cfg.icon} ${c.zona_riesgo}</b><br/>
        ${c.total_incidentes.toLocaleString("es-MX")} incidentes<br/>
        ${c.incidente_frecuente}
      `)
      .addTo(leafletMap);
  });
}


// ════════════════════════════════════════════════════════════════════════════
// ACCIONES DEL USUARIO
// ════════════════════════════════════════════════════════════════════════════

async function ejecutarETL() {
  if (!confirm("¿Ejecutar el ETL? Este proceso puede tardar varios minutos.")) return;
  showLoader("Ejecutando ETL: leyendo CSVs y guardando en MongoDB…");
  try {
    const res = await apiFetch(`${API_BASE}/api/ejecutar-etl`, { method: "POST" });
    hideLoader();
    showAlert(res.mensaje, "success");
  } catch (e) {
    hideLoader();
    showAlert(`Error en ETL: ${e.message}`);
  }
}

async function entrenarModelo() {
  // Número de clústeres elegido por el usuario (2-8)
  const k = parseInt(document.getElementById("num-clusters").value, 10) || 3;

  if (!confirm(`¿Re-entrenar el modelo K-Means con ${k} agrupaciones?`)) return;
  showLoader(`Entrenando K-Means con ${k} clústeres…`);
  try {
    const res = await apiFetch(`${API_BASE}/api/entrenar-modelo?n_clusters=${k}`, { method: "POST" });
    hideLoader();
    showAlert(
      `Modelo entrenado con ${res.n_clusters} clústeres: ${res.clusters.map(c => c.zona_riesgo).join(", ")}`,
      "success",
    );
    await cargarResultados(); // actualizar visualización
  } catch (e) {
    hideLoader();
    showAlert(`Error en entrenamiento: ${e.message}`);
  }
}


// ════════════════════════════════════════════════════════════════════════════
// PREDICCIÓN POR ALCALDÍA
// ════════════════════════════════════════════════════════════════════════════

const NIVEL_CONFIG = {
  "Alto":  { badge: "badge-alto",  icon: "🔴" },
  "Medio": { badge: "badge-medio", icon: "🟡" },
  "Bajo":  { badge: "badge-bajo",  icon: "🟢" },
};

/** Carga la lista de alcaldías y puebla el <select>. */
async function cargarAlcaldias() {
  const sel = document.getElementById("sel-alcaldia");
  try {
    const { alcaldias } = await apiFetch(`${API_BASE}/api/alcaldias`);
    if (!alcaldias.length) {
      sel.innerHTML = `<option value="">Sin datos — ejecuta el ETL</option>`;
      return;
    }
    sel.innerHTML =
      `<option value="">Elige tu alcaldía…</option>` +
      alcaldias.map(a => `<option value="${a}">${a}</option>`).join("");
  } catch (e) {
    sel.innerHTML = `<option value="">No disponible (${e.message})</option>`;
  }
}

/** Consulta la probabilidad de incidente para la alcaldía seleccionada. */
async function predecirAlcaldia() {
  const alcaldia = document.getElementById("sel-alcaldia").value;
  const cont     = document.getElementById("prediccion-resultado");

  if (!alcaldia) {
    cont.innerHTML = `<p class="text-warning mb-0" style="font-size:13px;">Primero elige una alcaldía.</p>`;
    return;
  }

  cont.innerHTML = `<div class="spinner-border spinner-border-sm text-primary"></div>
                    <span class="ms-2 text-muted" style="font-size:13px;">Calculando…</span>`;

  try {
    const d   = await apiFetch(`${API_BASE}/api/prediccion?alcaldia=${encodeURIComponent(alcaldia)}`);
    const cfg = NIVEL_CONFIG[d.nivel_riesgo] ?? { badge: "badge-bajo", icon: "⚪" };
    const pct = (d.probabilidad_ajustada * 100).toFixed(1);

    // Ranking: más común arriba → menos común abajo
    const filas = d.ranking_incidentes.map((r, i) => `
      <tr>
        <td class="text-muted">${i + 1}</td>
        <td style="max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${r.incidente}</td>
        <td class="text-end">${r.total.toLocaleString("es-MX")}</td>
        <td class="text-end">${r.porcentaje}%</td>
      </tr>`).join("");

    cont.innerHTML = `
      <div class="d-flex align-items-center gap-3 flex-wrap mb-3">
        <div>
          <div class="stat-label">Probabilidad de incidente (ahora)</div>
          <div class="centroid-number" style="color:var(--blue);">${pct}%</div>
        </div>
        <span class="badge ${cfg.badge} rounded-pill px-3 py-2" style="font-size:14px;">
          ${cfg.icon} Riesgo ${d.nivel_riesgo}
        </span>
        <div class="ms-auto text-muted" style="font-size:12px;">
          <div><i class="bi bi-clock me-1"></i>Hora evaluada: ${String(d.hora_consultada).padStart(2, "0")}:00</div>
          <div><i class="bi bi-cloud-rain me-1"></i>Factor clima: ×${d.factor_clima}</div>
          <div><i class="bi bi-database me-1"></i>${d.total_incidentes_alcaldia.toLocaleString("es-MX")} incidentes históricos</div>
        </div>
      </div>

      <div class="row g-2 mb-3" style="font-size:12px;">
        <div class="col-6"><span class="text-muted">P. histórica global:</span> <strong>${(d.probabilidad_global * 100).toFixed(1)}%</strong></div>
        <div class="col-6"><span class="text-muted">P. en esta hora:</span> <strong>${(d.probabilidad_hora * 100).toFixed(1)}%</strong></div>
      </div>

      <div class="stat-label mb-1">Incidentes en ${d.alcaldia} — del más común al menos común</div>
      <div style="max-height:240px;overflow-y:auto;">
        <table class="table table-dark table-sm table-hover mb-0 align-middle">
          <thead class="sticky-top"><tr><th>#</th><th>Incidente</th><th class="text-end">Total</th><th class="text-end">%</th></tr></thead>
          <tbody>${filas}</tbody>
        </table>
      </div>`;
  } catch (e) {
    cont.innerHTML = `<p class="text-danger mb-0" style="font-size:13px;">No se pudo calcular: ${e.message}</p>`;
  }
}


// ════════════════════════════════════════════════════════════════════════════
// VISTA GENERAL — TOP INCIDENTES CDMX
// ════════════════════════════════════════════════════════════════════════════

async function cargarTopIncidentes() {
  const ol = document.getElementById("top-incidentes");
  ol.innerHTML = `<li class="text-muted">Cargando…</li>`;
  try {
    const top = await apiFetch(`${API_BASE}/api/top-incidentes?limite=3`);
    if (!top.length) {
      ol.innerHTML = `<li class="text-muted">Sin datos — ejecuta el ETL</li>`;
      return;
    }
    const medallas = ["🥇", "🥈", "🥉"];
    ol.innerHTML = top.map((t, i) => `
      <li class="mb-2">
        <span class="me-1">${medallas[i] ?? ""}</span>
        <strong>${t.incidente}</strong>
        <div class="text-muted" style="font-size:12px;">
          ${t.total.toLocaleString("es-MX")} incidentes · ${t.porcentaje}% del total CDMX
        </div>
      </li>`).join("");
  } catch (e) {
    ol.innerHTML = `<li class="text-danger" style="font-size:13px;">No disponible: ${e.message}</li>`;
  }
}


// ════════════════════════════════════════════════════════════════════════════
// INICIALIZACIÓN
// ════════════════════════════════════════════════════════════════════════════

(async () => {
  // Cargar todo en paralelo al arrancar la página
  await Promise.allSettled([
    cargarClima(),
    cargarResultados(),
    cargarAlcaldias(),
    cargarTopIncidentes(),
  ]);
})();
