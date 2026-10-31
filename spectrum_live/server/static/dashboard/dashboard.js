// SPECTRUM Live — operator dashboard client.
// Consumes /ws/world (same feed the HUD goggles use) and renders the
// who / what / where picture: live map markers + entity list + stats.

const THREAT_COLORS = {
  low: "#1eff9b", medium: "#ffd11e", high: "#ff7a1e", critical: "#ff2e4d",
};

let map, markers = {};
let mapCentered = false;

function initMap() {
  map = L.map("map", { zoomControl: true, attributionControl: false })
         .setView([40.7128, -74.006], 18);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 22,
  }).addTo(map);
}

function renderMap(entities) {
  const seen = new Set();
  for (const e of entities) {
    if (e.lat == null || e.lon == null) continue;
    seen.add(e.entity_id);
    const color = THREAT_COLORS[e.threat_level] || "#1eff9b";
    if (!markers[e.entity_id]) {
      markers[e.entity_id] = L.circleMarker([e.lat, e.lon], {
        radius: e.is_person ? 8 : 6, color, fillColor: color, fillOpacity: 0.8, weight: 2,
      }).addTo(map);
    }
    markers[e.entity_id].setLatLng([e.lat, e.lon]);
    markers[e.entity_id].setStyle({ color, fillColor: color });
    markers[e.entity_id].bindTooltip(
      `${e.class_name} · ${(e.confidence * 100).toFixed(0)}% · ${e.threat_level}`,
      { direction: "top" });
    if (!mapCentered) { map.setView([e.lat, e.lon], 19); mapCentered = true; }
  }
  // remove stale markers
  for (const id of Object.keys(markers)) {
    if (!seen.has(id)) { map.removeLayer(markers[id]); delete markers[id]; }
  }
}

function renderList(entities) {
  const ul = document.getElementById("entity-list");
  // most threatening first
  const order = { critical: 0, high: 1, medium: 2, low: 3 };
  entities.sort((a, b) => (order[a.threat_level] - order[b.threat_level])
                          || b.confidence - a.confidence);
  ul.innerHTML = "";
  for (const e of entities) {
    const li = document.createElement("li");
    li.className = `entity ${e.threat_level}`;
    const rng = e.range_m != null ? `${e.range_m.toFixed(0)}m` : "--";
    const brg = e.bearing_deg != null ? `${e.bearing_deg.toFixed(0)}°` : "--";
    li.innerHTML = `
      <div class="row">
        <span class="cls">${e.class_name}${e.is_person ? ' <span class="person-tag">●PERSON</span>' : ''}</span>
        <span class="badge ${e.threat_level}">${e.threat_level}</span>
      </div>
      <div class="row meta">
        <span>${e.entity_id}</span>
        <span>${(e.confidence * 100).toFixed(0)}%</span>
      </div>
      <div class="row meta"><span>rng ${rng} · brg ${brg}</span>
        <span>${e.thermal_signature != null ? '🌡 ' + e.thermal_signature : ''}</span></div>`;
    ul.appendChild(li);
  }
}

function renderStats(stats, state) {
  document.getElementById("stat-total").textContent = stats.total_entities ?? 0;
  document.getElementById("stat-people").textContent = stats.person_count ?? 0;
  document.getElementById("stat-threat").textContent = stats.high_threat_count ?? 0;
  document.getElementById("fps").textContent = `${stats.fps ?? 0} FPS`;
  document.getElementById("pipeline-state").textContent = state || "--";
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/world`);
  const dot = document.getElementById("conn-dot");
  ws.onopen = () => dot.classList.add("ok");
  ws.onclose = () => { dot.classList.remove("ok"); setTimeout(connect, 2000); };
  ws.onmessage = (ev) => {
    const data = JSON.parse(ev.data);
    renderStats(data.stats || {}, data.pipeline_state);
    renderMap(data.entities || []);
    renderList(data.entities || []);
  };
}

fetch("/api/status").then(r => r.json()).then(s => {
  document.getElementById("source").textContent = "source: " + (s.config?.source || "--");
}).catch(() => {});

initMap();
connect();
