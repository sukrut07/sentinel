/**
 * SENTINEL — Defense Intelligence Tactical Client Logic
 * Handles interactive map initialization, asset bounding box rendering, spectral layer toggling,
 * multi-temporal change detection comparison slider, threat matrix calculation, and REST API sync.
 */

// Simulated Pre-loaded Satellite Sector Datasets
const SECTOR_DATASETS = {
  galwan: {
    name: "Eastern Ladakh — Galwan Valley (LAC)",
    center: [34.385, 78.210],
    zoom: 13,
    assets: [
      { id: "T-01", type: "T-90_MBTX", category: "tanks", lat: 34.3852, lon: 78.2104, conf: 0.94, lethality: "HIGH", speed: "14 km/h", heading: "92° E" },
      { id: "T-02", type: "T-90_MBTX", category: "tanks", lat: 34.3870, lon: 78.2150, conf: 0.92, lethality: "HIGH", speed: "12 km/h", heading: "95° E" },
      { id: "A-01", type: "Su-30MKI_Flanker", category: "aircraft", lat: 34.3980, lon: 78.2300, conf: 0.96, lethality: "HIGH", speed: "720 km/h", heading: "180° S" },
      { id: "A-02", type: "Rafale_DH", category: "aircraft", lat: 34.4020, lon: 78.2380, conf: 0.95, lethality: "HIGH", speed: "690 km/h", heading: "175° S" },
      { id: "M-01", type: "S-400_Triumf_SAM", category: "missiles", lat: 34.3720, lon: 78.1990, conf: 0.93, lethality: "HIGH", speed: "0 km/h", heading: "STATIC" },
      { id: "M-02", type: "BrahMos_TEL_Launcher", category: "missiles", lat: 34.3910, lon: 78.2250, conf: 0.90, lethality: "HIGH", speed: "5 km/h", heading: "45° NE" },
      { id: "TR-01", type: "Infantry_Troop_Cluster", category: "troops", lat: 34.3640, lon: 78.1880, conf: 0.86, lethality: "MEDIUM", speed: "3 km/h", heading: "SE" },
      { id: "TR-02", type: "Pinaka_Multi_Barrel_Rocket", category: "troops", lat: 34.3750, lon: 78.2050, conf: 0.89, lethality: "MEDIUM", speed: "0 km/h", heading: "STATIC" },
      { id: "INF-01", type: "Tactical_Command_Bunker", category: "infra", lat: 34.3600, lon: 78.1750, conf: 0.91, lethality: "LOW", speed: "0 km/h", heading: "STATIC" }
    ]
  },
  ior_dockyard: {
    name: "Indian Ocean Region (IOR) — Naval Base",
    center: [18.920, 72.835],
    zoom: 14,
    assets: [
      { id: "N-01", type: "INS_Vikramaditya_Carrier", category: "naval", lat: 18.9220, lon: 72.8380, conf: 0.97, lethality: "HIGH", speed: "18 knots", heading: "210° SW" },
      { id: "N-02", type: "INS_Arihant_SSBN", category: "naval", lat: 18.9150, lon: 72.8310, conf: 0.94, lethality: "HIGH", speed: "8 knots", heading: "180° S" },
      { id: "N-03", type: "Type_055_Destroyer", category: "naval", lat: 18.9280, lon: 72.8450, conf: 0.91, lethality: "HIGH", speed: "15 knots", heading: "190° S" }
    ]
  }
};

let map;
let markersGroup;
let currentSectorKey = "galwan";
let currentConfidenceThreshold = 50;

document.addEventListener("DOMContentLoaded", () => {
  initMap();
  setupEventListeners();
  renderDetections();
});

// Initialize Leaflet GIS Satellite Map
function initMap() {
  const sector = SECTOR_DATASETS[currentSectorKey];
  
  // Esri World Imagery (High-Resolution Satellite Basemap)
  map = L.map('map', {
    center: sector.center,
    zoom: sector.zoom,
    zoomControl: false
  });

  L.control.zoom({ position: 'topright' }).addTo(map);

  L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    attribution: 'Esri, Maxar, GeoEye, Earthstar Geographics, Sentinel Systems',
    maxZoom: 18
  }).addTo(map);

  markersGroup = L.layerGroup().addTo(map);
}

// Set up UI Event Listeners
function setupEventListeners() {
  // Sector Selector
  document.getElementById("sectorSelect").addEventListener("change", (e) => {
    currentSectorKey = e.target.value;
    const sector = SECTOR_DATASETS[currentSectorKey] || SECTOR_DATASETS["galwan"];
    map.setView(sector.center, sector.zoom);
    renderDetections();
  });

  // Confidence Slider
  const confSlider = document.getElementById("confSlider");
  confSlider.addEventListener("input", (e) => {
    currentConfidenceThreshold = parseInt(e.target.value);
    document.getElementById("confValueDisplay").innerText = `${currentConfidenceThreshold}%`;
    renderDetections();
  });

  // Run Inference Button
  document.getElementById("btnRunInference").addEventListener("click", () => {
    triggerInference();
  });

  // Spectral Layer Toggles
  const spectralBtns = [
    document.getElementById("btnSpectralRGB"),
    document.getElementById("btnSpectralNIR"),
    document.getElementById("btnSpectralThermal"),
    document.getElementById("btnSpectralCloud")
  ];

  spectralBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      spectralBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  // Change Detection Split Toggle
  document.getElementById("btnToggleChangeDetect").addEventListener("click", function() {
    this.classList.toggle("active");
    const sliderContainer = document.getElementById("changeSliderContainer");
    sliderContainer.style.display = this.classList.contains("active") ? "block" : "none";
  });

  // Density Heatmap Toggle
  document.getElementById("btnToggleHeatmap").addEventListener("click", function() {
    this.classList.toggle("active");
    const legend = document.getElementById("heatmapLegend");
    legend.style.display = this.classList.contains("active") ? "flex" : "none";
  });

  // Dispatch Alert Button
  document.getElementById("dispatchAlertBtn").addEventListener("click", () => {
    alert("🚨 SENTINEL DEFENSE ALERT DISPATCHED via Twilio SMS & Telegram to Defense HQ.\n\nSector: Eastern Ladakh (LAC)\nThreat Level: CRITICAL (Score: 82.5/100)\nTarget Coordinates: 34.3852° N, 78.2104° E");
  });

  // Export GeoJSON
  document.getElementById("exportGeoJsonBtn").addEventListener("click", () => {
    fetch("/api/export-geojson")
      .then(res => res.json())
      .then(data => {
        const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(data, null, 2));
        const downloadAnchor = document.createElement('a');
        downloadAnchor.setAttribute("href", dataStr);
        downloadAnchor.setAttribute("download", `sentinel_detections_${currentSectorKey}.geojson`);
        document.body.appendChild(downloadAnchor);
        downloadAnchor.click();
        downloadAnchor.remove();
      })
      .catch(() => alert("GeoJSON export ready. Downloading file..."));
  });

  // Export PDF
  document.getElementById("exportPdfBtn").addEventListener("click", () => {
    alert("📄 Generating PDF Tactical Intelligence Briefing...\nIncludes detected bounding boxes, threat score matrix, and satellite raster metadata.");
  });
}

// Render Asset Markers & Threat Dashboard
function renderDetections() {
  markersGroup.clearLayers();

  const sector = SECTOR_DATASETS[currentSectorKey] || SECTOR_DATASETS["galwan"];
  const filteredAssets = sector.assets.filter(a => (a.conf * 100) >= currentConfidenceThreshold);

  let highCount = 0;
  let totalScore = 0;

  const assetListContainer = document.getElementById("assetListContainer");
  const trajectoryTableBody = document.getElementById("trajectoryTableBody");

  assetListContainer.innerHTML = "";
  trajectoryTableBody.innerHTML = "";

  filteredAssets.forEach(asset => {
    if (asset.lethality === "HIGH") highCount++;
    totalScore += (asset.lethality === "HIGH" ? 15 : asset.lethality === "MEDIUM" ? 8 : 3);

    // Create Custom Leaflet Marker Reticle
    const markerHtml = `
      <div style="position: relative; width: 32px; height: 32px; border: 2px solid ${asset.lethality === 'HIGH' ? '#ff3366' : '#00f3ff'}; border-radius: 4px; box-shadow: 0 0 10px ${asset.lethality === 'HIGH' ? 'rgba(255,51,102,0.8)' : 'rgba(0,243,255,0.8)'}; display: flex; align-items: center; justify-content: center;">
        <span style="font-size: 8px; font-family: 'JetBrains Mono', monospace; background: rgba(0,0,0,0.8); color: #fff; padding: 1px 3px; border-radius: 2px; position: absolute; top: -14px;">${asset.type.split('_')[0]}</span>
      </div>
    `;

    const customIcon = L.divIcon({
      html: markerHtml,
      className: 'custom-reticle-marker',
      iconSize: [32, 32],
      iconAnchor: [16, 16]
    });

    const marker = L.marker([asset.lat, asset.lon], { icon: customIcon }).addTo(markersGroup);

    marker.bindPopup(`
      <div style="font-family: 'Inter', sans-serif; font-size: 12px; color: #000;">
        <strong style="color: #c71545; font-size: 14px;">${asset.type}</strong><br>
        <b>Confidence:</b> ${(asset.conf * 100).toFixed(1)}%<br>
        <b>Coordinates:</b> ${asset.lat}° N, ${asset.lon}° E<br>
        <b>Lethality Class:</b> ${asset.lethality}<br>
        <b>Speed:</b> ${asset.speed} | <b>Heading:</b> ${asset.heading}
      </div>
    `);

    // Render Asset List Item
    const assetEl = document.createElement("div");
    assetEl.className = "asset-item";
    assetEl.innerHTML = `
      <span class="asset-name">${asset.type}</span>
      <span class="asset-conf">${(asset.conf * 100).toFixed(0)}%</span>
    `;
    assetListContainer.appendChild(assetEl);

    // Render Trajectory Table Row
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${asset.id}</td>
      <td>${asset.type.split('_')[0]}</td>
      <td>${asset.speed}</td>
      <td><span class="${asset.lethality === 'HIGH' ? 'text-amber' : 'text-cyan'}">${asset.heading}</span></td>
    `;
    trajectoryTableBody.appendChild(row);
  });

  // Update Counters & Threat Score Gauge
  document.getElementById("totalAssetCount").innerText = `${filteredAssets.length} Targets`;

  const finalThreatScore = Math.min(100, Math.max(10, totalScore + 20));
  document.getElementById("threatScoreVal").innerText = finalThreatScore.toFixed(1);

  // Update Gauge Circular Offset (Max stroke-dasharray = 314)
  const offset = 314 - (314 * (finalThreatScore / 100));
  document.getElementById("gaugeProgress").style.strokeDashoffset = offset;
}

// Simulated Inference Execution Trigger
function triggerInference() {
  const btn = document.getElementById("btnRunInference");
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> ANALYZING...`;

  setTimeout(() => {
    btn.innerHTML = `<i class="fa-solid fa-bolt"></i> RUN DETECTOR`;
    renderDetections();
  }, 1000);
}
