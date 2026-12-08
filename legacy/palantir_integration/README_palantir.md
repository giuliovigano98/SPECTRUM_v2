# Palantir AIP Integration for Military Computer Vision System

Integrazione completa tra il sistema di computer vision militare e Palantir Artificial Intelligence Platform (AIP) per operazioni tattiche avanzate.

## 🎯 **Panoramica del Sistema**

Il sistema fornisce un'integrazione completa tra:
- **Sistema di Computer Vision Militare**: Rilevamento oggetti in tempo reale da UAV
- **Palantir AIP**: Piattaforma di intelligence per analisi e visualizzazione
- **Interfaccia HQ Militare**: Dashboard tattico per comandanti e analisti

## 🚀 **Caratteristiche Principali**

### 🔒 **Sicurezza Militare**
- **Crittografia AES-256** per dati sensibili
- **Autenticazione Flessibile**: API keys, certificati militari, OAuth 2.0, CAC/PIV
- **Connessioni Sicure**: TLS mutuo con verifica certificati
- **Gestione Chiavi**: Rotazione automatica e storage sicuro

### 📡 **Streaming Real-time**
- **WebSocket Connection** per aggiornamenti immediati
- **Accodamento Messaggi** per affidabilità
- **Fallback Batch** per problemi di connettività
- **Low Latency** (<100ms) per operazioni tattiche

### 🗺️ **Mappatura Tattica**
- **Mappe Interattive** con layer multipli
- **Filtri Dinamici** per livello minaccia
- **Visualizzazione UAV** e asset militari
- **Aree Operative** con classificazione NATO

### 📊 **Dashboard Avanzato**
- **Statistiche in Tempo Reale** dei rilevamenti
- **Distribuzione Minacce** per analisi rapida
- **Alert Immediati** per minacce alte/critiche
- **Storico Dati** per analisi post-missione

## 📋 **Formati Dati Supportati**

### 🌍 **GeoJSON**
```json
{
  "type": "Feature",
  "geometry": {
    "type": "Point",
    "coordinates": [lon, lat]
  },
  "properties": {
    "detection_id": "uuid",
    "object_class": "military_tank",
    "confidence": 0.95,
    "threat_level": "high"
  }
}
```

### 🎖️ **NATO STANAG**
```json
{
  "message_type": "DETECTION_REPORT",
  "classification": "military_tank",
  "confidence_level": 0.95,
  "threat_assessment": "high",
  "spatial_data": {
    "bounding_box": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}
  },
  "format_version": "STANAG_4586"
}
```

### 🔐 **Palantir Foundation**
```json
{
  "type": "military_detection",
  "source": {
    "platform": "UAV-001",
    "system": "computer_vision_pipeline"
  },
  "detection": {
    "object_class": "military_tank",
    "confidence": 0.95,
    "threat_level": "high"
  },
  "security_classification": "NATO_SECRET"
}
```

## 🛠️ **Installazione e Configurazione**

### Prerequisiti
```bash
# Installa dipendenze
pip install -r requirements_palantir.txt

# Installa librerie militari (se disponibili)
pip install military-crypto nato-comms palantir-sdk
```

### Configurazione Base
```python
from palantir_aip_client import PalantirAIPClient, PalantirConfig, AuthMethod, DataFormat

# Configurazione Palantir AIP
config = PalantirConfig(
    base_url="https://palantir-military.example.com",
    auth_method=AuthMethod.API_KEY,  # o CERTIFICATE, MILITARY_CAC
    credentials={"api_key": "your-military-api-key"},
    data_format=DataFormat.GEOJSON,  # o NATO_STANAG, PALANTIR_FOUNDATION
    encryption_key="your-32-byte-encryption-key",
    verify_ssl=True
)

# Crea client
client = PalantirAIPClient(config)
```

## 🎮 **Uso del Sistema**

### 1. **Avvio Sistema HQ Militare**
```python
from military_hq_interface import MilitaryHQInterface

# Crea interfaccia HQ
hq_interface = MilitaryHQInterface(palantir_config)

# Inizializza e connetti a Palantir
await hq_interface.initialize()

# Avvia dashboard tattico
hq_interface.run_dashboard(host='0.0.0.0', port=8050)
```

### 2. **Invio Dati Rilevamento**
```python
# Rilevamento esempio
detection = DetectionResult(
    detection_id="uuid-123",
    timestamp=datetime.now(),
    uav_id="UAV-001",
    object_class="military_tank",
    confidence=0.95,
    threat_level="high",
    position={"lat": 40.7128, "lon": -74.0060}
)

# Invia a Palantir
success = await client.send_detection(detection)
```

### 3. **Streaming Real-time**
```python
# Avvia streaming real-time
await client.start_realtime_stream(
    callback=lambda msg: print(f"Ricevuto: {msg}")
)

# Stream rilevamenti continui
for detection in live_detections:
    await client.stream_detection(detection)
```

## 🖥️ **Dashboard HQ Militare**

Il sistema fornisce un'interfaccia web completa per:

### **Mappa Tattica Interattiva**
- **Layer Detections**: Mostra tutti i rilevamenti con codice colore per minaccia
- **Positioni UAV**: Tracciamento tempo reale dei velivoli
- **Aree Operative**: Definizione zone con classificazione NATO
- **Intelligence Data**: Overlay informazioni intelligence da Palantir

### **Pannello Controllo**
- **Filtri Minaccia**: Tutte/Alta/Media/Bassa minaccia
- **Range Temporale**: Ultima ora/6 ore/24 ore/ultima settimana
- **Layer Visualizzazione**: Toggle per diversi tipi di dati
- **Aggiornamenti Automatici**: Refresh ogni 5 secondi

### **Statistiche e Alert**
- **Distribuzione Minacce**: Grafico barre per livello minaccia
- **Classi Più Comuni**: Top 5 oggetti rilevati
- **Alert Recenti**: Lista ultimi 10 allerte ad alta priorità
- **Metriche Performance**: FPS, latenza, accuratezza

## 🔐 **Sicurezza e Conformità**

### **Crittografia End-to-End**
- AES-256 per dati in transito
- Chiavi derivate da PBKDF2 con salt random
- Integrità dati con HMAC-SHA256
- Supporto certificati militari CAC/PIV

### **Autenticazione Multipla**
- **API Keys**: Per sviluppo e testing
- **Certificati X.509**: Per produzione militare
- **Military CAC/PIV**: Smart card militari
- **OAuth 2.0**: Per integrazioni enterprise
- **SAML 2.0**: Per federated identity

### **Conformità NATO**
- **Formati STANAG**: Supporto standard comunicazione NATO
- **Classificazione Sicurezza**: NATO_SECRET/CONFIDENTIAL/etc.
- **Protocolli Comunicazione**: Link 16, STANAG 4606
- **Interoperabilità**: Con altri sistemi militari

## 📈 **Monitoraggio e Performance**

### **Metriche Chiave**
- **Latenza End-to-End**: <100ms per operazioni tattiche
- **Throughput**: >100 rilevamenti/secondo
- **Affidabilità**: 99.9% uptime
- **Sicurezza**: Zero incidenti sicurezza

### **Logging e Audit**
- **Eventi Sicurezza**: Tutti gli accessi e autenticazioni
- **Performance Metrics**: Latenza, throughput, errori
- **Audit Trail**: Tracciamento completo operazioni
- **Compliance Reporting**: Report conformità NATO

## 🚀 **Deployment**

### **On-Premises (Militare)**
```bash
# Docker container per deployment sicuro
docker build -t military-hq-palantir .
docker run -d \
  --name military-hq \
  -p 8050:8050 \
  -v /config/military:/app/config \
  --security-opt no-new-privileges:true \
  military-hq-palantir
```

### **Cloud AIP Integration**
```bash
# Variabili ambiente
export PALANTIR_BASE_URL="https://palantir-military.cloud"
export PALANTIR_API_KEY="your-cloud-api-key"
export PALANTIR_ENCRYPTION_KEY="your-encryption-key"

# Avvio servizio
python military_hq_interface.py
```

## 🔧 **Troubleshooting**

### **Problemi Comuni**
1. **Autenticazione Fallita**
   - Verifica credenziali API key
   - Controlla validità certificati
   - Conferma connettività rete Palantir

2. **Streaming Non Funziona**
   - Verifica firewall porte WebSocket
   - Controlla configurazione SSL/TLS
   - Testa connessione con telnet/wscat

3. **Dashboard Non Carica**
   - Controlla dipendenze Dash/Plotly
   - Verifica porta 8050 disponibile
   - Controlla log errori browser

### **Debug Mode**
```python
# Abilita logging dettagliato
import logging
logging.basicConfig(level=logging.DEBUG)

# Test connessione Palantir
client = PalantirAIPClient(config)
success = await client.authenticate()
print(f"Auth result: {success}")
```

## 📞 **Supporto e Manutenzione**

### **Documentazione**
- **API Reference**: `docs/api_reference.md`
- **Guida Sicurezza**: `docs/security_guide.md`
- **Troubleshooting**: `docs/troubleshooting.md`

### **Contatto Supporto**
- **Help Desk Militare**: support@military-hq.example
- **Emergenze Operative**: +39-06-1234-5678
- **Report Bug**: GitHub Issues o canale sicuro militare

---

**Sistema completo per integrazione militare con Palantir AIP, progettato per operazioni tattiche avanzate con sicurezza massima e conformità NATO.**
