# TRL-4 Network Simulation and Validation Framework

Advanced 6G network emulation and TRL-4 validation framework for military computer vision systems with end-to-end integration testing.

## 🚀 Features

### 6G Network Emulation
- **Terahertz Band Simulation**: 100-300 GHz frequency bands
- **Ultra-Low Latency**: <1ms baseline latency with configurable jitter
- **Massive MIMO**: Up to 256 antenna elements with beamforming
- **High Bandwidth**: Up to 1 Tbps throughput capability
- **AI-Native Networking**: Adaptive modulation and optimization

### Network Condition Profiles
- **Optimal 6G**: 100 Gbps, 0.1ms latency, 0.1% packet loss
- **Battlefield Urban**: 50 Gbps, 0.5ms latency, 1% packet loss
- **Battlefield Rural**: 25 Gbps, 1.0ms latency, 2% packet loss
- **Jamming Attack**: 5 Gbps, 5.0ms latency, 10% packet loss
- **Electronic Warfare**: 1 Gbps, 10ms latency, 20% packet loss

### C2 Integration
- **REST API**: HTTP endpoints for detection and command processing
- **MQTT Broker**: Real-time pub/sub communication
- **WebSocket Support**: Live browser-based command interfaces
- **Message Routing**: Multi-UAV support with delivery guarantees

### TRL-4 Validation
- **Integration Testing**: End-to-end system integration validation
- **Performance Metrics**: Accuracy, FPS, latency, throughput measurement
- **Robustness Testing**: Noise tolerance, crash resistance, network stress
- **Reproducibility**: Consistent behavior verification across runs

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   UAV Node      │    │ Network Emulator│    │   C2 Node       │
│                 │    │                 │    │                 │
│ • CV Pipeline   │◄──►│ • 6G Conditions │◄──►│ • REST API      │
│ • Detection     │    │ • Traffic Ctrl  │    │ • MQTT Broker   │
│ • MQTT Client   │    │ • Monitoring    │    │ • WebSocket     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │ TRL-4 Validator│
                    │                 │
                    │ • Integration   │
                    │ • Performance   │
                    │ • Robustness    │
                    │ • Reproducibility│
                    └─────────────────┘
```

## 🛠️ Installation

### Prerequisites
- Docker Engine >= 20.10
- Docker Compose >= 2.0
- Python >= 3.11
- Git

### Quick Start

```bash
# Clone the repository
git clone <repository-url>
cd network_emulation

# Install Python dependencies
pip install -r requirements.txt

# Start the complete framework
docker-compose up -d

# Run TRL-4 validation
docker-compose run --rm trl4_validator
```

## 📊 Usage

### Network Emulation

```python
from network_emulation import NetworkEmulator6G, NetworkCondition

# Initialize emulator
emulator = NetworkEmulator6G()

# Create containers
uav_id = emulator.create_uav_container("uav_test")
c2_id = emulator.create_c2_container("c2_test")

# Apply battlefield conditions
emulator.apply_network_conditions(
    NetworkCondition.BATTLEFIELD_URBAN,
    "uav_test", "c2_test"
)

# Test transmission
result = emulator.simulate_6g_transmission("uav_test", "c2_test", 50.0)
print(f"Throughput: {result['throughput_mbps']:.2f} Mbps")
```

### C2 Integration

```python
from c2_simulator import C2Simulator

# Initialize C2 simulator
c2 = C2Simulator()
c2.start()

# Send detection
detection_data = {
    'object_class': 'military_tank',
    'confidence': 0.95,
    'threat_level': 'high',
    'uav_id': 'uav_001'
}

response = requests.post("http://localhost:8000/api/detection", json=detection_data)
print(f"Detection ID: {response.json()['detection_id']}")
```

### TRL-4 Validation

```python
from trl4_validator import TRL4Validator

# Run complete validation
validator = TRL4Validator()
report = validator.run_full_validation()

print(f"Validation Status: {report['status']}")
print(f"Success Rate: {report['success_rate']:.2f}")
print(f"TRL Level: {report['trl_level']}")
```

## 📈 Performance Metrics

### Validation Thresholds
- **Minimum Accuracy**: 80%
- **Minimum FPS**: 15
- **Maximum Latency**: 1000ms
- **Minimum Reproducibility**: 90%

### Test Results Example
```
Validation Status: passed
Success Rate: 0.88
Passed Tests: 7/8
TRL Level: TRL-4

Test Results:
- system_integration: PASSED (1.00 score)
- performance_evaluation: PASSED (85.2% accuracy, 18.5 FPS)
- robustness_evaluation: PASSED (0.82 overall robustness)
- reproducibility_evaluation: PASSED (0.94 reproducibility)
```

## 🔧 Configuration

### Network Configuration
```yaml
network_conditions:
  optimal_6g:
    bandwidth: 100.0  # Gbps
    latency: 0.1      # ms
    packet_loss: 0.001  # 0.1%
  
  battlefield_urban:
    bandwidth: 50.0
    latency: 0.5
    packet_loss: 0.01
```

### Validation Configuration
```yaml
validation:
  test_data_path: "DS2/test/images"
  num_test_images: 50
  robustness_tests: 10
  noise_levels: [0.0, 0.05, 0.1, 0.2]
  
  performance_thresholds:
    min_accuracy: 0.8
    min_fps: 15
    max_latency: 1000
    min_reproducibility: 0.9
```

## 📋 API Reference

### REST API Endpoints

#### System Status
```http
GET /api/status
```

#### Submit Detection
```http
POST /api/detection
Content-Type: application/json

{
  "object_class": "military_tank",
  "confidence": 0.95,
  "threat_level": "high",
  "uav_id": "uav_001",
  "bounding_box": {"x1": 100, "y1": 100, "x2": 200, "y2": 200}
}
```

#### Get Detections
```http
GET /api/detections?limit=100&threat_level=high
```

#### Update UAV Status
```http
POST /api/uav/status
Content-Type: application/json

{
  "uav_id": "uav_001",
  "position": {"lat": 40.7128, "lon": -74.0060, "alt": 1000},
  "battery_level": 85.0,
  "connection_status": "connected"
}
```

### MQTT Topics

#### UAV Status
```
military/uav/{uav_id}
```

#### Detection Results
```
military/detection/{uav_id}
```

#### Commands
```
military/command/{uav_id}
```

## 🧪 Testing

### Run All Tests
```bash
# Run complete test suite
python -m pytest tests/ -v

# Run TRL-4 validation specifically
python trl4_validator.py
```

### Individual Test Categories
```bash
# Integration tests
python -m pytest tests/test_integration.py -v

# Performance tests
python -m pytest tests/test_performance.py -v

# Robustness tests
python -m pytest tests/test_robustness.py -v

# Reproducibility tests
python -m pytest tests/test_reproducibility.py -v
```

## 📊 Monitoring

### Real-time Metrics
- Network throughput and latency
- Detection processing performance
- System resource utilization
- C2 communication status

### Logs and Reports
- Detailed validation reports (JSON)
- Performance benchmarking data
- Network condition logs
- Error tracking and diagnostics

## 🔒 Security Features

- Message authentication and encryption
- Access control mechanisms
- Secure MQTT communication
- API rate limiting
- Audit logging

## 📚 Documentation

- [Architecture Overview](docs/architecture.md)
- [API Documentation](docs/api.md)
- [Configuration Guide](docs/configuration.md)
- [Troubleshooting](docs/troubleshooting.md)

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Submit pull request

## 📄 License

This project is licensed under the Proprietary License - see the LICENSE file for details.

## 🎯 TRL-4 Compliance

This framework meets TRL-4 requirements:
- ✅ Functional prototype with integrated modules
- ✅ Laboratory validation with controlled conditions
- ✅ Quantitative metrics and baseline comparisons
- ✅ Reproducible results with stable code
- ✅ Minimum feedback loop demonstration
- ✅ Robustness testing with noisy data
- ✅ Complete technical documentation

---

**Built for advanced military computer vision systems with 6G network emulation and comprehensive TRL-4 validation.**
