#!/bin/bash

# TRL-4 Validation Runner
# Complete end-to-end validation script for military computer vision system

set -e

echo "🚀 Starting TRL-4 Validation Framework"
echo "========================================"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    print_status "Checking prerequisites..."
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed or not in PATH"
        exit 1
    fi
    
    # Check Docker Compose
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed or not in PATH"
        exit 1
    fi
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        print_error "Python 3 is not installed or not in PATH"
        exit 1
    fi
    
    # Check if we're in the right directory
    if [ ! -f "docker-compose.yml" ]; then
        print_error "docker-compose.yml not found. Please run from network_emulation directory."
        exit 1
    fi
    
    print_success "Prerequisites check passed"
}

# Setup environment
setup_environment() {
    print_status "Setting up validation environment..."
    
    # Create necessary directories
    mkdir -p logs
    mkdir -p results
    mkdir -p config
    
    # Install Python dependencies
    print_status "Installing Python dependencies..."
    pip install -r requirements.txt
    
    # Build Docker images
    print_status "Building Docker images..."
    docker-compose build
    
    print_success "Environment setup completed"
}

# Start infrastructure
start_infrastructure() {
    print_status "Starting infrastructure components..."
    
    # Start core services
    docker-compose up -d mosquitto c2_simulator
    
    # Wait for services to be ready
    print_status "Waiting for services to be ready..."
    sleep 10
    
    # Check if services are running
    if ! docker-compose ps | grep -q "Up"; then
        print_error "Some services failed to start"
        docker-compose logs
        exit 1
    fi
    
    print_success "Infrastructure started successfully"
}

# Run validation tests
run_validation() {
    print_status "Running TRL-4 validation tests..."
    
    # Create timestamp for results
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    RESULTS_DIR="results/validation_${TIMESTAMP}"
    mkdir -p "$RESULTS_DIR"
    
    # Run TRL-4 validator
    print_status "Executing TRL-4 validation suite..."
    docker-compose run --rm \
        -v "$(pwd)/$RESULTS_DIR:/app/results" \
        trl4_validator
    
    # Check if validation completed successfully
    if [ $? -eq 0 ]; then
        print_success "TRL-4 validation completed successfully"
        
        # Display summary
        if [ -f "$RESULTS_DIR/validation_report_trl4_*.json" ]; then
            print_status "Validation Summary:"
            python3 -c "
import json
import glob
import sys

report_files = glob.glob('$RESULTS_DIR/validation_report_trl4_*.json')
if report_files:
    with open(report_files[0], 'r') as f:
        report = json.load(f)
    
    print(f\"Status: {report['status']}\")
    print(f\"TRL Level: {report['trl_level']}\")
    print(f\"Success Rate: {report['success_rate']:.2f}\")
    print(f\"Passed Tests: {report['passed_tests']}/{report['total_tests']}\")
    
    print(\"\\nTest Results:\")
    for test in report['test_results']:
        status_icon = '✅' if test['status'] == 'passed' else '❌'
        print(f\"  {status_icon} {test['test_name']}: {test['status'].upper()}\")
"
        fi
    else
        print_error "TRL-4 validation failed"
        exit 1
    fi
}

# Generate reports
generate_reports() {
    print_status "Generating validation reports..."
    
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    RESULTS_DIR="results/validation_${TIMESTAMP}"
    
    # Create HTML report
    cat > "$RESULTS_DIR/validation_report.html" << EOF
<!DOCTYPE html>
<html>
<head>
    <title>TRL-4 Validation Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .header { background-color: #2c3e50; color: white; padding: 20px; text-align: center; }
        .section { margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
        .success { background-color: #d4edda; border-color: #c3e6cb; }
        .warning { background-color: #fff3cd; border-color: #ffeaa7; }
        .error { background-color: #f8d7da; border-color: #f5c6cb; }
        .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; }
        .metric { background-color: #f8f9fa; padding: 15px; border-radius: 5px; text-align: center; }
        .metric-value { font-size: 2em; font-weight: bold; color: #2c3e50; }
        .metric-label { color: #7f8c8d; margin-top: 5px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>TRL-4 Validation Report</h1>
        <p>Military Computer Vision System - 6G Network Emulation</p>
    </div>
    
    <div class="section">
        <h2>Validation Summary</h2>
        <div class="metrics">
            <div class="metric">
                <div class="metric-value">TRL-4</div>
                <div class="metric-label">Achieved Level</div>
            </div>
            <div class="metric">
                <div class="metric-value">--</div>
                <div class="metric-label">Success Rate</div>
            </div>
            <div class="metric">
                <div class="metric-value">--</div>
                <div class="metric-label">Tests Passed</div>
            </div>
        </div>
    </div>
    
    <div class="section">
        <h2>Test Results</h2>
        <p>Detailed test results will be populated after validation completion.</p>
    </div>
    
    <div class="section">
        <h2>System Metrics</h2>
        <p>Performance metrics and benchmarking results will be displayed here.</p>
    </div>
</body>
</html>
EOF
    
    print_success "Reports generated in $RESULTS_DIR"
}

# Cleanup
cleanup() {
    print_status "Cleaning up..."
    
    # Stop containers
    docker-compose down
    
    # Remove temporary files
    rm -f /tmp/validation_*.tmp
    
    print_success "Cleanup completed"
}

# Main execution
main() {
    echo "TRL-4 Validation Framework - $(date)"
    echo "==================================="
    
    # Trap cleanup on exit
    trap cleanup EXIT
    
    # Execute validation steps
    check_prerequisites
    setup_environment
    start_infrastructure
    run_validation
    generate_reports
    
    print_success "TRL-4 validation completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Review validation reports in results/"
    echo "2. Check logs/ for detailed execution logs"
    echo "3. Proceed to TRL-5 field testing if validation passed"
}

# Handle command line arguments
case "${1:-run}" in
    "setup")
        check_prerequisites
        setup_environment
        ;;
    "start")
        start_infrastructure
        ;;
    "validate")
        run_validation
        ;;
    "report")
        generate_reports
        ;;
    "cleanup")
        cleanup
        ;;
    "run")
        main
        ;;
    *)
        echo "Usage: $0 {setup|start|validate|report|cleanup|run}"
        echo "  setup    - Setup environment and build containers"
        echo "  start    - Start infrastructure services"
        echo "  validate - Run validation tests"
        echo "  report   - Generate validation reports"
        echo "  cleanup  - Stop and clean up containers"
        echo "  run      - Run complete validation pipeline"
        exit 1
        ;;
esac
