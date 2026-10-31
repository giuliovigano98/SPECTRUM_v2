#!/bin/bash
# Military HQ Docker Entrypoint Script
# Security-focused startup for military operations

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to log with timestamp
log() {
    echo "$(date '+%Y-%m-%d %H:%M:%S') [$$] $1"
}

log_info() {
    echo -e "${GREEN}$(date '+%Y-%m-%d %H:%M:%S') [INFO] $1${NC}"
}

log_warn() {
    echo -e "${YELLOW}$(date '+%Y-%m-%d %H:%M:%S') [WARN] $1${NC}"
}

log_error() {
    echo -e "${RED}$(date '+%Y-%m-%d %H:%M:%S') [ERROR] $1${NC}"
}

# Security checks
security_checks() {
    log_info "Performing security checks..."
    
    # Check if running as root (should not happen)
    if [ "$EUID" -eq 0 ]; then
        log_error "Container running as root - security risk!"
        exit 1
    fi
    
    # Verify SSL certificates exist
    if [ ! -f "/app/ssl_certs/server.crt" ] || [ ! -f "/app/ssl_certs/server.key" ]; then
        log_warn "SSL certificates not found - using HTTP only"
        export SSL_MODE="http"
    else
        log_info "SSL certificates found - enabling HTTPS"
        export SSL_MODE="https"
    fi
    
    # Check encryption key
    if [ -n "$PALANTIR_ENCRYPTION_KEY" ]; then
        log_info "Encryption key configured - data will be encrypted"
    else
        log_warn "No encryption key configured - data will be sent in clear text"
    fi
}

# Setup environment
setup_environment() {
    log_info "Setting up Military HQ environment..."
    
    # Set Python path
    export PYTHONPATH="/app:$PYTHONPATH"
    
    # Configure logging
    export LOG_LEVEL="${LOG_LEVEL:-INFO}"
    
    # Set default values if not provided
    export DASHBOARD_HOST="${DASHBOARD_HOST:-0.0.0.0}"
    export DASHBOARD_PORT="${DASHBOARD_PORT:-8050}"
    
    # Security configurations
    export PALANTIR_VERIFY_SSL="${PALANTIR_VERIFY_SSL:-true}"
    export PALANTIR_TIMEOUT="${PALANTIR_TIMEOUT:-30}"
    
    log_info "Environment setup completed"
}

# Health check function
health_check() {
    log_info "Performing health check..."
    
    # Check if Python application is running
    if pgrep -f "python.*military_hq_interface.py" > /dev/null; then
        echo "UP"
        return 0
    else
        echo "DOWN"
        return 1
    fi
}

# Start supervisor for process management
start_supervisor() {
    log_info "Starting supervisor for process management..."
    
    # Create supervisor configuration
    cat > /etc/supervisor/conf.d/military-hq.conf << EOF
[program:military-hq]
command=python military_hq_interface.py
directory=/app
user=military
autostart=true
autorestart=true
redirect_stderr=true
stdout_logfile=/app/logs/military-hq.log
stdout_logfile_maxbytes=10MB
stdout_logfile_backups=5
environment=PYTHONPATH="/app",PALANTIR_BASE_URL="%PALANTIR_BASE_URL%",PALANTIR_API_KEY="%PALANTIR_API_KEY%",PALANTIR_AUTH_METHOD="%PALANTIR_AUTH_METHOD%",PALANTIR_DATA_FORMAT="%PALANTIR_DATA_FORMAT%",PALANTIR_ENCRYPTION_KEY="%PALANTIR_ENCRYPTION_KEY%",DASHBOARD_HOST="%DASHBOARD_HOST%",DASHBOARD_PORT="%DASHBOARD_PORT%",LOG_LEVEL="%LOG_LEVEL%"

[program:health-check]
command=bash -c "while true; do sleep 30; curl -f http://localhost:8050/health || exit 1; done"
autostart=true
autorestart=true
redirect_stderr=true
stdout_logfile=/app/logs/health-check.log
EOF
    
    # Start supervisor
    exec /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
}

# Graceful shutdown
graceful_shutdown() {
    log_info "Received shutdown signal - performing graceful shutdown..."
    
    # Send SIGTERM to Python processes
    pkill -TERM -f "python.*military_hq_interface.py"
    
    # Wait for processes to stop
    sleep 5
    
    # Clean up temporary files
    rm -rf /app/tmp/*
    
    log_info "Graceful shutdown completed"
    exit 0
}

# Signal handlers
trap 'graceful_shutdown' SIGTERM SIGINT

# Main execution
main() {
    log_info "Starting Military HQ Dashboard..."
    
    # Perform security checks
    security_checks
    
    # Setup environment
    setup_environment
    
    # Create log directories
    mkdir -p /app/logs /app/data /app/tmp
    
    # Change to working directory
    cd /app
    
    # Start the application
    if [ "$1" = "health" ]; then
        health_check
    else
        start_supervisor
    fi
}

# Execute main function
main "$@"
