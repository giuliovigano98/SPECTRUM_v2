#!/bin/bash
# Real Foundry Integration Runner

echo "🚀 Starting Real Military System with Palantir Foundry"

# Set credentials (REPLACE WITH YOUR REAL VALUES)
export FOUNDRY_URL="https://giuliosmvigano.euw-3.palantirfoundry.co.uk"
: "${FOUNDRY_API_KEY:?set FOUNDRY_API_KEY in the environment}"

# Go to integration directory
cd "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1 copy/palantir_integration"

# Run the real system
echo "🔗 Connecting to: $FOUNDRY_URL"
echo "📡 Starting real integration..."
python3 palantir_http_client.py
