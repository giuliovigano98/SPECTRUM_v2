#!/bin/bash
# Real Foundry Integration Runner

echo "🚀 Starting Real Military System with Palantir Foundry"

# Set credentials (REPLACE WITH YOUR REAL VALUES)
export FOUNDRY_URL="https://giuliosmvigano.euw-3.palantirfoundry.co.uk"
export FOUNDRY_API_KEY="eyJwbG50ciI6IjZZbFhkWVA3UFBlS2RDbmwvY0RrWUE9PSIsImFsZyI6IkVTMjU2In0.eyJqdGkiOiJvSFY0SDdsVVQvZW1jVEUyTWtaRUNBPT0iLCJzdWIiOiJoSkV4enZveVNkZXUrM0Voc01mRGRRPT0iLCJleHAiOjE3NzU5NDQ3OTksIm9yZyI6Ik11eWZ3RTd1U1p5RnZROENVd0xUSWc9PSJ9.q-DlzY_ZOt6CouUiHG6hhUbykzKzaKYCoFBk_wWBYr2RtzKWgeVOBU-ClIG4WjL_A39OEx-FYrXCJjFu8D9jqA"

# Go to integration directory
cd "/Users/giuliovigano/Desktop/1-Giulio/Conference/NEW/1 copy/palantir_integration"

# Run the real system
echo "🔗 Connecting to: $FOUNDRY_URL"
echo "📡 Starting real integration..."
python3 palantir_http_client.py
