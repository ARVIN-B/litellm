#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "$0")"

AUTH_FILE="$PWD/chatgpt-auth/auth.json"
BACKUP_DIR="$HOME/.local/share/litellm-auth-backups"
BACKUP_FILE="$BACKUP_DIR/auth-$(date +%Y%m%d-%H%M%S).json"

mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"

echo "Stopping LiteLLM..."
docker compose stop litellm

# Backup current account
if [[ -f "$AUTH_FILE" ]]; then
    cp -p "$AUTH_FILE" "$BACKUP_FILE"
    chmod 600 "$BACKUP_FILE"
    rm -f "$AUTH_FILE"
    echo "Previous account backed up."
fi

echo
echo "Starting ChatGPT login..."
echo "Login using the NEW account in your browser."
echo

if docker compose run --rm --no-deps \
    --entrypoint python litellm -c \
    'from litellm.llms.chatgpt.authenticator import Authenticator; Authenticator().get_access_token(); print("\nLogin successful.")' \
    && [[ -s "$AUTH_FILE" ]]; then

    chmod 600 "$AUTH_FILE"
    docker compose up -d litellm

    echo
    echo "Account successfully switched!"
    echo "LiteLLM is running."

else
    echo
    echo "Login failed. Restoring previous account..."

    rm -f "$AUTH_FILE"

    if [[ -f "$BACKUP_FILE" ]]; then
        cp -p "$BACKUP_FILE" "$AUTH_FILE"
        chmod 600 "$AUTH_FILE"
    fi

    docker compose up -d litellm
    exit 1
fi