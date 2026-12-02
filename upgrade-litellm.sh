#!/usr/bin/env bash
set -Eeuo pipefail

NEW_IMAGE="ghcr.io/berriai/litellm:v1.112.0"
OLD_CONTAINER="litellm"

echo "========== PREFLIGHT =========="

# Verify required configuration files
for f in .env config.yaml generated_models.yaml generated_router.yaml chatgpt-auth/auth.json; do
    if [[ ! -e "$f" ]]; then
        echo "ERROR: Required file missing: $f"
        exit 1
    fi
done

# Verify compose configuration
docker compose config -q

if ! docker compose config --images | grep -Fxq "$NEW_IMAGE"; then
    echo "ERROR: docker-compose.yml does not reference $NEW_IMAGE"
    exit 1
fi

# Verify new image exists
if ! docker image inspect "$NEW_IMAGE" >/dev/null 2>&1; then
    echo "ERROR: New image is not available locally."
    exit 1
fi

# Capture old image ID before replacing the container
OLD_IMAGE_ID="$(docker inspect -f '{{.Image}}' "$OLD_CONTAINER")"
NEW_IMAGE_ID="$(docker image inspect -f '{{.Id}}' "$NEW_IMAGE")"

echo "Old image ID: $OLD_IMAGE_ID"
echo "New image ID: $NEW_IMAGE_ID"

if [[ "$OLD_IMAGE_ID" == "$NEW_IMAGE_ID" ]]; then
    echo "ERROR: Old and new image IDs are identical. Aborting."
    exit 1
fi

echo
echo "========== RECREATE CONTAINER =========="

docker compose up -d --no-deps --force-recreate litellm

echo
echo "========== VERIFY NEW CONTAINER =========="

if [[ "$(docker inspect -f '{{.State.Running}}' "$OLD_CONTAINER")" != "true" ]]; then
    echo "ERROR: New container is not running. Old image retained."
    exit 1
fi

VERSION="$(docker exec "$OLD_CONTAINER" litellm --version 2>&1)"
echo "$VERSION"

if ! grep -q '1.112.0' <<< "$VERSION"; then
    echo "ERROR: Version verification failed. Old image retained."
    exit 1
fi

if [[ "$(docker inspect -f '{{.Image}}' "$OLD_CONTAINER")" != "$NEW_IMAGE_ID" ]]; then
    echo "ERROR: Container is not using the expected image. Old image retained."
    exit 1
fi

echo
echo "========== REMOVE OLD IMAGE =========="

# Remove every tag pointing to the old image, including rollback tag.
mapfile -t OLD_TAGS < <(
    docker image ls --no-trunc --format '{{.Repository}}:{{.Tag}} {{.ID}}' |
    awk -v id="$OLD_IMAGE_ID" '$2 == id {print $1}'
)

if ((${#OLD_TAGS[@]})); then
    for tag in "${OLD_TAGS[@]}"; do
        echo "Removing old image tag: $tag"
        docker image rm "$tag"
    done
else
    echo "No remaining tags found for old image."
fi

echo
echo "========== FINAL STATUS =========="

docker compose ps
echo
docker exec "$OLD_CONTAINER" litellm --version
echo
df -h /

echo
echo "SUCCESS: LiteLLM upgraded to v1.112.0"
