#!/usr/bin/env bash

set -e

# Check if a command exists
has_cmd() {
  command -v "$1" >/dev/null 2>&1
}

# Ensure uv is installed
ensure_uv() {
  if has_cmd uv; then
    echo "✅ uv is already installed."
  else
    echo "🔍 uv not found. Attempting to install..."
    if has_cmd pipx; then
      echo "➡ Installing uv via pipx..."
      pipx install uv
    elif has_cmd pip; then
      echo "➡ Installing uv via pip (user)..."
      pip install --user uv
    else
      echo "❌ Error: Neither pipx nor pip is available to install uv."
      exit 1
    fi

    if ! has_cmd uv; then
      echo "❌ Failed to install uv."
      exit 1
    fi

    echo "✅ uv installed successfully."
  fi
}

# Check for a zip tool
check_zip_tool() {
  if has_cmd zip || has_cmd 7z || has_cmd tar; then
    echo "✅ A zip tool is available."
  else
    echo "❌ No zip tool found. Please install one of: zip, 7z, tar."
    exit 1
  fi
}

# Build step: ensure dependencies are locked and installed
build() {
  echo "🚀 Running build step: uv sync --frozen"
  uv sync --frozen
  echo "✅ Build complete."
}

# Run
run() {
  echo "🏃 Running robust-jssp simulation..."
  uv run robust-jssp \
    --instances ft10 \
    --instances la01 \
    --instances la02 \
    --instances la10 \
    --instances la20 \
    --limit=1000 \
    --n-simulations=500 \
    --rho-lower=-0.1 \
    --rho-upper=2 \
    --cut-off=0.1 \
    --alpha=0.95
  echo "✅ Simulation complete."
}

# Package results
package() {
  echo "📦 Packaging results into results.zip..."
  if [ "$ZIP_CMD" = "zip" ]; then
    zip -r results.zip saved_schedules models logs figures robust_schedule* schedule*
  elif [ "$ZIP_CMD" = "7z" ]; then
    7z a results.zip saved_schedules models logs figures robust_schedule* schedule*
  elif [ "$ZIP_CMD" = "tar" ]; then
    tar -czf results.tar.gz saved_schedules models logs figures robust_schedule* schedule*
    echo "📦 Created results.tar.gz instead of .zip (tar used)."
    return
  fi
  echo "✅ Packaging complete: results.zip"
}

### MAIN SCRIPT ###
ensure_uv
check_zip_tool
build
run
package

