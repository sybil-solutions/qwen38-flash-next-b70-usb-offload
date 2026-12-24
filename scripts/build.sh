#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${1:-${MODEL_DIR:-$HOME/models/qwen38fn}}"
SDK="${SDK:-/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk}"
cd "$ROOT"

echo "[1/4] Building libb70native.dylib (Chestnut ASM2464 USB4 -> Intel Arc Pro B70 bare-metal driver)..."
clang -O3 -mcpu=apple-m4 -shared -fPIC -isysroot "$SDK" b70_native.c -o libb70native.dylib

echo "[2/4] Building libexl3metal_k4.dylib (Apple M4 Metal EXL3 K=4 cold-expert tier)..."
clang++ -std=c++17 -O3 -mcpu=apple-m4 -ObjC++ -shared -fPIC -isysroot "$SDK" \
  exl3_metal_k4.mm -framework Metal -framework Foundation -o libexl3metal_k4.dylib

echo "[3/4] Building libqwen38.dylib (3-tier B70 + M4 Metal/BF16-SME + NVMe engine)..."
clang++ -std=c++17 -O3 -mcpu=apple-m4 -shared -fPIC -isysroot "$SDK" -DACCELERATE_NEW_LAPACK \
  qwen38_engine.cpp -L. -lb70native -lexl3metal_k4 -framework Accelerate \
  -Wl,-rpath,@loader_path -o libqwen38.dylib

echo "[4/4] Building qwen38_manifest.bin for $MODEL_DIR..."
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" build_manifest.py --model-dir "$MODEL_DIR" --b70-dir "$ROOT"
echo "BUILD_COMPLETE: $ROOT"
