#!/usr/bin/env bash
# All newly downloaded build tooling and sources live in this project's build/.
# Run in a normal local terminal with network access. No model upload/download.
set -euo pipefail
THREADED="${1:-}"
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
VENDOR="$ROOT/build/vendor"
mkdir -p "$VENDOR"
SDK_VERSION=4.0.23
SDK_COMMIT=c0bb220cb6e6f4e0fabb6f6db9efd53390ef5e56
NEUTTS_COMMIT=508ae30ef672c0c523365d1671fbbd29851ada4d
NEUTTS_TAG=v2.0.1
existing="$HOME/code/JackOBSIDIAN/.obsidian/plugins/neutts-reader/runtime/macos-arm64"
export NEUTTS_DATA="${NEUTTS_DATA:-$existing/neutts-data}"
export NEUTTS_VOICES="${NEUTTS_VOICES:-$existing/voices}"
export NEUTTS_LICENSES="${NEUTTS_LICENSES:-$existing/licenses}"
if [ ! -f "$NEUTTS_DATA/zh_g2p.bin" ] || [ ! -f "$NEUTTS_VOICES/mei.mtv" ] || [ ! -f "$NEUTTS_VOICES/voices.json" ] || [ ! -d "$NEUTTS_LICENSES" ]; then
  echo "缺少授权的中文 G2P、Mei 音色或许可文件。请设置 NEUTTS_DATA、NEUTTS_VOICES、NEUTTS_LICENSES。" >&2
  exit 1
fi
for tool in git cmake curl node; do
  command -v "$tool" >/dev/null || { echo "缺少 $tool 请先安装" >&2; exit 1; }
done
# Explicit local path or official tagged checkout. Never silently use moving main.
if [ -z "${NEUTTS_SOURCE:-}" ]; then
  export NEUTTS_SOURCE="$VENDOR/neutts-$NEUTTS_TAG"
  if [ ! -d "$NEUTTS_SOURCE/.git" ]; then
    echo "== 获取官方 NeuTTS $NEUTTS_TAG 源码（不下载模型权重）"
    git clone --depth 1 --branch "$NEUTTS_TAG" https://github.com/neuphonic/neutts.git "$NEUTTS_SOURCE"
  fi
  if [ "$(git -C "$NEUTTS_SOURCE" rev-parse HEAD)" != "$NEUTTS_COMMIT" ]; then
    echo "源码不是固定的官方 v2.0.1 提交，停止。" >&2
    exit 1
  fi
  # CMake can download the pinned ggml archive and check its SHA-256.
fi
if [ "$(cat "$NEUTTS_SOURCE/runtime/VERSION")" != "2.0.1" ]; then
  echo "官方运行库版本必须为 2.0.1" >&2
  exit 1
fi
# Use a user's already-installed emcc when available; otherwise bootstrap a pinned
# SDK locally, not Homebrew or any dependency outside the project.
if ! command -v emcc >/dev/null || ! command -v emcmake >/dev/null; then
  SDK="$VENDOR/emsdk-$SDK_VERSION"
  if [ ! -d "$SDK/.git" ]; then
    echo "== 安装项目内 Emscripten ${SDK_VERSION}（第一次下载可能较慢）"
    git clone --depth 1 --branch "$SDK_VERSION" https://github.com/emscripten-core/emsdk.git "$SDK"
  fi
  if [ "$(git -C "$SDK" rev-parse HEAD)" != "$SDK_COMMIT" ]; then
    echo "Emscripten SDK 提交不匹配，停止。" >&2
    exit 1
  fi
  "$SDK/emsdk" install "$SDK_VERSION"
  "$SDK/emsdk" activate "$SDK_VERSION"
  # shellcheck disable=SC1090
  source "$SDK/emsdk_env.sh"
fi
export EM_CACHE="$ROOT/build/emscripten-cache"
mkdir -p "$EM_CACHE"
echo "== 编译器"
emcc --version
echo "== 准备固定 ICU 78.3 源代码与精简中文前处理数据"
node scripts/icu-prepare.mjs
echo "== 编译 NeuTTS CPU WASM SIMD"
if [ "$THREADED" = "--frontend" ]; then
  node scripts/wasm-build.mjs --frontend
  exit
fi
if [ "$THREADED" = "--threads" ]; then
  node scripts/wasm-build.mjs --threads
  NEUTTS_SMOKE_DEVICE=wasm-mt2 node scripts/chrome-smoke.mjs
  NEUTTS_SMOKE_DEVICE=wasm-mt4 node scripts/chrome-smoke.mjs
  exit
fi
node scripts/wasm-build.mjs
echo "== 运行 Chrome 真正中文音频合成验收"
node scripts/chrome-smoke.mjs
