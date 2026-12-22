#!/usr/bin/env bash
# Starts the live page on http://localhost:8080 (or the port given as the first argument).
set -euo pipefail
source "$(dirname "$0")/env.sh"
port=${1:-8080}
if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then echo "Port $port is taken. Try: ./demo.sh $((port + 1))" >&2; exit 1; fi
compile
run stack.Main "$port" 2>&1 | grep --line-buffered -vE "^WARNING${CUDA_STACK_LAUNCHER:+|Open http|^\$}"
