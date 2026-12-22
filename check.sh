#!/usr/bin/env bash
# Runs every cell of the stack map without a browser and prints PASS / FAIL / not installed.
#   ./check.sh [cell id ...]
set -euo pipefail
source "$(dirname "$0")/env.sh"
compile
run stack.Check "$@"
