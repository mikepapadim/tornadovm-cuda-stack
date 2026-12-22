#!/usr/bin/env bash
# Runs every cell of the stack map without a browser and prints PASS / FAIL / not installed.
#   ./check.sh [cell id ...]
set -euo pipefail
source "$(dirname "$0")/env.sh"
compile
# Without the JVM's warnings about native libraries; the exit code is that of the checks.
run stack.Check "$@" 2>&1 | awk '/^WARNING/ {next} /^$/ {blank = 1; next} {if (blank && NR > 1 && /passed/) print ""; blank = 0; print; fflush()}'
