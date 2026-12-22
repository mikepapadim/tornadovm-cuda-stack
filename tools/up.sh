#!/usr/bin/env bash
# Starts the live page in the background and returns when it answers: tools/up.sh [port]. Stop it with tools/up.sh stop.
cd "$(dirname "$0")/.."
mkdir -p recordings
if [ -f recordings/server.pid ]; then kill -- "-$(cat recordings/server.pid)" 2>/dev/null; rm -f recordings/server.pid; sleep 1; fi
[ "${1:-}" = stop ] && exit 0
port=${1:-8080}
setsid ./demo.sh "$port" > recordings/server.out 2>&1 < /dev/null &
echo $! > recordings/server.pid
for _ in $(seq 240); do
  curl -fs -o /dev/null "http://localhost:$port/about" && exit 0
  kill -0 "$(cat recordings/server.pid)" 2>/dev/null || break
  sleep 0.5
done
cat recordings/server.out; exit 1
