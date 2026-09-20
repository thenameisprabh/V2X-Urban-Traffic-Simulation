#!/usr/bin/env bash
# Stop anything on :8000 and start a fresh server, waiting until it answers.
for pid in $(netstat -ano | grep ":8000 .*LISTENING" | awk '{print $NF}' | sort -u); do
  taskkill //F //PID "$pid" >/dev/null 2>&1
done
sleep 2
(python server.py > /tmp/kesk.log 2>&1 &)
for i in $(seq 1 40); do
  sleep 1
  if curl -s -m 2 http://localhost:8000/api/health >/dev/null 2>&1; then
    echo "server up after ${i}s"; exit 0
  fi
done
echo "server did NOT come up"; tail -20 /tmp/kesk.log; exit 1
