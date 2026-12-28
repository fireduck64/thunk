#!/bin/bash
set -euo pipefail

# Run from the repository root where data/*/config.toml live
cd "$(dirname "$0")/.."

rc=0
./scripts/send-news.py -c data/thunk/config.toml || rc=$?
./scripts/send-news.py -c data/wisp/config.toml || rc=$?
./scripts/send-news.py -c data/thunk/config.toml --mqtt-topic stuffleupagus/agent/inbox || rc=$?
exit "$rc"
