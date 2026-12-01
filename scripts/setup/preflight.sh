#!/usr/bin/env bash
# Check an install before spending anything: imports, the runtime audit (fake model, no API), the configured endpoint.
#     bash scripts/setup/preflight.sh            # all checks
#     bash scripts/setup/preflight.sh --offline  # skip the endpoint check
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../.."
source config/env.sh
PY="${EVH_PYTHON:-python3}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

echo "== imports"
"$PY" -c "import evovisualharness, inner.runtime.qa, outer.rounds.evolve; print('ok', evovisualharness.__version__)"
echo "== runtime audit (fake model: every kind of harness part reaches the model as designed)"
"$PY" scripts/tests/runtime_audit.py | tail -n 1
if [ "${1:-}" != "--offline" ]; then
  echo "== endpoint (${EVH_API_BASE}): one tiny call to the executor and the proposer"
  "$PY" scripts/setup/ping_api.py
fi
echo "preflight ok"
