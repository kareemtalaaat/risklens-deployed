#!/usr/bin/env bash
set -euo pipefail

{
  echo "== /health =="
  curl -sS -i http://localhost:8000/health
  echo
  echo "== whoami inside the running container =="
  docker exec risklens whoami
  docker exec risklens id
  echo
  echo "== /predict with a valid body =="
  curl -sS -i -X POST http://localhost:8000/predict \
    -H 'content-type: application/json' \
    -d @scripts/sample_request.json
  echo
  echo "== /predict with a wrong type, expect 422 =="
  curl -sS -i -X POST http://localhost:8000/predict \
    -H 'content-type: application/json' \
    -d '{"age":"forty one","balance":1200,"day":12,"campaign":2,"pdays":-1,"previous":0,"job":"management","marital":"married","education":"tertiary","default":"no","housing":"yes","loan":"no","contact":"cellular","month":"may","poutcome":"unknown"}'
  echo
  echo "== 422 schema published for POST /predict =="
  curl -sS http://localhost:8000/openapi.json | python -c "import json,sys; d=json.load(sys.stdin); print(json.dumps(d['paths']['/predict']['post']['responses'].get('422'), indent=1))"
  echo
  echo "== container logs =="
  docker logs risklens
} 2>&1 | tee ci-evidence.log
