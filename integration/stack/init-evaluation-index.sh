#!/bin/sh
# Create the GenAI evaluation index the way the observability stack does:
# the ISM rollover policy, the index template, then the first index as the
# write index of the alias otel-v1-genai-evaluation. Safe to run again.
set -eu
OS="${OPENSEARCH_URL:-http://opensearch:9200}"
put() {
  code=$(curl -s -o /tmp/out -w '%{http_code}' -X PUT "$OS/$1" \
    -H 'Content-Type: application/json' --data-binary "@$2")
  case "$code" in
    2*) echo "PUT $1: $code" ;;
    400|409) if grep -q 'already_exists\|version_conflict' /tmp/out; then echo "PUT $1: exists"; else cat /tmp/out; exit 1; fi ;;
    *) cat /tmp/out; exit 1 ;;
  esac
}
put _plugins/_ism/policies/otel-v1-genai-evaluation-policy /stack/otel-v1-genai-evaluation-policy.json
put _index_template/otel-v1-genai-evaluation-index-template /stack/otel-v1-genai-evaluation-index-template.json
printf '%s' '{"aliases":{"otel-v1-genai-evaluation":{"is_write_index":true}}}' > /tmp/first-index.json
put otel-v1-genai-evaluation-000001 /tmp/first-index.json
