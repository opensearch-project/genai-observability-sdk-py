# Shared travel assistant data

> **SDK version.** These examples install the published SDK (see `requirements.txt`). The newer reads (`get_trace()`, `get_session()`, `list_spans()`, `list_traces()`, `list_sessions()`, `from_time` / `to_time` / `time_field`) and `propagate_attributes()` need `opensearch-genai-observability-sdk-py>=0.4.0`.
>
> **Python.** 3.11 or later: the security fixes of some dependencies need it (the SDK itself supports 3.10; on 3.10 the examples install releases without those fixes).

Data used by every framework example in `examples/tracing/` and `examples/evals/`, so
results are comparable across frameworks.

- `travel_data.json`: the system prompt and 6 cities, each with weather and 2 to 3 events.
- `test_suite.jsonl`: 5 test cases, one JSON object per line: `id`, `name`, `input`, `expected`.

## Tool contract

Each example implements the two tools locally (copy-paste friendly, no shared code):

- `get_weather(city)` looks up `cities[city.strip().lower()]` and returns
  `{"city": "Paris", "condition": "sunny", "high_c": 24, "low_c": 15}`.
- `find_events(city)` returns `{"city": "Paris", "events": [{"name": ..., "time": ...}]}`.
- For an unknown city both return `{"error": "no data for <city>"}`.

The data is static, so the only non-deterministic part of a run is the model.
