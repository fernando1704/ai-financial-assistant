from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "path"]
)

REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "path"],
)

LLM_DURATION = Histogram(
    "llm_request_duration_seconds",
    "LLM request duration in seconds",
    ["operation"],
)
