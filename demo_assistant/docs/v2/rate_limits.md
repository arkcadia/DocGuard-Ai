# CloudPulse Rate Limits

## Per-Plan Burst and Concurrency Limits

CloudPulse enforces per-second burst and concurrent connection limits by plan: Free allows 10 requests/second and 2 concurrent connections, Pro allows 200 requests/second and 25 concurrent connections, and Enterprise allows 1,200 requests/second and 200 concurrent connections.

## Rate Limit Headers and 429 Handling

Every API response includes `X-RateLimit-Limit`, `X-RateLimit-Remaining`, and `X-RateLimit-Reset` (Unix epoch seconds). Exceeding a limit returns `HTTP 429 Too Many Requests` along with a `Retry-After` header indicating how many seconds to wait before retrying.
