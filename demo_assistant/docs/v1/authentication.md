# CloudPulse Authentication

## Bearer Token Authentication

All CloudPulse API requests must include the `Authorization: Bearer <token>` HTTP header over HTTPS with TLS 1.2 or higher. Plaintext HTTP requests are rejected.

## API Key Prefixes and Scopes

Production API keys use the `cp_live_` prefix and sandbox keys use the `cp_test_` prefix. Keys can be scoped to `metrics:read`, `metrics:write`, and `alerts:manage` permissions.

## Key Rotation and Auth Errors

Rotate active keys without downtime via `POST /v1/keys/rotate`, which keeps the previous key valid during a 24-hour overlap window. Missing or invalid credentials return `HTTP 401 Unauthorized`, while insufficient scopes return `HTTP 403 Forbidden`.
