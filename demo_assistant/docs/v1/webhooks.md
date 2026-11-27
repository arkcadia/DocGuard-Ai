# CloudPulse Webhooks

## Signature Verification

CloudPulse signs every outgoing webhook request using an HMAC-SHA256 hex digest in the `X-CloudPulse-Signature` header. Verify the signature with your `whsec_` signing secret using constant-time comparison before processing payloads.

## Delivery Retry Policy

If your webhook endpoint fails to respond with a 2xx status code within a 5-second delivery timeout, CloudPulse retries delivery up to 3 attempts using exponential backoff intervals of 5s, 30s, and 120s.

## Supported Webhook Events

CloudPulse emits webhook events for `alert.triggered`, `alert.resolved`, `metric.threshold_exceeded`, and `quota.warning`.
