# CloudPulse Quickstart Guide

## Installation and CLI Setup

CloudPulse requires Python 3.11 or newer. Install the SDK with `pip install cloudpulse-sdk`, run `cloudpulse init` to scaffold your workspace, and export your API key in the `CLOUDPULSE_API_KEY` environment variable.

## Metric Ingestion and Querying

Ingest your first metric by sending a `POST https://api.cloudpulse.io/v1/metrics` request with the JSON payload `{"service": "checkout", "latency_ms": 42, "status": 200}`. Query aggregated metrics with `GET https://api.cloudpulse.io/v1/metrics/query?window=15m&aggregation=p95`.
