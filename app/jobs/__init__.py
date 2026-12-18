"""Offline jobs that drive the app services: campaigns, replays, readiness.

They live in ``app`` because they use the telemetry stores and pricing
services; ``src`` stays free of any dependency on the web application.
"""
