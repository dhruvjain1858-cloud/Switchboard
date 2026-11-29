"""Vercel entry point: the public demo.

Serves the gateway as a Python serverless function in demo mode: simulated providers,
real Redis (REDIS_URL or KV_URL from the Vercel Redis integration). The dashboard in
web/ is served as static files by Vercel.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("SWITCHBOARD_DEMO", "1")

from gateway.app import app  # noqa: E402,F401
