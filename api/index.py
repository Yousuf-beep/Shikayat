"""
Vercel entry point. Vercel runs every request through the class named `handler` in this file.

Vercel's disk is read-only except /tmp, so the database lives there.
"""

import os
import sys

os.environ.setdefault("DATABASE_FILE", "/tmp/shikayat.db")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # find shikayat.py

import shikayat  # noqa: E402

shikayat.setup_database()
shikayat.MODEL = shikayat.train_classifier()

handler = shikayat.ShikayatServer
