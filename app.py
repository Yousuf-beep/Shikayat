"""
WSGI entry point for Vercel (and any WSGI server, e.g. `gunicorn app:app`).

Vercel runs every request through the `app` callable below. Its disk is read-only except
/tmp, so without a DATABASE_URL the SQLite database lives in /tmp (temporary).
"""

from shikayat import app  # noqa: F401
