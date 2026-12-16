"""WSGI entry point used by Vercel (and any WSGI server such as gunicorn)."""
from app import create_app

app = create_app()
