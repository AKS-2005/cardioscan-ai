import os
import sys

# Ensure the project root (where app.py lives) is on the path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app import app

class VercelRoutingMiddleware:
    """
    Vercel routes all requests to this single serverless function.
    It passes the original request path in the HTTP_X_VERCEL_FORWARDED_FOR
    header or the PATH_INFO WSGI variable directly.
    We just need to make sure PATH_INFO is not '/api/index' 
    but the original user-facing path.
    """
    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path = environ.get('PATH_INFO', '/')

        # Vercel sets PATH_INFO to the original request path directly
        # (e.g. /models, /dataset, /predict) because vercel.json routes
        # src: "/(.*)" dest: "api/index.py" — Vercel passes the matched
        # path as PATH_INFO so no stripping is needed.
        # However the old rewrite approach set dest to /api/index/<path>
        # so strip that prefix just in case it's still cached.
        if path.startswith('/api/index/'):
            environ['PATH_INFO'] = '/' + path[len('/api/index/'):]
        elif path == '/api/index':
            environ['PATH_INFO'] = '/'

        return self.wsgi_app(environ, start_response)

app.wsgi_app = VercelRoutingMiddleware(app.wsgi_app)
