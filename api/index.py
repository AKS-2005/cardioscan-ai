import os
import sys

# Add parent directory to path so app.py and its assets can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app

class VercelPathMiddleware:
    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        # Check if Vercel provided original URL path in headers
        original_path = (
            environ.get('HTTP_X_VERCEL_ORIGINAL_PATH') or 
            environ.get('HTTP_X_FORWARDED_URI') or 
            environ.get('HTTP_X_MATCHED_PATH')
        )
        
        if original_path:
            if '?' in original_path:
                original_path = original_path.split('?', 1)[0]
            environ['PATH_INFO'] = original_path
        elif environ.get('PATH_INFO', '').startswith('/api/index'):
            rest = environ['PATH_INFO'][len('/api/index'):]
            environ['PATH_INFO'] = rest if rest.startswith('/') else ('/' + rest if rest else '/')

        return self.wsgi_app(environ, start_response)

app.wsgi_app = VercelPathMiddleware(app.wsgi_app)
