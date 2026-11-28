import os
import sys

# Add parent directory to path so app.py and its assets can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app

class VercelPathMiddleware:
    def __init__(self, wsgi_app):
        self.wsgi_app = wsgi_app

    def __call__(self, environ, start_response):
        path_info = environ.get('PATH_INFO', '')
        if path_info.startswith('/api/index'):
            rest = path_info[len('/api/index'):]
            environ['PATH_INFO'] = rest if rest.startswith('/') else ('/' + rest if rest else '/')
        elif not path_info or path_info == '':
            environ['PATH_INFO'] = '/'

        # Also support header-based original path if present
        orig = environ.get('HTTP_X_VERCEL_ORIGINAL_PATH') or environ.get('HTTP_X_FORWARDED_URI')
        if orig and (environ['PATH_INFO'] == '/' or environ['PATH_INFO'] == ''):
            clean_orig = orig.split('?')[0]
            if clean_orig:
                environ['PATH_INFO'] = clean_orig

        return self.wsgi_app(environ, start_response)

app.wsgi_app = VercelPathMiddleware(app.wsgi_app)
