"""Local-only, read-only training monitor. Run with Python's standard library."""
import argparse
import json
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlparse,parse_qs
from monitor import Monitor,clean
from legacy_results import load_catalog

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8770)
    parser.add_argument('--no-remote',action='store_true');args=parser.parse_args()
    monitor=Monitor(remote=not args.no_remote);monitor.start()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def send(self,payload,status=200,kind='application/json; charset=utf-8'):
            body=json.dumps(clean(payload),ensure_ascii=False,allow_nan=False).encode() if not isinstance(payload,bytes) else payload
            self.send_response(status);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlparse(self.path);query=parse_qs(path.query)
            if path.path=='/api/overview':return self.send(monitor.overview())
            if path.path=='/api/run':
                detail=monitor.detail(query.get('id',[''])[0]);return self.send(detail if detail else dict(error='未找到该训练记录'),200 if detail else 404)
            if path.path=='/api/health':return self.send(dict(ok=True,read_only=True))
            if path.path=='/api/legacy-results':return self.send(load_catalog())
            files={'/':('index.html','text/html; charset=utf-8'),'/app.js':('app.js','application/javascript; charset=utf-8'),'/legacy.js':('legacy.js','application/javascript; charset=utf-8'),'/style.css':('style.css','text/css; charset=utf-8')}
            if path.path in files:
                name,kind=files[path.path];return self.send((HERE/'static'/name).read_bytes(),kind=kind)
            return self.send(dict(error='not found'),404)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),Handler)
    print(f'Training monitor http://127.0.0.1:{args.port}',flush=True)
    try:server.serve_forever()
    finally:monitor.stop.set();server.server_close()

if __name__=='__main__':main()
