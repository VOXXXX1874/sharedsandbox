from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest
from urllib.request import ProxyHandler, Request, build_opener

from sharedsandbox.model_lanes_proxy import make_handler


class ModelLanesProxyTests(unittest.TestCase):
    def test_scheduler_bypasses_saturated_generation_lane(self):
        release = threading.Event()
        saturated = threading.Event()
        lock = threading.Lock()
        entered = []

        class Backend(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers['Content-Length']))
                if body == b'generation':
                    with lock:
                        entered.append(body)
                        if len(entered) == 7:
                            saturated.set()
                    release.wait(10)
                self.send_response(200)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *arguments):
                pass

        backend = ThreadingHTTPServer(('127.0.0.1', 0), Backend)
        generation = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(
            backend.server_port, threading.BoundedSemaphore(7)))
        scheduler = ThreadingHTTPServer(('127.0.0.1', 0), make_handler(
            backend.server_port, threading.BoundedSemaphore(1)))
        servers = [backend, generation, scheduler]
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()

        def request(server, body):
            opener = build_opener(ProxyHandler({}))
            with opener.open(Request(f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                                    data=body), timeout=10) as response:
                return response.read()

        try:
            with ThreadPoolExecutor(max_workers=9) as executor:
                pending = [executor.submit(request, generation, b'generation') for _ in range(8)]
                try:
                    self.assertTrue(saturated.wait(5))
                    self.assertEqual(request(scheduler, b'scheduler'), b'scheduler')
                    with lock:
                        self.assertEqual(len(entered), 7)
                finally:
                    release.set()
                self.assertTrue(all(future.result() == b'generation' for future in pending))
        finally:
            release.set()
            for server in servers:
                server.shutdown()
                server.server_close()
