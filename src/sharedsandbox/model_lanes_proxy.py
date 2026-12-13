"""Reserve independent generation and scheduler lanes on one model engine."""

import argparse
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading


def make_handler(backend_port, slots):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def forward(self):
            content = self.rfile.read(int(self.headers.get('Content-Length', 0)))
            acquired = False
            connection = None
            try:
                if self.command == 'POST':
                    acquired = slots.acquire(timeout=600)
                    if not acquired:
                        self.send_error(503, 'Model lane admission timed out')
                        return
                headers = {name: value for name, value in self.headers.items()
                           if name.lower() not in {'host', 'connection', 'transfer-encoding'}}
                connection = HTTPConnection('127.0.0.1', backend_port, timeout=600)
                connection.request(self.command, self.path, body=content, headers=headers)
                response = connection.getresponse()
                body = response.read()
                self.send_response(response.status)
                for name, value in response.getheaders():
                    if name.lower() not in {'content-length', 'connection', 'transfer-encoding'}:
                        self.send_header(name, value)
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (OSError, TimeoutError) as error:
                self.close_connection = True
                self.log_error('Model forwarding failed: %s', error)
            finally:
                if connection is not None:
                    connection.close()
                if acquired:
                    slots.release()

        do_GET = forward
        do_POST = forward

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend-port', type=int, required=True)
    parser.add_argument('--generation-port', type=int, required=True)
    parser.add_argument('--scheduler-port', type=int, required=True)
    arguments = parser.parse_args()
    ports = [arguments.backend_port, arguments.generation_port, arguments.scheduler_port]
    if len(set(ports)) != 3:
        parser.error('All model ports must differ')
    servers = [ThreadingHTTPServer(('0.0.0.0', port),
               make_handler(arguments.backend_port, threading.BoundedSemaphore(capacity)))
               for port, capacity in [(arguments.generation_port, 7), (arguments.scheduler_port, 1)]]
    for server in servers:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Event().wait()


if __name__ == '__main__':
    main()
