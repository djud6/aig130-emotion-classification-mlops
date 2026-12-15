"""Start the Streamlit app as a real server, check it responds, then stop it.

Usage (from the project root):  python scripts/smoke_test_server.py [--port 8599] [--timeout 90]
Exit code 0 means the server started and served both its health check and the app page.
Interactions are covered by the AppTest tests; this checks the app starts the way users run it.
"""
import argparse
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.read().decode('utf-8', 'replace')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8599)
    parser.add_argument('--timeout', type=int, default=90)
    args = parser.parse_args()
    base = f'http://localhost:{args.port}'
    command = [sys.executable, '-m', 'streamlit', 'run', 'app.py', '--server.headless', 'true',
               '--server.port', str(args.port), '--browser.gatherUsageStats', 'false']
    print('$', ' '.join(command), flush=True)
    server = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            if server.poll() is not None:
                print(server.stdout.read())
                print(f'FAIL: server exited early with code {server.returncode}')
                return 1
            try:
                status, body = get(f'{base}/_stcore/health')
                if status == 200 and body.strip() == 'ok':
                    break
            except OSError:
                time.sleep(1)
        else:
            print(f'FAIL: no healthy response from {base}/_stcore/health within {args.timeout}s')
            return 1
        print(f'health check: {status} {body.strip()!r}')
        status, body = get(f'{base}/')
        print(f'GET /: {status}, {len(body)} bytes, streamlit page: {"<div id=\"root\">" in body}')
        return 0 if status == 200 and '<div id="root">' in body else 1
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        print('server stopped')


if __name__ == '__main__':
    sys.exit(main())
