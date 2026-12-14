"""Recover the published Qwen GGUF from cells and run it with llama.cpp."""

import base64
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from xml.etree import ElementTree
from zipfile import ZipFile


SHA256 = '57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf'
MODEL_BYTES = 563_036_064
BLOCK_BYTES = 18_000
ODF = 'urn:oasis:names:tc:opendocument:xmlns:'
TABLE = '{' + ODF + 'table:1.0}'
TEXT = '{' + ODF + 'text:1.0}'
OFFICE = '{' + ODF + 'office:1.0}'


def recover(workbook, output):
    total = block_index = 0
    digest = hashlib.sha256()
    temporary = output.with_suffix('.partial')
    try:
        with ZipFile(workbook) as archive, archive.open('content.xml') as xml, temporary.open('wb') as model:
            current_sheet = None
            header = True
            for event, node in ElementTree.iterparse(xml, events=('start', 'end')):
                if event == 'start' and node.tag == TABLE + 'table':
                    current_sheet = node
                elif event == 'end' and node.tag == TABLE + 'table-row':
                    if current_sheet is not None and current_sheet.get(TABLE + 'name') == 'Weight Bytes':
                        if header:
                            header = False
                        else:
                            cells = node.findall(TABLE + 'table-cell')
                            if len(cells) != 4:
                                raise ValueError(f'Wrong cell count in Weight Bytes row {block_index + 2}.')
                            index, offset, declared_size = (int(cells[i].get(OFFICE + 'value', '-1')) for i in (0, 1, 3))
                            payload = cells[2].findtext(TEXT + 'p') or ''
                            raw = base64.b64decode(payload, validate=True)
                            expected_size = min(BLOCK_BYTES, MODEL_BYTES - total)
                            if (index, offset, declared_size, len(raw)) != (block_index, total, expected_size, expected_size) or not raw:
                                raise ValueError(f'Wrong index, offset, or size in Weight Bytes row {block_index + 2}.')
                            model.write(raw)
                            digest.update(raw)
                            total += len(raw)
                            block_index += 1
                    if current_sheet is not None:
                        current_sheet.remove(node)
                elif event == 'end' and node.tag == TABLE + 'table':
                    current_sheet = None
        if total != MODEL_BYTES or digest.hexdigest() != SHA256:
            raise ValueError('Recovered checkpoint failed byte count or SHA-256 verification.')
        temporary.replace(output)
        return block_index
    finally:
        temporary.unlink(missing_ok=True)


def request(url, path, payload=None, timeout=5):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = Request(url + path, data=data, headers={'Content-Type': 'application/json'})
    with build_opener(ProxyHandler({})).open(req, timeout=timeout) as response:
        return json.load(response)


def server_binary():
    binary = os.environ.get('CALC_QWEN_LLAMA_SERVER') or shutil.which('llama-server')
    if not binary or not os.access(binary, os.X_OK):
        raise RuntimeError('Set CALC_QWEN_LLAMA_SERVER to a Qwen 3.5 compatible llama-server executable.')
    return str(binary)


@contextmanager
def load_model(workbook, directory):
    binary = server_binary()
    model = directory / 'from-cells.gguf'
    print(f'Recovering Qwen weights from {workbook}', flush=True)
    blocks = recover(workbook, model)
    print(f'Verified SHA-256 after reading {blocks:,} worksheet cells.', flush=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    log_path = directory / 'llama-server.log'
    with log_path.open('w') as log:
        process = subprocess.Popen([binary, '--host', '127.0.0.1', '--port', str(port),
                                    '--model', str(model), '--ctx-size', '8192', '--parallel', '1',
                                    '--n-gpu-layers', '0', '--threads', '6', '--no-webui',
                                    '--chat-template-kwargs', '{"enable_thinking":false}'], stdout=log, stderr=log)
        try:
            for _ in range(300):
                if process.poll() is not None:
                    raise RuntimeError('llama.cpp could not load the recovered model.\n' + '\n'.join(log_path.read_text().splitlines()[-12:]))
                try:
                    if request(url, '/health', timeout=1).get('status') == 'ok':
                        break
                except (URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError('Timed out while starting llama.cpp.')
            yield url
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
