#!/usr/bin/python3
"""Open the Calc conversation using Qwen weights recovered from Weights.ods."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import uno
import unohelper
from com.sun.star.connection import NoConnectException
from com.sun.star.lang import DisposedException
from com.sun.star.util import XCloseListener

from weight_runtime import load_model, request

FIRST_TURN = 12  # UNO row index for Calc row 13.
NEW_CHAT = 'New conversation'
READY = 'Checkpoint recovered and verified. Enter a message in B8.'
OFFLINE = 'Run start-chat.py to load the weights from Weights.ods.'
SYSTEM = 'You are a conversational assistant in LibreOffice Calc. Answer naturally and concisely unless asked for more detail.'


class ChatError(Exception):
    """An error that can be reported in the sheet."""


class DocumentCloseListener(unohelper.Base, XCloseListener):
    def __init__(self):
        self.closed = False

    def queryClosing(self, event, gets_ownership):
        pass

    def notifyClosing(self, event):
        self.closed = True

    def disposing(self, event):
        self.closed = True


def answer(url, turns, prompt):
    context = []
    remaining_chars = 7_000 - len(prompt)
    for question, response in reversed(turns[-16:]):
        size = len(question) + len(response)
        if size > remaining_chars:
            break
        context.append((question, response))
        remaining_chars -= size
    messages = [{'role': 'system', 'content': SYSTEM}]
    for question, response in reversed(context):
        messages.extend([{'role': 'user', 'content': question}, {'role': 'assistant', 'content': response}])
    messages.append({'role': 'user', 'content': prompt})
    response = request(url, '/v1/chat/completions', {
        'messages': messages, 'stream': False, 'temperature': 0.25, 'max_tokens': 450,
    }, timeout=180)
    choice = response['choices'][0]
    reply = choice['message'].get('content', '').strip()
    if not reply:
        raise ChatError('The model returned an empty reply.')
    return reply, choice.get('finish_reason') == 'length'


def connect(pipe, process):
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext('com.sun.star.bridge.UnoUrlResolver', local)
    for _ in range(150):
        try:
            remote = resolver.resolve(f'uno:pipe,name={pipe};urp;StarOffice.ComponentContext')
            return remote.ServiceManager.createInstanceWithContext('com.sun.star.frame.Desktop', remote)
        except NoConnectException:
            if process.poll() is not None:
                break
            time.sleep(0.1)
    raise RuntimeError('LibreOffice did not start the chat session.')


class Chat:
    def __init__(self, document, url):
        self.document = document
        self.url = url
        self.sheet = document.Sheets.getByName('Chat')
        self.composer = self.sheet.getCellRangeByName('B8')
        self.status = self.sheet.getCellRangeByName('B10')
        cursor = self.sheet.createCursor()
        cursor.gotoEndOfUsedArea(False)
        end = max(FIRST_TURN, cursor.RangeAddress.EndRow)
        entries = self.sheet.getCellRangeByPosition(1, FIRST_TURN, 2, end).getDataArray()
        self.history = []
        self.next_row = FIRST_TURN
        for index, (question, response) in enumerate(entries, FIRST_TURN):
            if question or response:
                self.next_row = index + 1
            if question == NEW_CHAT and not response:
                self.history.clear()
            elif isinstance(question, str) and isinstance(response, str) and question and response:
                self.history.append((question, response))
        self.pending = None
        self.submitted = None
        self.observed = self.composer.String
        self.status.String = READY
        self.document.CurrentController.select(self.composer)

    def append(self, question, response):
        row = self.next_row
        cells = self.sheet.getCellRangeByPosition(1, row, 2, row)
        for column, text, background in [(1, question, 0xF2F7F4), (2, response, 0xFFFFFF)]:
            target = self.sheet.getCellByPosition(column, row)
            target.String = text
            target.CellBackColor = background
        cells.CharFontName = 'Arial'
        cells.CharHeight = 11
        cells.CharColor = 0x203A31
        cells.IsTextWrapped = True
        self.sheet.getRows().getByIndex(row).OptimalHeight = True
        self.next_row += 1

    def save(self, live_status):
        # The file also opens as a transcript when the launcher is offline.
        self.status.String = OFFLINE
        try:
            self.document.store()
        except Exception as exc:
            self.status.String = f'Conversation is open. Save failed: {exc.Message if hasattr(exc, "Message") else exc}'
        else:
            self.status.String = live_status
            self.document.setModified(False)

    def tick(self, pool):
        if self.pending is not None:
            if not self.pending.done():
                return
            future, self.pending = self.pending, None
            try:
                reply, truncated = future.result()
            except Exception as exc:
                self.status.String = f'{exc} Edit B8 to retry.'
                return
            self.append(self.submitted, reply)
            self.history.append((self.submitted, reply))
            if self.composer.String.strip() == self.submitted:
                self.composer.String = ''
                self.observed = ''
            self.save('Reply reached its length limit. Ask Qwen to continue.' if truncated else READY)
            return

        raw = self.composer.String
        if raw == self.observed:
            return
        self.observed = raw
        prompt = raw.strip()
        if not prompt:
            return
        if prompt == '/new':
            self.append(NEW_CHAT, '')
            self.history.clear()
            self.composer.String = self.observed = ''
            self.save(READY)
            return
        if len(prompt) > 4000:
            self.status.String = 'Use 4,000 characters or fewer per message.'
            return
        self.submitted = prompt
        self.status.String = 'Qwen is generating a reply…'
        self.pending = pool.submit(answer, self.url, tuple(self.history), prompt)


def start_calc(profile, pipe, headless=False):
    command = ['libreoffice', f'-env:UserInstallation={Path(profile).as_uri()}',
               f'--accept=pipe,name={pipe};urp;StarOffice.ServiceManager', '--norestore', '--nodefault']
    if headless:
        command.append('--headless')
    return subprocess.Popen(command)


def main():
    directory = Path(__file__).resolve().parent
    path = directory / 'Weights Chat.ods'
    with (directory / '.chat.lock').open('a') as lock, tempfile.TemporaryDirectory(prefix='calc-cell-weights-') as temporary:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print('The chat workbook is already open through this launcher.', file=sys.stderr)
            return 1
        if not path.exists():
            shutil.copyfile(directory / 'Chat.ods', path)
        runtime_dir = Path(temporary)
        with load_model(directory / 'Weights.ods', runtime_dir) as url:
            pipe = 'calc_qwen_' + uuid4().hex
            process = start_calc(runtime_dir / 'profile', pipe)
            try:
                desktop = connect(pipe, process)
                document = desktop.loadComponentFromURL(path.as_uri(), '_blank', 0, ())
                if document is None:
                    raise RuntimeError(f'Could not open {path}.')
                if document.isReadonly():
                    raise RuntimeError('Close Weights Chat.ods in your other Calc window before launching chat.')
                listener = DocumentCloseListener()
                document.addCloseListener(listener)
                chat = Chat(document, url)
                print(f'Spreadsheet-weight chat is open at {path}', flush=True)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    while not listener.closed and process.poll() is None:
                        chat.tick(pool)
                        time.sleep(0.2)
            except (DisposedException, KeyboardInterrupt):
                pass
            finally:
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=10)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
