"""Shared HTTP range and CSV utilities for the Hypersim download."""
import csv
import io
import os
from pathlib import Path
import re
import time

import requests


DATA = Path('E:/sth_interesting/depth_lora')
SPLIT_URL = ('https://raw.githubusercontent.com/apple-aiml-research/ml-hypersim/'
             'main/evermotion_dataset/analysis/metadata_images_split_scene_v1.csv')
ARCHIVE = 'https://docs-assets.developer.apple.com/ml-research/datasets/hypersim/v1/scenes/'


def get(session, url, headers=None):
    for attempt in range(4):
        try:
            with session.get(url, headers=headers, timeout=(20, 40), stream=True) as response:
                response.raise_for_status()
                if headers and response.status_code != 206:
                    raise ValueError(f'Range request not supported by {url}')
                return response.content, response.headers
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


class RemoteArchive(io.RawIOBase):
    """Read ZIP metadata and individual members without fetching the full archive."""
    def __init__(self, session, url):
        self.session = session
        self.url = url
        tail, headers = self.fetch('-262144')
        span = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', headers['Content-Range'])
        self.tail_at, end, self.size = map(int, span.groups())
        if end + 1 != self.size or len(tail) != self.size - self.tail_at:
            raise ValueError(f'Invalid ZIP tail for {url}')
        self.tail = tail
        self.position = 0
        self.cached_at = 0
        self.cached = b''

    def fetch(self, spec):
        url = f'{self.url}?range={spec}'
        return get(self.session, url, {'Range': f'bytes={spec}', 'Accept-Encoding': 'identity'})

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.size
        self.position = offset
        return offset

    def read(self, size=-1):
        start = self.position
        stop = self.size if size < 0 else min(self.size, start + size)
        self.position = stop
        if stop <= start:
            return b''
        if start >= self.tail_at:
            return self.tail[start - self.tail_at:stop - self.tail_at]
        if start >= self.cached_at and stop <= self.cached_at + len(self.cached):
            return self.cached[start - self.cached_at:stop - self.cached_at]
        end = min(self.size, max(stop, start + 65536)) - 1
        payload, headers = self.fetch(f'{start}-{end}')
        if headers['Content-Range'] != f'bytes {start}-{end}/{self.size}' or len(payload) != end - start + 1:
            raise ValueError(f'Mismatched ZIP byte range for {self.url}')
        self.cached_at, self.cached = start, payload
        return payload[:stop-start]


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write_rows(path, rows):
    temp = path.with_suffix('.tmp')
    with temp.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)
