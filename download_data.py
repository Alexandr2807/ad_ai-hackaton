import hashlib
import os
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sources = json.loads(Path('sources.json').read_text())
root = Path('data')
root.mkdir(exist_ok=True)


def fetch(name):
    record, checksum = sources[name]
    target = root / name
    tmp = target.with_suffix(f'.{os.getpid()}.part')
    if target.exists() and hashlib.md5(target.read_bytes()).hexdigest() == checksum:
        return True
    for url in [f'https://zenodo.org/records/{record}/files/{name}?download=1',
                f'https://zenodo.org/api/records/{record}/files/{name}/content']:
        rc = subprocess.call(['curl', '-fsSL', '--retry', '2', '--max-time', '150',
                              '-o', str(tmp), url])
        if rc == 0 and hashlib.md5(tmp.read_bytes()).hexdigest() == checksum:
            tmp.replace(target)
            print(name, flush=True)
            return True
    print('FAILED', name, flush=True)
    return False


if __name__ == '__main__':
    with ThreadPoolExecutor(5) as pool:
        if not all(list(pool.map(fetch, sorted(sources, key=lambda n: n.endswith('.zip'))))):
            raise SystemExit('Retry download')

