"""Download the original REHAB26 annotations and MediaPipe sequences."""
from pathlib import Path
import hashlib
import json
import time
import zipfile
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading


def ranged_download(url, path):
    probe = requests.get(url,headers={'Range':'bytes=0-0'},timeout=(20,40))
    probe.raise_for_status()
    if probe.status_code != 206: raise ValueError('Server does not support byte ranges')
    size=int(probe.headers['Content-Range'].split('/')[-1]);block=4*1024*1024
    lock=threading.Lock()
    with path.open('wb') as output:
        output.truncate(size)
        def part(start):
            end=min(start+block,size)-1
            for attempt in range(5):
                try:
                    r=requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(20,60));r.raise_for_status()
                    if r.status_code!=206 or len(r.content)!=end-start+1: raise ValueError('Range size mismatch')
                    with lock: output.seek(start);output.write(r.content)
                    return len(r.content)
                except (requests.RequestException,ValueError):
                    if attempt==4: raise
                    time.sleep(2+attempt)
        done=0
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(part,start) for start in range(0,size,block)]
            for future in as_completed(futures):
                done+=future.result()
                if done//(32*1024*1024)!=(done-future.result())//(32*1024*1024):
                    print(path.name,round(done/1e6),'/',round(size/1e6),'MB',flush=True)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
URL = 'https://zenodo.org/records/23018128/files/'


def fetch(name, expected=None):
    DATA.mkdir(parents=True, exist_ok=True)
    target = DATA / name
    if target.exists() and (expected is None or hashlib.md5(target.read_bytes()).hexdigest() == expected):
        return target
    partial = target.with_suffix(target.suffix + '.part')
    for attempt in range(4):
        try:
            if name.endswith('.zip'):
                ranged_download(URL+name+'?download=1',partial)
                digest=hashlib.md5(partial.read_bytes()).hexdigest()
                if expected and digest!=expected: raise ValueError('Original-file checksum mismatch: '+name)
                partial.replace(target)
                print('Downloaded',name,target.stat().st_size,'md5',digest,flush=True)
                return target
            with requests.get(URL + name + '?download=1', stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                total = int(r.headers.get('Content-Length', 0)); count = 0; last = 0
                with partial.open('wb') as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk); count += len(chunk)
                        if count - last >= 64 * 1024 * 1024:
                            print(name, round(count / 1e6), '/', round(total / 1e6), 'MB', flush=True); last = count
            digest = hashlib.md5(partial.read_bytes()).hexdigest()
            if expected and digest != expected:
                raise ValueError('Original-file checksum mismatch: ' + name)
            partial.replace(target)
            print('Downloaded', name, target.stat().st_size, 'md5', digest, flush=True)
            return target
        except (requests.RequestException, ValueError) as error:
            print('Retry', attempt + 1, name, str(error)[:160], flush=True)
            if attempt == 3: raise
            time.sleep(5 * (attempt + 1))


def main():
    files = {'Segmentation.csv': '3d1cf6b552f60ef03eb8f5db977c139f',
             'Segmentation.txt': '502475f709390d96b599da65fa45ffd3',
             'Error_types.csv': '2f89da48c2c26b4868a59deaa4fb3ed9',
             'joint_names.txt': '2d6999cedf3775d3e9dded2e87b8d035',
             'jointSequences-mediapipe.zip': '303ba8e1c236ee52dac7c0b8ac23789f'}
    import sys
    for name, checksum in files.items():
        if '--annotations' in sys.argv and name.endswith('.zip'): continue
        path = fetch(name, checksum)
        if name.endswith('.zip'):
            with zipfile.ZipFile(path) as archive:
                for info in archive.infolist():
                    dest = (DATA / info.filename).resolve()
                    if not dest.is_relative_to(DATA.resolve()): raise ValueError('Unsafe archive path')
                archive.extractall(DATA)
            print('Extracted skeleton sequences', flush=True)
    (DATA/'source.json').write_text(json.dumps({'title': 'REHAB26-ViewAngles',
        'doi': '10.5281/zenodo.23018128', 'url': 'https://zenodo.org/records/23018128',
        'license': 'Academic/non-profit, non-commercial research only; cite original authors',
        'original_md5': files}, ensure_ascii=False, indent=2), encoding='utf8')


if __name__ == '__main__': main()
