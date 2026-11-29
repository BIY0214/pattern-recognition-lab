"""Extract a few aligned real examples from the authors' original video ZIP."""
from pathlib import Path
import io
import csv
import json
import subprocess
import zipfile
import struct
from concurrent.futures import ThreadPoolExecutor
import requests
from data import ROOT

URL='https://zenodo.org/records/23018128/files/videos.zip?download=1'


def track_size(data):
    pos=data.find(b'tkhd')
    if pos<4:raise ValueError('MP4 track header not found')
    size=struct.unpack_from('>I',data,pos-4)[0]
    w,h=struct.unpack('>II',data[pos-4+size-8:pos-4+size])
    return int(w/65536),int(h/65536)


def repair_dimensions():
    target=ROOT/'web/media/examples.json';rows=json.loads(target.read_text('utf8'));dimensions={}
    remote=RemoteZipFile()
    with zipfile.ZipFile(remote) as archive:
        for name in dict.fromkeys(r['source_member'] for r in rows):
            info=archive.getinfo(name)
            if info.compress_type!=zipfile.ZIP_STORED:raise ValueError('Metadata range access requires stored member')
            remote.seek(info.header_offset);header=remote.read(30);n,e=struct.unpack_from('<HH',header,26)
            start=info.header_offset+30+n+e
            remote.seek(start+max(0,info.file_size-1048576));w,h=track_size(remote.read(min(info.file_size,1048576)))
            clip=next(r['file'] for r in rows if r['source_member']==name)
            cw,ch=track_size((ROOT/'web/media'/clip).read_bytes())
            if abs(w/h-cw/ch)>.02:w,h=h,w
            if abs(w/h-cw/ch)>.02:raise ValueError('Video orientation metadata does not match encoded clip')
            dimensions[name]=(w,h);print(name,w,h,flush=True)
    for row in rows:row['source_width'],row['source_height']=dimensions[row['source_member']]
    target.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')


class RemoteZipFile(io.RawIOBase):
    def __init__(self):
        r=requests.get(URL,headers={'Range':'bytes=0-0'},timeout=45);r.raise_for_status()
        if r.status_code!=206:raise ValueError('HTTP range support required')
        self.size=int(r.headers['Content-Range'].split('/')[-1]);self.position=0
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else (self.position if whence==1 else self.size)+offset
        return self.position
    def read(self,n=-1):
        start=self.position;end=self.size if n<0 else min(start+n,self.size)
        if start>=end:return b''
        def get(bounds):
            a,b=bounds
            for _ in range(4):
                try:
                    r=requests.get(URL,headers={'Range':f'bytes={a}-{b-1}'},timeout=(20,90));r.raise_for_status()
                    if r.status_code!=206 or len(r.content)!=b-a:raise ValueError('Truncated range')
                    return r.content
                except (requests.RequestException,ValueError):
                    if _==3:raise
        ranges=[(a,min(a+4*1024*1024,end)) for a in range(start,end,4*1024*1024)]
        with ThreadPoolExecutor(max_workers=4) as pool:parts=list(pool.map(get,ranges))
        self.position=end
        return b''.join(parts)


def main():
    import sys
    ffmpeg=Path(sys.argv[1]);target=ROOT/'web/media';target.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader((ROOT/'data/Segmentation.csv').open(encoding='utf8'),delimiter=';'))
    records=[]
    with zipfile.ZipFile(RemoteZipFile()) as z:
        names=z.namelist();print('Original video entries',len(names),flush=True)
        for ex in [1,6,7]:
            name=next(n for n in names if n.endswith(f'ex{ex}_Vasil_cam1.mp4'))
            subset=[(i,r) for i,r in enumerate(rows) if r['video_id']==f'ex{ex}_Vasil' and r['person_orientation']=='0']
            chosen=[]
            for score in ['1','5']:
                chosen.extend([(i,r) for i,r in subset if r['correctness_score']==score][:2])
            source=ROOT/'data'/f'_ex{ex}_source.mp4'
            print('Reading',name,'compressed MB',round(z.getinfo(name).compress_size/1e6),flush=True)
            source.write_bytes(z.read(name))
            import cv2
            capture=cv2.VideoCapture(str(source));source_width=int(capture.get(cv2.CAP_PROP_FRAME_WIDTH));source_height=int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT));capture.release()
            for group,r in chosen:
                out=target/f'ex{ex}_g{group}.mp4';first,last=int(r['first_frame']),int(r['last_frame'])
                args=[str(ffmpeg),'-hide_banner','-loglevel','error','-y','-ss',str(first/30),'-i',str(source),
                      '-t',str((last-first+1)/30),'-vf','scale=960:-2','-r','30','-c:v','libx264','-preset','fast',
                      '-crf','23','-an','-movflags','+faststart',str(out)]
                subprocess.run(args,check=True)
                records.append({'exercise':ex,'group':group,'view':1,'person':4,'file':out.name,
                   'truth':int(r['correctness_score']=='5'),'error':r['error_description'] or 'CORRECT',
                   'source_member':name,'source_crc32':f'{z.getinfo(name).CRC:08x}',
                   'first_frame':first,'last_frame':last,'fps':30,'start_seconds':first/30,
                   'source_width':source_width,'source_height':source_height})
                print('Saved',out.name,flush=True)
            source.unlink()
    (target/'examples.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    import sys
    repair_dimensions() if '--metadata' in sys.argv else main()
