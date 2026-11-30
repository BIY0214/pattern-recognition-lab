from pathlib import Path
import hashlib,json,csv,shutil
import numpy as np
from PIL import Image
from features import normalize

ROOT=Path(__file__).resolve().parent


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_write(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf8')


def prepare(source=None):
    """Copy teacher BMPs locally for a portable submission; record provenance."""
    dest=ROOT/'data'/'teacher'; dest.mkdir(parents=True,exist_ok=True)
    if source is None: source=ROOT.parent/'模式识别期中作业'
    if not (dest/'0').exists():
        for f in sorted(Path(source).rglob('*.bmp')):
            folder=dest/f.parent.name; folder.mkdir(exist_ok=True)
            shutil.copyfile(f,folder/f.name)
    rows=[]; groups={}; shape_counts={}
    for f in sorted(dest.rglob('*.bmp')):
        a=np.array(Image.open(f).convert('L'))
        h=hashlib.sha256(str(a.shape).encode()+a.tobytes()).hexdigest()
        row={'path':str(f.relative_to(ROOT)).replace('\\','/'),'label':int(f.parent.name) if f.parent.name.isdigit() else None,
             'pixel_sha256':h,'file_sha256':digest(f),'width':a.shape[1],'height':a.shape[0]}
        rows.append(row); groups.setdefault(h,[]).append(row)
        shape_counts[str(a.shape)]=shape_counts.get(str(a.shape),0)+1
    conflicts=[h for h,g in groups.items() if len({r['label'] for r in g if r['label'] is not None})>1]
    assert not conflicts,'Conflicting labels for identical content require human review'
    labelled=[r for r in rows if r['label'] is not None]
    seen=set(); unique=[]
    for r in labelled:
        if r['pixel_sha256'] not in seen: unique.append(r); seen.add(r['pixel_sha256'])
    external=[r for r in rows if r['label'] is None]
    matched=sum(r['pixel_sha256'] in seen for r in external)
    audit={'total_files':len(rows),'labelled_files':len(labelled),'unique_labelled':len(unique),
           'unlabelled_files':len(external),'unlabelled_matches':matched,'unique_all':len(groups),
           'duplicate_groups':sum(len(g)>1 for g in groups.values()),'label_conflicts':conflicts,
           'class_counts':{str(k):sum(r['label']==k for r in unique) for k in range(10)},'shapes':shape_counts,
           'data_source':'teacher BMP directories; provenance as standard MNIST is not established',
           'manifest_sha256':hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()}
    json_write(ROOT/'results'/'audit.json',audit); json_write(ROOT/'results'/'manifest.json',rows)
    json_write(ROOT/'results'/'duplicate_groups.json',{h:[r['path'] for r in g] for h,g in groups.items() if len(g)>1})
    canonical=np.array([normalize(Image.open(ROOT/r['path'])) for r in unique])
    raw=np.array([normalize(Image.open(ROOT/r['path']),'raw') for r in unique])
    deskew=np.array([normalize(Image.open(ROOT/r['path']),'deskew') for r in unique])
    y=np.array([r['label'] for r in unique])
    np.savez_compressed(ROOT/'data'/'teacher_processed.npz',center=canonical,raw=raw,deskew=deskew,y=y)
    # Exact feature collisions can create a second kind of content leakage.
    canonhash=[hashlib.sha256(a.tobytes()).hexdigest() for a in canonical]
    audit['canonical_unique']=len(set(canonhash)); assert len(set(canonhash))==len(unique)
    json_write(ROOT/'results'/'audit.json',audit)
    return canonical,raw,deskew,y,unique,rows


def split(y,seed):
    rng=np.random.default_rng(seed); train=[];val=[];test=[]
    for k in np.unique(y):
        ix=rng.permutation(np.flatnonzero(y==k)); nv=int(round(len(ix)*.2)); nt=nv
        test.extend(ix[:nt]); val.extend(ix[nt:nt+nv]); train.extend(ix[nt+nv:])
    return np.array(train),np.array(val),np.array(test)


def write_split(rows,parts,seed):
    mapping={int(i):name for name,ix in zip(['train','validation','test'],parts) for i in ix}
    hashes=[{rows[i]['pixel_sha256'] for i in ix} for ix in parts]
    assert not (hashes[0]&hashes[1] or hashes[0]&hashes[2] or hashes[1]&hashes[2])
    result=[dict(index=i,split=mapping[i],**r) for i,r in enumerate(rows)]
    json_write(ROOT/'results'/f'split_{seed}.json',result)
    return result
