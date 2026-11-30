"""Repetition-level dataset with synchronized-camera group identifiers."""
from pathlib import Path
import csv
import json
import numpy as np
from features import extract,EXERCISES

ROOT=Path(__file__).resolve().parent
SEED=20261126


def read_json(name): return json.loads((ROOT/'results'/name).read_text('utf8'))
def save_json(name,value):
    (ROOT/'results').mkdir(exist_ok=True)
    (ROOT/'results'/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')


def prepare():
    path=ROOT/'data/processed.npz'
    if path.exists(): return load()
    rows=list(csv.DictReader((ROOT/'data/Segmentation.csv').open(encoding='utf8'),delimiter=';'))
    people=sorted({r['person'] for r in rows});person_codes={p:i for i,p in enumerate(people)}
    fields={k:[] for k in ['x','seq','static','camera','camera_seq','y','exercise','person','view','orientation','angle','group','first','last','error']}
    sequences={}
    failures=[]
    for i,r in enumerate(rows):
        for view in [1,2,3]:
            name=f"{r['video_id']}_cam{view}_3d.npy"
            if name not in sequences:
                matches=list((ROOT/'data').rglob(name))
                if len(matches)!=1: raise ValueError('Missing/ambiguous original '+name)
                sequences[name]=np.load(matches[0],mmap_mode='r')
            lo,hi=int(r['first_frame']),int(r['last_frame'])
            raw=sequences[name][lo:hi+1]
            try:
                x,seq,static=extract(raw);cam,camseq,_=extract(raw,'camera')
            except ValueError as e:
                failures.append({'group':i,'view':view,'reason':str(e)});continue
            vals=[x,seq,static,cam,camseq,int(r['correctness_score']=='5'),int(r['exercise_id']),
                  person_codes[r['person']],view,int(r['person_orientation']),45*(view-1)-int(r['person_orientation']),
                  i,lo,hi,r['error_description'] or 'CORRECT']
            for k,v in zip(fields,vals): fields[k].append(v)
    arrays={k:np.asarray(v) for k,v in fields.items()}
    np.savez_compressed(path,**arrays)
    save_json('data.json',{'dataset':'REHAB26-ViewAngles','doi':'10.5281/zenodo.23018128',
              'source_repetitions':len(rows),'camera_observations':len(arrays['y']),
              'people':{str(i):f'P{i+1:02d}' for i in range(len(people))},
              'original_person_mapping':person_codes,'exercises':EXERCISES,'excluded':failures,
              'label_mapping':{'1':0,'5':1},'sequence_shape':list(arrays['seq'].shape[1:]),
              'feature_count':int(arrays['x'].shape[1]),'static_count':int(arrays['static'].shape[1]),
              'seed':SEED,'source_fps':30,'boundary':'both first_frame and last_frame included'})
    print('Prepared',len(arrays['y']),'camera observations from',len(rows),'physical repetitions; exclusions',len(failures),flush=True)
    return arrays


def load():
    with np.load(ROOT/'data/processed.npz',allow_pickle=False) as d: return {k:d[k] for k in d.files}


def raw_sequence(index):
    d=load();i=int(index)
    if not 0<=i<len(d['y']): raise ValueError('样本序号超出范围')
    people=read_json('data.json')['original_person_mapping']
    person=next(k for k,v in people.items() if v==int(d['person'][i]))
    name=f"ex{d['exercise'][i]}_{person}_cam{d['view'][i]}_3d.npy"
    p=next((ROOT/'data').rglob(name))
    return np.array(np.load(p,mmap_mode='r')[d['first'][i]:d['last'][i]+1])


if __name__=='__main__': prepare()
