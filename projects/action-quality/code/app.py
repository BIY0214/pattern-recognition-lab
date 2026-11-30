"""Offline full-body capture, real annotated examples and saved NumPy inference."""
from functools import lru_cache
from pathlib import Path
import csv
import io
import json
import mimetypes
import pickle
import time
import numpy as np
from flask import Flask,jsonify,request,send_from_directory,Response
from threadpoolctl import threadpool_limits
from data import ROOT,load,read_json,raw_sequence
from features import EXERCISES,QUALITY,ANGLE_NAMES,extract,frame_features
from experiments import NAMES,metrics
from additional_experiments import NAMES as ADDITIONAL_NAMES
NAMES={**NAMES,**ADDITIONAL_NAMES}

mimetypes.add_type('application/wasm','.wasm')
mimetypes.add_type('application/javascript','.mjs')
app=Flask(__name__,static_folder=str(ROOT/'web'),static_url_path='/web')
app.config['MAX_CONTENT_LENGTH']=6*1024*1024
from follow import bp as follow_blueprint
app.register_blueprint(follow_blueprint)


@lru_cache(maxsize=1)
def dataset():return load()


@lru_cache(maxsize=48)
def pipeline(exercise,key):
    if exercise not in EXERCISES or key not in NAMES:raise ValueError('请选择已有动作与模型')
    return pickle.loads((ROOT/'models'/f'{exercise}_{key}.pkl').read_bytes())


def integer(value,low,high):
    value=int(value)
    if not low<=value<=high:raise ValueError('参数超出范围')
    return value


def examples():
    p=ROOT/'web/media/examples.json'
    return json.loads(p.read_text('utf8')) if p.exists() else []


def error_dictionary():
    descriptions={'CORRECT':'符合本数据集动作标注要求','ERR_ARM_FORWARD':'手臂偏离身体侧向平面',
       'ERR_ELEVATED_SHOULDER':'运动侧肩部上提','ERR_HEAD_TO_SIDE':'头部侧倾',
       'ERR_LOW_ABDUCTION':'侧平举幅度不足','ERR_BENT_ARM':'肘部弯曲',
       'ERR_KNEES_INSIDE':'膝或踝向内偏移','ERR_TORSO_TO_SIDE':'躯干侧倾',
       'ERR_SHALLOW_SQUAT':'下蹲幅度不足','ERR_KNEES_FORWARD':'膝部超出脚尖（数据集标注项）',
       'ERR_LIFTED_HEELS':'脚跟抬起','ERR_TORSO_FORWARD':'躯干前倾',
       'ERR_TORSO_ROTATION':'躯干旋转','ERR_ARM_TO_SIDE':'手臂向侧方偏移'}
    return descriptions


@app.errorhandler(ValueError)
def bad_input(error):return jsonify(error=str(error)),400


@app.errorhandler(413)
def too_large(error):return jsonify(error='输入超过6MB，请录制单次动作'),413


@app.get('/')
def home():return send_from_directory(ROOT/'web','index.html')


@app.get('/figures/<path:name>')
def figures(name):return send_from_directory(ROOT/'figures',name)


@app.get('/api/results')
def results():
    rows=read_json('benchmark.json');selected={}
    for ex in EXERCISES:
        row=max((r for r in rows if r['exercise']==ex),key=lambda r:r['validation']['macro_f1'])
        selected[str(ex)]=row['key']
    expanded=read_json('additional_benchmark.json') if (ROOT/'results/additional_benchmark.json').exists() else []
    return jsonify(benchmark=rows+expanded,additional_studies=read_json('additional_studies.json') if (ROOT/'results/additional_studies.json').exists() else [],studies=read_json('studies.json'),data=read_json('data.json'),
       protocol=read_json('protocol.json'),exercises=EXERCISES,quality=QUALITY,names=NAMES,
       selected=selected,examples=examples(),error_dictionary=error_dictionary(),angle_names=ANGLE_NAMES)


@app.get('/api/sample')
def sample():
    d=dataset();i=integer(request.args.get('index',0),0,len(d['y'])-1)
    seq=raw_sequence(i);a,_=frame_features(seq)
    return jsonify(index=i,world=seq.tolist(),features=a.tolist(),truth=int(d['y'][i]),
            exercise=int(d['exercise'][i]),person=int(d['person'][i]),group=int(d['group'][i]),
            view=int(d['view'][i]),angle=int(d['angle'][i]),error=str(d['error'][i]))


@app.get('/api/example/<int:group>')
def example(group):
    d=dataset();ix=np.flatnonzero((d['group']==group)&(d['view']==1))
    if len(ix)!=1:raise ValueError('未找到对应动作')
    i=int(ix[0]);seq=raw_sequence(i);angles,_=frame_features(seq)
    # The downloaded arrays were verified to contain normalized x/y, despite
    # the dataset page describing them as pixels. Do not normalize twice.
    row=next((r for r in examples() if r['group']==group),None)
    if row is None:raise ValueError('该样本未提供视频片段')
    world_name=next((ROOT/'data').rglob(f"ex{d['exercise'][i]}_*_cam1_3d.npy"),None)
    mapping=read_json('data.json')['original_person_mapping']
    person=next(k for k,v in mapping.items() if v==int(d['person'][i]))
    image_file=next((ROOT/'data').rglob(f"ex{d['exercise'][i]}_{person}_cam1_2d.npy"))
    image=np.array(np.load(image_file,mmap_mode='r')[d['first'][i]:d['last'][i]+1])
    return jsonify(index=i,world=seq.tolist(),image=image.tolist(),features=angles.tolist(),
        truth=int(d['y'][i]),exercise=int(d['exercise'][i]),person=int(d['person'][i]),
        error=str(d['error'][i]),fps=30,file=row['file'],frames=len(seq))


@app.get('/api/errors')
def errors():
    ex=integer(request.args.get('exercise',6),1,7);key=request.args.get('model','lda')
    if ex not in EXERCISES or key not in NAMES:raise ValueError('未知模型')
    d=dataset();r=np.load(ROOT/'results'/f'{ex}_{key}_predictions.npz');ix=r['indices'];pred=r['prediction'];truth=r['truth']
    mask=(pred!=truth) if request.args.get('only','1')=='1' else np.ones(len(ix),dtype=bool)
    if request.args.get('truth','')!='':mask&=truth==integer(request.args['truth'],0,1)
    if request.args.get('prediction','')!='':mask&=pred==integer(request.args['prediction'],0,1)
    positions=np.flatnonzero(mask)
    return jsonify(total=len(positions),metrics=metrics(truth,pred),samples=[{'index':int(ix[j]),'truth':int(truth[j]),
        'prediction':int(pred[j]),'person':int(d['person'][ix[j]]),'view':int(d['view'][ix[j]]),
        'angle':int(d['angle'][ix[j]]),'error':str(d['error'][ix[j]])} for j in positions[:100]])


@app.post('/api/predict')
def predict():
    body=request.get_json(silent=True)
    if not isinstance(body,dict):raise ValueError('需要JSON输入')
    ex=integer(body.get('exercise',6),1,7);keys=body.get('models',['lda','mlp'])
    if ex not in EXERCISES or not isinstance(keys,list) or not 1<=len(keys)<=4 or any(k not in NAMES for k in keys):
        raise ValueError('请选择1—4个已有模型')
    truth=None;i=None
    if 'index' in body:
        d=dataset();i=integer(body['index'],0,len(d['y'])-1)
        if int(d['exercise'][i])!=ex:raise ValueError('样本与动作类别不一致')
        raw=raw_sequence(i);truth=int(d['y'][i])
    else:
        try:raw=np.asarray(body.get('world'),dtype=float)
        except (TypeError,ValueError):raise ValueError('姿态数据格式错误')
    try:x,s,static=extract(raw);angles,_=frame_features(raw)
    except ValueError:
        if i is not None:raise
        from partial_pose import compare_visible
        reference=np.median(dataset()['seq'][(dataset()['exercise']==ex)&(dataset()['person']<4)&(dataset()['y']==0)],axis=0)
        return jsonify(compare_visible(raw,reference))
    out=[]
    with threadpool_limits(2):
        for key in dict.fromkeys(keys):
            p=pipeline(ex,key);v={'x':x,'seq':s,'static':static}[p.representation]
            start=time.perf_counter();score=p.scores(v[None])[0];prediction=int(p.estimator.classes[score.argmax()]);ms=(time.perf_counter()-start)*1000
            out.append({'key':key,'prediction':prediction,'scores':score.tolist(),'milliseconds':ms})
    reference=np.median(dataset()['seq'][(dataset()['exercise']==ex)&(dataset()['person']<4)&(dataset()['y']==0)],axis=0)
    return jsonify(results=out,truth=truth,index=i,frames=len(raw),features=angles.tolist(),reference=reference.tolist())


@app.get('/api/export/results.csv')
def export():
    stream=io.StringIO();writer=csv.writer(stream);writer.writerow(['exercise','model','test_n','correct','accuracy','macro_f1','train_seconds'])
    rows=read_json('benchmark.json')+(read_json('additional_benchmark.json') if (ROOT/'results/additional_benchmark.json').exists() else [])
    for r in rows:writer.writerow([r['exercise'],r['name'],r['test']['n'],r['test']['correct'],r['test']['accuracy'],r['test']['macro_f1'],r['train_seconds']])
    return Response('\ufeff'+stream.getvalue(),mimetype='text/csv',headers={'Content-Disposition':'attachment; filename=results.csv'})


if __name__=='__main__':
    app.run(host='127.0.0.1',port=8880,debug=False,threaded=True)
