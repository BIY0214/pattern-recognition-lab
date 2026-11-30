"""Local Flask demonstration; inference uses the saved handwritten models."""
from pathlib import Path
import json,pickle,io,base64,time,argparse
import numpy as np
from PIL import Image,UnidentifiedImageError
from flask import Flask,request,jsonify,send_from_directory,send_file
from threadpoolctl import threadpool_limits
from features import normalize,hog
from algorithms import distances
from data import ROOT
from catalog import entries
from report_content import DETAILS
from extended_catalog import entries as extended_entries, DETAILS as EXTENDED_DETAILS

EXTENDED_RESULTS=ROOT/'results'/'expansion_20261022'

app=Flask(__name__,static_folder='web',static_url_path='/web');app.config['MAX_CONTENT_LENGTH']=6*1024*1024
cache={}


def read(name,default=None):
    path=ROOT/'results'/name
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default


def read_extended(name,default=None):
    path=EXTENDED_RESULTS/name
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else default


def prediction_path(key):
    if key.startswith('mnist_Ext_'):
        return EXTENDED_RESULTS/('mnist_'+key[len('mnist_'):]+'_predictions.npz')
    if key.startswith('Ext_'):
        return EXTENDED_RESULTS/('course_'+key+'_predictions.npz')
    return ROOT/'results'/(key+'_predictions.npz')


def model(key):
    allowed=[p.stem for p in (ROOT/'models').glob('*.pkl')]
    if key not in allowed:raise ValueError('模型不存在')
    if key not in cache:
        with (ROOT/'models'/(key+'.pkl')).open('rb') as f:cache[key]=pickle.load(f)
    return cache[key]


def data(dataset):
    if dataset not in ['teacher','mnist']:raise ValueError('数据来源不存在')
    cachekey='data_'+dataset
    if cachekey in cache:return cache[cachekey]
    if dataset=='mnist':
        with np.load(ROOT/'data'/'mnist_subset_processed.npz') as d:
            cache[cachekey]=(d['test'],d['test_y'],np.arange(len(d['test_y'])))
    else:
        split=read('split_20261014.json');ids=np.array([r['index'] for r in split if r['split']=='test'])
        with np.load(ROOT/'data'/'teacher_processed.npz') as d:cache[cachekey]=(d['center'][ids],d['y'][ids],ids)
    return cache[cachekey]


def decision_explanation(p,z):
    m=p.model
    if type(m).__name__=='CART':
        node=m.root;steps=[]
        while 'feature' in node:
            f,t=node['feature'],node['threshold'];left=bool(z[f]<=t)
            steps.append({'component':f+1,'value':float(z[f]),'threshold':float(t),'branch':'左支' if left else '右支'})
            node=node['left'] if left else node['right']
        return {'kind':'tree','title':'实际决策路径','steps':steps,
          'note':'PC 坐标经过 PCA 与训练 RMS 缩放，不能直接解释为原图单个像素。'}
    return None


@app.get('/')
def home():return send_from_directory(ROOT/'web','index.html')


@app.get('/favicon.ico')
def favicon():return '',204


@app.get('/api/results')
def results():
    names=['audit','benchmark','tuning','ablations','stability','robustness','augmentation','learning_curves',
           'similarity_audit','grouped_results','mnist_benchmark','mnist_full_scale','cross_domain','mnist_audit','paired_comparisons','leakage_demonstration','ensemble_members','environment',
           'training_histories','mnist_paired_scale','cart_decision_case']
    expansion={n:read_extended(n+'.json',[]) for n in ['course_benchmark','mnist_benchmark','group097_benchmark',
        'course_tuning','mnist_tuning','group097_tuning','cross_domain','robustness','feature_ablations','learning_curves','tree_feature_study']}
    return jsonify({**{n:read(n+'.json',[]) for n in names},'catalog':entries()+extended_entries(),
                    'theory_details':{**DETAILS,**EXTENDED_DETAILS},'expansion':expansion,
                    'method_counts':{'original':18,'added':17,'variants':2},
                    'models':[p.stem for p in sorted((ROOT/'models').glob('*.pkl'))]})


@app.get('/api/samples')
def samples():
    dataset=request.args.get('dataset','teacher');key=request.args.get('model','MLP')
    ims,y,ids=data(dataset);limit=min(max(int(request.args.get('limit',60)),1),200)
    if dataset=='mnist' and not key.startswith('mnist_'):key='mnist_'+key
    predpath=prediction_path(key)
    if predpath.exists():
        saved=np.load(predpath);pred=saved['prediction']
        if 'index' in saved:
            lookup={int(i):int(p) for i,p in zip(saved['index'],pred)}
            pred=np.array([lookup[int(i)] for i in ids])
    else:pred=model(key).predict(ims)
    error=request.args.get('errors','0')=='1'
    chosen=np.flatnonzero(pred!=y) if error else np.arange(len(y))
    truth=request.args.get('truth');guessed=request.args.get('prediction')
    if truth is not None:chosen=chosen[y[chosen]==int(truth)]
    if guessed is not None:chosen=chosen[pred[chosen]==int(guessed)]
    if request.args.get('spread','0')=='1' and len(chosen)>limit:
        chosen=chosen[np.linspace(0,len(chosen)-1,limit).astype(int)]
    return jsonify({'total':len(chosen),'samples':[{'position':int(i),'index':int(ids[i]),'label':int(y[i]),'prediction':int(pred[i]),
                    'image':f'/api/image?dataset={dataset}&position={i}'} for i in chosen[:limit]]})


@app.get('/api/expansion/history')
def expansion_history():
    dataset=request.args.get('dataset','mnist');name=request.args.get('name','Ext_Gradient_Boosting')
    if dataset not in ['course','mnist','group097'] or name not in {r['key'] for r in extended_entries()}:
        return jsonify(error='实验或算法不存在'),400
    path=EXTENDED_RESULTS/(dataset+'_'+name+'_history.json')
    if not path.exists():return jsonify(name=name,series=[],definition='该方法没有逐轮训练记录')
    values=json.loads(path.read_text(encoding='utf8'))
    if name=='Ext_AdaBoost_SAMME':
        values=[r['training_error'] for r in values];definition='累计集成的训练错误率'
    else:
        definition={'Ext_LVQ':'在线错分次数','Ext_Kernel_Perceptron':'字典在线错分次数',
            'Ext_Passive_Aggressive':'在线平均间隔损失','Ext_Logistic_OVR':'轮末Bernoulli交叉熵 + L2',
            'Ext_Gradient_Boosting':'训练多项交叉熵（首项为提升前）'}.get(name,'训练记录')
    return jsonify(name=name,series=values,definition=definition)


@app.get('/api/image')
def image():
    ims,y,ids=data(request.args.get('dataset','teacher'));pos=int(request.args.get('position',0))
    if not 0<=pos<len(ims):return jsonify(error='样本编号越界'),400
    im=Image.fromarray(np.uint8((1-ims[pos])*255)).resize((140,140),Image.Resampling.NEAREST)
    b=io.BytesIO();im.save(b,format='PNG');b.seek(0);return send_file(b,mimetype='image/png')


@app.get('/api/figure/<name>')
def research_figure(name):
    allowed={'system_pipeline','feature_pipeline','knn_vote','svm_margin','mlp_network',
             'training_history','mnist_paired_errors','cart_actual_path',
             'bayes_decision','fisher_projection','pca_representation','forest_aggregation'}
    if name not in allowed:return jsonify(error='图表不存在'),404
    return send_from_directory(ROOT/'figures',name+'.png')


@app.get('/api/compare')
def compare_saved():
    """Compare stored predictions on one aligned test partition, without fitting."""
    dataset=request.args.get('dataset','mnist');_,y,ids=data(dataset)
    keys=[request.args.get('a','mnist_MLP'),request.args.get('b','mnist_full_MLP')]
    available={p.stem for p in (ROOT/'models').glob('*.pkl')}
    predictions=[]
    for key in keys:
        if key not in available or key.startswith('mnist_')!=(dataset=='mnist'):
            return jsonify(error='请选择同一数据来源的两个保存模型'),400
        path=prediction_path(key)
        if not path.exists():return jsonify(error='该模型没有独立保存的预测记录'),400
        with np.load(path) as saved:
            if 'index' in saved:
                lookup={int(i):(int(t),int(p)) for i,t,p in zip(saved['index'],saved['y'],saved['prediction'])}
                aligned=[lookup[int(i)] for i in ids]
                truth,pred=np.array(aligned).T
            else:truth,pred=saved['y'].copy(),saved['prediction'].copy()
        if not np.array_equal(truth,y):raise ValueError('保存标签与当前测试分区不一致')
        predictions.append(pred)
    a,b=predictions;ca=a==y;cb=b==y;disagree=np.flatnonzero(a!=b)
    return jsonify(n=len(y),a=keys[0],b=keys[1],both_correct=int((ca&cb).sum()),
        a_only=int((ca&~cb).sum()),b_only=int((~ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),
        disagreement_count=len(disagree),samples=[{'position':int(i),'index':int(ids[i]),
          'truth':int(y[i]),'a':int(a[i]),'b':int(b[i]),
          'image':f'/api/image?dataset={dataset}&position={i}'} for i in disagree[:60]])


@app.post('/api/predict/compare')
def compare_input():
    """Decode one input once, then evaluate frozen models on identical pixels."""
    try:
        body=request.get_json() or {};keys=body.get('models',[])
        if not isinstance(keys,list) or not 2<=len(keys)<=6 or len(set(keys))!=len(keys):
            raise ValueError('请选择2至6个不同模型')
        if not all(isinstance(key,str) for key in keys):raise ValueError('模型名称无效')
        if 'position' in body:
            ims,y,ids=data(body.get('dataset','teacher'));pos=int(body['position'])
            if not 0<=pos<len(ims):raise ValueError('样本编号越界')
            a=ims[pos];truth=int(y[pos]);source='独立测试样本'
        else:
            payload=body.get('image','').split(',',1)[-1]
            im=Image.open(io.BytesIO(base64.b64decode(payload,validate=True)))
            a=normalize(im);truth=None;source='手写或上传图像'
        if float(a.sum())<1e-8:raise ValueError('未检测到有效笔画，请写入数字或选择图片')
        outputs=[]
        for key in keys:
            start=time.perf_counter();p=model(key);s=p.scores(a[None])[0]
            if not np.isfinite(s).all():raise ValueError('模型输出非有限数值')
            order=np.argsort(-s,kind='stable')
            outputs.append({'model':key,'prediction':int(p.model.classes[order[0]]),
                'top_labels':[int(p.model.classes[j]) for j in order[:3]],
                'scores':[float(v) for v in s],'milliseconds':(time.perf_counter()-start)*1000})
        b=io.BytesIO();Image.fromarray(np.uint8((1-a)*255)).resize((140,140),Image.Resampling.NEAREST).save(b,format='PNG')
        return jsonify(results=outputs,truth=truth,input_source=source,
            normalized='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode(),
            note='同一图像只解码与规范化一次；各模型使用各自保存的特征管线。得分尺度不同，比较类别排序。')
    except (ValueError,KeyError,UnidentifiedImageError,IndexError,TypeError) as e:
        return jsonify(error=str(e)),400


@app.post('/api/predict')
def predict():
    try:
        if request.is_json:
            body=request.get_json();key=body.get('model','MLP')
            if 'position' in body:
                ims,y,ids=data(body.get('dataset','teacher'));pos=int(body['position'])
                if not 0<=pos<len(ims):raise ValueError('样本编号越界')
                a=ims[pos];truth=int(y[pos]);input_source='独立测试样本'
            else:
                payload=body.get('image','').split(',',1)[-1]
                im=Image.open(io.BytesIO(base64.b64decode(payload,validate=True)))
                a=normalize(im);truth=None;input_source='手写画布'
        else:
            key=request.form.get('model','MLP');im=Image.open(request.files['image'].stream);a=normalize(im);truth=None;input_source='上传图像'
        if float(a.sum())<1e-8:raise ValueError('未检测到有效笔画，请写入数字或选择图片')
        start=time.perf_counter();p=model(key);z=p.transform(a[None]);s=p.model.scores(z)[0]
        prediction=int(p.model.classes[s.argmax()]);elapsed=(time.perf_counter()-start)*1000
        probs=np.exp(s-s.max());probs/=probs.sum()
        normalized=Image.fromarray(np.uint8((1-a)*255)).resize((140,140),Image.Resampling.NEAREST)
        b=io.BytesIO();normalized.save(b,format='PNG')
        # Nearest training examples in that model's feature space.
        if key.startswith('mnist_'):
            d=np.load(ROOT/'data'/'mnist_subset_processed.npz');base=d['images'];labels=d['y']
        else:
            d=np.load(ROOT/'data'/'teacher_processed.npz');sp=read('split_20261014.json')
            ix=np.array([r['index'] for r in sp if r['split']!='test']);base=d['center'][ix];labels=d['y'][ix]
        transform_key=key+'_train_features'
        if transform_key not in cache:cache[transform_key]=p.transform(base)
        nearest=np.argsort(distances(z,cache[transform_key])[0],kind='stable')[:5]
        neighbors=[]
        for i in nearest:
            n=io.BytesIO();Image.fromarray(np.uint8((1-base[i])*255)).resize((90,90),Image.Resampling.NEAREST).save(n,format='PNG')
            neighbors.append({'label':int(labels[i]),'image':'data:image/png;base64,'+base64.b64encode(n.getvalue()).decode()})
        return jsonify(model=key,input_source=input_source,prediction=prediction,truth=truth,milliseconds=elapsed,scores=[{'label':int(c),'value':float(v),'normalized_score':float(q)} for c,v,q in zip(p.model.classes,s,probs)],
                       normalized='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode(),neighbors=neighbors,
                       neighbor_scope=f'在 {len(base)} 张训练参考图中检索；用于形态对照，不作为所有模型的决策解释。',
                       explanation=decision_explanation(p,z[0]),
                       score_note='归一化判别分数仅作可视化，不是经过校准的正确概率。')
    except (ValueError,KeyError,UnidentifiedImageError,IndexError) as e:return jsonify(error=str(e)),400


@app.get('/api/export/<name>')
def export(name):
    if name in ['expansion_course.csv','expansion_mnist.csv','expansion_group097.csv','expansion_plan.json']:
        filename={'expansion_course.csv':'course_benchmark.csv','expansion_mnist.csv':'mnist_benchmark.csv',
                  'expansion_group097.csv':'group097_benchmark.csv','expansion_plan.json':'plan.json'}[name]
        return send_from_directory(EXTENDED_RESULTS,filename,as_attachment=True)
    if name not in ['benchmark.csv','test_predictions.csv','ablations.csv','manifest.json','experiment_plan.json']:
        return jsonify(error='文件不存在'),404
    return send_from_directory(ROOT/'results',name,as_attachment=True)


@app.errorhandler(413)
def too_large(e):return jsonify(error='图片超过 6 MB，请缩小后重试'),413


@app.errorhandler(ValueError)
def invalid_argument(e):return jsonify(error=str(e)),400


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--port',type=int,default=8765);args=ap.parse_args()
    with threadpool_limits(2):app.run(host='127.0.0.1',port=args.port,debug=False)
