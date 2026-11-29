"""Rebuild research figures exclusively from recorded predictions and source data."""
import csv
import json
from pathlib import Path
import pickle
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from data import ROOT,load,read_json,save_json,raw_sequence
from features import EXERCISES,ANGLE_NAMES,frame_features
from experiments import NAMES,metrics

plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['SimSun','Microsoft YaHei','DejaVu Sans'],
 'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
 'figure.dpi':160,'savefig.dpi':220,'axes.titlepad':12,'axes.labelcolor':'#34445b','text.color':'#34445b'})
COLORS=['#3569ac','#cb8551','#45968b'];FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)


def save(name):
    plt.savefig(FIG/(name+'.png'),bbox_inches='tight',facecolor='white');plt.close()


def main():
    d=load();b=read_json('benchmark.json');s=read_json('studies.json');info=read_json('data.json')
    selected={ex:max((r for r in b if r['exercise']==ex),key=lambda r:r['validation']['macro_f1']) for ex in EXERCISES}
    fig,axs=plt.subplots(1,3,figsize=(13,6.6),sharey=True)
    for ax,(ex,name),color in zip(axs,EXERCISES.items(),COLORS):
        rows=[r for r in b if r['exercise']==ex];y=np.arange(len(rows));ax.barh(y,[r['test']['accuracy']*100 for r in rows],color=color,alpha=.85)
        ax.set_yticks(y,[r['name'] for r in rows]);ax.set_xlim(0,100);ax.set_xlabel('固定测试人员准确率 / %');ax.set_title(name);ax.invert_yaxis();ax.axvline(50,color='#b8c1cb',linestyle=':',linewidth=1)
        for i,r in enumerate(rows):ax.text(r['test']['accuracy']*100+1,i,f"{r['test']['accuracy']*100:.1f}",va='center',fontsize=8)
    fig.tight_layout();save('comparison')
    fig,axs=plt.subplots(1,3,figsize=(12,3.6),sharey=True)
    for ax,(ex,name) in zip(axs,EXERCISES.items()):
        for key,color in zip(['lda','svm','mlp'],COLORS):
            rows=sorted([r for r in s['loso'] if r['exercise']==ex and r['key']==key],key=lambda r:r['test_person'])
            ax.plot(range(1,6),[r['test']['accuracy']*100 for r in rows],'o-',label=NAMES[key],color=color,markersize=4)
        ax.set_xticks(range(1,6),[f'P{i:02d}' for i in range(1,6)]);ax.set_title(name);ax.set_ylim(40,100);ax.set_xlabel('留出的测试人员');ax.grid(axis='y',alpha=.15)
    axs[0].set_ylabel('准确率 / %');axs[-1].legend(fontsize=8);fig.tight_layout();save('loso')
    for study,name,field in [('ablation','ablation','name'),('grouping','grouping','name')]:
        fig,axs=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
        for ax,(ex,title),color in zip(axs,EXERCISES.items(),COLORS):
            rows=[r for r in s[study] if r['exercise']==ex];ax.bar(range(len(rows)),[r['test']['accuracy']*100 for r in rows],color=color)
            labels=[r[field].replace('时序统计与空间结构','时序+空间').replace('未旋转的相机坐标','相机坐标').replace('完整特征不降维','不降维').replace('按视角样本随机划分','视角随机').replace('按动作重复分组划分','动作分组').replace('按人员隔离划分','人员隔离') for r in rows]
            ax.set_xticks(range(len(rows)),labels,rotation=20,ha='right');ax.set_title(title);ax.set_ylim(0,100);ax.grid(axis='y',alpha=.15)
            for i,r in enumerate(rows):ax.text(i,r['test']['accuracy']*100+1,f"{r['test']['accuracy']*100:.1f}",ha='center',fontsize=9)
        axs[0].set_ylabel('准确率 / %');fig.tight_layout();save(name)
    fig,ax=plt.subplots(figsize=(8.6,3.5))
    for ex,color in zip(EXERCISES,COLORS):
        rows=[r for r in s['viewpoint'] if r['exercise']==ex];ax.plot(range(3),[r['test']['accuracy']*100 for r in rows],'o-',color=color,label=EXERCISES[ex])
    ax.set_xticks(range(3),['|角度| ≤ 20°','20° < |角度| ≤ 50°','50° < |角度| ≤ 90°']);ax.set_ylabel('准确率 / %');ax.set_ylim(40,100);ax.legend();ax.grid(axis='y',alpha=.2);save('viewpoint')
    fig,axs=plt.subplots(1,3,figsize=(12,3.4),sharey=True)
    for ax,(ex,title) in zip(axs,EXERCISES.items()):
        for key,color in zip(['mlp','cnn'],COLORS):
            best=max([r for r in read_json('search.json') if r['id']==f'{ex}_{key}'],key=lambda r:r['validation']['macro_f1'])
            h=best['history'];ax.plot([r['epoch'] for r in h],[r['train_ce'] for r in h],color=color,label=NAMES[key]+' 训练')
            ax.plot([r['epoch'] for r in h],[r['val_ce'] for r in h],'--',color=color,label=NAMES[key]+' 验证')
        ax.set_title(title);ax.set_xlabel('训练轮数');ax.grid(alpha=.15)
    axs[0].set_ylabel('交叉熵损失');axs[-1].legend(fontsize=7);fig.tight_layout();save('training')
    fig,axs=plt.subplots(1,3,figsize=(10,3.4))
    for ax,(ex,title) in zip(axs,EXERCISES.items()):
        row=selected[ex];cm=np.array(row['test']['confusion']);ax.imshow(cm,cmap='Blues',vmin=0,vmax=cm.max());ax.set_xticks([0,1],['符合','偏差']);ax.set_yticks([0,1],['符合','偏差']);ax.set_xlabel('预测类别');ax.set_ylabel('真实类别');ax.set_title(title+'\n'+row['name'],fontsize=10)
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>.6*cm.max() else '#34445b',fontsize=14)
    fig.tight_layout();save('confusion')
    fig,ax=plt.subplots(figsize=(8.5,3.5))
    for ex,color in zip(EXERCISES,COLORS):
        rows=[r for r in s['pca'] if r['exercise']==ex];ax.plot(range(len(rows)),[r['validation']['macro_f1'] for r in rows],'o-',label=EXERCISES[ex],color=color)
    ax.set_xticks(range(5),['8','16','32','64','不降维']);ax.set_ylabel('验证 Macro-F1');ax.set_xlabel('PCA维数');ax.legend();ax.grid(alpha=.2);save('pca')
    fig,axs=plt.subplots(1,3,figsize=(11,3.4),sharey=True)
    for ax,(ex,title) in zip(axs,EXERCISES.items()):
        rows=[r for r in s['clustering'] if r['exercise']==ex];ax.bar(range(3),[r['test']['ari'] for r in rows],color=COLORS);ax.set_xticks(range(3),[r['name'] for r in rows]);ax.set_title(title);ax.axhline(0,color='#a0aaba',linewidth=.8)
    axs[0].set_ylabel('测试调整兰德指数 ARI');fig.tight_layout();save('clustering')
    # Coverage by physical viewing angle; all excluded observations are counted.
    original=list(csv.DictReader((ROOT/'data/Segmentation.csv').open(encoding='utf8'),delimiter=';'))
    excluded={(r['group'],r['view']) for r in info['excluded']};coverage=[]
    for lo,hi in [(0,20),(21,50),(51,90)]:
        all_pairs=[(i,v) for i,r in enumerate(original) for v in [1,2,3] if lo<=abs(45*(v-1)-int(r['person_orientation']))<=hi]
        keep=sum(pair not in excluded for pair in all_pairs);coverage.append({'angle':[lo,hi],'all':len(all_pairs),'retained':keep,'coverage':keep/len(all_pairs)})
    fig,ax=plt.subplots(figsize=(7.3,3.2));ax.bar(range(3),[r['coverage']*100 for r in coverage],color=COLORS);ax.set_xticks(range(3),['0—20°','21—50°','51—90°']);ax.set_ylim(0,105);ax.set_xlabel('观察角度绝对值');ax.set_ylabel('视角样本保留率 / %')
    for i,r in enumerate(coverage):ax.text(i,r['coverage']*100+1,f"{r['retained']}/{r['all']}",ha='center')
    save('coverage')
    # Frame-level illustration from the real synchronized video and stored landmarks.
    import cv2
    examples=json.loads((ROOT/'web/media/examples.json').read_text('utf8'))
    fig,axs=plt.subplots(2,3,figsize=(10.2,8.1));bones=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,31),(28,32)]
    chosen=[]
    for col,(ex,title) in enumerate(EXERCISES.items()):
        for row,truth in enumerate([0,1]):
            item=next(r for r in examples if r['exercise']==ex and r['truth']==truth);cap=cv2.VideoCapture(str(ROOT/'web/media'/item['file']));cap.set(cv2.CAP_PROP_POS_FRAMES,(item['last_frame']-item['first_frame'])//2);ok,image=cap.read();cap.release();assert ok
            ax=axs[row,col];ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(title+' · '+('符合标注要求' if truth==0 else '执行偏差'),fontsize=11)
            src=next((ROOT/'data').rglob(f'ex{ex}_Vasil_cam1_2d.npy'));p=np.load(src,mmap_mode='r')[(item['first_frame']+item['last_frame'])//2]
            for a,z in bones:ax.plot([p[a,0]*image.shape[1],p[z,0]*image.shape[1]],[p[a,1]*image.shape[0],p[z,1]*image.shape[0]],color='#37e2c1',linewidth=1.7)
            chosen.append(item['group'])
    fig.tight_layout();save('real_examples')
    fig,axs=plt.subplots(1,3,figsize=(11,3.5))
    for ax,(ex,title),k in zip(axs,EXERCISES.items(),[7,3,12]):
        for truth,color in zip([0,1],COLORS):
            item=next(r for r in examples if r['exercise']==ex and r['truth']==truth);ix=np.flatnonzero((d['group']==item['group'])&(d['view']==1))[0];a,_=frame_features(raw_sequence(ix));ax.plot(np.linspace(0,1,len(a)),a[:,k],color=color,label='符合' if truth==0 else '偏差')
        ax.set_title(title);ax.set_xlabel('归一化动作进度');ax.set_ylabel(ANGLE_NAMES[k]);ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();save('trajectories')
    summary={'selected':{str(ex):r['id'] for ex,r in selected.items()},'coverage':coverage,'unique_retained_groups':int(len(np.unique(d['group']))),
             'counts_by_person':{str(p):int((d['person']==p).sum()) for p in range(5)},
             'counts_by_exercise':{str(ex):{'physical':sum(int(r['exercise_id'])==ex for r in original),'retained':int((d['exercise']==ex).sum()),'test':int(((d['exercise']==ex)&(d['person']==4)).sum())} for ex in EXERCISES},
             'example_groups':chosen,'loso':[],'error_types':[]}
    for ex in EXERCISES:
        for key in ['lda','svm','mlp']:
            rows=[r for r in s['loso'] if r['exercise']==ex and r['key']==key];a=np.array([r['test']['accuracy'] for r in rows]);f=np.array([r['test']['macro_f1'] for r in rows]);summary['loso'].append({'exercise':ex,'key':key,'mean_accuracy':float(a.mean()),'std_accuracy':float(a.std(ddof=1)),'mean_macro_f1':float(f.mean())})
        r=selected[ex];rec=np.load(ROOT/'results'/f"{r['id']}_predictions.npz");ix=rec['indices'];pred=rec['prediction']
        for code in np.unique(d['error'][ix]):
            mask=d['error'][ix]==code;summary['error_types'].append({'exercise':ex,'model':r['key'],'error':str(code),'n':int(mask.sum()),'correct':int((pred[mask]==d['y'][ix][mask]).sum()),'accuracy':float((pred[mask]==d['y'][ix][mask]).mean())})
    save_json('interpretation.json',summary)
    print('Generated',len(list(FIG.glob('*.png'))),'real-data figures; summary saved',flush=True)


if __name__=='__main__':main()
