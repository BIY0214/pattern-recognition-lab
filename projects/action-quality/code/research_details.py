"""Rebuild detailed report plots from frozen search and prediction records; no fitting."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
EX={1:'右臂侧平举',6:'深蹲',7:'右肩后伸'}

def load():
    read=lambda n:json.loads((ROOT/'results'/n).read_text('utf8'))
    return read('benchmark.json'),read('search.json'),read('studies.json')

def main():
    b,s,studies=load();out=ROOT/'figures';out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    fig,axs=plt.subplots(2,3,figsize=(11.3,6.2),layout='constrained')
    for col,(key,param,title) in enumerate([('knn','k','加权kNN：近邻数量'),('svm','reg','线性SVM：正则系数'),('qda','shrink','QDA：协方差收缩')]):
        for ex,color in zip(EX,['#3265a8','#ba6131','#357e63']):
            rows=[r for r in s if r['id']==f'{ex}_{key}'];rows.sort(key=lambda r:r['params'][param])
            axs[0,col].plot([r['params'][param] for r in rows],[r['validation']['macro_f1'] for r in rows],'-o',label=EX[ex],color=color)
        axs[0,col].set(title=title,ylabel='验证 Macro-F1',xlabel=param,ylim=(0,1));axs[0,col].grid(alpha=.16)
        if key=='svm':axs[0,col].set_xscale('log')
    for ax,ex in zip(axs[1],EX):
        rows=[r for r in studies['pca'] if r['exercise']==ex]
        ax.plot(range(len(rows)),[r['validation']['macro_f1'] for r in rows],'-o',color='#3265a8')
        ax.set(xticks=range(len(rows)),xticklabels=[str(r['components'] or '全维') for r in rows],title=EX[ex]+'：固定LDA',xlabel='PCA维数',ylabel='验证 Macro-F1',ylim=(0,1));ax.grid(alpha=.16)
    axs[0,0].legend(fontsize=8)
    fig.savefig(out/'parameter_details.png');plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11.3,6.3),layout='constrained')
    for row,key in enumerate(['mlp','cnn']):
        for col,ex in enumerate(EX):
            chosen=next(r for r in b if r['exercise']==ex and r['key']==key)
            r=next(r for r in s if r['id']==chosen['id'] and r['params']==chosen['params'])
            hist=r['history'];epochs=[v['epoch'] for v in hist];ax=axs[row,col]
            ax.plot(epochs,[v['train_ce'] for v in hist],label='拟合人员 CE',color='#3265a8')
            ax.plot(epochs,[v['val_ce'] for v in hist],label='验证人员 CE',color='#ba6131')
            ax.axvline(r['epochs'],ls=':',color='#555',label=f"保留第{r['epochs']}轮")
            ax.set(title=EX[ex]+' / '+key.upper(),xlabel='训练轮次',ylabel='交叉熵');ax.grid(alpha=.15);ax.legend(fontsize=7)
    fig.savefig(out/'learning_details.png');plt.close(fig)
    data=np.load(ROOT/'data/processed.npz')
    names={'ERR_ARM_FORWARD':'手臂前移','ERR_BENT_ARM':'肘部弯曲','ERR_ELEVATED_SHOULDER':'肩部上提','ERR_HEAD_TO_SIDE':'头部侧倾','ERR_LOW_ABDUCTION':'幅度不足','ERR_KNEES_FORWARD':'膝部前移','ERR_KNEES_INSIDE':'膝踝内移','ERR_LIFTED_HEELS':'脚跟抬起','ERR_SHALLOW_SQUAT':'下蹲不足','ERR_TORSO_TO_SIDE':'躯干侧倾','ERR_ARM_TO_SIDE':'手臂侧移','ERR_TORSO_FORWARD':'躯干前倾','ERR_TORSO_ROTATION':'躯干旋转'}
    for ex in EX:
        rows=[r for r in b if r['exercise']==ex]
        codes=sorted(set(data['error'][(data['person']==4)&(data['exercise']==ex)])-{'CORRECT'})
        values=[]
        for r in rows:
            a=np.load(ROOT/'results'/f"{r['id']}_predictions.npz");errors=data['error'][a['indices']]
            values.append([np.mean(a['prediction'][errors==v]==1) for v in codes])
        f,ax=plt.subplots(figsize=(7.8,5.5),layout='constrained')
        im=ax.imshow(values,vmin=0,vmax=1,cmap='Blues',aspect='auto')
        ax.set(yticks=range(len(rows)),yticklabels=[r['name'] for r in rows],xticks=range(len(codes)),xticklabels=[names.get(c,c) for c in codes],title=EX[ex]+'：主要偏差类型召回率')
        ax.tick_params(axis='x',labelrotation=20,labelsize=10)
        for i,line in enumerate(values):
            for j,v in enumerate(line):ax.text(j,i,f'{v:.0%}',ha='center',va='center',fontsize=10,color='white' if v>.62 else '#172331')
        f.colorbar(im,ax=ax,label='召回率',shrink=.8)
        f.savefig(out/f'error_details_{ex}.png');plt.close(f)

    fig,axs=plt.subplots(1,3,figsize=(11.3,4.2),layout='constrained')
    for ax,ex in zip(axs,EX):
        rows=[r for r in b if r['exercise']==ex]
        for r in rows:
            ax.scatter(r['train_seconds'],r['test']['macro_f1'],s=24,color='#3265a8')
            ax.annotate(r['key'],(r['train_seconds'],r['test']['macro_f1']),xytext=(3,3),textcoords='offset points',fontsize=7)
        ax.set(xscale='log',xlabel='最终管线拟合时间 / s（对数轴）',ylabel='P05 Macro-F1',title=EX[ex]);ax.grid(alpha=.15)
    fig.savefig(out/'cost_details.png');plt.close(fig)
    print('Rebuilt 6 figures from frozen records; no model training.')

if __name__=='__main__':main()
