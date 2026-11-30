"""Plots for the completed additional experiments; all values come from saved records."""
from pathlib import Path
import json
import numpy as np

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(__file__).resolve().parent;read=lambda n:json.loads((root/'results'/n).read_text('utf8'))
    old,new=read('benchmark.json'),read('additional_benchmark.json');search=read('additional_search.json');studies=read('additional_studies.json')
    exnames={1:'右臂侧平举',6:'深蹲',7:'右肩后伸'}
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
    for ex in exnames:
        rows=[r for r in old+new if r['exercise']==ex];fig,ax=plt.subplots(figsize=(8,8),layout='constrained');positions=np.arange(len(rows))
        ax.barh(positions,[100*r['test']['accuracy'] for r in rows],color=['#8997a9' if r in old else '#326bc0' for r in rows])
        ax.set(yticks=positions,yticklabels=[r['name'] for r in rows],xlim=(0,102),xlabel='P05准确率 / %',title=exnames[ex]+'：基础与扩展配置完整比较');ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
        for i,r in enumerate(rows):ax.text(100*r['test']['accuracy']+.5,i,f"{100*r['test']['accuracy']:.1f}",va='center',fontsize=8)
        fig.savefig(root/'figures'/f'additional_comparison_{ex}.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,ex in zip(axs,exnames):
        chosen=next(r for r in new if r['exercise']==ex and r['key']=='rnn');trial=next(r for r in search if r['id']==chosen['id'] and r['params']==chosen['params']);hist=trial['history']
        ax.plot([v['epoch'] for v in hist],[v['train_ce'] for v in hist],label='训练',color='#326bc0');ax.plot([v['epoch'] for v in hist],[v['val_ce'] for v in hist],label='验证',color='#b7633e');ax.axvline(trial['epochs'],ls=':',color='#555')
        ax.set(title=exnames[ex],xlabel='轮次',ylabel='RNN交叉熵');ax.legend();ax.grid(alpha=.15)
    fig.savefig(root/'figures/additional_rnn_training.png');plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(11,4.2),layout='constrained')
    labels={'lvq':'LVQ','student_t':'Student-t','crc':'CRC'}
    for ax,ex in zip(axs,exnames):
        for key,color in zip(labels,['#326bc0','#b7633e','#38856c']):
            rows=sorted([r for r in studies if r['exercise']==ex and r['key']==key],key=lambda r:r['test_person'])
            ax.plot(range(1,6),[100*r['test']['accuracy'] for r in rows],'-o',label=labels[key],color=color)
        ax.set(title=exnames[ex],xlabel='留出测试人员',ylabel='准确率 / %',xticks=range(1,6),ylim=(30,100));ax.legend(fontsize=8);ax.grid(alpha=.15)
    fig.savefig(root/'figures/additional_loso.png');plt.close(fig)
    print('Rebuilt 5 additional experiment figures.')

if __name__=='__main__':main()
