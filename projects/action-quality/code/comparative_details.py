"""Read-only comparison of saved predictions, training features and fixed video cases."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent
CASES={1:[1151,1154,1162,1164],6:[2742,2744,2748,2750],7:[4251,4254,4266,4268]}
REFS={1:1151,6:2742,7:4251}

def records():
    return json.loads((ROOT/'results/benchmark.json').read_text('utf8'))

def saved(row):
    return np.load(ROOT/'results'/f"{row['id']}_predictions.npz")

def paired(first,second):
    a,b=saved(first),saved(second)
    assert np.array_equal(a['indices'],b['indices']) and np.array_equal(a['truth'],b['truth'])
    ok_a=a['truth']==a['prediction'];ok_b=b['truth']==b['prediction']
    return {'both_correct':int((ok_a&ok_b).sum()),'first_only':int((ok_a&~ok_b).sum()),
            'second_only':int((~ok_a&ok_b).sum()),'both_wrong':int((~ok_a&~ok_b).sum()),
            'disagreement':float((a['prediction']!=b['prediction']).mean())}

def feature_summary(data,feature):
    rows=[];factor=180 if feature<8 or feature in [8,17] else 1
    for ex in CASES:
        values=[]
        for y in [0,1]:
            v=data['static'][(data['exercise']==ex)&(data['person']<4)&(data['y']==y),feature]*factor
            values.append((len(v),float(v.mean()),float(v.std())))
        a,b=values;den=np.sqrt((a[2]**2+b[2]**2)/2)
        rows.append((ex,a,b,(b[1]-a[1])/max(den,1e-8)))
    return rows

def view_summary(data,row):
    a=saved(row);ix=a['indices'];groups=data['group'][ix];prediction=a['prediction'];truth=a['truth']
    result={'groups':0,'unanimous_correct':0,'unanimous_wrong':0,'mixed':0}
    for group in np.unique(groups):
        mask=groups==group
        if mask.sum()<2:continue
        assert len(np.unique(truth[mask]))==1
        result['groups']+=1
        if len(np.unique(prediction[mask]))>1:result['mixed']+=1
        elif prediction[mask][0]==truth[mask][0]:result['unanimous_correct']+=1
        else:result['unanimous_wrong']+=1
    return result

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from data import raw_sequence
    from features import clean
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'savefig.dpi':220})
    data=np.load(ROOT/'data/processed.npz');b=records();out=ROOT/'figures'
    names={1:'右臂侧平举',6:'深蹲',7:'右肩后伸'}
    for ex in CASES:
        rows=[r for r in b if r['exercise']==ex];matrix=np.array([[paired(a,c)['disagreement'] for c in rows] for a in rows])
        fig,ax=plt.subplots(figsize=(8,6.2),layout='constrained');im=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGnBu')
        ax.set(xticks=range(15),yticks=range(15),xticklabels=[r['key'] for r in rows],yticklabels=[r['key'] for r in rows],title=names[ex]+'：同一测试输入上的模型分歧比例')
        ax.tick_params(axis='x',rotation=55,labelsize=9);fig.colorbar(im,ax=ax,label='预测类别不同的比例')
        fig.savefig(out/f'model_disagreement_{ex}.png');plt.close(fig)
    bones=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32),(0,7),(0,8)]
    def normalized(index):
        a=clean(raw_sequence(index));hip=a[:,[23,24]].mean(1);shoulder=a[:,[11,12]].mean(1)
        scale=max(np.median(np.linalg.norm(shoulder-hip,axis=1)),.03)
        return (a-hip[:,None])/scale
    for ex,indices in CASES.items():
        ref=normalized(REFS[ex])
        for index in indices:
            own=normalized(index);fig,axs=plt.subplots(2,3,figsize=(8.5,5),layout='constrained')
            for row,sequence,color,label in [(0,ref,'#8290a3','参考'),(1,own,'#326bc0','样本 #'+str(index))]:
                for column,phase in enumerate([.1,.5,.9]):
                    points=sequence[min(len(sequence)-1,round((len(sequence)-1)*phase))];ax=axs[row,column]
                    for a,c in bones:ax.plot(points[[a,c],0],-points[[a,c],1],color=color,lw=1.8)
                    ax.scatter(points[11:,0],-points[11:,1],s=6,color=color)
                    ax.set(xlim=(-2.2,2.2),ylim=(-2.3,2.3),aspect='equal',title=label+f' · {phase:.0%}')
                    ax.axis('off')
            fig.savefig(out/f'case_pose_{index}.png');plt.close(fig)
    print('Rebuilt 3 prediction disagreement figures and 12 fixed-case skeleton figures; no fitting.')

if __name__=='__main__':main()
