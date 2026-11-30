"""Publication-style figures generated solely from saved actual experiments."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(ROOT/'cache'/'matplotlib')
import numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from catalog import CATALOG

FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
font=FontProperties(fname='C:/Windows/Fonts/simsun.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':10,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#677080','text.color':'black',
 'axes.labelcolor':'black','xtick.color':'#454d59','ytick.color':'#454d59','savefig.facecolor':'white'})
names={k:n for k,n,*_ in CATALOG};colors=['#355c7d','#aa572c','#3c8784','#8265a0','#647a94']
def read(n):return json.loads((ROOT/'results'/(n+'.json')).read_text(encoding='utf8'))
def save(fig,n):fig.savefig(FIG/(n+'.png'),dpi=300,bbox_inches='tight');fig.savefig(FIG/(n+'.svg'),bbox_inches='tight');plt.close(fig)


def run():
    bench=read('benchmark');perfect=[r for r in bench if r['correct']==r['n']]
    assert len(perfect)==20 and all(r['wilson95']==perfect[0]['wilson95'] for r in perfect)
    summary=[perfect[0],next(r for r in bench if r['name']=='Bernoulli_NB'),next(r for r in bench if r['name']=='CART')]
    fig,ax=plt.subplots(figsize=(7.6,2.7))
    yy=np.arange(len(summary));vals=np.array([r['accuracy']*100 for r in summary]);lo=vals-np.array([r['wilson95'][0]*100 for r in summary]);hi=np.array([r['wilson95'][1]*100 for r in summary])-vals
    ax.errorbar(vals,yy,xerr=[np.maximum(lo,0),np.maximum(hi,0)],fmt='o',color=colors[0],markersize=4,capsize=2,lw=1)
    ax.set_yticks(yy,['其余 20 个配置（完全同分）','伯努利朴素贝叶斯','Gini 决策树']);ax.invert_yaxis();ax.set_ylim(2.6,-.6);ax.set_xlim(94,101.5);ax.set_xlabel('测试准确率及 Wilson 95% 区间  %');ax.grid(axis='x',alpha=.18)
    for i,r in enumerate(summary):ax.text(100.3,i,f"{r['correct']}/{r['n']}",va='center',fontsize=9)
    save(fig,'benchmark')
    abl=read('ablations');modes=['raw','center','deskew'];feats=['pixels','zoning','hog','combined'];z=np.array([[next(r['validation_accuracy'] for r in abl if r['mode']==m and r['feature']==f and r['dim']==48) for f in feats] for m in modes])
    fig,ax=plt.subplots(figsize=(7,3.5));im=ax.imshow(z*100,cmap='Blues',vmin=85,vmax=100)
    ax.set_xticks(range(4),['像素','分区与投影','HOG','像素与 HOG']);ax.set_yticks(range(3),['直接缩放','裁剪居中','倾斜校正'])
    for i in range(3):
        for j in range(4):ax.text(j,i,f'{z[i,j]*100:.1f}%',ha='center',va='center',color='white' if z[i,j]>.96 else '#20332a')
    fig.colorbar(im,ax=ax,label='验证准确率  %',shrink=.85);save(fig,'feature_ablation')
    for name,key,groups,xlab in [('learning_curve','learning_curves','name','每类训练图片数'),('robustness','robustness','name','规范化输入扰动')]:
        rows=read(key);xs=list(dict.fromkeys(r['train_per_class'] if key=='learning_curves' else r['condition'] for r in rows));fig,ax=plt.subplots(figsize=(7.8,4.1))
        for j,g in enumerate(dict.fromkeys(r[groups] for r in rows)):
            rs=[r for r in rows if r[groups]==g];ax.plot(range(len(xs)),[r['accuracy']*100 for r in rs],'-o',label=names[g],color=colors[j],markersize=4)
        labels=[str(x) for x in xs] if key=='learning_curves' else ['干净','右移 2px','旋转 +15°','噪声 σ=.15','中心遮挡 6px']
        ax.set_xticks(range(len(xs)),labels);ax.set_xlabel(xlab);ax.set_ylabel(('验证' if key=='learning_curves' else '测试')+'准确率  %');ax.grid(alpha=.18);ax.legend(fontsize=8,ncol=3,loc='lower left');save(fig,name)
    stable=read('stability');fig,ax=plt.subplots(figsize=(7.5,3.9));models=list(dict.fromkeys(r['name'] for r in stable))
    for j,n in enumerate(models):
        a=np.array([r['accuracy'] for r in stable if r['name']==n])*100
        ax.scatter(np.full(len(a),j)+np.linspace(-.12,.12,len(a)),a,color=colors[j],s=24)
        ax.errorbar(j,a.mean(),yerr=a.std(ddof=1),fmt='D',color='#303c51',capsize=5,markersize=5)
    ax.set_xticks(range(len(models)),['加权 kNN','LDA','线性 SVM','RBF SVM','MLP']);ax.set_ylabel('测试准确率  %');ax.grid(axis='y',alpha=.18);save(fig,'stability')
    mnist=read('mnist_benchmark');full=read('mnist_full_scale');fig,ax=plt.subplots(figsize=(7.5,3.8));ms=mnist+[dict(full,name='MLP full')];a=[r['accuracy']*100 for r in ms];ax.bar(range(len(ms)),a,color=colors+[colors[-1]])
    ax.set_xticks(range(len(ms)),['Centroid','w-kNN','LDA','Softmax','MLP 6k','MLP 60k']);ax.set_ylim(0,108);ax.set_ylabel('官方测试准确率  %');ax.grid(axis='y',alpha=.18)
    for i,v in enumerate(a):ax.text(i,v+.25,f'{v:.2f}%',ha='center',fontsize=9)
    save(fig,'mnist_benchmark')
    cross=read('cross_domain');fig,ax=plt.subplots(figsize=(7.4,3.8));modelnames=list(dict.fromkeys(r['name'] for r in cross));xx=np.arange(len(modelnames))
    for j,direction in enumerate(['teacher_to_MNIST','MNIST_to_teacher']):
        a=[next(r['accuracy']*100 for r in cross if r['name']==n and r['direction']==direction) for n in modelnames]
        bars=ax.bar(xx+(j-.5)*.32,a,width=.32,color=colors[j],label=['课程数据 → MNIST','MNIST → 课程数据'][j])
        for b,v in zip(bars,a):ax.text(b.get_x()+b.get_width()/2,v+1,f'{v:.1f}',ha='center',fontsize=9)
    ax.set_xticks(xx,[names[n] for n in modelnames]);ax.set_ylim(0,108);ax.set_ylabel('跨来源准确率  %')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,frameon=False,fontsize=9)
    ax.grid(axis='y',alpha=.18);save(fig,'cross_domain')
    for filename,metric,title in [('confusion_mnist_mlp',next(r for r in mnist if r['name']=='MLP'),'MNIST MLP  6000 张训练'),('confusion_teacher_cart',next(r for r in bench if r['name']=='CART'),'课程数据集  CART')]:
        cm=np.array(metric['confusion']);fig,ax=plt.subplots(figsize=(6.3,5.3));im=ax.imshow(cm,cmap='Blues')
        for i in range(10):
            for j in range(10):
                if cm[i,j]:ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8,color='white' if cm[i,j]>.55*cm.max() else '#183b28')
        ax.set_xticks(range(10));ax.set_yticks(range(10));ax.set_xlabel('预测标签');ax.set_ylabel('真实标签');ax.set_title(title,fontsize=11);fig.colorbar(im,ax=ax,shrink=.8);save(fig,filename)
    d=np.load(ROOT/'data'/'mnist_subset_processed.npz');pred=np.load(ROOT/'results'/'mnist_MLP_predictions.npz')['prediction'];wrong=np.flatnonzero(pred!=d['test_y']);fig,axes=plt.subplots(4,6,figsize=(7.7,5.5))
    for ax,i in zip(axes.flat,wrong[:24]):ax.imshow(d['test'][i],cmap='gray_r');ax.set_title(f"#{i}  {d['test_y'][i]} → {pred[i]}",fontsize=8);ax.axis('off')
    fig.tight_layout();save(fig,'mnist_errors')
    teacher=np.load(ROOT/'data'/'teacher_processed.npz');from features import hog
    chosen=[0,126,252,378,504,630,756,882,1008,1134];fig,axes=plt.subplots(3,10,figsize=(9,3.4))
    for j,i in enumerate(chosen):
        for row,kind in enumerate(['raw','center','deskew']):axes[row,j].imshow(teacher[kind][i],cmap='gray_r');axes[row,j].axis('off')
        axes[0,j].set_title(str(teacher['y'][i]),fontsize=10)
    for row,label in enumerate(['直接缩放','裁剪居中','倾斜校正']):axes[row,0].text(-.3,.5,label,transform=axes[row,0].transAxes,ha='right',va='center',fontsize=9)
    fig.tight_layout();save(fig,'preprocessing')
    # Validation-only parameter curves, non-comparable x values shown separately.
    tuning=read('tuning');fig,axs=plt.subplots(2,2,figsize=(7.7,5.5))
    specs=[('kNN','k'),('Gaussian_QDA','shrink'),('Parzen','bandwidth'),('LMSE','reg')]
    for ax,(name,key) in zip(axs.flat,specs):
        rows=[r for r in tuning if r['name']==name];ax.plot(range(len(rows)),[r['validation_accuracy']*100 for r in rows],'-o',color=colors[0]);ax.set_xticks(range(len(rows)),[str(r['params'][key]) for r in rows]);ax.set_title(names[name],fontsize=10);ax.set_xlabel(key);ax.set_ylabel('验证准确率  %');ax.set_ylim(97.0,100.2);ax.set_yticks([97,98,99,100]);ax.grid(alpha=.18)
    fig.tight_layout();save(fig,'parameters')
    print('FIGURES',len(list(FIG.glob('*.png'))))


if __name__=='__main__':run()
