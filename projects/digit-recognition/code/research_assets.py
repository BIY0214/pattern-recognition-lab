"""Read saved models and predictions to build explanatory research assets.

No training, tuning, relabelling or modification of existing measurements.
Illustrative geometry is explicitly separated from digit experiment figures.
"""
from pathlib import Path
import os,json,pickle,hashlib,math
import numpy as np
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache'/'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle,FancyArrowPatch
from matplotlib.font_manager import FontProperties
from PIL import Image
from algorithms import distances
from features import foreground,normalize,hog

FIG=ROOT/'figures';FIG.mkdir(exist_ok=True)
BLUE='#355c7d';ORANGE='#aa572c';GRAY='#565656'
plt.rcParams.update({'font.family':['Times New Roman',FontProperties(fname='C:/Windows/Fonts/simsun.ttc').get_name()],
 'mathtext.fontset':'cm',
 'font.size':10,'axes.unicode_minus':False,'text.color':'black','axes.labelcolor':'black',
 'xtick.color':'black','ytick.color':'black','savefig.facecolor':'white','svg.fonttype':'path'})
def read(name):return json.loads((ROOT/'results'/(name+'.json')).read_text(encoding='utf8'))
def save_data(name,data):(ROOT/'results'/(name+'.json')).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def load(name):
    with (ROOT/'models'/(name+'.pkl')).open('rb') as f:return pickle.load(f)
def save(fig,name):
    fig.savefig(FIG/(name+'.png'),dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'.svg'),bbox_inches='tight',facecolor='white');plt.close(fig)
def canvas(w=9,h=4):
    fig,ax=plt.subplots(figsize=(w,h));ax.set_xlim(0,100);ax.set_ylim(0,60);ax.axis('off');return fig,ax
def box(ax,x,y,w,h,text,size=10,fill='#f3f5f7'):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=GRAY,lw=.9))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.6)
def arrow(ax,a,b,color=GRAY,text=None):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.1,color=color))
    if text:ax.text((a[0]+b[0])/2,(a[1]+b[1])/2+2,text,ha='center',fontsize=9,color=color)

def derive():
    names=['Softmax','Perceptron','Averaged_Perceptron','MLP','mnist_MLP','mnist_full_MLP']
    histories=[]
    for name in names:
        m=load(name).model;values=np.asarray(m.history,dtype=float)
        assert np.isfinite(values).all()
        kind='online_update_count' if 'Perceptron' in name else 'end_of_epoch_training_CE_plus_L2'
        histories.append({'name':name,'definition':kind,'epochs':len(values),'values':values.tolist(),
          'first':float(values[0]),'last':float(values[-1]),'nonmonotone_steps':int((np.diff(values)>1e-12).sum()),
          'source_sha256':hashlib.sha256((ROOT/'models'/(name+'.pkl')).read_bytes()).hexdigest()})
    save_data('training_histories',histories)
    a=np.load(ROOT/'results'/'mnist_MLP_predictions.npz');b=np.load(ROOT/'results'/'mnist_full_MLP_predictions.npz')
    assert np.array_equal(a['y'],b['y'])
    ca=a['prediction']==a['y'];cb=b['prediction']==b['y'];n=len(ca)
    recovered=int((~ca&cb).sum());regressed=int((ca&~cb).sum());d=recovered+regressed
    p=min(1.,2*sum(math.comb(d,k) for k in range(min(recovered,regressed)+1))/2**d) if d else 1.
    rng=np.random.default_rng(20261014);delta=cb.astype(int)-ca.astype(int)
    # Chunked paired resampling retains row pairing and bounds temporary memory.
    samples=np.concatenate([delta[rng.integers(n,size=(100,n))].mean(1) for _ in range(50)])
    comparison={'protocol':'exploratory paired reanalysis; same official test; no model selection or new training',
      'n':n,'small_correct':int(ca.sum()),'full_correct':int(cb.sum()),'both_correct':int((ca&cb).sum()),
      'both_wrong':int((~ca&~cb).sum()),'recovered':recovered,'regressed':regressed,
      'accuracy_difference':float(delta.mean()),'exact_mcnemar_two_sided_p':p,
      'paired_bootstrap95':np.quantile(samples,[.025,.975]).tolist(),'bootstrap_repeats':5000,'seed':20261014,
      'per_class':[{'label':k,'n':int((a['y']==k).sum()),
        'small_errors':int((~ca&(a['y']==k)).sum()),'full_errors':int((~cb&(a['y']==k)).sum())} for k in range(10)],
      'source_sha256':{f:hashlib.sha256((ROOT/'results'/f).read_bytes()).hexdigest() for f in ['mnist_MLP_predictions.npz','mnist_full_MLP_predictions.npz']}}
    save_data('mnist_paired_scale',comparison)
    p=load('CART');saved=np.load(ROOT/'results'/'CART_predictions.npz');j=int(np.flatnonzero(saved['prediction']!=saved['y'])[0])
    source_id=int(saved['index'][j]);d=np.load(ROOT/'data'/'teacher_processed.npz');ims,y=d['center'],d['y']
    sp=read('split_20261014');train=np.array([r['index'] for r in sp if r['split']!='test'])
    z=p.transform(ims[[source_id]])[0];ztrain=p.transform(ims[train]);labels=y[train]
    node=p.model.root;path=[];mask=np.ones(len(train),dtype=bool)
    while 'feature' in node:
        f,t=node['feature'],node['threshold'];left=bool(z[f]<=t)
        path.append({'pc':f+1,'threshold':float(t),'value':float(z[f]),'branch':'left' if left else 'right',
                     'node_train_n':int(mask.sum())})
        condition=ztrain[:,f]<=t;mask &= condition if left else ~condition
        node=node['left'] if left else node['right']
    counts=np.bincount(labels[mask],minlength=10);prob=(counts+1)/(mask.sum()+10)
    assert np.allclose(prob,node['probs']) and int(prob.argmax())==int(saved['prediction'][j])
    case={'index':source_id,'label':int(y[source_id]),'prediction':int(prob.argmax()),'path':path,
      'leaf_train_n':int(mask.sum()),'leaf_counts':counts.tolist(),'leaf_smoothed_scores':prob.tolist(),
      'feature_interpretation':'PCA coordinates after global RMS scaling, not individual image pixels',
      'selection':'first wrong row in stored primary test ordering, no visual cherry picking'}
    save_data('cart_decision_case',case)
    print('DERIVED',json.dumps(comparison,ensure_ascii=False));print('TREE CASE',json.dumps(case,ensure_ascii=False))
    return histories,comparison,case

def system_diagram():
    fig,ax=canvas(9,4.2)
    boxes=[(2,42,20,12,'来源分离与内容审计\nBMP / 官方 IDX'),(27,42,20,12,'分层或按组划分\n训练 / 验证 / 测试'),
      (52,42,20,12,'统一规范化与 HOG\n训练部分拟合 PCA'),(77,42,21,12,'预定网格验证选参\n并列采用固定顺序'),
      (77,20,21,12,'参数冻结后重训练\n训练与验证并集'),(52,20,20,12,'保留测试一次评价\n预测 / 指标 / 错误'),
      (27,20,20,12,'补充研究独立记录\n扰动 / 分组 / 跨来源'),(2,20,20,12,'模型与证据保存\n报告 / 交互演示')]
    for x,y,w,h,t in boxes:box(ax,x,y,w,h,t,9)
    for a,b in [((22,48),(27,48)),((47,48),(52,48)),((72,48),(77,48)),((87,42),(87,32)),
                ((77,26),(72,26)),((52,26),(47,26)),((27,26),(22,26))]:arrow(ax,a,b)
    ax.text(50,7,'训练学习参数；验证选择配置；测试用于最终评估。补充研究不回写主实验选择。',ha='center',fontsize=10)
    save(fig,'system_pipeline')

def feature_diagram():
    manifest=[r for r in read('manifest') if r['label'] is not None];entry=next(r for r in manifest if r['label']==5)
    image=Image.open(ROOT/entry['path']);ink=foreground(image);points=np.argwhere(ink>max(.02,.15*ink.max()))
    top,left=points.min(0);bottom,right=points.max(0)+1;crop=ink[top:bottom,left:right];a=normalize(image)
    gx=np.zeros_like(a);gy=np.zeros_like(a);gx[:,1:-1]=a[:,2:]-a[:,:-2];gy[1:-1]=a[2:]-a[:-2]
    fig,axs=plt.subplots(1,5,figsize=(9,2.2))
    for ax,array,title in zip(axs,[1-ink,1-crop,1-a,np.hypot(gx,gy),a],
                            ['实际 BMP 输入','前景包围框','20 像素缩放与质心','中心差分梯度幅值','4×4 cell / 9 block']):
        ax.imshow(array,cmap='gray' if title!='中心差分梯度幅值' else 'viridis');ax.set_title(title,fontsize=9);ax.axis('off')
    for v in [6.5,13.5,20.5]:axs[-1].axhline(v,color=ORANGE,lw=.8);axs[-1].axvline(v,color=ORANGE,lw=.8)
    axs[-1].add_patch(Rectangle((-.5,-.5),14,14,fill=False,edgecolor=BLUE,lw=2))
    fig.text(.5,.01,'方向插值投票 → 2×2 cell 的 L2-Hys → 324 维 → 训练均值中心化与 PCA → 48 维',ha='center',fontsize=10)
    fig.tight_layout(rect=[0,.12,1,1]);save(fig,'feature_pipeline')

def knn_diagram():
    # Explicit geometry: ordinary vote 3:2; inverse-distance vote reverses it.
    points=np.array([[.8,.1],[-.85,.15],[.5,-.8],[.18,.08],[-.25,-.10],[1.5,1.3],[-1.3,-1.5]])
    labels=np.array([0,0,0,1,1,0,1]);q=np.zeros((1,2));dist=np.sqrt(distances(q,points)[0]);ix=np.argsort(dist,kind='stable')[:5]
    weights=1/np.maximum(dist[ix],1e-9);votes=np.bincount(labels[ix],minlength=2);weighted=np.bincount(labels[ix],weights,minlength=2)
    save_data('knn_illustration',{'role':'illustrative geometry; not digit experiment data','points':points.tolist(),
      'labels':labels.tolist(),'neighbor_indices':ix.tolist(),'distances':dist[ix].tolist(),
      'ordinary_votes':votes.tolist(),'weighted_votes':weighted.tolist()})
    fig,axs=plt.subplots(1,2,figsize=(8,3.4));ax=axs[0]
    for k,(color,marker) in enumerate([(BLUE,'o'),(ORANGE,'^')]):
        v=points[labels==k];ax.scatter(v[:,0],v[:,1],color=color,marker=marker,s=45,label=f'类 {k}')
    ax.scatter([0],[0],marker='*',s=140,color='black',label='查询点')
    for i in ix:ax.plot([0,points[i,0]],[0,points[i,1]],':',color=GRAY,lw=.8)
    ax.add_patch(Circle((0,0),dist[ix[-1]],fill=False,ls='--',color=GRAY))
    ax.set_aspect('equal');ax.set_xlim(-1.7,1.7);ax.set_ylim(-1.7,1.7);ax.set_xlabel('示意特征 1');ax.set_ylabel('示意特征 2');ax.legend(fontsize=8,loc='upper left')
    axs[1].axis('off');rows=[[f'{rank+1}',str(labels[i]),f'{dist[i]:.3f}',f'{weights[rank]:.3f}'] for rank,i in enumerate(ix)]
    tab=axs[1].table(cellText=rows,colLabels=['近邻序号','类别','距离','倒数权重'],loc='upper center',cellLoc='center');tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.45)
    axs[1].text(.5,.28,f'普通票数：类 0 = {votes[0]}，类 1 = {votes[1]}\n加权票数：类 0 = {weighted[0]:.3f}，类 1 = {weighted[1]:.3f}\n普通 kNN 选类 0；加权 kNN 选类 1',ha='center',va='center',linespacing=1.8)
    fig.tight_layout();save(fig,'knn_vote')

def svm_diagram():
    fig,axs=plt.subplots(1,2,figsize=(8,3.5));ax=axs[0]
    neg=np.array([[-1,-.7],[-1,.8],[-1.7,.1],[-2,.9]]);pos=np.array([[1,-.6],[1,.9],[1.7,.15],[2,-1]])
    for a,color,mark,label in [(neg,BLUE,'o','负类'),(pos,ORANGE,'^','正类')]:ax.scatter(a[:,0],a[:,1],s=50,c=color,marker=mark,label=label)
    for x,ls in [(-1,'--'),(0,'-'),(1,'--')]:ax.axvline(x,color=GRAY,ls=ls,lw=1)
    support=np.r_[neg[:2],pos[:2]];ax.scatter(support[:,0],support[:,1],s=125,facecolors='none',edgecolors='black')
    ax.annotate('',xy=(1,-1.4),xytext=(-1,-1.4),arrowprops=dict(arrowstyle='<->',color='black'))
    ax.text(0,-1.65,r'$2/\|w\|$',ha='center');ax.text(0,1.7,r'$w^Tx+b=0$',ha='center')
    ax.set_xlim(-2.5,2.5);ax.set_ylim(-2,2);ax.set_xlabel('示意特征 1');ax.set_ylabel('示意特征 2');ax.legend(fontsize=8)
    m=np.linspace(-1,2.2,150);axs[1].plot(m,np.maximum(0,1-m),color=BLUE,lw=1.8)
    axs[1].axvline(1,color=GRAY,ls='--');axs[1].axvline(0,color=GRAY,ls=':',lw=.8)
    axs[1].set_xlabel('有符号函数间隔');axs[1].text(.65,.8,r'$y(w^Tx+b)$',transform=axs[1].transAxes,ha='center')
    axs[1].set_ylabel('铰链损失');axs[1].grid(alpha=.2)
    fig.tight_layout();save(fig,'svm_margin')

def mlp_diagram():
    fig,ax=canvas(9,4.1);centers=[15,43,71]
    for layer,(x,count,label) in enumerate(zip(centers,[4,5,4],['输入 z\nPCA 后 48 维','单隐层 ReLU\n课程数据 48 / MNIST 96','输出 logit\n10 类'])):
        ys=np.linspace(22,46,count)
        for y in ys:ax.add_patch(Circle((x,y),1.8,facecolor='white',edgecolor=BLUE,lw=1.2))
        ax.text(x,53,label,ha='center',va='center',fontsize=10,linespacing=1.5)
        if layer:
            for y0 in previous:
                for y1 in ys:ax.plot([centers[layer-1]+1.8,x-1.8],[y0,y1],color='#c2c9d0',lw=.6,zorder=0)
        previous=ys
    box(ax,82,29,16,12,'稳定 Softmax\n交叉熵 + L2',9)
    arrow(ax,(74,35),(82,35));arrow(ax,(17,16),(69,16),BLUE,'前向：线性变换 → ReLU → 类别得分')
    arrow(ax,(92,7),(17,7),ORANGE,'反向：P−T → 输出层梯度 → ReLU 掩码 → 输入层梯度')
    ax.text(50,-1,'He 初始化；手写 Adam；固定轮数。圆点为结构示意，未逐一画出全部神经元。',ha='center',fontsize=9)
    save(fig,'mlp_network')

def training_figures(histories,comparison,case):
    by={r['name']:r for r in histories};fig,axs=plt.subplots(1,3,figsize=(9,3.2))
    for name,color in [('Softmax',BLUE),('MLP',ORANGE)]:
        r=by[name];axs[0].plot(np.arange(1,r['epochs']+1),r['values'],label=name,color=color)
    axs[0].set_yscale('log');axs[0].set_ylabel('训练交叉熵 + L2（对数轴）');axs[0].set_title('课程数据集 1010 张重训练');axs[0].legend(fontsize=8)
    r=by['Perceptron'];axs[1].plot(np.arange(1,r['epochs']+1),r['values'],color=BLUE,marker='.',ms=3)
    axs[1].set_ylabel('一轮在线错分更新次数');axs[1].set_title('感知机训练过程')
    for name,color,label in [('mnist_MLP',BLUE,'6000 张'),('mnist_full_MLP',ORANGE,'60000 张')]:
        r=by[name];axs[2].plot(np.arange(1,r['epochs']+1),r['values'],label=label,color=color)
    axs[2].set_ylabel('训练交叉熵 + L2');axs[2].set_title('MNIST MLP');axs[2].legend(fontsize=8)
    for ax in axs:ax.set_xlabel('训练轮数');ax.grid(alpha=.2)
    fig.tight_layout();save(fig,'training_history')
    fig,axs=plt.subplots(1,2,figsize=(8,3.5));rows=comparison['per_class'];xx=np.arange(10)
    for offset,key,label,color in [(-.18,'small_errors','6000 张',BLUE),(.18,'full_errors','60000 张',ORANGE)]:
        axs[0].bar(xx+offset,[r[key] for r in rows],width=.36,label=label,color=color)
    axs[0].set_xticks(xx);axs[0].set_xlabel('真实数字类别');axs[0].set_ylabel('官方测试错分张数');axs[0].legend(fontsize=8)
    mat=np.array([[comparison['both_correct'],comparison['regressed']],[comparison['recovered'],comparison['both_wrong']]])
    axs[1].imshow(mat,cmap='Blues',norm=matplotlib.colors.LogNorm(vmin=1,vmax=mat.max()))
    for i in range(2):
        for j in range(2):axs[1].text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>1000 else 'black',fontsize=12)
    axs[1].set_xticks([0,1],['全量正确','全量错误']);axs[1].set_yticks([0,1],['小规模正确','小规模错误']);axs[1].set_title('相同测试图片逐样本配对')
    fig.tight_layout();save(fig,'mnist_paired_errors')
    fig,ax=plt.subplots(figsize=(8,2.8+len(case['path'])*.14));ax.axis('off')
    rows=[[str(i+1),f"PC{r['pc']}",f"{r['value']:.4f}",f"{r['threshold']:.4f}",'≤ 左支' if r['branch']=='left' else '> 右支',str(r['node_train_n'])] for i,r in enumerate(case['path'])]
    tab=ax.table(cellText=rows,colLabels=['步骤','主成分','样本取值','阈值','实际分支','节点训练数'],loc='center',cellLoc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.5)
    ax.set_title(f"真实 CART 错分路径：原索引 {case['index']}，标签 {case['label']} → 预测 {case['prediction']}",fontsize=11,pad=12)
    nonzero=', '.join(f'{i}: {n}' for i,n in enumerate(case['leaf_counts']) if n)
    fig.text(.5,.02,f"叶节点 {case['leaf_train_n']} 张训练图；类别计数 [{nonzero}]。PC 坐标不能直接解释为原图单个像素。",ha='center',fontsize=9)
    save(fig,'cart_actual_path')

def run():
    histories,comparison,case=derive();system_diagram();feature_diagram();knn_diagram();svm_diagram();mlp_diagram()
    training_figures(histories,comparison,case)
if __name__=='__main__':run()
