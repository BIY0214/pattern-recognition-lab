"""Publication figures from saved arrays/models and explicitly labelled teaching geometry.

Run after make_figures.py and research_assets.py. Never fits a classifier.
"""
from pathlib import Path
import json
import numpy as np
from matplotlib.patches import Ellipse, Rectangle
from research_assets import plt, load, read, save, BLUE, ORANGE, ROOT
from features import extract, hog, normalize, foreground
from PIL import Image

plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.7,'font.size':10,'legend.frameon':False})
COLORS=[BLUE,ORANGE,'#3c8784','#8265a0','#7592b7','#ac8348','#67864f','#b16a7e','#596677','#9c8d7b']

def panel(ax,title):
    ax.set_title(title,loc='left',fontsize=11,pad=10)

def feature_figure():
    entry=next(r for r in read('manifest') if r['label']==5)
    image=Image.open(ROOT/entry['path']);a=normalize(image);ink=foreground(image)
    gx=np.zeros_like(a);gy=np.zeros_like(a)
    gx[:,1:-1]=a[:,2:]-a[:,:-2];gy[1:-1]=a[2:]-a[:-2]
    mag=np.hypot(gx,gy);bins=np.mod(np.arctan2(gy,gx),np.pi)*9/np.pi
    lo=np.floor(bins).astype(int)%9;frac=bins-np.floor(bins);cells=np.zeros((4,4,9))
    for y in range(4):
        for x in range(4):
            s=np.s_[y*7:(y+1)*7,x*7:(x+1)*7]
            for k in range(9):cells[y,x,k]=(mag[s]*((lo[s]==k)*(1-frac[s])+((lo[s]+1)%9==k)*frac[s])).sum()
    fig,axs=plt.subplots(2,3,figsize=(9,5.5))
    for ax,im,title in zip(axs.flat[:3],[1-ink,1-a,mag],['(a) 原始 BMP 图像','(b) 裁剪、缩放与质心居中','(c) 中心差分梯度幅值']):
        ax.imshow(im,cmap='gray' if ax is not axs[0,2] else 'magma');panel(ax,title);ax.axis('off')
    ax=axs[1,0];ax.set_xlim(-.5,27.5);ax.set_ylim(27.5,-.5);ax.set_aspect('equal')
    for y in range(4):
        for x in range(4):
            for k in range(9):
                theta=k*np.pi/9;length=3*cells[y,x,k]/max(cells.max(),1e-12)
                cx,cy=x*7+3,y*7+3
                ax.plot([cx-length*np.cos(theta),cx+length*np.cos(theta)],
                        [cy-length*np.sin(theta),cy+length*np.sin(theta)],color=BLUE,lw=1.6)
    for v in [-.5,6.5,13.5,20.5,27.5]:ax.axhline(v,color='.85',lw=.5);ax.axvline(v,color='.85',lw=.5)
    selected=np.unravel_index(cells.sum(2).argmax(),(4,4));sy,sx=selected
    ax.add_patch(Rectangle((sx*7-.5,sy*7-.5),7,7,fill=False,ec=ORANGE,lw=1.6))
    ax.set_xticks([]);ax.set_yticks([]);panel(ax,'(d) 16 个 cell 的方向直方图')
    axs[1,1].bar(np.arange(9)*20,cells[sy,sx],width=15,color=BLUE)
    axs[1,1].set_xticks([0,40,80,120,160]);axs[1,1].set_xlabel('无符号方向 / 度')
    axs[1,1].set_ylabel('梯度幅值加权票数');panel(axs[1,1],f'(e) 橙框 cell ({sy+1}, {sx+1})')
    axs[1,2].plot(np.arange(324)+1,hog(a),color=BLUE,lw=.75)
    axs[1,2].set_xlabel('HOG 分量索引');axs[1,2].set_ylabel('L2-Hys 后数值');panel(axs[1,2],'(f) 9 个重叠 block → 324 维')
    fig.tight_layout();save(fig,'feature_pipeline')

def bayes_figure():
    x=np.linspace(-4,6,600);means=[0,2];sigma=[1,1.25];priors=[.65,.35]
    density=np.array([np.exp(-.5*((x-m)/s)**2)/(s*np.sqrt(2*np.pi)) for m,s in zip(means,sigma)])
    joint=density*np.array(priors)[:,None];post=joint/joint.sum(0)
    fig,axs=plt.subplots(1,3,figsize=(9,2.9))
    for k,color in enumerate(COLORS[:2]):
        axs[0].plot(x,density[k],color=color,label=f'类 {k}')
        axs[1].plot(x,joint[k],color=color,label=f'先验 {priors[k]:.2f}')
        axs[2].plot(x,post[k],color=color,label=f'P({k}|x)')
    for ax,t in zip(axs,['(a) 类条件密度 p(x|k)','(b) 密度 × 先验','(c) 后验概率与决策']):
        panel(ax,t);ax.set_xlabel('一维示意特征 x');ax.legend(fontsize=8);ax.grid(alpha=.15)
    axs[2].axhline(.5,color='.6',ls=':',lw=.7);axs[2].set_ylim(0,1.03)
    fig.tight_layout();save(fig,'bayes_decision')

def fisher_figure():
    rng=np.random.default_rng(4780);cov=np.array([[1.4,1.12],[1.12,1.15]])
    groups=[rng.multivariate_normal(m,cov,70) for m in [[-.65,.65],[.65,-.65]]]
    diff=groups[1].mean(0)-groups[0].mean(0)
    sw=sum((a-a.mean(0)).T@(a-a.mean(0)) for a in groups)/140
    directions=[np.array([1.,0.]),np.linalg.solve(sw+.01*np.eye(2),diff)]
    directions=[w/np.linalg.norm(w) for w in directions]
    fig=plt.figure(figsize=(9,3.3));gs=fig.add_gridspec(2,2,width_ratios=[1.1,1])
    ax=fig.add_subplot(gs[:,0])
    for k,a in enumerate(groups):ax.scatter(a[:,0],a[:,1],s=12,alpha=.6,c=COLORS[k],label=f'类 {k}')
    w=directions[1];ax.plot([-3*w[0],3*w[0]],[-3*w[1],3*w[1]],c='.2',lw=1.3,label='Fisher 方向')
    ax.axhline(0,color='.65',ls='--',lw=.8);ax.set_aspect('equal');ax.legend(fontsize=8,loc='upper left')
    ax.set_xlabel('特征 1');ax.set_ylabel('特征 2');panel(ax,'(a) 均值距离与类内离散需同时考虑')
    for row,(w,t) in enumerate(zip(directions,['(b) 仅向特征 1 投影','(c) 向 Fisher 方向投影'])):
        ax=fig.add_subplot(gs[row,1])
        for k,a in enumerate(groups):ax.hist(a@w,bins=np.linspace(-4,4,24),alpha=.5,color=COLORS[k],density=True)
        panel(ax,t);ax.set_ylabel('密度');ax.set_xlim(-4,4)
    fig.tight_layout();save(fig,'fisher_projection')

def knn_figure():
    d=read('knn_illustration');p=np.array(d['points']);labels=np.array(d['labels']);ix=np.array(d['neighbor_indices'])
    fig,axs=plt.subplots(1,3,figsize=(9,3.1),gridspec_kw={'width_ratios':[1.2,1,1]})
    for k in range(2):
        a=p[labels==k];axs[0].scatter(a[:,0],a[:,1],s=42,c=COLORS[k],marker=['o','^'][k],label=f'类 {k}')
    for i in ix:axs[0].plot([0,p[i,0]],[0,p[i,1]],':',c='.65',lw=.8)
    axs[0].scatter([0],[0],s=110,c='black',marker='*',label='查询点')
    from matplotlib.patches import Circle
    axs[0].add_patch(Circle((0,0),max(d['distances']),fill=False,ls='--',ec='.4'))
    axs[0].set_aspect('equal');axs[0].legend(fontsize=8);panel(axs[0],'(a) 同一组 K=5 近邻')
    for ax,key,t in zip(axs[1:],['ordinary_votes','weighted_votes'],['(b) 普通投票','(c) 距离倒数加权']):
        vals=d[key];ax.bar([0,1],vals,color=COLORS[:2],width=.55)
        for k,v in enumerate(vals):ax.text(k,v+.02*max(vals),f'{v:.2f}' if key.startswith('weighted') else str(v),ha='center',fontsize=10)
        ax.set_ylim(0,max(vals)*1.22);ax.set_xticks([0,1],['类 0','类 1']);ax.set_ylabel('类别累计票数');panel(ax,t)
    fig.tight_layout();save(fig,'knn_vote')

def svm_figure():
    fig,axs=plt.subplots(1,2,figsize=(8.5,3.5));ax=axs[0]
    w=np.array([1.,.55]);wn=np.linalg.norm(w);u=w/wn;v=np.array([-u[1],u[0]])
    for sign,c,mark in [(-1,BLUE,'o'),(1,ORANGE,'^')]:
        pts=np.array([sign*u/wn+t*v for t in [-.8,.8]]+[sign*1.8*u+t*v for t in [-1.1,.2,1.2]])
        ax.scatter(pts[:,0],pts[:,1],c=c,s=40,marker=mark,label=f'类别 {sign:+d}')
        ax.scatter(pts[:2,0],pts[:2,1],facecolors='none',edgecolors='.15',s=115,lw=.9)
    x=np.linspace(-2.5,2.5,100)
    for m,ls in [(-1,'--'),(0,'-'),(1,'--')]:ax.plot(x,(m-w[0]*x)/w[1],ls,c='.4',lw=.9)
    ax.fill_between(x,(-1-x)/.55,(1-x)/.55,color=BLUE,alpha=.08)
    p=-u/wn-.15*v;q=u/wn-.15*v
    ax.annotate('',xy=q,xytext=p,arrowprops={'arrowstyle':'<->','color':'black'})
    ax.text(.9,-1.8,r'$2/\|w\|$',fontsize=11);ax.set_xlim(-2.3,2.3);ax.set_ylim(-2.1,2.1)
    ax.set_aspect('equal');ax.set_xlabel('特征 1');ax.set_ylabel('特征 2');ax.legend(fontsize=8,loc='upper left')
    panel(ax,'(a) 最大间隔的二维几何')
    m=np.linspace(-1,2,300);loss=np.maximum(0,1-m)
    axs[1].plot(m,loss,c=BLUE,lw=2);axs[1].fill_between(m,0,loss,color=BLUE,alpha=.08)
    axs[1].axvline(0,c='.6',ls=':',lw=.8);axs[1].axvline(1,c='.6',ls='--',lw=.8)
    axs[1].text(-.7,1.85,'错分');axs[1].text(.25,1.2,'间隔内');axs[1].text(1.15,.3,'零损失')
    axs[1].set_xlabel('有符号函数间隔\n'+r'$y(w^Tx+b)$');axs[1].set_ylabel('铰链损失');panel(axs[1],'(b) 软间隔对困难样本的惩罚')
    fig.tight_layout();save(fig,'svm_margin')

def model_figures():
    data=np.load(ROOT/'data'/'teacher_processed.npz');sp=read('split_20261014')
    train=np.array([r['index'] for r in sp if r['split']!='test']);images=data['center'];y=data['y'][train]
    p=load('MLP');x=extract(images[train],'hog');z=p.transform(images[train]);case=read('cart_decision_case');idx=case['index']
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.3))
    for k in range(10):axs[0].scatter(z[y==k,0],z[y==k,1],s=9,c=COLORS[k],alpha=.7,label=str(k))
    panel(axs[0],'(a) 训练 HOG 的前两个主成分');axs[0].set_xlabel('PC1 / 全局 RMS');axs[0].set_ylabel('PC2 / 全局 RMS');axs[0].legend(ncol=5,fontsize=7,loc='lower left')
    var=(z*p.pca.scale).var(0,ddof=1);total=(x-p.pca.mean).var(0,ddof=1).sum();energy=np.cumsum(var)/total
    axs[1].plot(np.arange(1,49),energy*100,c=BLUE,lw=1.8);axs[1].scatter([48],[energy[-1]*100],c=ORANGE)
    axs[1].annotate(f'48 维：{energy[-1]*100:.2f}%',(48,energy[-1]*100),xytext=(-90,-25),textcoords='offset points')
    axs[1].set_ylim(0,100);axs[1].set_xlabel('保留主成分数');axs[1].set_ylabel('相对原 324 维 HOG 总方差 / %');panel(axs[1],'(b) 已保存投影的累计能量');axs[1].grid(alpha=.15)
    fig.tight_layout();save(fig,'pca_representation')
    m=p.model;w1,b1,w2,b2=m.params;sample=p.transform(images[[idx]]);a=sample@w1+b1;h=np.maximum(a,0);g=h@w2+b2
    prob=np.exp(g-g.max());prob/=prob.sum()
    fig=plt.figure(figsize=(9,4.8));gs=fig.add_gridspec(2,4,height_ratios=[1.3,1],width_ratios=[1,1,1,1.4])
    arrays=[sample.reshape(6,8),a.reshape(6,8),h.reshape(6,8)]
    for j,(arr,t) in enumerate(zip(arrays,['(a) 输入 48 维','(b) 仿射输出 A₁','(c) ReLU 输出 H'])):
        ax=fig.add_subplot(gs[0,j]);ax.imshow(arr,cmap='RdBu_r' if j<2 else 'Blues');ax.set_xticks([]);ax.set_yticks([]);panel(ax,t)
    ax=fig.add_subplot(gs[0,3]);ax.barh(np.arange(10),prob[0],color=[ORANGE if i==prob.argmax() else BLUE for i in range(10)]);ax.set_yticks(range(10));ax.set_xlabel('Softmax 输出');ax.invert_yaxis();panel(ax,'(d) 十类网络输出')
    for j,(arr,t) in enumerate([(w1,'(e) W₁：48 × 48'),(w2,'(f) W₂：48 × 10')]):
        ax=fig.add_subplot(gs[1,j]);ax.imshow(arr,cmap='RdBu_r',aspect='auto');ax.set_xticks([]);ax.set_yticks([]);panel(ax,t)
    ax=fig.add_subplot(gs[1,2:]);ax.axis('off')
    ax.text(0,.88,'前向传播',fontsize=11,weight='bold');ax.text(0,.63,'48 维输入 → 48 个 ReLU → 10 类 logit',fontsize=10)
    ax.text(0,.34,'反向传播',fontsize=11,weight='bold');ax.text(0,.05,'P − T → 输出层梯度 → ReLU 掩码 → 输入层梯度',fontsize=9)
    fig.tight_layout();save(fig,'mlp_network')
    forest=load('Random_Forest');zz=forest.transform(images[[idx]])
    scores=[]
    for tree in forest.model.models:
        aligned=np.zeros(10);aligned[tree.classes.astype(int)]=tree.scores(zz)[0];scores.append(aligned)
    scores=np.array(scores)
    fig,axs=plt.subplots(1,2,figsize=(9,3.3),gridspec_kw={'width_ratios':[2,1]})
    im=axs[0].imshow(scores.T,aspect='auto',cmap='Blues',vmin=0,vmax=1)
    axs[0].set_yticks(range(10));axs[0].set_xlabel(f'{len(scores)} 棵树的索引');axs[0].set_ylabel('类别');panel(axs[0],'(a) 同一真实样本的各树平滑叶得分')
    mean=scores.mean(0);axs[1].barh(range(10),mean,color=[ORANGE if i==mean.argmax() else BLUE for i in range(10)]);axs[1].set_yticks(range(10));axs[1].invert_yaxis();axs[1].set_xlabel('平均叶得分');panel(axs[1],f'(b) 森林预测 {mean.argmax()}，真实 {case["label"]}')
    fig.colorbar(im,ax=axs[0],fraction=.025,pad=.025);fig.tight_layout();save(fig,'forest_aggregation')
    # Retrieve the actual training leaf, then show its images beside the test input.
    tree=load('CART');zt=tree.transform(images[train]);mask=np.ones(len(train),dtype=bool)
    for step in case['path']:
        condition=zt[:,step['pc']-1]<=step['threshold']
        mask &= condition if step['branch']=='left' else ~condition
    leaf=train[mask];assert len(leaf)==case['leaf_train_n']
    fig=plt.figure(figsize=(9,5.4));gs=fig.add_gridspec(2,5,height_ratios=[1,1.7])
    for j,i in enumerate([idx,*leaf]):
        ax=fig.add_subplot(gs[0,j]);ax.imshow(1-images[i],cmap='gray',vmin=0,vmax=1);ax.axis('off')
        panel(ax,f'测试 #{i}：真实 {data["y"][i]}' if j==0 else f'叶训练 #{i}：{data["y"][i]}')
    ax=fig.add_subplot(gs[0,4]);ax.bar(range(10),case['leaf_smoothed_scores'],color=COLORS[0]);ax.set_xticks([1,6,7]);ax.set_xlabel('类别');panel(ax,'平滑叶得分')
    ax=fig.add_subplot(gs[1,:]);ax.axis('off')
    rows=[[j+1,f"PC{r['pc']}",f"{r['value']:.4f}",f"{r['threshold']:.4f}",'≤ 左支' if r['branch']=='left' else '> 右支',r['node_train_n']] for j,r in enumerate(case['path'])]
    tab=ax.table(cellText=rows,colLabels=['步骤','坐标','输入值','阈值','分支','节点训练数'],cellLoc='center',loc='center')
    tab.auto_set_font_size(False);tab.set_fontsize(9);tab.scale(1,1.3)
    for (r,c),cell in tab.get_celld().items():cell.set_edgecolor('#d0d5dc');cell.set_linewidth(.5);cell.set_facecolor('#eef2f7' if r==0 else 'white')
    fig.tight_layout();save(fig,'cart_actual_path')
    return {'pca48_explained':float(energy[-1]),'mlp_sample_index':idx,'forest_tree_count':len(scores),'forest_scores':mean.tolist()}

def run():
    feature_figure();bayes_figure();fisher_figure();knn_figure();svm_figure();derived=model_figures()
    sources={'date':'2026-10-15','license':'All added figures are newly drawn; no third-party image is embedded.',
      'teaching_geometry':['bayes_decision','fisher_projection','knn_vote','svm_margin'],
      'saved_data_and_models':['feature_pipeline','pca_representation','mlp_network','forest_aggregation'],
      'references':{'SVM':'https://see.stanford.edu/materials/aimlcs229/cs229-notes3.pdf',
        'MLP':'https://cs231n.github.io/neural-networks-1/',
        'tree_and_bagging':'https://courses.cs.cornell.edu/cs4780/2024sp/lectures/lecturenote18.html',
        'PCA':'https://www.cs.toronto.edu/~jlucas/teaching/csc411/lectures/tut7_handout.pdf',
        'HOG':'https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf'},
      'derived':derived}
    (ROOT/'assets'/'figure_sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(derived,ensure_ascii=False))

if __name__=='__main__':run()
