"""Figures from saved predictions, frozen real trajectories and source video frames."""
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data import load
ROOT=Path(__file__).parent
plt.rcParams.update({'font.sans-serif':['SimSun','Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':10,'savefig.dpi':210})

def main():
 d=json.loads((ROOT/'results/interaction_checks.json').read_text('utf8'));z=np.load(ROOT/'results/interaction_reference.npz');times=z['times'][:120];a=z['angles'][:120,1]
 fig,axes=plt.subplots(1,2,figsize=(10,3.7));axes[0].plot(times,a,label='冻结参考右肘');axes[0].plot(times+.8,a,'--',label='同一轨迹时钟延后0.8秒');axes[0].set(xlabel='播放时钟 / 秒',ylabel='右肘角度 / 度',title='时间变化的受控输入');axes[0].legend(fontsize=8)
 records=[r for r in d['records'] if r['score'] is not None];names=['同一轨迹','延迟0.8秒','角度+20°','只留双肘'];axes[1].bar(range(4),[r['score'] for r in records],color=['#376ca4','#5c96ac','#cc8954','#6b9d83']);axes[1].set_xticks(range(4),names,rotation=15);axes[1].set(ylim=(0,110),ylabel='角度匹配分',title='程序受控验证，不是人体识别准确率')
 for i,r in enumerate(records):axes[1].text(i,r['score']+2,f"{r['score']:.2f}",ha='center')
 fig.tight_layout();fig.savefig(ROOT/'figures/matching_checks.png',bbox_inches='tight');plt.close(fig)
 examples=json.loads((ROOT/'web/media/examples.json').read_text('utf8'));data=load();fig,axs=plt.subplots(3,4,figsize=(10,11))
 names={1:'右臂侧平举',6:'深蹲',7:'右肩后伸'}
 for ax,e in zip(axs.ravel(),examples):
  i=int(np.flatnonzero((data['group']==e['group'])&(data['view']==1))[0]);cap=cv2.VideoCapture(str(ROOT/'web/media'/e['file']));n=cap.get(cv2.CAP_PROP_FRAME_COUNT);cap.set(cv2.CAP_PROP_POS_FRAMES,int(n//2));ok,im=cap.read();cap.release();assert ok
  preds=[]
  for key in ['qda','mlp']:
   p=np.load(ROOT/'results'/f"{e['exercise']}_{key}_predictions.npz");j=int(np.flatnonzero(p['indices']==i)[0]);preds.append(int(p['prediction'][j]))
  ax.imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(f"{names[e['exercise']]} · #{i}\n标注 {int(data['y'][i])} | QDA {preds[0]} | MLP {preds[1]}",fontsize=9)
 fig.suptitle('按预先固定顺序选择的12段真实视频与保存预测：0=符合，1=偏差',fontsize=11);fig.tight_layout();fig.savefig(ROOT/'figures/clip_predictions.png',bbox_inches='tight');plt.close(fig)
 print('Saved matching_checks.png and clip_predictions.png')

if __name__=='__main__':main()
