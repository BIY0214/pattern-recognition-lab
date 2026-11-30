"""Controlled checks on a frozen real reference trace; no participant accuracy claims."""
from pathlib import Path
import json,time,hashlib
import numpy as np
from app import app
from follow import CACHE
ROOT=Path(__file__).parent

def main():
 snapshot=ROOT/'results/interaction_reference.npz'
 if not snapshot.exists():
  rows=json.loads(CACHE.read_text('utf8'))['frames']
  np.savez_compressed(snapshot,times=np.array([r['time'] for r in rows]),angles=np.array([r['angles'] for r in rows]))
 z=np.load(snapshot);times=z['times'];angles=z['angles'];reference=[{'time':float(t),'angles':a.tolist()} for t,a in zip(times,angles)]
 original=[{'time':float(t),'angles':a.tolist()} for t,a in zip(times[:120],angles[:120])]
 cases=[('same','同一参考片段',original,{}),('delay','播放时钟延后0.8秒',[{'time':r['time']+.8,'angles':r['angles']} for r in original],{}),('angle_offset','人工将角度增加20度并截断至180度',[{'time':r['time'],'angles':np.minimum(np.array(r['angles'])+20,180).tolist()} for r in original],{}),('upper_only','只保留左右肘角',[{'time':r['time'],'angles':r['angles'][:2]+[None]*6} for r in original],{}),('empty','无动作输入',[],{})]
 rows=[]
 with app.test_client() as c:
  for key,name,frames,extra in cases:
   body={'frames':frames,'elapsed':float(max([f['time'] for f in frames],default=0)), 'reference_frames':reference,'reference_duration':69.75,**extra}
   start=time.perf_counter();response=c.post('/api/follow/compare',json=body);duration=time.perf_counter()-start;d=response.get_json()
   rows.append({'key':key,'name':name,'input_frames':len(frames),'status':response.status_code,'seconds':duration, 'score':d.get('score'),'mean_angle_error':d.get('mean_angle_error'),'median_lag':d.get('median_lag'),'joints':d.get('joints'),'timeline':d.get('timeline'),'error':d.get('error')})
 result={'protocol':'冻结真实示范骨架；前120帧进行受控检查。时间与角度变化由程序施加，不是新的人体实验或分类准确率。','source':'本地八法五步拳参考视频前69.75秒','snapshot_sha256':hashlib.sha256(snapshot.read_bytes()).hexdigest(),'reference_frames':len(reference),'records':rows}
 (ROOT/'results/interaction_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
 for r in rows:print(r['key'],r['status'],r['score'],r['median_lag'])

if __name__=='__main__':main()
