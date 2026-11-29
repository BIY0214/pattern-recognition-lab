"""Same-side pose matching. Scores are explicitly defined distances, not expert grades."""
from pathlib import Path
import json
import threading,time,uuid
import numpy as np
from flask import Blueprint,request,jsonify
bp=Blueprint('follow',__name__)
CACHE=Path(__file__).parent/'data/bafa_reference.json'
TRIPLES=[(11,13,15),(12,14,16),(23,25,27),(24,26,28),(11,23,25),(12,24,26),(13,11,23),(14,12,24)]
NAMES=['左肘','右肘','左膝','右膝','左髋','右髋','左肩','右肩']
def feature(world):
 p=np.asarray(world,float)
 if p.shape!=(33,4) or not np.isfinite(p).all():raise ValueError('需要33×4有效骨架')
 needed=sorted(set(sum(([a,b,c] for a,b,c in TRIPLES),[])))
 if np.min(p[needed,3])<.35:raise ValueError('关键关节可见性不足')
 out=[]
 for a,b,c in TRIPLES:
  u=p[a,:3]-p[b,:3];v=p[c,:3]-p[b,:3];den=np.linalg.norm(u)*np.linalg.norm(v)
  if den<1e-8:raise ValueError('骨架退化')
  out.append(np.degrees(np.arccos(np.clip(u@v/den,-1,1))))
 return np.array(out)
def similarity(a,b):
 e=np.abs(np.asarray(a,dtype=float)-np.asarray(b,dtype=float));valid=np.isfinite(e)
 if not valid.any():raise ValueError('当前没有可比较的关节')
 return float(np.clip(100*(1-e[valid].mean()/60),0,100)),e
@bp.get('/api/follow/reference')
def reference():
 return jsonify(json.loads(CACHE.read_text('utf8')) if CACHE.exists() else {'frames':[]})
@bp.post('/api/follow/reference')
def save_reference():
 d=request.get_json();frames=d.get('frames',[])
 if not 100<=len(frames)<=600:raise ValueError('参考提取帧数异常，请完整分析视频')
 kept=[]
 for f in frames:
  try:a=feature(f['world'])
  except ValueError:continue
  t=float(f['time'])
  if not 0<=t<69.75:raise ValueError('参考帧超出前半段')
  kept.append({'time':t,'angles':a.tolist(),'image':f['image']})
 if len(kept)<80:raise ValueError('有效骨架不足，不能建立可靠参考')
 if any(a['time']>=b['time'] for a,b in zip(kept,kept[1:])):raise ValueError('参考时间必须递增')
 result={'frames':kept,'sampled':len(frames),'duration':69.75,'joint_names':NAMES,'rule':'100 × max(0, 1 − 八关节平均绝对角度差 / 60°)','version':1}
 CACHE.write_text(json.dumps(result,ensure_ascii=False,separators=(',',':')),encoding='utf8');return jsonify(result)
def compute(d,progress=None):
 r=d.get('reference_frames') if 'reference_frames' in d else (json.loads(CACHE.read_text('utf8'))['frames'] if CACHE.exists() else [])
 duration=float(d.get('reference_duration',69.75))
 if not np.isfinite(duration) or duration<=0:raise ValueError('参考视频时长无效')
 if not isinstance(r,list) or len(r)>1200:raise ValueError('参考帧数无效')
 q=d.get('frames',[])
 if not r:raise ValueError('参考动作未准备好，请先分析参考视频')
 if not q:raise ValueError('还没有识别到你的动作。请确认本人画面出现骨架后，再开始跟练')
 if len(q)>1800:raise ValueError('采样数量超出单次跟练范围')
 x=np.array([f['angles'] for f in q],float);y=np.array([f['angles'] for f in r],float)
 if x.shape!=(len(q),8) or np.isinf(x).any() or not np.isfinite(x).any(axis=1).all():raise ValueError('没有可比较的关节，请让手臂或其他动作部位进入画面')
 if y.shape!=(len(r),8) or np.isinf(y).any() or not np.isfinite(y).any(axis=1).all():raise ValueError('参考关节数据无效')
 qt=np.array([f['time'] for f in q],float)
 if not np.isfinite(qt).all() or (np.diff(qt)<=0).any() or qt.min()<0 or qt.max()>duration+.25:raise ValueError('跟练时间必须递增且位于参考范围内')
 if (x<0).any() or (x>180).any():raise ValueError('关节角度必须位于0—180度')
 rt=np.array([f['time'] for f in r],float)
 if not np.isfinite(rt).all() or (np.diff(rt)<=0).any() or rt.min()<0 or rt.max()>duration+.25:raise ValueError('参考时间无效')
 diff=np.abs(x[:,None,:]-y[None,:,:]);valid=np.isfinite(diff);cost=np.divide(np.nansum(diff,axis=2),valid.sum(axis=2),out=np.full(diff.shape[:2],np.inf),where=valid.sum(axis=2)>0)
 # Banded DTW retains the shared playback clock, allowing at most +/-4 s.
 n,m=cost.shape;dp=np.full((n,m),np.inf);prev=np.full((n,m),-1,np.int8)
 for i in range(n):
  if progress:progress(i,n)
  for j in np.flatnonzero(np.abs(rt-qt[i])<=4):
   if i==0:dp[i,j]=cost[i,j]+abs(rt[j]-qt[i])*2;continue
   candidates=[dp[i-1,j],dp[i-1,j-1] if j else np.inf,dp[i,j-1] if j else np.inf];k=int(np.argmin(candidates))
   dp[i,j]=cost[i,j]+candidates[k];prev[i,j]=k
 if not np.isfinite(dp[-1]).any():raise ValueError('有效跟踪中断过长，无法连续对齐，请重新录制')
 j=int(np.argmin(dp[-1]));i=n-1;path=[]
 while i>=0:
  path.append((i,j));k=prev[i,j]
  if i==0:break
  if k==0:i-=1
  elif k==1:i-=1;j-=1
  elif k==2:j-=1
  else:break
 path=path[::-1];by={}
 for i,j in path:by.setdefault(i,[]).append(j)
 rows=[];errs=[]
 for i,js in by.items():
  j=js[len(js)//2];s,e=similarity(x[i],y[j]);errs.append(e);rows.append({'time':float(qt[i]),'reference_time':float(rt[j]),'score':s,'lag':float(qt[i]-rt[j]),'joint_errors':[float(v) if np.isfinite(v) else None for v in e],'joint_differences':[float(v) if np.isfinite(v) else None for v in (x[i]-y[j])]})
 errs=np.array(errs);counts=np.isfinite(errs).sum(axis=0);errors=np.divide(np.nansum(errs,axis=0),counts,out=np.full(8,np.nan),where=counts>0);mean_error=float(np.mean([np.mean(e[np.isfinite(e)]) for e in errs]));score=float(np.clip(100*(1-mean_error/60),0,100))
 elapsed=max(float(d.get('elapsed',0)),float(qt.max()),1);coverage=min(1,len(q)/(elapsed*min(6,1200/duration)))
 if progress:progress(n,n)
 return dict(score=score,coverage=coverage,duration=elapsed,complete=elapsed>=duration*.97 and coverage>=.7,mean_angle_error=mean_error,joints=[{'name':n,'error':float(e) if np.isfinite(e) else None,'observations':int(count)} for n,e,count in zip(NAMES,errors,counts)],timeline=rows,median_lag=float(np.median([r['lag'] for r in rows])),rule='角度匹配分=100×max(0,1−平均绝对角度差/60°)；60°为可解释的显示尺度，未经专家标定。')

@bp.post('/api/follow/compare')
def compare():return jsonify(compute(request.get_json()))

_jobs={};_lock=threading.Lock()
@bp.post('/api/follow/jobs')
def create_job():
 payload=request.get_json();key=uuid.uuid4().hex
 with _lock:
  for k,v in list(_jobs.items()):
   if time.monotonic()-v['created']>600:del _jobs[k]
  if len(_jobs)>=16:raise ValueError('分析任务较多，请稍后重试')
  _jobs[key]={'created':time.monotonic(),'status':'running','done':0,'total':len(payload.get('frames',[]))}
 def work():
  def progress(i,n):
   with _lock:_jobs[key].update(done=i,total=n)
  try:
   result=compute(payload,progress)
   with _lock:_jobs[key].update(status='done',result=result)
  except Exception as e:
   with _lock:_jobs[key].update(status='error',error=str(e))
 threading.Thread(target=work,daemon=True).start();return jsonify(id=key)
@bp.get('/api/follow/jobs/<key>')
def job(key):
 with _lock:
  if key not in _jobs:raise ValueError('分析任务已过期，请重新分析')
  return jsonify({k:v for k,v in _jobs[key].items() if k!='created'})
