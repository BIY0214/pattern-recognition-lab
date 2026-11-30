"""Visible-joint comparison for partial camera inputs; no missing-body imputation."""
import numpy as np
from follow import TRIPLES,NAMES

def compare_visible(raw,reference):
 raw=np.asarray(raw,float)
 if raw.ndim!=3 or raw.shape[1]!=33 or raw.shape[2] not in [3,4] or not 1<=len(raw)<=1800:raise ValueError('请录制可见动作部位后再分析')
 angles=np.full((len(raw),8),np.nan)
 for k,(a,b,c) in enumerate(TRIPLES):
  for t,p in enumerate(raw):
   if not np.isfinite(p[[a,b,c],:3]).all():continue
   if p.shape[1]==4 and (p[[a,b,c],3]<.35).any():continue
   u=p[a,:3]-p[b,:3];v=p[c,:3]-p[b,:3];den=np.linalg.norm(u)*np.linalg.norm(v)
   if den>1e-8:angles[t,k]=np.degrees(np.arccos(np.clip(u@v/den,-1,1)))
 if not np.isfinite(angles).any():raise ValueError('还没识别到可比较的关节。让手臂或要比较的部位进入画面后再试')
 ref=np.asarray(reference)[:,:8]*180
 target=np.stack([np.interp(np.linspace(0,1,len(raw)),np.linspace(0,1,len(ref)),ref[:,k]) for k in range(8)],axis=1)
 err=np.abs(angles-target);valid=np.isfinite(err);mean=float(np.nansum(err)/valid.sum())
 rows=[]
 for k,n in enumerate(NAMES):
  values=err[:,k];good=np.isfinite(values)
  rows.append({'name':n,'error':float(values[good].mean()) if good.any() else None,'observations':int(good.sum())})
 features=np.full((len(raw),18),np.nan);features[:,:8]=angles/180
 return {'mode':'partial','results':[],'truth':None,'index':None,'frames':len(raw),'features':[[float(v) if np.isfinite(v) else None for v in row] for row in features],'reference':np.asarray(reference).tolist(),'partial':{'score':max(0,100*(1-mean/60)),'joints':rows,'mean_angle_error':mean}}
