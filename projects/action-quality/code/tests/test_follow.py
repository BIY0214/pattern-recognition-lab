import numpy as np
from app import app
from follow import feature,similarity

def test_identical_and_changed_pose_scores():
 a=np.array([80,90,160,170,150,140,45,50.]);assert similarity(a,a)[0]==100
 score,e=similarity(a,a+30);assert abs(score-50)<1e-10
 assert similarity(a,a+100)[0]==0

def test_feature_scale_and_translation():
 rng=np.random.default_rng(2);p=np.column_stack([rng.normal(size=(33,3)),np.ones(33)])
 a=feature(p);q=p.copy();q[:,:3]=p[:,:3]*3+[2,4,6];assert np.allclose(feature(q),a)

def test_follow_resources_and_bad_requests():
 with app.test_client() as c:
  for path in ['/web/follow.html','/web/follow.js','/web/media/bafa_reference.mp4']:
   assert c.get(path).status_code==200
  assert c.post('/api/follow/compare',json={'frames':[]}).status_code==400


def test_async_progress_and_low_coverage_not_complete():
 import json,time
 from follow import CACHE
 refs=json.loads(CACHE.read_text('utf8'))['frames']
 with app.test_client() as c:
  frames=[{'time':r['time'],'angles':r['angles']} for r in refs]
  key=c.post('/api/follow/jobs',json={'frames':frames,'elapsed':69.75}).get_json()['id']
  deadline=time.monotonic()+10;last=0
  while time.monotonic()<deadline:
   d=c.get('/api/follow/jobs/'+key).get_json();assert d['done']>=last;last=d['done']
   if d['status']!='running':break
   time.sleep(.01)
  assert d['status']=='done' and d['done']==d['total']==len(frames)
  assert d['result']['score']==100
  sparse=frames[::10]
  d=c.post('/api/follow/compare',json={'frames':sparse,'elapsed':69.75}).get_json()
  assert d['coverage']<.2 and not d['complete']


def test_short_fragment_is_allowed():
 import json
 from follow import CACHE
 f=json.loads(CACHE.read_text('utf8'))['frames'][0]
 with app.test_client() as c:
  response=c.post('/api/follow/compare',json={'frames':[{'time':f['time'],'angles':f['angles']}],'elapsed':1})
  assert response.status_code==200
  d=response.get_json();assert d['score']==100 and not d['complete']
  response=c.post('/api/follow/compare',json={'frames':[],'elapsed':1})
  assert response.status_code==400 and '还没有识别到你的动作' in response.get_json()['error']


def test_partial_body_ignores_unseen_joints():
 import json
 from follow import CACHE
 ref=json.loads(CACHE.read_text('utf8'))['frames'][0]
 partial=[ref['angles'][0],ref['angles'][1]]+[None]*6
 with app.test_client() as c:
  response=c.post('/api/follow/compare',json={'frames':[{'time':ref['time'],'angles':partial}],'elapsed':1})
  assert response.status_code==200
  d=response.get_json();assert d['score']==100
  assert d['joints'][2]['error'] is None and d['joints'][2]['observations']==0
  assert c.post('/api/follow/compare',json={'frames':[{'time':ref['time'],'angles':[None]*8}],'elapsed':1}).status_code==400


def test_replay_joint_differences_are_real():
 import json
 from follow import CACHE
 f=json.loads(CACHE.read_text('utf8'))['frames'][0]
 with app.test_client() as c:
  d=c.post('/api/follow/compare',json={'frames':[{'time':f['time'],'angles':f['angles']}],'elapsed':1}).get_json()
  row=d['timeline'][0]
  assert len(row['joint_errors'])==len(row['joint_differences'])==8
  assert all(v==0 for v in row['joint_errors'])


def test_custom_reference_is_used_without_replacing_builtin():
 from follow import CACHE
 original=CACHE.read_bytes()
 refs=[{'time':120.,'angles':[90]*8},{'time':121.,'angles':[100]*8}]
 with app.test_client() as c:
  r=c.post('/api/follow/compare',json={'reference_frames':refs,'reference_duration':150,'frames':refs,'elapsed':122})
  assert r.status_code==200 and r.get_json()['score']==100
 assert CACHE.read_bytes()==original
