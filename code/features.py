"""Shared feature extraction for recorded and live MediaPipe world landmarks."""
import numpy as np

JOINTS = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
ANGLE_NAMES = ['左肘夹角', '右肘夹角', '左膝夹角', '右膝夹角', '左髋夹角', '右髋夹角',
               '左肩抬臂角', '右肩抬臂角', '躯干侧倾', '头部侧倾', '右肩高度差', '双膝横向间距',
               '右臂向前分量', '右臂侧向分量', '左脚跟高度差', '右脚跟高度差', '髋部高度', '躯干前倾']
EXERCISES = {1: '右臂侧平举', 6: '深蹲', 7: '右肩后伸'}
QUALITY = ['符合标注要求', '存在执行偏差']


def clean(sequence):
    a = np.asarray(sequence, dtype=float)
    if a.ndim != 3 or a.shape[1] != 33 or a.shape[2] < 3 or not 8 <= len(a) <= 1800:
        raise ValueError('需要8—1800帧、每帧33个人体关键点')
    x = a[:, :, :3].copy()
    valid = np.isfinite(x).all(2)
    if a.shape[2] >= 4: valid &= a[:, :, 3] >= .15
    for j in range(33):
        ix = np.flatnonzero(valid[:, j])
        if len(ix) < 2: raise ValueError('关键点缺失过多，请保证全身可见')
        for d in range(3): x[:, j, d] = np.interp(np.arange(len(x)), ix, x[ix, j, d])
    return x


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def angle(p, q, r):
    return np.arccos(np.clip((unit(p-q)*unit(r-q)).sum(-1), -1, 1)) / np.pi


def frame_features(sequence, representation='world'):
    x = clean(sequence)
    hip = (x[:, 23]+x[:, 24])/2
    shoulder = (x[:, 11]+x[:, 12])/2
    scale = max(float(np.median(np.linalg.norm(shoulder-hip, axis=1))), .03)
    # Normalize yaw only. Preserve gravity-relative trunk lean and shoulder tilt.
    # MediaPipe world coordinates use image-down Y for an upright camera.
    up = np.array([0.,-1.,0.])
    side = np.median(x[:, 12]-x[:, 11], axis=0)
    side = unit(side-(side@up)*up)
    forward = unit(np.cross(side, up))
    basis = np.stack([side, up, forward], axis=1)
    if representation == 'camera': basis = np.eye(3)
    q = ((x-hip[:, None]) @ basis) / scale
    values = [angle(x[:, a], x[:, b], x[:, c]) for a,b,c in
              [(11,13,15),(12,14,16),(23,25,27),(24,26,28),(11,23,25),(12,24,26),
               (23,11,13),(24,12,14)]]
    torso = q[:, [11,12]].mean(1)
    values += [np.arctan2(torso[:,0],torso[:,1])/np.pi,
               (q[:,8,1]-q[:,7,1]), q[:,12,1]-q[:,11,1], q[:,26,0]-q[:,25,0],
               q[:,16,2]-q[:,12,2], q[:,16,0]-q[:,12,0],
               q[:,29,1]-q[:,31,1], q[:,30,1]-q[:,32,1],
               -q[:,[27,28],1].mean(1), np.arctan2(torso[:,2],torso[:,1])/np.pi]
    a = np.stack(values,axis=1)
    if not np.isfinite(a).all(): raise ValueError('姿态特征包含非有限值')
    return a, q[:,JOINTS].reshape(len(q),-1)


def resample(a, length=32):
    t=np.linspace(0,1,len(a));out=np.linspace(0,1,length)
    return np.stack([np.interp(out,t,a[:,j]) for j in range(a.shape[1])],axis=1)


def extract(sequence, representation='world', smooth=3):
    a,q=frame_features(sequence,representation)
    if smooth>1:
        kernel=np.ones(smooth)/smooth
        a=np.stack([np.convolve(np.pad(a[:,j],(smooth//2,smooth//2),mode='edge'),kernel,mode='valid')[:len(a)] for j in range(a.shape[1])],axis=1)
    temporal=resample(a)
    velocity=np.diff(temporal,axis=0)
    stats=np.concatenate([a.mean(0),a.std(0),np.quantile(a,.1,axis=0),np.median(a,axis=0),
                          np.quantile(a,.9,axis=0),a.min(0),a.max(0),np.ptp(a,axis=0),
                          np.abs(velocity).mean(0),temporal[-1]-temporal[0],
                          temporal.argmax(0)/31,q.mean(0),q.std(0)])
    return stats.astype(np.float32),temporal.astype(np.float32),a.mean(0).astype(np.float32)


class Standardize:
    def __init__(self, components=None): self.components=components
    def fit(self,x):
        self.mean=x.mean(0);self.scale=np.maximum(x.std(0),1e-5)
        z=(x-self.mean)/self.scale
        self.axes=None
        if self.components:
            v,u=np.linalg.eigh(z.T@z/max(len(z)-1,1));ix=np.argsort(v)[::-1]
            self.axes=u[:,ix[:min(self.components,len(v))]]
            self.variance_ratio=float(np.maximum(v[ix[:self.components]],0).sum()/np.maximum(v,0).sum())
        return self
    def transform(self,x):
        z=(x-self.mean)/self.scale
        return z if self.axes is None else z@self.axes
