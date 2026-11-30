"""Deterministic image normalization, handwritten HOG, train-only PCA."""
import numpy as np
from PIL import Image


def bilinear(a,x,y):
    h,w = a.shape; x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    dx,dy = x-x0,y-y0; result = np.zeros_like(x,dtype=float)
    for ox,oy,weights in [(0,0,(1-dx)*(1-dy)),(1,0,dx*(1-dy)),(0,1,(1-dx)*dy),(1,1,dx*dy)]:
        xx,yy = x0+ox,y0+oy; valid = (xx>=0)&(xx<w)&(yy>=0)&(yy<h)
        result[valid] += weights[valid]*a[yy[valid],xx[valid]]
    return result


def shift(a,dx,dy):
    y,x = np.mgrid[:a.shape[0],:a.shape[1]]
    return bilinear(a,x-dx,y-dy)


def foreground(image):
    a = np.asarray(image.convert('L'),dtype=float)/255
    edge = np.r_[a[0],a[-1],a[:,0],a[:,-1]]
    return 1-a if np.median(edge)>.5 else a


def normalize(image,mode='center'):
    ink = foreground(image)
    if mode=='raw':
        return np.asarray(Image.fromarray(np.uint8(ink*255)).resize((28,28),Image.Resampling.LANCZOS),dtype=float)/255
    points = np.argwhere(ink>max(.02,ink.max()*.15))
    if len(points)==0: return np.zeros((28,28))
    top,left = points.min(0); bottom,right = points.max(0)+1
    crop = ink[top:bottom,left:right]; h,w = crop.shape
    nw,nh = max(1,round(w*20/max(h,w))),max(1,round(h*20/max(h,w)))
    small = np.asarray(Image.fromarray(np.uint8(crop*255)).resize((nw,nh),Image.Resampling.LANCZOS),dtype=float)/255
    a = np.zeros((28,28)); y0,x0 = (28-nh)//2,(28-nw)//2; a[y0:y0+nh,x0:x0+nw] = small
    a /= max(a.max(),1e-8)
    yy,xx = np.mgrid[:28,:28]; mass = max(a.sum(),1e-8)
    cx,cy = (xx*a).sum()/mass,(yy*a).sum()/mass
    a = shift(a,13.5-cx,13.5-cy)
    if mode=='deskew':
        mass = max(a.sum(),1e-8); cx,cy = (xx*a).sum()/mass,(yy*a).sum()/mass
        mu02 = ((yy-cy)**2*a).sum(); mu11 = ((xx-cx)*(yy-cy)*a).sum()
        skew = np.clip(mu11/max(mu02,1e-8),-1.,1.)
        a = bilinear(a,xx+skew*(yy-cy),yy.astype(float))
    return a


def hog(a):
    """28x28, 7x7 cells, 9 unsigned bins, orientation interpolation,
    overlapping 2x2 cells, L2-Hys block normalization, 324 dimensions.
    Spatial cell assignment is hard; this is an explicit HOG variant.
    """
    gx = np.zeros_like(a); gy = np.zeros_like(a)
    gx[:,1:-1] = a[:,2:]-a[:,:-2]; gy[1:-1] = a[2:]-a[:-2]
    magnitude = np.hypot(gx,gy); bins = np.mod(np.arctan2(gy,gx),np.pi)*9/np.pi
    lo = np.floor(bins).astype(int)%9; frac = bins-np.floor(bins)
    cells = np.zeros((4,4,9))
    for cy in range(4):
        for cx in range(4):
            s = np.s_[cy*7:(cy+1)*7,cx*7:(cx+1)*7]
            for k in range(9):
                cells[cy,cx,k] = (magnitude[s]*((lo[s]==k)*(1-frac[s])+((lo[s]+1)%9==k)*frac[s])).sum()
    blocks = []
    for cy in range(3):
        for cx in range(3):
            b = cells[cy:cy+2,cx:cx+2].ravel(); b = b/np.sqrt((b*b).sum()+1e-8)
            b = np.minimum(b,.2); b /= np.sqrt((b*b).sum()+1e-8); blocks.append(b)
    return np.concatenate(blocks)


def extract(images,kind='hog'):
    if kind=='hog': return np.array([hog(a) for a in images])
    if kind=='combined': return np.array([np.r_[a.ravel()/np.sqrt(784),hog(a)/np.sqrt(324)] for a in images])
    if kind=='zoning':
        return np.array([np.r_[a.reshape(7,4,7,4).mean((1,3)).ravel(),a.sum(0)/28,a.sum(1)/28] for a in images])
    return np.array(images).reshape(len(images),-1)


class PCA:
    """Explicit sample centering + SVD; no ready-made dimension reduction."""
    def __init__(self,dim=48): self.dim = dim

    def fit(self,x):
        self.mean = x.mean(0); z = x-self.mean
        _,s,vt = np.linalg.svd(z,full_matrices=False)
        self.components = vt[:min(self.dim,len(vt))].copy()
        var = s*s/max(len(x)-1,1); self.explained = float(var[:self.dim].sum()/max(var.sum(),1e-12))
        projected = z@self.components.T
        self.scale = max(float(np.sqrt(np.mean(projected*projected))),1e-8)
        return self

    def transform(self,x): return (x-self.mean)@self.components.T/self.scale


class Pipeline:
    def __init__(self,model,feature='hog',dim=48):
        self.model,self.feature,self.dim = model,feature,dim

    def fit(self,images,y):
        x = extract(images,self.feature)
        self.pca = PCA(self.dim).fit(x) if self.dim else None
        self.model.fit(self.pca.transform(x) if self.pca else x,y)
        return self

    def transform(self,images):
        x = extract(images,self.feature)
        return self.pca.transform(x) if self.pca else x

    def predict(self,images): return self.model.predict(self.transform(images))
    def scores(self,images): return self.model.scores(self.transform(images))
