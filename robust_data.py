import numpy as np
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from io import BytesIO
import os,json
from hashlib import sha256
folder=Path.home()/'Desktop'/'Brain-tumor-dataset'
root=Path(__file__).parent
classes=['glioma','meningioma','notumor','pituitary']
now=monotonic()
def log(*s):print(round(monotonic()-now,1),*s,flush=True)
def get(im):
 a=np.asarray(im.convert('RGB').resize((160,160),Image.Resampling.NEAREST),dtype='uint16')
 return ((a.sum(2)+1)//3).astype('uint8')
def shot(im,i):
 # Simulate variable display brightness, framing, fine border and recompression in validation only.
 rng=np.random.default_rng(i)
 g=im.convert('L')
 x=np.asarray(g)
 y0,x0=np.where(x>max(22,np.percentile(x,5)+15))
 if len(y0)>0:
  y1,y2=np.percentile(y0,[.5,99.5])
  x1,x2=np.percentile(x0,[.5,99.5])
  pad=rng.uniform(0,.12)
  g=g.crop((int(max(0,x1-pad*g.width)),int(max(0,y1-pad*g.height)),int(min(g.width,x2+pad*g.width)),int(min(g.height,y2+pad*g.height))))
 m=int(rng.integers(120,221))
 a=np.array(g.resize((m,m),Image.Resampling.LANCZOS),float)
 a=np.clip((a/255)**rng.uniform(.78,1.22)*255*rng.uniform(.8,1.45)+rng.uniform(12,38),0,255).astype('uint8')
 s=rng.integers(0,4)
 if s:a[:,:s]=a[:,-s:]=255
 b=BytesIO();Image.fromarray(a).save(b,format='JPEG',quality=int(rng.integers(50,87)));b.seek(0)
 return get(Image.open(b))
def examples(pair):
 i,(cls,path)=pair
 raw=path.read_bytes()
 with Image.open(BytesIO(raw)) as im:
  a=get(im);b=shot(im,i) if path.parent.parent.name=='Validation' else 0
  return a,b,sha256(raw).hexdigest(),cls
def load(split):
 dest=root/(split+'_gray.npz')
 if not dest.exists():
  paths=[(j,p) for j,c in enumerate(classes) for p in sorted((folder/split/c).glob('*.jpg'))]
  with ThreadPoolExecutor(max_workers=4) as pool:
   data=list(pool.map(examples,enumerate(paths)))
  X,b,h,y=map(np.array,zip(*data))
  np.savez(dest,X=X,shot=b,h=h,y=y)
  log('saved',split,X.shape)
 d=np.load(dest)
 return [d[k] for k in ['X','shot','h','y']]
if __name__=='__main__':
 for s in ['Training','Validation','Testing']:
  a,b,h,y=load(s)
  print(s, np.unique(y,return_counts=True))
  for j in range(4):
   z=a[y==j]
   print(j,'mean brightness',np.percentile(z.mean((1,2)),[1,50,99]),'dark %',np.percentile(np.mean(z<15,(1,2))*100,[1,50,99]))

