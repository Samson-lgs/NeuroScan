import numpy as np, json, base64
from threadpoolctl import threadpool_limits
rng=np.random.default_rng(2026)
# Signed random projection of the 160x160 average channel intensities
order=rng.permutation(25600)
s=rng.choice([-1,1],25600)
def pack(a):return base64.b64encode(a.tobytes()).decode()
def project(x):
 out=[]
 for i in range(0,len(x),100):
  u=x[i:i+100].reshape(-1,25600)[:,order].astype(np.int32)*s
  out.append(np.clip(np.floor(u.reshape(-1,512,50).sum(2)/16+.5),-128,127).astype('int8'))
 return np.concatenate(out)
def get(name):
 a=np.load(name+'_gray.npz')
 return project(a['X']),a['y'],a['h']
t,y,h=get('Training')
def evalset(name):
 a,b,hh=get(name)
 x=t.astype('float32')
 d=(x*x).sum(1)[None,:]-2*a.astype('float32')@x.T
 ids=np.argsort(d,axis=1,kind='stable')[:,:3]
 votes=np.eye(4)[y[ids]].sum(1)
 pred=votes.argmax(1)
 pred[votes.max(1)<2]=-1
 print(name,(b==pred).mean(),(b==pred)[~np.isin(hh,h)].mean(),[(int(sum((pred==i)&(b==i))),int(sum(b==i))) for i in range(4)],sum(pred==-1))
 return (b==pred).mean(),(b==pred)[~np.isin(hh,h)].mean(),votes,b
with threadpool_limits(3):
 va,*_=evalset('Validation')
 te,clean,v,b=evalset('Testing')
 np.save('compact_votes.npy',v)
 print('clipped',np.mean(abs(t.astype('int32'))>126))
 json.dump(dict(order=pack(order.astype('<u2')),sign=pack(s.astype('i1')),bank=pack(t),val=va,test=te,clean=clean),open('compact.json','w'),separators=(',',':'))
