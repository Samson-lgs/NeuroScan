"""Build compact, local copies of the three tree classifiers for an offline demonstration."""
from pathlib import Path
from time import monotonic
import json, os, sys
import numpy as np
from PIL import Image
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import multilabel_confusion_matrix
from threadpoolctl import threadpool_limits
from hashlib import sha256

base=Path(__file__).resolve().parent
data=Path.home()/'Desktop'/'Brain-tumor-dataset'
order=['glioma','meningioma','notumor','pituitary']
start=monotonic()
def log(*msg): print(round(monotonic()-start,1),*msg,flush=True)
def load(split):
    files=[(k,p) for k,d in enumerate(order) for p in sorted((data/split/d).glob('*.jpg'))]
    n=len(files)
    assert n=={'Training':5268,'Testing':701,'Validation':1054}[split]
    path=base/(split+'.npy')
    y=np.eye(4,dtype=np.float32)[[k for k,p in files]]
    if not path.exists():
        x=np.lib.format.open_memmap(base/'tmp.npy',mode='w+',dtype='float32',shape=(n,76800))
        for i,(k,p) in enumerate(files):
            with Image.open(p) as im:
                im=im.convert('RGB').resize((160,160),Image.Resampling.NEAREST)
                x[i]=np.asarray(im,dtype=np.float32).ravel()*np.float32(1./255.)
            if i%1000==0:log(split,i)
        x.flush()
        del x
        (base/'tmp.npy').rename(path)
    return np.load(path,mmap_mode='r'),y,files
def encode_tree(t):
    a=t.tree_
    records=[]
    for i,j in enumerate(a.feature):
        if j<0:
            v=a.value[i]
            records.append([int(row[1]>row[0]) if min(row)==0 else float(row[1]/row.sum()) for row in v])
        else:records.append([int(j),float(a.threshold[i]),int(a.children_left[i]),int(a.children_right[i]),int(a.n_node_samples[i])])
    return records
def encode_model(m):
    return [encode_tree(t) for t in getattr(m,'estimators_',[m])]
def predict(trees,z):
    p=np.zeros((len(z),4))
    for i,row in enumerate(z):
        for tr in trees:
            n=tr[0]
            while len(n)==5: n=tr[n[2] if row[n[0]]<=n[1] else n[3]]
            p[i]+=n
    return p/len(trees)
def main():
    X,Y,tr=load('Training')
    a,b,va=load('Validation')
    z,w,te=load('Testing')
    log('Ready',X.shape)
    models=dict(ET=ExtraTreesClassifier(n_estimators=20,max_depth=None,min_samples_split=4,n_jobs=2,random_state=42),
      RF=RandomForestClassifier(n_estimators=20,max_depth=None,min_samples_split=5,n_jobs=2,random_state=42),
      DT=DecisionTreeClassifier(class_weight='balanced',criterion='entropy',max_depth=10,min_samples_leaf=5,min_samples_split=10,random_state=1))
    for key in sys.argv[1:] or models:
        m=models[key]
        log('Fitting',key)
        m.fit(X,Y)
        log('Fitted',key)
        scores=[m.score(r,s) for r,s in [(X,Y),(a,b),(z,w)]]
        trees=encode_model(m)
        prob=predict(trees,z)
        py=np.stack([r[:,1] for r in m.predict_proba(z)],axis=1)
        assert np.allclose(py,prob)
        assert np.array_equal(prob>.5,m.predict(z))
        cm=multilabel_confusion_matrix(w,m.predict(z)).tolist()
        (base/(key+'.json')).write_text(json.dumps(dict(trees=trees,scores=scores,cm=cm),separators=(',',':')))
        (base/(key+'pred.json')).write_text(json.dumps({p.name:ps.tolist() for ps,(k,p) in zip(py,te)}))
        log('Done',key,scores,cm, sum(map(len,trees)))
    hashes=lambda fs:set(sha256(p.read_bytes()).digest() for _,p in fs)
    h=hashes(tr)
    log('identical files across train and test',len(h & hashes(te)))
if __name__=='__main__':
    with threadpool_limits(limits=2):main()
