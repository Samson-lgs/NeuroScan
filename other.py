from train import *
from sklearn.neural_network import MLPClassifier
import base64
def encoded(a):
    return base64.b64encode(np.asarray(a,dtype='<f4').tobytes()).decode()
def run():
    X,Y,tr=load('Training')
    a,b,va=load('Validation')
    z,w,te=load('Testing')
    log('KNN')
    ks=[]
    labels=Y.argmax(axis=1)
    # Unscaled 8-bit channels are exactly recoverable and squared Euclidean distances are integers.
    def neighbours(block):
        q=np.rint(block*255)
        qn=np.einsum('ij,ij->i',q,q,dtype=np.float64)
        dist=np.empty((len(block),len(X)),dtype=np.float64)
        for i in range(0,len(X),256):
            r=np.rint(X[i:i+256]*255)
            rn=np.einsum('ij,ij->i',r,r,dtype=np.float64)
            dist[:,i:i+len(r)]=qn[:,None]+rn[None,:]-2*(q @ r.T).astype(np.float64)
        # Recheck the closest candidates in double precision.
        idx=np.argpartition(dist,8)[:,:8]
        nb=[]
        for i,ix in enumerate(idx):
            dd=(X[ix].astype(np.float64)-block[i])**2
            scores=dd.sum(axis=1)
            best=np.argsort(scores)[:3]
            nb.append([[int(labels[ix[j]]),float(np.sqrt(scores[j])),tr[ix[j]][1].name] for j in best])
        return nb
    for split,matrix,true,files in [('test',z,w,te),('validation',a,b,va),('training',X,Y,tr)]:
        nb=[]
        for i in range(0,len(matrix),320):
            nb.extend(neighbours(matrix[i:i+320]))
            log(split,i)
        pred=np.array([(np.bincount([item[0] for item in row],minlength=4)>1) for row in nb])
        if split=='test':
            cm=multilabel_confusion_matrix(true,pred).tolist()
            (base/'KNNpred.json').write_text(json.dumps({f.name:row for (_,f),row in zip(files,nb)}))
        ks.append(float((pred==true).all(axis=1).mean()))
        log(split,ks)
    (base/'KNN.json').write_text(json.dumps(dict(scores=ks[::-1],cm=cm)))
def mlp():
    X,Y,tr=load('Training')
    a,b,va=load('Validation')
    z,w,te=load('Testing')
    log('MLP')
    m=MLPClassifier(hidden_layer_sizes=10,activation='tanh',solver='adam',alpha=0.0005,learning_rate='constant',learning_rate_init=0.0001,random_state=1,max_iter=25,verbose=True)
    m.fit(X,Y)
    scores=[m.score(r,s) for r,s in [(X,Y),(a,b),(z,w)]]
    cm=multilabel_confusion_matrix(w,m.predict(z)).tolist()
    (base/'MLP.json').write_text(json.dumps(dict(scores=scores,cm=cm,weights=encoded(m.coefs_[0]),bias=m.intercepts_[0].tolist(),w2=m.coefs_[1].tolist(),b2=m.intercepts_[1].tolist()),separators=(',',':')))
    (base/'MLPpred.json').write_text(json.dumps({p.name:ps.tolist() for ps,(k,p) in zip(m.predict_proba(z),te)}))
    log('MLP',scores)
if __name__=='__main__':
    with threadpool_limits(limits=3):
        if 'MLP' in sys.argv:mlp()
        if 'KNN' in sys.argv:run()
