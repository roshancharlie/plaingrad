import sys,time,itertools; sys.path.insert(0,'.')
from optimized_autodiff_benchmark import adult_data
from pure_python_tensor_autodiff_nn import TensorMLP
Xtr,ytr,Xte,yte,_=adult_data(data_path='data/adult.data',seed=42)
v=len(Xtr)//10; Xf,yf,Xv,yv=Xtr[:-v],ytr[:-v],Xtr[-v:],ytr[-v:]
res=[]
for hidden,act,lr in itertools.product([[16],[32],[64],[32,16]],['tanh','relu'],[0.003,0.01]):
    m=TensorMLP([len(Xf[0]),*hidden,1],seed=42,activation=act)
    t=time.perf_counter(); h=m.fit(Xf,yf,epochs=25,learning_rate=lr,batch_size=128,patience=4,min_delta=1e-5,validation_data=(Xv,yv))
    best=min(r['val_loss'] for r in h); acc=sum((p>=.5)==(t==1) for p,t in zip(m.predict_proba_batch(Xv),yv))/len(yv)
    res.append((best,hidden,act,lr,len(h),acc,time.perf_counter()-t))
    print(f"{str(hidden):8s} {act:5s} lr={lr:<6} epochs={len(h):2d} val_loss={best:.4f} val_acc={acc:.4f} {time.perf_counter()-t:.1f}s",flush=True)
res.sort(); print("BEST",res[0])
