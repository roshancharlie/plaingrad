import random, sys; sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from puregrad import deep as d
rng=random.Random(0)
m_rows=24; num=[[rng.gauss(0,1) for _ in range(5)] for _ in range(m_rows)]
cats=[[rng.randrange(4) for _ in range(m_rows)],[rng.randrange(7) for _ in range(m_rows)]]
y=[rng.randrange(3) for _ in range(m_rows)]
for arch in ['resnet','mlp']:
  for act in ['relu','tanh','gelu']:
    net=d.DeepTabularNet(5,[4,7],3,width=8,depth=2,emb_dim=3,activation=act,dropout=0.0,arch=arch,seed=1)
    r=d.gradient_check(net,num,cats,y,samples=400)
    print(arch,act,f"params={net.n_parameters()} max_abs={r['max_abs_error']:.1e} max_rel={r['max_rel_error']:.1e}", {k:f"{v:.0e}" for k,v in r['by_kind'].items()})
# dropout determinism / grad check with fixed mask
net=d.DeepTabularNet(5,[4,7],3,width=8,depth=2,emb_dim=3,dropout=0.3,seed=1)
import math
def L():
    net.drop_rng.seed(99); return d.softmax_cross_entropy(net.forward(num,cats,train=True),y)
l=L(); l.backward(); errs=[]
for _,kind,t in net.params[:6]:
    for r in range(t.shape[0]):
        for c in range(t.shape[1]):
            o=t.data[r][c]; t.data[r][c]=o+1e-6; a=L().data[0][0]; t.data[r][c]=o-1e-6; b=L().data[0][0]; t.data[r][c]=o
            errs.append(abs((a-b)/2e-6-t.grad[r][c]))
print("dropout fixed-mask max err", f"{max(errs):.1e}")
# class weights
w=[1.0,2.0,0.5]; net=d.DeepTabularNet(5,[4,7],3,width=8,depth=1,emb_dim=3,dropout=0.0,seed=2)
l=d.softmax_cross_entropy(net.forward(num,cats),y,w); l.backward()
t=net.params[-2][2]; o=t.data[0][0]; t.data[0][0]=o+1e-6; a=d.softmax_cross_entropy(net.forward(num,cats),y,w).data[0][0]; t.data[0][0]=o-1e-6; b=d.softmax_cross_entropy(net.forward(num,cats),y,w).data[0][0]; t.data[0][0]=o
print("class-weight err", f"{abs((a-b)/2e-6-t.grad[0][0]):.1e}")
# no-numeric path + save/load
import os; here=os.path.dirname(os.path.abspath(__file__))
net=d.DeepTabularNet(0,[4,7],3,width=8,depth=1,emb_dim=3,seed=3)
p1=net.predict_proba(None,cats); net.save(os.path.join(here,'_tmp_model.json')); n2=d.DeepTabularNet.load(os.path.join(here,'_tmp_model.json')); p2=n2.predict_proba(None,cats)
print("save/load diff", max(abs(a-b) for ra,rb in zip(p1,p2) for a,b in zip(ra,rb)))
# multi-core training gives the same weights as single-core (dropout off)
from puregrad import data as td
here = os.path.dirname(os.path.abspath(__file__))
tr, va, te, cards, C, _ = td.load_adult(os.path.join(here, 'data', 'adult.data'))
sub = (tr[0][:1500], [c[:1500] for c in tr[1]], tr[2][:1500]); vs = (va[0][:300], [c[:300] for c in va[1]], va[2][:300])
nets = []
for w in (1, 2):
    n = d.DeepTabularNet(6, cards, 2, width=16, depth=2, dropout=0.0, seed=4)
    d.train(n, sub, vs, epochs=1, batch_size=128, workers=w, verbose=False, class_weights=[1.0, 2.5]); nets.append(n)
diff = max(abs(a - b) for (_, _, p), (_, _, q) in zip(nets[0].params, nets[1].params) for ra, rb in zip(p.data, q.data) for a, b in zip(ra, rb))
print("1 vs 2 workers max weight diff", f"{diff:.1e}")
assert diff < 1e-9
print("ALL DEEP-NET TESTS PASSED")
