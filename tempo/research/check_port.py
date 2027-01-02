import sys, numpy as np
sys.path.insert(0,'.'); sys.path.insert(0,sys.argv[1])
from team09_tempo.board import Position, geometry
from team09_tempo import network
from team09_tempo.search import EndgameSearch
geo=geometry(3,3); worst=0; n=0; ex=0; batch=[]
for line in open(sys.argv[2]):
    left,right=line.split(' |'); f=left.split(); right=right.split('#')
    p=Position(); p.geo=geo; p.empty,a,b=(int(x,16) for x in f[:3]); p.reach=[a,b]; p.turn,p.diff,k=map(int,f[3:6]); p.pairs=0;p.pair_reach=[0,0];p.n_pairs=0;p.kill=p.near=[0]*81
    pairs=[divmod(int(x),10) for x in f[6:6+k]]; sol=[int(c) for c in f[6+k]]
    if pairs: p.set_pairs(pairs,sol)
    m,v,o=network.evaluate_children([p]); t=np.array([float(x) for x in right[0].split()])
    assert len(t)==len(v),(len(t),len(v)); worst=max(worst,abs(v-t).max()); n+=len(t)
    if len(right)>1:
        s=EndgameSearch(geo,None); s.table={}; r=s._search(p,-10**6,10**6,99); assert r==int(right[1]),(r,right[1]); ex+=1
print('children compared',n,'max difference %.4f'%worst,'| endgames compared',ex,'all equal')
