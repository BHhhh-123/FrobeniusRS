import numpy as np, csv, math, itertools, functools
from pathlib import Path
polys={5:37,6:67,7:131,8:285}
@functools.cache
def field(s):
 q=2**s; x=1; power=[]
 for _ in range(q-1):
  power.append(x);x*=2
  if x>=q:x^=polys[s]
 assert len(set(power))==q-1 and x==1
 log=np.zeros(q,int);log[power]=np.arange(q-1);P=np.array(power,np.uint8)
 mul=P[(log[:,None]+log[None,:])%(q-1)];mul[0]=0;mul[:,0]=0
 return mul,P[-log%(q-1)]
def draw(s,r,a,j):
 n=2**s;g=np.random.default_rng([20261215,s,r,a,j]);z=g.integers(1,n,n,dtype=np.uint16).astype(np.uint8)
 return z,g.random((n,s))<a*r/(100*n)
def ranks(A,r,s,mul,inv):
 h=0;out=[];p=A.shape[1]
 for j in range(p):
  I=np.flatnonzero(A[h:,j]);
  if not len(I):continue
  i=h+I[0];A[[h,i]]=A[[i,h]];u=mul[inv[A[h,j]],A[h,j:]]
  A[h+1:,j:]^=mul[A[h+1:,j,None],u];h+=1
 return h
@functools.cache
def local(s,b,J):
 mul,inv=field(s);A=[];v=np.array([1<<i for i in range(s) if b>>i&1],np.uint8)
 for i in range(s):
  if J>>i&1:A.append(v)
  v=mul[v,v]
 return ranks(np.array(A),0,s,mul,inv)
def one(par):
 s,r,a,j=par;n=2**s;z,B=draw(*par);b=B.sum(1);M=int(b.sum());mul,inv=field(s);nodes,bits=np.where(B)
 # Full evaluation set, so unscaled dual weights equal one.
 v=mul[z[nodes],1<<bits];H=[]
 for i in range(r):H.append(v);v=mul[v,nodes]
 H=np.array(H);A=np.empty((0,M),np.uint8);rank=0;rows=[]
 for t in range(1,s+1):
  # Recompute directly only after puncturing. If h>r, no parity checks remain.
  h=int((b>=t).sum());F=int(np.minimum(b,t).sum()-r*t);R=r-h
  if R<=0:d=g=int(sorted(b)[:n-r] and sum(sorted(b)[:n-r]))
  else:
   keep=b[nodes]<t;K=H[:R,keep];w=np.ones(K.shape[1],np.uint8)
   for x in np.flatnonzero(b>=t):w=mul[w,nodes[keep]^x]
   K=mul[K,w];blocks=[]
   for l in range(t):blocks.append(K);K=mul[K,K]
   d=K.shape[1]-ranks(np.vstack(blocks),r,s,mul,inv);g=max(0,F)
   assert d>=g
   if d>g:
    masks=[sum(1<<int(i) for i in np.flatnonzero(row)) for row in B[(b>0)&(b<t)]]
    for J in range(1,2**t-1):
     cut=R*(t-J.bit_count())+sum(local(s,mask,J) for mask in masks)
     g=max(g,K.shape[1]-cut)
    assert g<=d
  rows.append((n,r,a,j,M,t,F,h,g,d,max(2**t,d)))
 return rows
if __name__=='__main__':
 import multiprocessing as mp
 with mp.Pool(4) as pool,open('trials.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('n r ratio_pct trial M t F heavy generic delta cost'.split())
  for s in range(5,9):
   for z in pool.imap(one,[(s,r,a,j) for r in (2**(s-2),3*2**(s-3)) for a in (35,60,85) for j in range(40)]):w.writerows(z)
   f.flush();print(s,flush=True)
