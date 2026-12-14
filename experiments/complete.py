from simulate import draw,field
import numpy as np,json,collections
s=5;n=32;mul,inv=field(s)
def binary(eq):
 piv={}
 for key in eq:
  while key>1:
   p=key.bit_length()-1
   if p not in piv:piv[p]=key;break
   key^=piv[p]
  if key==1:return None
 ans=1
 for p in sorted(piv):ans|=(((ans&piv[p]).bit_count()&1)<<p)
 return len(piv),ans
def fold(mat):
 for row in mat:
  for i in range(s):yield sum((int(x)>>i&1)<<j for j,x in enumerate(row))
def affine(A):
 piv=[];u=0
 for j in range(1,A.shape[1]):
  ix=np.flatnonzero(A[u:,j]);
  if not len(ix):continue
  p=u+ix[0];A[[u,p]]=A[[p,u]];a=mul[inv[A[u,j]],A[u]];A^=mul[A[:,j,None],a];A[u]=a;piv.append(j);u+=1
 if A[u:,0].any():return None
 free=[i for i in range(A.shape[1]) if i not in piv];Z=np.zeros((A.shape[1],len(free)),np.uint8);Z[free]=np.eye(len(free),dtype=np.uint8);Z[piv]=A[:u,free];return Z

def test(r,a,j,valid):
 z,B=draw(5,r,a,j);k=n-r;b=B.sum(1);g=np.random.default_rng([913,r,a,j,valid]);v=np.arange(n,dtype=np.uint8);V=np.ones((n,k),np.uint8)
 for h in range(1,k):V[:,h]=mul[v,V[:,h-1]]
 G=mul[inv[z,None],V];word=np.bitwise_xor.reduce(mul[G,g.integers(n,size=k)],axis=1) if valid else g.integers(n,size=n,dtype=np.uint8)
 obs=word&np.array([sum(1<<i for i in range(s) if not row[i]) for row in B],np.uint8)
 def known(U):
  for x,row in enumerate(U):
   for h,vv in enumerate(fold([row])):
    if not B[x,h]:yield vv^int(obs[x]>>h&1)
 def expand(Z):return np.column_stack([Z[:,0],mul[Z[:,1:,None],1<<np.arange(s)].reshape(len(Z),(Z.shape[1]-1)*s)])
 base=binary(known(expand(np.column_stack([np.zeros(n,np.uint8),G]))));dim=k*s-base[0] if base else -1
 L=[max(2**t,int(b.sum())-r*t-sum(max(int(x)-t,0) for x in sorted(b,reverse=True)[:r])) for t in range(1,s+1)];t=L.index(min(L))+1
 P=set(sorted((x for x in range(n) if b[x]>=t),key=lambda x:-int(b[x]))[:r]);I=[x for x in range(n) if x not in P];pairs=[(x,h) for x in I for h in range(s) if B[x,h]];A=np.zeros((len(I)*t,1+k*t+len(pairs)),np.uint8)
 for ix,x in enumerate(I):
  val=mul[z[x],obs[x]];ev=V[x];w=np.array([mul[z[x],1<<h] if y==x else 0 for y,h in pairs],np.uint8)
  for l in range(t):
   row=A[ix*t+l];row[0]=val;row[1+l*k:1+(l+1)*k]=ev;row[1+k*t:]=w;val=mul[val,val];ev=mul[ev,ev];w=mul[w,w]
 Z=affine(A)
 if Z is None:assert dim==-1;return 'field_rejection'
 W=np.bitwise_xor.reduce(mul[G[:,:,None],Z[None,1:k+1,:]],axis=1);Wb=expand(W)
 # Check physical bits only at punctures. Retained xi must lie in GF(2).
 eq=[row^int(obs[x]>>h&1) for x in P for h,row in enumerate(fold([Wb[x]])) if not B[x,h]]
 eq.extend(row for i,row in enumerate(fold(expand(Z[1+k*t:]))) if i%s)
 got=binary(eq);assert dim==((Z.shape[1]-1)*s-got[0] if got else -1)
 if not got:return 'binary_rejection'
 recovered=np.bitwise_xor.reduce(Wb[:,[h for h in range(Wb.shape[1]) if got[1]>>h&1]],axis=1)
 assert all(B[x,h] or (recovered[x]^obs[x])>>h&1==0 for x in range(n) for h in range(s))
 if valid and dim==0:assert np.array_equal(recovered,word)
 return 'unique' if dim==0 else 'multiple'
if __name__=='__main__':
 counts=collections.Counter()
 for r in (8,12):
  for a in (35,60,85):
   for j in range(40):
    for val in [True,False]:counts[str(val)+'_'+test(r,a,j,val)]+=1
 print(counts);open('completion.json','w').write(json.dumps(counts,indent=2))
