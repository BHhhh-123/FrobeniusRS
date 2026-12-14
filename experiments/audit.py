from simulate import draw,polys
import numpy as np, csv,itertools,collections,json
# An independent binary rank computation for the unpunctured stack.
def times(a,b,s):
 v=0
 while b:
  if b&1:v^=a
  a*=2
  if a>=1<<s:a^=polys[s]
  b>>=1
 return v
def audit(p):
 n,r,a,j=p;s=n.bit_length()-1;z,B=draw(s,r,a,j);b=list(map(int,B.sum(axis=1)));b.sort(reverse=True)
 data=[];basis={};m=sum(b)
 for x,i in zip(*np.where(B)):
  col=[];v=times(int(z[x]),1<<int(i),s)
  for _ in range(r):col.append(v);v=times(v,int(x),s)
  data.append(col)
 for t in range(1,s+1):
  for h in range(r):
   v=[u[h] for u in data]
   for l in range(s):
    vec=sum(value<<(s*k) for k,value in enumerate(v))
    while vec:
     k=vec.bit_length()
     if k not in basis:basis[k]=vec;break
     vec^=basis[k]
    v=[times(2,w,s) for w in v]
  data=[[times(val,val,s) for val in u] for u in data]
  assert len(basis)%s==0
  yield m-len(basis)//s-sum(max(count-t,0) for count in b[:r])
from multiprocessing import Pool
def check(p):return list(audit(p))
if __name__=='__main__':
 x=np.loadtxt('trials.csv',delimiter=',',skiprows=1,dtype=int).tolist();stats=collections.Counter();pairs=[];records=[]
 for p,group in itertools.groupby(x,key=lambda row:tuple(row[:4])):
  n,r,a,j=p;s=n.bit_length()-1;z,B=draw(s,r,a,j);b=sorted(map(int,B.sum(1)),reverse=True);group=list(group);d=[];cost=[];bounds=[]
  for row in group:
   t,F,h,g,delta,c=row[5:];lo=max(0,sum(b)-r*t-sum(max(k-t,0) for k in b[:r]));assert g>=lo and c==max(delta,1<<t);stats['generic_gap']+=g>lo;stats['loss']+=delta>g
   d.append(delta);cost.append(c);bounds.append(max(1<<t,lo))
  order=sorted(range(s),key=lambda k:bounds[k]);idx=order[0];cnt=1;best=cost[idx]
  for k in order[1:]:
   if bounds[k]>=best:break
   best=min(best,cost[k]);cnt+=1
  assert best==min(cost);stats['certified_%d'%cnt]+=1;stats['hit']+=cost[idx]==best
  records.append([*p,idx+1,cost[idx],best,cnt])
  if n==32 or j==0:pairs.append((p,d))
 with open('certificate.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('n r a j selected cost minimum checks'.split());w.writerows(records)
 print(stats,flush=True)
 with Pool(4) as pool:
  for got,(p,d) in zip(pool.imap(check,[p for p,d in pairs]),pairs):
   assert got==d,(p,got,d);stats['binary_depths']+=len(d)
 print(stats);open('audit.json','w').write(json.dumps(stats,indent=2))
