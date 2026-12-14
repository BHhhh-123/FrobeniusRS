import simulate as sm
import numpy as np, csv, multiprocessing as mp
# Separate holdout with intermediate ratios and new masks.
def test(p):
 s,r,a,j=p;n=2**s;z,B=sm.draw(*p);b=sorted(map(int,B.sum(1)),reverse=True);M=sum(b)
 lo=[max(1<<t,M-r*t-sum(max(x-t,0) for x in b[:r])) for t in range(1,s+1)]
 u=lo.index(min(lo));rows=sm.one(p);C=[x[-1] for x in rows];return [n,r,a,j,u+1,min(lo),C[u],min(C),int(C[u]==min(lo)),int(C[u]==min(C))]
if __name__=='__main__':
 with mp.Pool(4) as pool,open('holdout.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow('n r a j t lower chosen minimum attained optimal'.split());rows=pool.map(test,[(s,5*2**(s-4),a,j) for s in (5,6,7,8) for a in (25,48,72,95) for j in range(100,115)]);w.writerows(rows);print(np.sum(rows,axis=0))
