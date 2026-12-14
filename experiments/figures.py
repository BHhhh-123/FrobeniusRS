import csv,itertools,collections,math
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#80929e','axes.titleweight':'bold','axes.titlelocation':'left'})
x=np.loadtxt('trials.csv',delimiter=',',skiprows=1,dtype=int);S=[]
for id,group in itertools.groupby(x,lambda v:tuple(v[:4])):
 y=np.array(list(group));n,r,a,j=id; t=y[:,5];F=y[:,6];d=y[:,9];c=y[:,10];V=t[F<=0];T=V[0] if len(V) else 0;opt=t[c==min(c)];D=2.**T+2.**(2*T/3);L=min(t[F<=D],default=0);q=min(t[d<=D],default=0)
 S.append([*id,T,min(opt),int(T in opt),int(T in opt and len(opt)==1),int(T in opt or T-1 in opt),c[T-1]/min(c) if T else 0,L,q,int(T>0 and D<n*min(r/n,1-r/n)),int(T and y[T-1,7]<=r),int(T and all(o in (T-1,T) for o in opt))])
with open('summary.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('n r a j T first_opt hit unique pair ratio L actual small_budget feasible all_in_pair'.split());w.writerows(S)
S=np.array(S);print('loss',collections.Counter(x[:,9]-x[:,8]),'generic gaps',sum(x[:,8]>np.maximum(x[:,6],0)))
for a in [35,60,85,0]:
 z=S[S[:,2]==a] if a else S;v=z[z[:,4]>0];print(a,len(z),len(v),v[:,[6,7,8,12,13,14]].sum(0),max(v[:,9]),'L=',sum(v[:,10]==v[:,11]),'L1',sum(v[:,10]==1))
 for n in [32,64,128,256]:
  y=v[v[:,0]==n];print(n,len(y),y[:,[6,8]].sum(0),end=' / ')
 print()
print(x[(x[:,9]>x[:,8])][:6]);print('exceptions',S[(S[:,4]>0)&(S[:,8]==0)][:3])
fig,axs=plt.subplots(1,2,figsize=(7.1,2.7),layout='constrained');ns=[32,64,128,256];colors=['#0f766e','#3265ad','#b84b21']
for ax,col,title in zip(axs,[6,8],['A   Crossing is optimal','B   Pair contains an optimum']):
 for a,color,m in zip([35,60,85],colors,'os^'):
  z=S[(S[:,2]==a)&(S[:,4]>0)];ys=[z[z[:,0]==n,col].mean() for n in ns];ax.plot(range(4),ys,marker=m,c=color,label=f'{a/100:.2f}',lw=1.6,ms=5)
 ax.set(xticks=range(4),xticklabels=ns,ylim=(-.03,1.04),xlabel='Symbols',yticks=[0,.25,.5,.75,1]);ax.grid(axis='y',alpha=.25);ax.set_title(title,fontsize=10)
axs[0].set_ylabel('Fraction with finite $T$ that succeed');axs[1].legend(title=r'$\epsilon/\rho_n$',frameon=False,loc='lower right',ncol=3,handlelength=1,columnspacing=.8);fig.savefig('depth.pdf')
fig,axs=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained');ax=axs[0];z=x[(x[:,0]==256)&(x[:,1]==96)&(x[:,2]==60)];
for col,l,c,m in [(8,'Generic nullity',colors[1],'o'),(9,'Field nullity',colors[2],'x'),(10,'Size proxy',colors[0],'^')]:
 y=z[:,col].reshape(-1,8);ax.plot(range(1,9),y.mean(0),marker=m,label=l,c=c,lw=1.25,ms=5,ls='--' if col==9 else '-')
ax.set(xticks=range(1,9),xlabel='Depth',ylabel='Mean over 40 masks');ax.set_title('A   Width versus nullity',fontsize=10);ax.legend(frameon=False,fontsize=8,loc='upper center');ax.grid(axis='y',alpha=.25)
ax=axs[1];rho=np.linspace(.001,1,500);ax.fill_between(rho,0,rho/1.4,color='#c6e7df');ax.fill_between(rho,rho/1.4,rho,color='#f7ddd1');ax.plot(rho,rho/1.4,color=colors[0]);ax.plot(rho,rho,color=colors[2],ls='--');ax.set(xlim=(0,1),ylim=(0,1),xlabel=r'Redundancy $\rho$',ylabel=r'Erasure rate $\epsilon$');ax.set_title('B   Exponent comparison',fontsize=10);ax.text(.43,.13,'Below 2',color=colors[0]);ax.text(.63,.53,'Above 2',color=colors[2],rotation=31);ax.text(.075,.81,'Outside model',color='#586275');fig.savefig('phase.pdf')
