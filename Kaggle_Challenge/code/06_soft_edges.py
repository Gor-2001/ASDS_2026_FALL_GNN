import numpy as np, pandas as pd, networkx as nx, sys
from scipy.sparse.linalg import svds, spsolve, splu
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
D=sys.argv[1]
tr=pd.read_csv(D+'/train.txt',sep=' ',header=None).values
te=pd.read_csv(D+'/test.txt',sep=' ',header=None).values
ni=pd.read_csv(D+'/node_information.csv',header=None)
row={n:i for i,n in enumerate(ni[0])}; N=len(row)
u=np.array([row[a] for a in tr[:,0]]); v=np.array([row[a] for a in tr[:,1]]); y=tr[:,2]
ut=np.array([row[a] for a in te[:,0]]); vt=np.array([row[a] for a in te[:,1]])
X=ni.iloc[:,1:].values.astype(float)
idf=np.log(N/(1+X.sum(0))); Z=X*idf; Z/=np.linalg.norm(Z,axis=1,keepdims=True)+1e-9
# how often each actor is listed in ANY pair (train+test, no labels used)
au=np.r_[u,ut]; av=np.r_[v,vt]; occ=np.bincount(np.r_[au,av],minlength=N)
P=nx.Graph(); P.add_nodes_from(range(N)); P.add_edges_from((a,b) for a,b in zip(au,av) if a!=b)

def graph_f(a_tr,b_tr,a,b):
    G=nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from((i,j) for i,j in zip(a_tr,b_tr) if i!=j)
    A=nx.to_scipy_sparse_array(G,nodelist=range(N),format='csr',dtype=float); d=np.asarray(A.sum(1)).ravel()
    Di=sp.diags(1/np.sqrt(np.maximum(d,1))); S=(Di@A@Di).tocsc()
    T=(sp.diags(1/np.maximum(d,1))@A).tocsr()
    U,s,Vt=svds(S,k=64,random_state=0); E=U*np.sqrt(s); En=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-9)
    ppr=splu(sp.identity(N,format='csc')-0.85*T.T.tocsc()).solve(0.15*np.eye(N))  # column j = PPR from j
    A2=(A@A).tocsr(); A3=(A2@A).tocsr(); core=nx.core_number(G); pr=nx.pagerank(G)
    nbkw=T@Z
    nb=[set(G[i]) for i in range(N)]; R=[]
    for i,j in zip(a,b):
        c=nb[i]&nb[j]
        dist=nx.shortest_path_length(G,i,j) if nx.has_path(G,i,j) else 20
        R.append([min(d[i],d[j]),max(d[i],d[j]),d[i]*d[j],len(c),len(c)/max(len(nb[i]|nb[j]),1),
          sum(1/np.log(max(d[w],2)) for w in c),sum(1/max(d[w],1) for w in c),dist,min(core[i],core[j]),max(core[i],core[j]),
          min(pr[i],pr[j]),max(pr[i],pr[j]),A3[i,j],A2[i,j],ppr[i,j]+ppr[j,i],min(ppr[i,j],ppr[j,i]),En[i]@En[j],E[i]@E[j],
          max(Z[i]@nbkw[j],Z[j]@nbkw[i]),nbkw[i]@nbkw[j],int(i==j)])
    return np.array(R)
def kw_f(a,b):
    return np.c_[(X[a]*X[b]).sum(1),(Z[a]*Z[b]).sum(1),X[a].sum(1)+X[b].sum(1),np.abs(X[a].sum(1)-X[b].sum(1))]
def pair_f(a,b):
    R=[]
    for i,j in zip(a,b):
        has=P.has_edge(i,j)
        c=set(P[i])&set(P[j])
        R.append([min(occ[i],occ[j]),max(occ[i],occ[j]),occ[i]*occ[j],len(c),sum(1/np.log(max(P.degree(w),2)) for w in c)])
    return np.array(R,float)


def soft_f(W, a, b):
    W=W.tocsr(); d=np.asarray(W.sum(1)).ravel()
    Dn=sp.diags(1/np.log(d+2)); Dr=sp.diags(1/np.maximum(d,1e-9)*(d>0))
    CN=(W@W).tocsr(); AA=(W@Dn@W).tocsr(); RA=(W@Dr@W).tocsr(); A3=(CN@W).tocsr()
    T=(Dr@W).tocsr()
    ppr=splu(sp.identity(N,format='csc')-0.85*T.T.tocsc()).solve(0.15*np.eye(N))
    Di=sp.diags(1/np.sqrt(np.maximum(d,1))); U,s_,_=svds((Di@W@Di).tocsc(),k=64,random_state=0)
    E=U*np.sqrt(s_); En=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-9)
    nbkw=T@Z; R=[]
    for i,j in zip(a,b):
        w=W[i,j]; di,dj=d[i]-w,d[j]-w; c=CN[i,j]
        R.append([min(di,dj),max(di,dj),di*dj,c,c/max(di+dj-c,1e-9),AA[i,j],RA[i,j],
          A3[i,j]-w*(d[i]+d[j]-w),(A3[i,j]-w*(d[i]+d[j]-w))/max(di*dj,1e-9),ppr[i,j]+ppr[j,i]-0,min(ppr[i,j],ppr[j,i]),En[i]@En[j],
          max(Z[i]@nbkw[j],Z[j]@nbkw[i]),int(i==j)])
    return np.array(R)
def W_of(pa,pb,w):
    m=(pa!=pb)
    M=sp.coo_matrix((w[m],(pa[m],pb[m])),shape=(N,N)).tocsr()
    return M.maximum(M.T)

folds=list(StratifiedKFold(10,shuffle=True,random_state=42).split(u,y))
def build(q_tr,q_te):
    """q = weight given to each pair while it is unlabeled"""
    F=None
    for k,h in folds:
        p=k[y[k]==1]
        W=W_of(np.r_[u[p],u[h],ut],np.r_[v[p],v[h],vt],np.r_[np.ones(len(p)),q_tr[h],q_te])
        f=np.c_[soft_f(W,u[h],v[h]),graph_f(u[p],v[p],u[h],v[h])]
        if F is None: F=np.zeros((len(y),f.shape[1]))
        F[h]=f
    p=y==1
    W=W_of(np.r_[u[p],ut],np.r_[v[p],vt],np.r_[np.ones(p.sum()),q_te])
    Ft=np.c_[soft_f(W,ut,vt),graph_f(u[p],v[p],ut,vt)]
    return np.c_[F,kw_f(u,v),pair_f(u,v)],np.c_[Ft,kw_f(ut,vt),pair_f(ut,vt)]
q=np.full(len(y),.4); qt=np.full(len(te),.5)
for it in range(4):
    A_,B_=build(q,qt)
    oof=np.zeros(len(y)); pt=np.zeros(len(te))
    for seed in range(3):
        for k,h in StratifiedKFold(10,shuffle=True,random_state=seed).split(A_,y):
            m=LGBMClassifier(n_estimators=700,learning_rate=0.01,num_leaves=31,subsample=.8,subsample_freq=1,colsample_bytree=.5,reg_lambda=5,verbose=-1,random_state=seed).fit(A_[k],y[k])
            oof[h]+=m.predict_proba(A_[h])[:,1]/3; pt+=m.predict_proba(B_)[:,1]/30
    print('iter',it,'acc',accuracy_score(y,oof>.5),'auc',roc_auc_score(y,oof),'test share',(pt>.5).mean(),flush=True)
    for suf,pred in (('',pt>.5),('_half',pt>np.median(pt))):
        pred=pred.astype(int); pred[ut==vt]=1
        pd.DataFrame({'ID':np.arange(len(pred)),'Predicted':pred}).to_csv(f"sub_soft{it}{suf}.csv",index=False)
    q,qt=oof**2,pt**2
