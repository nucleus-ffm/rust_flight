import numpy as np
from scipy.linalg import lapack
def dot_strided(xs, ys):
    acc=[0.0]*4; n=len(xs); k=0
    for _ in range(n>>2):
        for q in range(4): acc[q]+=xs[k+q]*ys[k+q]
        k+=4
    for _ in range(n&3):
        acc[0]+=xs[k]*ys[k]; k+=1
    return (acc[0]+acc[1])+(acc[2]+acc[3])
def getf2(A):
    n=A.shape[0]; a=[[float(A[i,j]) for i in range(n)] for j in range(n)]  # a[col][row]
    ipiv=[0]*n; info=0
    for j in range(n):
        b=a[j]
        for i in range(j):
            ip=ipiv[i]-1
            if ip!=i: b[i],b[ip]=b[ip],b[i]
        for i in range(1,j):
            b[i]-=dot_strided([a[k][i] for k in range(i)], b[:i])
        if j>0:
            xs=[-b[k] for k in range(j)]
            for i in range(j,n):
                s=0.0
                for k in range(j): s=s+a[k][i]*xs[k]
                b[i]=b[i]+s
        jp=j; amax=abs(b[j])
        for i in range(j+1,n):
            if abs(b[i])>amax: amax=abs(b[i]); jp=i
        ipiv[j]=jp+1
        t=b[jp]
        if t!=0.0:
            if abs(t)>=2.2250738585072014e-308:
                r=1.0/t
                if jp!=j:
                    for k in range(j+1): a[k][j],a[k][jp]=a[k][jp],a[k][j]
                for i in range(j+1,n): b[i]*=r
        elif info==0: info=j+1
    return np.array(a).T, np.array(ipiv), info
def getrs_ref(lu, ipiv, b):
    n=len(b); b=[float(v) for v in b]
    for i in range(n):
        ip=ipiv[i]-1
        if ip!=i: b[i],b[ip]=b[ip],b[i]
    for j in range(n):
        t=b[j]
        for i in range(j+1,n): b[i]-=t*lu[i,j]
    for j in reversed(range(n)):
        b[j]/=lu[j,j]; t=b[j]
        for i in range(j): b[i]-=t*lu[i,j]
    return np.array(b)
rng=np.random.default_rng(3)
bf=bs=0
for t in range(2000):
    n=int(rng.integers(1,14))
    A=np.asfortranarray(rng.standard_normal((n,n))*10.0**rng.integers(-3,3,(n,n)))
    lu,piv,info=lapack.dgetrf(A)
    mlu,mpiv,minfo=getf2(A)
    if not (np.array_equal(lu,mlu) and np.array_equal(piv+1,mpiv)): bf+=1; continue
    b=rng.standard_normal(n)
    x,_=lapack.dgetrs(lu,piv,b)
    if not np.array_equal(x,getrs_ref(lu,piv+1,b)): bs+=1
print('getrf bad',bf,'getrs bad',bs)
