import numpy as np, sys
def k4x4(rows, x, NB):
    out=[]
    for a in rows:
        t=0.0
        for i in range(0,NB,4):
            t += ((a[i]*x[i] + a[i+1]*x[i+1]) + a[i+2]*x[i+2]) + a[i+3]*x[i+3]
        out.append(t)
    return out
def k4x2(a0,a1,x,NB):
    r=[]
    for a in (a0,a1):
        e=o=0.0
        for i in range(0,NB,2):
            e+=a[i]*x[i]; o+=a[i+1]*x[i+1]
        r.append(e+o)
    return r
def k4x1(a,x,NB):
    l=[0.0]*4
    for i in range(0,NB,4):
        for q in range(4): l[q]+=a[i+q]*x[i+q]
    return (l[0]+l[2])+(l[1]+l[3])
def gemv(A,x):  # A: n x m C-order, returns A@x as dgemv_t(m, n)
    n,m=A.shape
    A=[list(map(float,r)) for r in A]; x=list(map(float,x))
    y=[0.0]*n
    m3=m&3; NB=m-m3
    if NB>0:
        n1=n>>2; n2=n&3
        for b in range(n1):
            t=k4x4(A[4*b:4*b+4],x,NB)
            for q in range(4): y[4*b+q]=0.0+t[q]*1.0
        j=4*n1
        if n2&2:
            t=k4x2(A[j],A[j+1],x,NB); y[j]+=t[0]; y[j+1]+=t[1]; j+=2
        if n2&1:
            y[j]+=k4x1(A[j],x,NB)
    if m3:
        xt=[x[NB+q]*1.0 for q in range(m3)]
        for j in range(n):
            s=A[j][NB]*xt[0]
            for q in range(1,m3): s=s+A[j][NB+q]*xt[q]
            y[j]+=s
    return y
rng=np.random.default_rng(1)
bad=0;tot=0
for trial in range(3000):
    n=rng.integers(2,16); m=rng.integers(1,14)
    A=rng.standard_normal((n,m))*10.0**rng.integers(-5,5,(n,m))
    x=rng.standard_normal(m)
    ref=np.dot(A,x); mod=np.array(gemv(A,x))
    tot+=1
    if not np.array_equal(ref,mod):
        bad+=1
        if bad<5: print(n,m,ref-mod)
print(bad,tot)
