import numpy as np
from scipy.linalg import blas
def model(A, x, y, alpha, aligned):
    m,n=A.shape
    xs=[alpha*xj for xj in x]
    if aligned:
        acc=[float(v) for v in y]
    else:
        acc=[0.0]*m
    for i in range(m):
        s=acc[i]
        for j in range(n):
            s = s + A[i,j]*xs[j]
        acc[i]=s
    if aligned: return np.array(acc)
    return np.array([y[i]+acc[i] for i in range(m)])
rng=np.random.default_rng(0)
bad={True:0,False:0}
for t in range(4000):
    m=int(rng.integers(1,14)); n=int(rng.integers(1,13))
    A=np.asfortranarray(rng.standard_normal((m,n))*10.0**rng.integers(-4,4,(m,n)))
    x=rng.standard_normal(n); alpha=float(rng.choice([-1.0,1.0,0.7]))
    yb=rng.standard_normal(m)
    for aligned in (True,False):
        buf=np.zeros(m+2)
        off=0 if (buf.ctypes.data%16==0)==aligned else 1
        y=buf[off:off+m]; y[:]=yb
        assert (y.ctypes.data%16==0)==aligned
        r=blas.dgemv(alpha,A,x,beta=1.0,y=y,overwrite_y=1)
        if not np.array_equal(r, model(A,x,yb,alpha,False)):  # buffer path is taken for aligned y too (checked via ctypes cblas_dgemv)
            bad[aligned]+=1
print(bad)
