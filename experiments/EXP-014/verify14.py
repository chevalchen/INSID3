"""Read-only preflight on the first complete block, then full run consistency checks."""
from run14 import *
import csv
def check():
    for f,n in enumerate(N):
        r=dict(np.load(old/f'fold{f}p1.npz'))
        j=r['names'].tolist().index('fixedCM9')
        col=r['fields'].tolist().index('fixedCM9')
        num=0
        for i in range(n):
            path=Path(f'p1/{sum(N[:f])+i}.npz')
            if not path.exists():break
            with np.load(path) as z:
                assert np.array_equal(z['X'][0],r['X'][i,j]),(f,i,z['X'][0],r['X'][i,j])
                assert np.isclose(z['D'][0,0],r['D'][i,col,0],atol=1e-5)
                assert np.array_equal(z['grid'][0],z['scan'][10])
                assert z['u'].shape==(10,4096)
                assert z['stats'][2]>=0 and z['stats'][2]<=.5
                num+=1
            if num==100:break
        print('prefix',f,num)
if __name__=='__main__':check()
