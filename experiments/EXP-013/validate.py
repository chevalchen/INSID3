from prior import *
from scipy.ndimage import label
import numpy as np
torch.manual_seed(13)
for i in range(10):
    x=torch.rand(64,4096,device='cuda')<torch.linspace(0,1,64,device='cuda')[:,None]
    a=torch.rand(1,4096,device='cuda')<.02
    if not i:
        x[0].view(64,64)[::2]=True
        x[0].view(64,64)[1::4,0]=True
        x[0].view(64,64)[3::4,-1]=True
    z=components(x)
    kept=protect(x,a,z).cpu().numpy()
    for m,r,v in zip(x.cpu().numpy(),z.cpu().numpy(),kept):
        b,n=label(m.reshape(64,64));b=b.flatten()
        assert len(np.unique(r[m]))==n
        assert (b[r[m]]==b[m]).all()
        goal=np.isin(b,b[m&a.cpu().numpy()[0]])|~m
        if not (goal&m).any():goal[:]=True
        assert np.array_equal(goal,v)
print('validated 640 masks including a winding path, empty and full masks')
