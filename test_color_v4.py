"""CPU-only checks; no neural network weights needed."""
import numpy as np
from color_v4 import clothing_colors, classify
rng=np.random.default_rng(21)
def solid(rgb,n=4000):
    return np.clip(np.array(rgb)+rng.normal(0,2,(n,3)),0,255).astype(np.uint8)
def gradient(lo,hi,n=7000):
    t=rng.uniform(lo,hi,(n,1))
    return np.clip(t+np.array([3,0,-2])+rng.normal(0,1.5,(n,3)),0,255).astype(np.uint8)
checks=[('true gray',solid([165,165,165]),'gray'),('true white',solid([240,240,240]),'white'),('navy',solid([7,19,31]),'blue'),('black',solid([16,16,16]),'black'),('red',solid([103,21,21]),'red'),('shaded white and red',np.vstack([gradient(150,235),solid([103,21,21],4000)]),'white'),('separate gray and white',np.vstack([solid([155,155,155],6000),solid([240,240,240],3000)]),'gray'),('gray with red',np.vstack([solid([165,165,165],6000),solid([103,21,21],4000)]),'gray')]
for name,pixels,want in checks:
    out,diag=clothing_colors(pixels,True)
    actual=out[0]['name']
    print(f'{name}: {actual} (expected {want}) | {[(x["name"], x["share_percent"]) for x in out]}')
    assert actual==want, (name,out,diag)
    assert abs(sum(x['share_percent'] for x in diag['all_color_groups'])-100)<0.1
print(f'PASS {len(checks)}/{len(checks)} synthetic checks')
