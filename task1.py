"""Synchronous value iteration from zero."""
from market import *
import json

def solve(r,p,eta=1e-10):
    v=np.zeros(M); trace=[v[I0]]
    while True:
        new=backup(r,p,v).max(1); delta=np.max(np.abs(new-v)); v=new
        trace.append(v[I0])
        if delta<=eta: break
    return v,backup(r,p,v).argmax(1),trace,delta

if __name__=='__main__':
    r,p,_=model(); v,g,trace,delta=solve(r,p)
    plot(np.arange(len(trace)),[('VI',trace)],'Sweep k','Value at initial wealth','value_iteration.pdf')
    result=dict(value=float(v[I0]),portfolio=str(NAMES[g[I0]]),sweeps=len(trace)-1,delta=float(delta),values=v.tolist(),policy=g.tolist())
    (OUT/'task1.json').write_text(json.dumps(result,indent=2)); print(result)
