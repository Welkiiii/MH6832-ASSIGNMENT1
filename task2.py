"""Exact policy evaluation by linear solve; retain incumbent on ties."""
from market import *
from task1 import solve
import json

if __name__=='__main__':
    r,p,_=model(); gs,vs=pi_solve(r,p); v,g,_,_=solve(r,p)
    err=float(np.max(np.abs(vs[-1]-v))); assert err<1e-8
    plot(np.arange(len(vs)),[('PI',vs[:,I0])],'Policy round j','Value at initial wealth','policy_iteration.pdf')
    rows=[[int(GRID[i]),*NAMES[gs[[0,min(1,len(gs)-1),-1],i]].tolist()] for i in [0,I0,M-1]]
    result=dict(value=float(vs[-1,I0]),rounds=len(vs)-1,max_difference=err,policy_differences=int(np.sum(g!=gs[-1])),table=rows,values=vs[-1].tolist(),policy=gs[-1].tolist(),trace=vs[:,I0].tolist())
    (OUT/'task2.json').write_text(json.dumps(result,indent=2)); print(result)
