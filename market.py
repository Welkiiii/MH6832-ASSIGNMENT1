"""Shared finite binomial market; exact model and sampling use identical parameters."""
import itertools
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'results'
OUT.mkdir(exist_ok=True)
D = 10
INITIAL_PRICES = np.full(D, 100.)
UP = np.full(D, .12)
DOWN = np.full(D, -.08)
PROB = np.linspace(.45, .72, D)
L, X0, H = 80, 100, 120
GRID = np.arange(L, H, 2)
ALPHA, GAMMA = .02, .95
# Each row specifies dollar positions, with uninvested wealth held as cash.
MENU = np.array([np.full(D, 2.), np.full(D, 5.), np.full(D, 8.),
                 [0.]*9+[80.], [0.]*9+[100.]])
NAMES = np.array(['A','B','C','D','E'])
FEAS = GRID[:,None] >= MENU.sum(axis=1)
I0 = int(np.where(GRID == X0)[0][0])
M, K = FEAS.shape
TIE = 1e-12

def model():
    bits = np.array(list(itertools.product([0,1], repeat=D)))
    z = np.where(bits, UP, DOWN)
    prob = np.prod(np.where(bits, PROB, 1-PROB), axis=1)
    gains = np.rint(z * 100).astype(np.int64) @ MENU.astype(np.int64).T
    r = np.zeros((M,K)); p = np.zeros((M,K,M))
    exits = np.zeros((M,K,2))
    for s,x in enumerate(GRID):
        for a in np.flatnonzero(FEAS[s]):
            yc = 100*x + gains[:,a]
            y = yc / 100
            r[s,a] = prob @ (-np.expm1(-ALPHA*y))
            lo,hi = yc<100*L,yc>=100*H
            inside = ~(lo|hi)
            idx = np.searchsorted(100*GRID,yc[inside],side='right')-1
            p[s,a] = np.bincount(idx,weights=prob[inside],minlength=M)
            exits[s,a] = [prob[lo].sum(),prob[hi].sum()]
    assert np.allclose(p.sum(2)[FEAS]+exits.sum(2)[FEAS],1)
    return r,p,exits

def backup(r,p,v):
    return np.where(FEAS,r+GAMMA*(p@v),-np.inf)

def policy_matrix(g,eps=0.):
    pi = eps*FEAS/FEAS.sum(1,keepdims=True)
    pi[np.arange(M),g] += 1-eps
    return pi

def evaluate(r,p,g,eps=0.):
    pi=policy_matrix(g,eps)
    rp=np.sum(pi*r,axis=1); pp=np.einsum('sa,saj->sj',pi,p)
    v=np.linalg.solve(np.eye(M)-GAMMA*pp,rp)
    assert np.max(np.abs(v-rp-GAMMA*pp@v))<1e-10
    return v

def pi_solve(r,p):
    g=np.zeros(M,dtype=int); policies=[]; values=[]
    while True:
        v=evaluate(r,p,g); policies.append(g.copy()); values.append(v.copy())
        q=backup(r,p,v); best=q.argmax(1)
        new=np.where(q[np.arange(M),g]>=q.max(1)-TIE,g,best)
        if np.array_equal(new,g): return np.array(policies),np.array(values)
        assert len(policies)<1000
        g=new

def plot(x, curves, xlabel, ylabel, filename, log=False):
    fig,ax=plt.subplots(figsize=(6.4,2.05))
    for label,y in curves:
        ax.plot(x,y,marker='o' if len(x)<15 else None,markersize=3,label=label)
    if log: ax.set_xscale('log')
    ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.23)
    if len(curves)>1: ax.legend(fontsize=8,frameon=False)
    fig.tight_layout(pad=.65); fig.savefig(OUT/filename); plt.close(fig)
