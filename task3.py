"""First-visit MC control: sample returns for training; exact law for evaluation only."""
from market import *
from numba import njit
import json
CHECKPOINTS=np.array([100,1000,5000,20000,50000],dtype=np.int64)
TRAIN_SEEDS=[68321,68322,68323]
EPS=[0.,.05,.20]
TEST_N=10000
TEST_SEEDS=[68331,68332]
POSITIONS=MENU.astype(np.int64)
PAIRS=np.argwhere(FEAS)
COUNTS=FEAS.sum(1)

@njit
def step(s,a):
    # Integer cents preserve exact projection at grid boundaries.
    yc=100*GRID[s]
    for i in range(D):
        yc+=POSITIONS[a,i]*(12 if np.random.random()<PROB[i] else -8)
    reward=-np.expm1(-ALPHA*(yc/100.))
    if yc<100*L: return -1,reward
    if yc>=100*H: return -2,reward
    return (yc-100*L)//200,reward

@njit
def choose(s,g,eps):
    if eps>0 and np.random.random()<eps:
        return np.random.randint(COUNTS[s])
    return g[s]

@njit
def episode(g,eps,es):
    if es:
        s,a=PAIRS[np.random.randint(len(PAIRS))]
    else:
        s=I0; a=choose(s,g,eps)
    states=[]; actions=[]; rewards=[]
    while True:
        nxt,reward=step(s,a)
        states.append(s); actions.append(a); rewards.append(reward)
        if nxt<0: return states,actions,rewards,nxt
        s=nxt; a=choose(s,g,eps)

@njit
def train(seed,eps,es,checkpoints):
    np.random.seed(seed)
    q=np.zeros((M,K)); counts=np.zeros((M,K),np.int64)
    g=np.zeros(M,np.int64); snapshots=np.zeros((len(checkpoints),M),np.int64)
    lengths=np.zeros(len(checkpoints)); total=0; j=0
    for n in range(1,checkpoints[-1]+1):
        states,actions,rewards,_=episode(g,eps,es)
        total+=len(states)
        # Compute discounted returns backwards, then visit pairs forwards.
        returns=np.empty(len(states)); ret=0.
        for t in range(len(states)-1,-1,-1):
            ret=rewards[t]+GAMMA*ret; returns[t]=ret
        seen=np.zeros((M,K),np.bool_); visited=np.zeros(M,np.bool_)
        for t in range(len(states)):
            s,a=states[t],actions[t]; visited[s]=True
            if not seen[s,a]:
                seen[s,a]=True; counts[s,a]+=1
                q[s,a]+=(returns[t]-q[s,a])/counts[s,a]
        # Improve only after the episode; smallest index wins ties.
        for s in range(M):
            if visited[s]:
                best=0
                for a in range(1,COUNTS[s]):
                    if q[s,a]>q[s,best]: best=a
                g[s]=best
        if n==checkpoints[j]:
            snapshots[j]=g; lengths[j]=total/n; j+=1
    return snapshots,lengths,counts

@njit
def test(seed,g,eps,n):
    np.random.seed(seed); low=0; total=0
    for _ in range(n):
        s=I0; length=0
        while True:
            a=choose(s,g,eps); s,_=step(s,a); length+=1
            if s<0: break
        low+=int(s==-1); total+=length
    return low/n,1-low/n,total/n

if __name__=='__main__':
    assert np.all(FEAS==(np.arange(K)[None,:]<COUNTS[:,None]))
    r,p,_=model(); _,vs=pi_solve(r,p); benchmark=vs[-1,I0]
    pilot=test(68320,np.zeros(M,dtype=np.int64),0.,1000)
    print('Pilot:',pilot,flush=True)
    runs=[]; curves=[]; final=[]
    for seed,eps in zip(TRAIN_SEEDS,EPS):
        es=eps==0.; label='Exploring starts' if es else f'epsilon = {eps:.2f}'
        gs,lengths,counts=train(seed,eps,es,CHECKPOINTS)
        gaps=[float(benchmark-evaluate(r,p,g,eps)[I0]) for g in gs]
        assert min(gaps)>-1e-8
        curves.append((label,gaps)); final.append(gs[-1])
        result=dict(label=label,seed=seed,epsilon=eps,gaps=gaps,greedy_at_x0=NAMES[gs[:,I0]].tolist(),mean_training_lengths=lengths.tolist(),final_policy=NAMES[gs[-1]].tolist(),visited_pairs=int(np.sum(counts>0)))
        runs.append(result); print(result,flush=True)
    tests=[]
    for i,seed in enumerate(TEST_SEEDS):
        stats=test(seed,final[i],EPS[i],TEST_N)
        tests.append(dict(label=runs[i]['label'],seed=seed,low=stats[0],high=stats[1],mean_weeks=stats[2])); print(tests[-1],flush=True)
    plot(CHECKPOINTS,curves,'Training episodes n (log scale)','Optimality gap','exploration_sensitivity.pdf',log=True)
    result=dict(benchmark=float(benchmark),checkpoints=CHECKPOINTS.tolist(),pilot=list(pilot),runs=runs,tests=tests,test_n=TEST_N)
    (OUT/'task3.json').write_text(json.dumps(result,indent=2))
