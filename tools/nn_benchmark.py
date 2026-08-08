"""Reproducible pre-integration benchmark for a 52→40→6 int8 model."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_contract as C
from nnbrain_fixed import NNBrainFixed


def offline(model, dataset):
    d=np.load(dataset); C.validate_archive(d,dataset,stage='ko_benchmark')
    X=d['X']; Y=d['Y']; M=d['M']
    C.validate_dataset(X,Y,M,dataset); brain=NNBrainFixed(model)
    Z=np.array([brain.scores(x) for x in X])
    pred=np.argmax(np.where(M>0,Z,-10**18),axis=1)
    teach=np.argmax(np.where(M>0,Y,-1e9),axis=1)
    out={'rows':len(X),'teacher_agreement':100*float(np.mean(pred==teach))}
    for k,key in ((2,'certain_ko'),(3,'expected_ko')):
        avail=np.stack([(X[:,j*C.PER_MOVE+k]>.5)&(M[:,j]>0)
                        for j in range(C.NMOVES)],axis=1)
        ids=np.where(avail.any(axis=1))[0]
        good=[pred[i]<C.NMOVES and avail[i,pred[i]] for i in ids]
        nondmg=[pred[i]<C.NMOVES and X[i,pred[i]*C.PER_MOVE]<=0 for i in ids]
        out[key+'_states']=len(ids)
        out[key+'_compliance']=100*float(np.mean(good)) if len(ids) else None
        out[key+'_nondamage']=100*float(np.mean(nondmg)) if len(ids) else None
    return out


def battles(model,seeds,pairs,procs):
    from parallel_eval import evaluate_multi,sample_team_pairs
    team_pairs=sample_team_pairs(pairs,seed=2468); seed_list=range(7200,7200+seeds)
    out={}; vals=[]
    for label,opponent in (('damage',('damage',{})),('status',('status',{}))):
        wr,turns,left,use,per=evaluate_multi(('nnfixed',{'model':model}),opponent,
                                             seed_list,team_pairs,procs)
        out[label]={'win':wr,'turns':turns,'per_matchup':per}; vals.append(wr)
    out['mean_win']=sum(vals)/len(vals)
    return out


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('benchmark')
    ap.add_argument('--battle-seeds',type=int,default=0)
    ap.add_argument('--team-pairs',type=int,default=6)
    ap.add_argument('--procs',type=int,default=os.cpu_count() or 1)
    ap.add_argument('--json')
    a=ap.parse_args()
    import numpy as _np
    C.check_pool_version(_np.load(a.benchmark), a.benchmark)
    result={'offline':offline(a.model,a.benchmark)}
    if a.battle_seeds:
        result['battles']=battles(a.model,a.battle_seeds,a.team_pairs,a.procs)
    print(json.dumps(result,indent=2))
    if a.json:
        with open(a.json,'w') as f: json.dump(result,f,indent=2)

if __name__=='__main__': main()
