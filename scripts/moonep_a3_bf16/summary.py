"""Summarize complete non-profiled 8-rank runs only."""
from pathlib import Path
from statistics import median
import json,math,sys,yaml
for arg in sys.argv[1:]:
    d=Path(arg)
    cfg=yaml.safe_load((d/'config.yaml').read_text())
    steps=cfg['training']['max_steps']
    seq=cfg['dataset']['data_config']['max_seq_len']
    def read(name):
        return json.loads((d/name).read_text())
    ranks=[read(f'rank{i}.json') for i in range(8)]
    policies=[read(f'policy{i}.json') for i in range(8)]
    for rank in ranks:
        if [r['step'] for r in rank]!=list(range(1,steps+1)):
            raise ValueError(f'Incomplete steps {d}')
        for r in rank:
            if r['profiled'] or not all(math.isfinite(r[k]) for k in ('ms','loss','grad_norm')) or r['ms']<=0:
                raise ValueError(f'Profiled or invalid step {d} {r}')
    out=dict(run=d.name,steps=steps,seq=seq,policy0=policies[0],
             peak_GiB=round(max(r['peak_bytes'] for rank in ranks for r in rank)/2**30,3),
             loss_first_last=[ranks[0][i]['loss'] for i in (0,-1)],
             grad_norm_first_last=[ranks[0][i]['grad_norm'] for i in (0,-1)])
    if d.name.startswith('hot.') and not all(x['placements'] for x in policies):
        out['warning']='HotReplica submissions not confirmed on every rank'
    if d.name.startswith('moon.') and not all(x.get('planner') == 'MoonEPDevicePlanner' and
                                                x.get('device_plan_calls') == steps * 16 for x in policies):
        raise ValueError(f'MoonEPDevicePlanner call count mismatch in {d}')
    if steps>=20:
        times=[max(r['ms'] for r in row) for row in list(zip(*ranks))[5:]]
        out.update(median_ms=round(median(times),3),p95_ms=round(sorted(times)[math.ceil(.95*len(times))-1],3),
                   packed_slots_s=round(2*seq*1000/median(times),1))
    print(json.dumps(out,ensure_ascii=False))
