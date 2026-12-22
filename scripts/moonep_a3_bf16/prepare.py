"""Resolve paths, check local assets and parse the actual run configuration."""
import json,os,sys,yaml
from pathlib import Path
from types import SimpleNamespace
from hyper_parallel.trainer.config.parser import load_training_config
from hyper_parallel.trainer.config.parallelism import normalize_distributed_setup_overrides
src,dst=map(Path,sys.argv[1:])
d=yaml.safe_load(src.read_text())
cfg=d['model']['config']
assets=Path(os.getenv('ASSETS',cfg['config_path'])).resolve()
engram=Path(os.getenv('ENGRAM',cfg['engram_assets_path'])).resolve()
data=Path(os.getenv('DATA_ROOT',d['dataset']['data_path'])).resolve()
for f in [assets/'config.json',assets/'tokenizer.json',assets/'tokenizer_config.json',engram]:
    if not f.is_file(): raise FileNotFoundError(f)
if not next((data/'data').glob('train-*.parquet'),None): raise FileNotFoundError(data/'data/train-*.parquet')
a=json.loads((assets/'config.json').read_text())
t=a['text_config']
if [t[k] for k in ('hidden_size','moe_intermediate_size','num_experts_per_tok','num_attention_heads')]!=[5120,2304,6,64]:
    raise ValueError('Wrong model assets')
cfg.update(config_path=str(assets),engram_assets_path=str(engram))
d['dataset']['model_assets']['config_path']=str(assets)
d['dataset']['data_path']=str(data)
steps=int(os.getenv('STEPS',20))
seq=int(os.getenv('SEQ',32768))
profile=int(os.getenv('MOONEP_PROFILE_STEP',-1))
if steps<1 or seq not in (8192,16384,32768) or not (profile==-1 or 1<=profile<=steps): raise ValueError('Invalid steps, sequence length or profiler window')
if os.environ['A3_CASE'] == 'moon':
    from inspect import signature
    from hyper_parallel.distributed.expert_parallel.moonep.runtime import CollectiveExpertBinding
    if 'weight_transport' not in signature(CollectiveExpertBinding).parameters:
        raise RuntimeError('Check that HyperParallel is loaded from the current moonep-hp-plan checkout')
    opts=d['plan_overrides'][0]['replace']['implementation']['execution_options']
    if (opts.get('replica_planner'),opts.get('weight_transport'),opts.get('placement_policy'),
        opts.get('precision')) != ('moonep','hccl','bounded','bf16'):
        raise ValueError('moon requires BF16 MoonEPDevicePlanner with HCCL')
    opts['device_route_token_bound']=seq//d['accelerator']['cp_size']
    from hyper_multicore.experimental import MoonEPDevicePlanner
    print('A3 planner',MoonEPDevicePlanner.__name__,opts)
d['training']['max_steps']=steps
d['dataset']['data_config']['max_seq_len']=seq
dst.write_text(yaml.safe_dump(d,sort_keys=False))
c=load_training_config(str(dst))
s=SimpleNamespace(mesh_context=c.accelerator,low_precision_config=c.training.low_precision)
normalize_distributed_setup_overrides(s,c)
for r in s.module_replacement_requests:
    print(r.match,r.target.__name__,r.kwargs)
    if any(r.kwargs.get(k) for k in ['linear_format','weight_format','act_format','use_mxfp8','quantized_linears']):
        raise ValueError('Unexpected quantization')
