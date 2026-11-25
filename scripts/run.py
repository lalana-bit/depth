"""Four fixed samplers: fresh global random and retained, verified Z predictions."""
import runtime
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
import z_data
from sampling import COUNTS,METHODS,select_points,clustered
from experiment import (ROOT,OUT,STORE,DEV_SCENES,sha,dump,relative,is_dev,identity,
    seeds,depth_edges,scores,aggregate,save_bundle)
from cache_mono import prepare
from priorda_adapter import OfficialPriorDA


def protocol():
    paths=[ROOT/'scripts'/f for f in ['run.py','sampling.py','experiment.py','cache_mono.py','priorda_adapter.py','z_data.py','depth_geometry.py']]
    paths += [ROOT/'data/z_depth.json',ROOT/'data/meta/geometry/metadata_camera_parameters.csv',
        ROOT/'models/dav2_small.pth',ROOT/'models/prior_depth_anything_vitb_1_1.pth']
    data=json.loads((ROOT/'data/z_depth.json').read_text(encoding='utf-8'))
    paths += [Path(p) for p in data['manifests'].values()]
    source_path=OUT/'source.json'
    if source_path.exists():paths.append(source_path)
    path=OUT/'protocol.json'
    if path.exists():
        p=json.loads(path.read_text(encoding='utf-8'))
        for name,digest in p['protected'].items():
            if sha(name)!=digest:raise ValueError('Frozen Z protocol changed: '+name)
        if p['methods']!=METHODS:raise ValueError('Incorrect sampler set')
    else:
        p=dict(protocol='optical_axis_z_m_v3_fixed_four',counts=COUNTS,methods=METHODS,
            cluster_weights={'spatial_cluster':0.,'depth_cluster':1.},
            reserved_scenes=sorted(DEV_SCENES),reserved_frames=10,evaluation_frames=292,
            model='Frozen full PriorDA v1.1 ViT-B K=5, full RGB, cached DA V2 Small, N actual metric Z observations',
            geometry='Native positive optical-axis Z metres; per-scene official Hypersim ray conversion',
            selection='Fixed strategies; no development weight search or budget lookup',
            seeds={'random':[42,43,44],'stratified':[42,43,44],'clusters':[42]},
            evaluation='Same native valid pixels excluding union of all FOUR policies, all seeds and all three budgets; recomputed after changing methods',
            aggregation='Scene equal; original60 and extra232 separated; dataset families separated',
            eligibility='GT validity only; no GT values in selectors; TartanAir<1000m; VKITTI raw<65535',
            prediction='Raw full float32 network prediction, no GT injection',
            lineage='Retained verified Z inputs/outputs keep exact hashes; only missing/new cases run neural inference',
            limitations='Exploratory revisited datasets; original10 development images reserved, not retuned; possible pretraining overlap',
            protected={str(p):sha(p) for p in paths})
        if source_path.exists():
            source=json.loads(source_path.read_text(encoding='utf-8'))
            p['source_protocol_sha256']=source['source_protocol_sha256']
            p['retained_input_prediction_digest']=source['retained_input_prediction_digest']
        dump(path,p)
    return p,sha(path)


def case_list():
    return [(n,m,seed) for n in COUNTS for m in METHODS for seed in seeds(m)]


def observations(row,gt,valid,mono,retained=None):
    """Existing coordinates are reused verbatim; new selectors never get GT values."""
    retained=retained or {};result=[];excluded=np.zeros(gt.shape,bool)
    for n,method,seed in case_list():
        key=(n,method,seed)
        if key in retained:
            old,x,y,v=retained[key]
            x=x.copy();y=y.copy();v=v.copy();sample_s=float(old['sampling_seconds']);a=old['weight']
            np.testing.assert_array_equal(v,gt[y,x])
        else:
            before=time.perf_counter();s=identity(row,n,seed);a=''
            if method in ('random','stratified'):
                flat=select_points(valid,n,method,np.random.default_rng(s))[0]
            else:
                a=0. if method=='spatial_cluster' else 1.
                flat=clustered(mono,valid,n,s,a)[0]
            sample_s=time.perf_counter()-before;y,x=np.divmod(flat,gt.shape[1]);v=gt[y,x].copy()
        if len(np.unique(y*gt.shape[1]+x))!=n or not valid[y,x].all():raise ValueError('Invalid sparse budget')
        excluded[y,x]=True
        result.append(dict(points=n,method=method,seed=seed,weight=a,x=x,y=y,depth_m=v,sampling_seconds=sample_s))
    return result,excluded


def phase_run(rows,engine,protocol_hash,source_hash):
    target=OUT/'eval';target.mkdir(parents=True,exist_ok=True)
    records=[];calls=0;checks=0;done=0;reused=0;started=time.perf_counter()
    for row in rows:
        path=STORE/'eval'/relative(row)
        retained={};old_predictions={};old_meta=None;old_bytes=path.stat().st_size if path.exists() else 0
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                meta=json.loads(str(z['metadata_json']))
                if meta['protocol_sha256']==protocol_hash:
                    assert len(meta['records'])==24 and {r['method'] for r in meta['records']}==set(METHODS)
                    records.extend(meta['records']);done+=1;continue
                if meta['protocol_sha256']!=source_hash:raise ValueError('Foreign prediction cache rejected')
                old_meta=meta
                for r in meta['records']:
                    if r['method'] not in METHODS:continue
                    key=(int(r['points']),r['method'],int(r['seed']));s=r['sample_key']
                    retained[key]=(r,z[s+'_x'].copy(),z[s+'_y'].copy(),z[s+'_z_m'].copy())
                    if r['raw_key'] not in old_predictions:old_predictions[r['raw_key']]=z[r['raw_key']].copy()
            assert len(retained)==15
        gt,valid,rgb=z_data.load(row);gt_sha=sha(row['depth']);rgb_sha=sha(row['rgb'])
        if row.get('depth_sha256') and row['depth_sha256']!=gt_sha:raise ValueError('GT hash mismatch')
        if old_meta:assert old_meta['gt_sha256']==gt_sha and old_meta['rgb_sha256']==rgb_sha
        with np.load(STORE/'mono'/relative(row),allow_pickle=False) as z:
            assert str(z['rgb_sha256'])==rgb_sha
            mono=z['prediction'].copy();mono_s=float(z['seconds'])
        if old_meta:assert old_meta['mono_sha256']==hashlib.sha256(mono.tobytes()).hexdigest()
        obs,excluded=observations(row,gt,valid,mono,retained)
        edges=depth_edges(gt,valid);arrays={'excluded':excluded};frame_records=[]
        for j,o in enumerate(obs):
            n=o['points'];x=o['x'];y=o['y'];v=o['depth_m'];key=(n,o['method'],o['seed'])
            digest=hashlib.sha256(mono.tobytes()+x.tobytes()+y.tobytes()+v.tobytes()).hexdigest()
            if key in retained:
                old=retained[key][0];raw=old_predictions[old['raw_key']]
                assert digest==old['input_sha256'] and hashlib.sha256(raw.tobytes()).hexdigest()==old['prediction_sha256']
                seconds=float(old['seconds']);origin='retained_verified_z';reused+=1
            else:
                if engine is None:engine=OfficialPriorDA()
                def check(module,args,kwargs):
                    nonlocal checks
                    sparse=kwargs['sparse_depths'];mask=kwargs['sparse_masks']
                    assert int(torch.count_nonzero(sparse))==int(mask.sum())==n
                    assert not torch.count_nonzero(sparse[~mask])
                    np.testing.assert_array_equal(sparse[0,0,y,x].cpu().numpy(),v);checks+=1
                hook=engine.completion.register_forward_pre_hook(check,with_kwargs=True)
                try:output,timing=engine.infer(rgb,x,y,v,mono,identity(row,n,42))
                finally:hook.remove()
                raw=np.array(output['priorda_full'],dtype=np.float32,copy=True)
                seconds=timing['coarse_seconds']+timing['fine_seconds'];origin='fresh_neural_forward';calls+=1
            if not(np.isfinite(raw).all() and (raw>=0).all()):raise ValueError('Invalid native prediction')
            raw_key=f'p{j:02d}';sample_key=f's{j:02d}';arrays[raw_key]=raw
            arrays[sample_key+'_x']=x;arrays[sample_key+'_y']=y;arrays[sample_key+'_z_m']=v
            metric=scores(raw,gt,valid,excluded,edges)
            frame_records.append(dict(subset=row['subset'],dataset=row['dataset'],scene=row['scene'],sequence=row['sequence'],
                frame=row['frame'],scene_type=row.get('scene_type',''),points=n,method=o['method'],seed=o['seed'],weight=o['weight'],
                seconds=seconds,seconds_with_mono=seconds+mono_s+o['sampling_seconds'],sampling_seconds=o['sampling_seconds'],
                status='ok',depth_definition='optical_axis_z',input_sha256=digest,prediction_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),
                raw_key=raw_key,sample_key=sample_key,raw_file=str(path),origin=origin,
                raw_observed_mae_m=float(np.abs(raw[y,x]-v).mean()),**metric))
        meta=dict(protocol_sha256=protocol_hash,source_protocol_sha256=source_hash if old_meta else '',
            gt_sha256=gt_sha,rgb_sha256=rgb_sha,mono_sha256=hashlib.sha256(mono.tobytes()).hexdigest(),records=frame_records)
        arrays['metadata_json']=np.array(json.dumps(meta,ensure_ascii=False));save_bundle(path,arrays)
        records.extend(frame_records);done+=1
        dump(OUT/'progress.json',dict(frames=done,target=len(rows),cases=len(records),new_calls=calls,new_tensor_checks=checks,
            retained_cases=reused,seconds=time.perf_counter()-started))
        print('Four samplers',done,'/',len(rows),row['dataset'],row['scene'],row['frame'],
            'new_calls',calls,'retained',reused,'seconds',round(time.perf_counter()-started),flush=True)
        del old_predictions,arrays
    aggregate(records,target)
    dump(target/'run.json',dict(complete=True,frames=done,cases=len(records),new_calls_this_process=calls,
        new_sparse_tensor_checks_this_process=checks,retained_cases_this_process=reused,
        seconds_this_process=time.perf_counter()-started,protocol_sha256=protocol_hash))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',nargs='?',choices=['all','eval'],default='all');parser.parse_args()
    torch.set_num_threads(4);rows=[r for r in z_data.pairs() if not is_dev(r)]
    assert len(rows)==292
    p,digest=protocol();prepare(rows)
    phase_run(rows,None,digest,p.get('source_protocol_sha256',''))
    gc.collect();torch.cuda.empty_cache();protocol()
    print('Four fixed sampler evaluation complete.',flush=True)


if __name__=='__main__':main()
