"""Add classical CS and frozen PriorDA + CS to the existing six-way benchmark."""
import runtime
import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import csv,json,hashlib,time,argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from recon_data import ROOT,rows,load,observation,SPLIT
from priorda_adapter import OfficialPriorDA
from recon_utils import scores,summarize
from sample import depth_edges
from cs_core import recover

OUT=ROOT/'results/recon'
REFERENCE=OUT/'reference.csv'
METHODS=['linear','global','local','weighted','priorda_coarse','priorda_full','cs_dct','priorda_cs']
RATIOS=[.001,.01,.1]
ITERATIONS=200


def cache_path(row,count):
    return OUT/'cache'/row['dataset']/row['scene']/f'{row["frame"]}_{count}.npz'


def discard_case_cache(row,count,keep_cache=False):
    path=cache_path(row,count)
    if not keep_cache and path.exists():path.unlink()


def model_prediction(row,count,engine):
    depth,valid,rgb=load(row);x,y,values,mask=observation(row,count)
    with np.load(ROOT/'models/mono'/row['dataset']/row['scene']/f'{row["frame"]}.npz') as z:
        mono=z['prediction'];mono_seconds=float(z['seconds'])
    identity=hashlib.sha256(mono.tobytes()+x.tobytes()+y.tobytes()+values.tobytes()).hexdigest()
    path=cache_path(row,count)
    if path.exists():
        with np.load(path) as z:
            assert str(z['input_sha256'])==identity
            coarse=z['coarse'].copy();fine=z['fine'].copy();timing=json.loads(str(z['timing']))
    else:
        if engine[0] is None:engine[0]=OfficialPriorDA()
        seed=int.from_bytes(hashlib.sha256(f'{row["sampling_id"]}|{count}|42'.encode()).digest()[:4],'little')
        raw,timing=engine[0].infer(rgb,x,y,values,mono,seed)
        coarse=raw['priorda_coarse'];fine=raw['priorda_full']
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,coarse=coarse,fine=fine,input_sha256=identity,timing=json.dumps(timing))
    return depth,valid,rgb,x,y,values,mask,mono,mono_seconds,coarse,fine,timing


def pilot():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4);engine=[None];records=[];chosen=[]
    # Two predetermined first frames per existing dev scene. No other
    # scene or failure case enters selection. All scoring is native size.
    for scene in ['ai_002_001','Scene02']:
        chosen.extend([r for r in rows() if r['scene']==scene][:2])
    for row in chosen:
        for count in [100,500,2000]:
            depth,valid,rgb,x,y,values,mask,mono,ms,coarse,fine,timing=model_prediction(row,count,engine)
            selected=valid&~mask
            for method in ['cs_dct','priorda_cs']:
                for ratio in RATIOS:
                    result,info=recover(depth.shape,x,y,values,prior=fine if method=='priorda_cs' else None,
                                        lambda_ratio=ratio,iterations=ITERATIONS)
                    records.append(dict(dataset=row['dataset'],scene=row['scene'],frame=row['frame'],points=count,
                        method=method,absrel_pct=float(np.mean(np.abs(result[selected]-depth[selected])/depth[selected])*100),
                        **info))
            print(f'CS dev {row["scene"]}/{row["frame"]} N={count}',flush=True)
    candidates=[];selected_settings={}
    for method in ['cs_dct','priorda_cs']:
        for ratio in RATIOS:
            rs=[r for r in records if r['method']==method and r['lambda_ratio']==ratio]
            objective=float(np.mean([np.log(max(r['absrel_pct'],1e-12)) for r in rs]))
            candidates.append(dict(method=method,lambda_ratio=ratio,mean_log_absrel=objective))
        selected_settings[method]=min([c for c in candidates if c['method']==method],key=lambda c:c['mean_log_absrel'])['lambda_ratio']
    selection=dict(settings=selected_settings,iterations=ITERATIONS,ratios=RATIOS,seed=42,
        dev_frames=[dict(scene=r['scene'],frame=r['frame']) for r in chosen],
        selection='Native-resolution unobserved valid pixels; mean log AbsRel, each dev scene and count equally weighted; no nondev frame used',
        candidates=candidates)
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    write_csv(OUT/'pilot.csv',records)
    print(json.dumps(selection,indent=2),flush=True)


def write_csv(path,records):
    keys=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(records)


def main(keep_cache=False):
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    selection=json.loads((OUT/'selection.json').read_text());selection_hash=hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest()
    source_hash=hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    with REFERENCE.open(encoding='utf-8-sig') as f:old=list(csv.DictReader(f))
    records=[]
    for r in old:
        if r['method'].startswith('priorda_'):continue
        for k,v in r.items():
            if k not in ['dataset','scene','frame','split','method'] and v!='':r[k]=float(v)
        r['points']=int(r['points']);records.append(r)
    engine=[None];visualized=set();start_all=time.perf_counter();drifts=[];input_manifest=[]
    backend='cuda' if torch.cuda.is_available() else 'cpu'
    with ThreadPoolExecutor(max_workers=1 if backend=='cuda' else 2) as pool:
        for row in rows():
            for count in [100,500,2000]:
                depth,valid,rgb,x,y,values,mask,mono,ms,coarse,fine,timing=model_prediction(row,count,engine)
                input_manifest.append(dict(dataset=row['dataset'],scene=row['scene'],frame=row['frame'],points=count,
                    input_sha256=hashlib.sha256(mono.tobytes()+x.tobytes()+y.tobytes()+values.tobytes()).hexdigest(),
                    fine_sha256=hashlib.sha256(fine.tobytes()).hexdigest(),coarse_sha256=hashlib.sha256(coarse.tobytes()).hexdigest()))
                if backend=='cuda':torch.cuda.empty_cache()
                edges=depth_edges(depth,valid);predictions={}
                for method,raw in [('priorda_coarse',coarse),('priorda_full',fine)]:
                    result=raw.copy();sample_error=np.abs(result[mask]-values);result[mask]=values;predictions[method]=result
                    seconds=timing['coarse_seconds']+(timing['fine_seconds'] if method=='priorda_full' else 0.)
                    metrics=scores(result,depth,valid,mask,edges)
                    previous=next(r for r in old if r['scene']==row['scene'] and r['frame']==row['frame'] and int(r['points'])==count and r['method']==method)
                    drifts.append(dict(scene=row['scene'],frame=row['frame'],points=count,method=method,
                        absrel_difference=metrics['absrel_pct']-float(previous['absrel_pct'])))
                    records.append(dict(dataset=row['dataset'],scene=row['scene'],frame=row['frame'],split=SPLIT[row['scene']],points=count,
                        method=method,seconds=seconds,seconds_with_mono=seconds+ms,raw_observed_mae_m=float(sample_error.mean()),
                        raw_observed_max_error_m=float(sample_error.max()),**metrics))
                futures={method:pool.submit(recover,depth.shape,x,y,values,prior=fine if method=='priorda_cs' else None,
                    lambda_ratio=selection['settings'][method],iterations=selection['iterations'],backend=backend) for method in ['cs_dct','priorda_cs']}
                for method,future in futures.items():
                    result,info=future.result();predictions[method]=result
                    assert np.isfinite(result).all() and (result>=0).all() and np.array_equal(result[mask],values)
                    seconds=info.pop('seconds')+(timing['coarse_seconds']+timing['fine_seconds'] if method=='priorda_cs' else 0.)
                    records.append(dict(dataset=row['dataset'],scene=row['scene'],frame=row['frame'],split=SPLIT[row['scene']],points=count,
                        method=method,seconds=seconds,seconds_with_mono=seconds+(ms if method=='priorda_cs' else 0.),
                        **scores(result,depth,valid,mask,edges),**info))
                if backend=='cuda':
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks();cp.fft.config.get_plan_cache().clear()
                if (row['scene'],count) not in visualized:
                    folder=OUT/'examples';folder.mkdir(exist_ok=True)
                    np.savez_compressed(folder/f'{row["scene"]}_{count}.npz',gt=depth,valid=valid,mask=mask,
                        prior_raw=fine,**predictions)
                    visualized.add((row['scene'],count))
                discard_case_cache(row,count,keep_cache)
                print(f'CS compare {row["scene"]}/{row["frame"]} N={count}',flush=True)
    summarize(records,output=OUT,methods=METHODS);write_csv(OUT/'baseline_drift.csv',drifts)
    write_csv(OUT/'inputs.csv',input_manifest)
    import pylops
    info=dict(frames=70,cases=210,evaluations=len(records),methods=METHODS,seed=42,counts=[100,500,2000],
        iterations=selection['iterations'],selection=selection,selection_sha256=selection_hash,old_baseline_sha256=source_hash,
        old_custom_840_reused=True,official_420_rerun_or_validated_cache=True,new_cs_420=True,
        model='Same frozen DA V2 Small relative inverse-depth cache + official PriorDA v1.1 ViT-B, no new training',
        solver=f'Unmodified PyLops {pylops.__version__} FISTA, orthonormal DCT-II; CPU SciPy / CUDA CuPy',backend=backend,
        pilot_backend='CPU SciPy; settings unchanged for CUDA evaluation after CPU/GPU equivalence testing',
        objective='0.5||A IDCT(alpha) - b||^2 + lambda ||alpha||_1; b=y/scale for CS, b=(y-A D0)/scale for residual CS',
        regularization='lambda=dev_selected_ratio * max(abs(B.T @ b)); scale=median observed depth; alpha0=0; solver step=1',
        projection='After optimization: nonnegative depth and exact observed values, all methods scored only on unobserved valid pixels',
        raw_prior='Residual CS uses official fine output BEFORE observation projection; unobserved GT never enters optimization',
        scope='This is DCT sparse recovery with pixel subsampling and pretrained side information; not an implementation of CSGM, Sparse-Gen, or a Gaussian-measurement theorem',
        cache_retained=keep_cache,new_training=False,seconds=time.perf_counter()-start_all)
    assert source_hash==hashlib.sha256(REFERENCE.read_bytes()).hexdigest()
    assert selection_hash==hashlib.sha256((OUT/'selection.json').read_bytes()).hexdigest()
    (OUT/'run.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(f'Finished CS comparison: {len(records)} records, {info["seconds"]:.1f}s',flush=True)


def convergence_check(keep_cache=False):
    selection=json.loads((OUT/'selection.json').read_text());records=[];engine=[None]
    for scene in ['ai_002_001','Scene02']:
        row=next(r for r in rows() if r['scene']==scene)
        gt,valid,rgb,x,y,values,mask,mono,ms,coarse,prior,timing=model_prediction(row,500,engine)
        selected=valid&~mask
        for method in ['cs_dct','priorda_cs']:
            for iterations in [200,800]:
                pred,info=recover(gt.shape,x,y,values,prior=prior if method=='priorda_cs' else None,
                    lambda_ratio=selection['settings'][method],iterations=iterations)
                records.append(dict(scene=scene,points=500,method=method,
                    absrel_pct=float(np.mean(np.abs(pred[selected]-gt[selected])/gt[selected])*100),**info))
                print(f'Convergence {scene} {method} {iterations}',flush=True)
        discard_case_cache(row,500,keep_cache)
    (OUT/'convergence.json').write_text(json.dumps(dict(records=records,scope='Two dev frames only, 500 points; no main parameters changed'),indent=2),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group();group.add_argument('--pilot',action='store_true');group.add_argument('--convergence',action='store_true');parser.add_argument('--keep-cache',action='store_true');args=parser.parse_args()
    if args.pilot:pilot()
    elif args.convergence:convergence_check(keep_cache=args.keep_cache)
    else:main(keep_cache=args.keep_cache)
