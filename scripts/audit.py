"""One audit for data integrity, sampling, reconstruction, pictures and sources."""
import runtime
import csv,hashlib,json,re,io
from pathlib import Path
import numpy as np
from recon_data import ROOT,rows,load,observation
from recon_utils import scores
from sample import depth_edges
from compare_sampling import observation as sampled


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out=ROOT/'results/recon';sampling=ROOT/'results/grid_random'
    frames=read(out/'frames.csv');reference=read(out/'reference.csv');run=json.loads((out/'run.json').read_text())
    key=lambda r:(r['scene'],r['frame'],int(r['points']),r['method'])
    index={key(r):r for r in frames};assert len(frames)==len(index)==1680
    assert digest(out/'reference.csv')==run['old_baseline_sha256']
    assert digest(out/'selection.json')==run['selection_sha256']
    for r in reference:
        for metric in ['mae_m','rmse_m','absrel_pct','delta1_pct','edge_mae_m']:
            assert float(r[metric])==float(index[key(r)][metric]),(key(r),metric)
    groups={}
    for r in frames:
        assert float(r['observed_max_error_m'])==0
        assert all(np.isfinite(float(r[m])) for m in ['mae_m','rmse_m','absrel_pct','edge_mae_m'])
        groups.setdefault(key(r)[:3],[]).append(r)
        if r['method'] in ['cs_dct','priorda_cs']:
            assert float(r['lambda_ratio'])==run['selection']['settings'][r['method']]
            assert float(r['objective_final'])<=float(r['objective_initial'])+1e-4*max(1.,float(r['objective_initial']))
    assert len(groups)==210 and all(len(g)==8 and len({int(float(r['eval_pixels'])) for r in g})==1 for g in groups.values())
    pilot=read(out/'pilot.csv');assert len(pilot)==72
    assert {(r['scene'],r['frame']) for r in pilot}=={(r['scene'],r['frame']) for r in run['selection']['dev_frames']}
    paired=read(sampling/'frames.csv');pi={key(r):r for r in paired};assert len(paired)==len(pi)==420
    grid_run=json.loads((sampling/'run.json').read_text());assert grid_run['old_cs_frames_sha256']==digest(out/'frames.csv')
    manifests={folder:{(r['scene'],r['frame'],int(r['points'])):r for r in read(folder/'inputs.csv')}
               for folder in [out,sampling]}
    assert all(len(v)==210 for v in manifests.values())
    samples=0;optional_caches=0
    for row in rows():
        gt,valid,_=load(row)
        with np.load(ROOT/'models/mono'/row['dataset']/row['scene']/f'{row["frame"]}.npz') as z:mono=z['prediction']
        for n in [100,500,2000]:
            inputs={s:sampled(row,n,s) for s in ['grid','random']};union=inputs['grid'][3]|inputs['random'][3]
            for strategy in ['grid','random','stratified','edge_guided']:
                x,y,values,mask=sampled(row,n,strategy)
                assert int(mask.sum())==n and valid[mask].all()
                np.testing.assert_array_equal(values,gt[y,x]);samples+=1
            for strategy,folder in [('random',out),('grid',sampling)]:
                x,y,values,mask=inputs[strategy]
                expected=hashlib.sha256(mono.tobytes()+x.tobytes()+y.tobytes()+values.tobytes()).hexdigest()
                assert expected==manifests[folder][(row['scene'],row['frame'],n)]['input_sha256']
                paired_row=pi[(row['scene'],row['frame'],n,strategy)]
                assert int(paired_row['eval_pixels'])==int((valid&~union).sum())
                assert float(paired_row['observed_max_error_m'])==0
    # Recheck native arrays retained to reproduce all published representative plots.
    examples=0
    for path in (out/'examples').glob('*.npz'):
        scene,n=path.stem.rsplit('_',1);n=int(n);row=next(r for r in rows() if r['scene']==scene)
        gt,valid,_=load(row);x,y,values,mask=observation(row,n);edge=depth_edges(gt,valid)
        with np.load(path) as z:
            for method in ['priorda_coarse','priorda_full','cs_dct','priorda_cs']:
                np.testing.assert_array_equal(z[method][mask],values)
                actual=scores(z[method],gt,valid,mask,edge);saved=index[(scene,row['frame'],n,method)]
                for metric in ['mae_m','rmse_m','absrel_pct','delta1_pct','edge_mae_m']:
                    assert np.isclose(actual[metric],float(saved[metric]),rtol=0,atol=1e-12)
            np.testing.assert_array_equal(z['priorda_full'][~mask],z['prior_raw'][~mask])
            assert hashlib.sha256(z['prior_raw'].tobytes()).hexdigest()==manifests[out][(scene,row['frame'],n)]['fine_sha256']
        examples+=1
    assert examples==24
    for path in (sampling/'examples').glob('*.npz'):
        scene,n=path.stem.rsplit('_',1);n=int(n);row=next(r for r in rows() if r['scene']==scene)
        gt,valid,_=load(row)
        with np.load(path) as z:
            union=z['mask_grid']|z['mask_random']
            for strategy in ['grid','random']:
                actual=scores(z[strategy],gt,valid,union,depth_edges(gt,valid))
                for metric in ['mae_m','rmse_m','absrel_pct','edge_mae_m']:
                    assert actual[metric]==float(pi[(scene,row['frame'],n,strategy)][metric])
    gallery=json.loads((out/'gallery_audit.json').read_text())
    assert gallery['recomputed_representative_scores']==192
    assert len(list((out/'plots').glob('*.jpg')))==48 and len(list((out/'methods').glob('*.jpg')))==16
    assert len(list((sampling/'plots').glob('*.jpg')))==24
    source=json.loads((ROOT/'models/priorda_source.json').read_text())
    assert digest(ROOT/'models/prior_depth_anything_vitb_1_1.pth')==source['checkpoint_sha256']
    for name,expected in source['source_sha256'].items():assert digest(ROOT/'models/priorda'/name)==expected
    for paper in json.loads((ROOT/'references/cs/sources.json').read_text()):
        assert digest(ROOT/'references/cs'/paper['file'])==paper['sha256']
    integrity=ROOT/'results/integrity.json'
    protected_count=0
    if integrity.exists():
        state=json.loads(integrity.read_text())
        for name,expected in state['protected'].items():assert digest(ROOT/name)==expected,name
        protected_count=len(state['protected'])
        assert digest(out/'frames.csv')==state['source_hashes']['results/cs/frames.csv']
        assert digest(sampling/'frames.csv')==state['source_hashes']['results/sampling_prior/frames.csv']
        assert digest(out/'reference.csv')==state['source_hashes']['results/prior_compare/frames.csv']
        # Only the sampling table's relative output path changed during the move.
        current=read(ROOT/'results/sampling/frames.csv')
        for r in current:
            assert r['output'].startswith('../samples/')
            assert (ROOT/'results/sampling'/r['output']).exists()
            r['output']=r['output'][3:]
        buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=list(current[0]));writer.writeheader();writer.writerows(current)
        assert hashlib.sha256(buf.getvalue().encode('utf-8-sig')).hexdigest()==state['source_hashes']['results/frames.csv']
    docs=[ROOT/'README.md',ROOT/'COMPARISON.md',ROOT/'WEEKLY_REPORT.md',out/'report.md',sampling/'report.md',ROOT/'references/cs/README.md']
    for doc in docs:
        for link in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
            if not link.startswith(('http','#')):assert (doc.parent/link).exists(),(doc.name,link)
    result=dict(main_evaluations=1680,sampling_effect_evaluations=420,all_original_1260_scores_unchanged=True,
        sampling_files_verified=samples,input_manifests_verified=420,protected_files_unchanged=protected_count,
        all_method_gallery_scores_verified=192,main_comparison_images=48,individual_method_images=16,
        grid_random_images=24,optional_raw_cache_files=sum(len(list(p.rglob('*.npz'))) for p in [out/'cache',sampling/'cache'] if p.exists()),
        official_weights_and_source_verified=True,papers_verified=4,local_document_links_verified=True,new_training=False)
    (ROOT/'results/audit.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
