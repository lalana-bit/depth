"""Grid vs random sampling using the same frozen complete PriorDA network.

Both are scored on EXACTLY the same valid pixels, excluding the union of
their observations. Random raw predictions reuse the verified CS cache.
"""
import runtime
import csv,json,time,hashlib,argparse
import numpy as np
import torch
from PIL import Image,ImageDraw
from recon_data import ROOT,rows,load,SPLIT
from priorda_adapter import OfficialPriorDA
from recon_utils import scores,summarize
from sample import depth_edges

OUT=ROOT/'results/grid_random'


def observation(row,count,strategy):
    path=ROOT/'results/samples'/row['dataset']/row['scene']/f'{row["frame"]}_{strategy}_{count}.npz'
    with np.load(path) as z:
        return z['x'].copy(),z['y'].copy(),z['depth_m'].copy(),z['mask'].copy()


def save_plot(row,count,rgb,depth,valid,inputs,predictions):
    folder=OUT/'plots';folder.mkdir(exist_ok=True)
    width=360;height=round(depth.shape[0]*width/depth.shape[1]);tile=height+25
    lo,hi=np.percentile(depth[valid],[1,99])
    palette=np.array([[35,23,80],[35,125,170],[60,190,120],[250,230,45]])
    def color(array,error=False):
        if error:
            t=np.clip(np.where(valid,array,0)/(.5 if row['dataset']=='hypersim' else 20),0,1)
            colored=np.stack([255*t,80*(1-t),255*(1-t)],axis=-1).astype('uint8')
        else:
            t=np.clip((np.where(valid,array,lo)-lo)/max(float(hi-lo),1e-6),0,1)
            colored=np.stack([np.interp(t,np.linspace(0,1,4),palette[:,i]) for i in range(3)],axis=-1).astype('uint8')
        colored[~valid]=0
        return Image.fromarray(colored)
    items=[('RGB',Image.fromarray(rgb)),('GT (meters)',color(depth))]
    for strategy in ['grid','random']:
        canvas=Image.new('RGB',(depth.shape[1],depth.shape[0]));draw=ImageDraw.Draw(canvas)
        x,y,values,mask=inputs[strategy]
        for xx,yy in zip(x,y):draw.ellipse((int(xx)-2,int(yy)-2,int(xx)+2,int(yy)+2),fill='white')
        items.append((strategy+' measurements',canvas))
    for strategy in ['grid','random']:items.append(('PriorDA / '+strategy,color(predictions[strategy])))
    for strategy in ['grid','random']:items.append(('Error / '+strategy,color(np.abs(predictions[strategy]-depth),True)))
    sheet=Image.new('RGB',(4*width,2*tile+35),'white');draw=ImageDraw.Draw(sheet)
    draw.text((8,8),f'{row["scene"]} | N={count} | same model, different sample positions | metric scale {lo:.2f}-{hi:.2f}m',fill='black')
    for i,(label,img) in enumerate(items):
        xx=(i%4)*width;yy=(i//4)*tile+35
        sheet.paste(img.resize((width,height)),(xx,yy+25));draw.text((xx+5,yy+5),label,fill='black')
    sheet.save(folder/f'{row["dataset"]}_{row["scene"]}_{count}.jpg',quality=95)


def main(keep_cache=False):
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    engine=None;records=[];visualized=set();start_all=time.perf_counter();input_manifest=[]
    random_source=ROOT/'results/recon/frames.csv'
    original_hash=hashlib.sha256(random_source.read_bytes()).hexdigest()
    for row in rows():
        depth,valid,rgb=load(row);edges=depth_edges(depth,valid)
        with np.load(ROOT/'models/mono'/row['dataset']/row['scene']/f'{row["frame"]}.npz') as z:
            mono=z['prediction'];mono_seconds=float(z['seconds'])
        for count in [100,500,2000]:
            inputs={s:observation(row,count,s) for s in ['grid','random']}
            excluded=inputs['grid'][3]|inputs['random'][3]
            predictions={};times={}
            for strategy in ['grid','random']:
                x,y,values,mask=inputs[strategy]
                identity=hashlib.sha256(mono.tobytes()+x.tobytes()+y.tobytes()+values.tobytes()).hexdigest()
                own_path=OUT/'cache'/strategy/row['dataset']/row['scene']/f'{row["frame"]}_{count}.npz'
                path=own_path
                existing_random=ROOT/'results/recon/cache'/row['dataset']/row['scene']/f'{row["frame"]}_{count}.npz'
                if strategy=='random' and existing_random.exists():path=existing_random
                if path.exists():
                    with np.load(path) as z:
                        assert str(z['input_sha256'])==identity
                        raw=z['fine'].copy();timing=json.loads(str(z['timing']))
                else:
                    if engine is None:engine=OfficialPriorDA()
                    # Same per-case perturbation seed as the random baseline;
                    # only the measured positions and values change.
                    seed=int.from_bytes(hashlib.sha256(f'{row["sampling_id"]}|{count}|42'.encode()).digest()[:4],'little')
                    result,timing=engine.infer(rgb,x,y,values,mono,seed)
                    raw=result['priorda_full']
                    path.parent.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(path,fine=raw,input_sha256=identity,timing=json.dumps(timing))
                if strategy=='grid':input_manifest.append(dict(dataset=row['dataset'],scene=row['scene'],frame=row['frame'],points=count,
                    input_sha256=identity,fine_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),coarse_sha256=''))
                if not keep_cache and own_path.exists():own_path.unlink()
                prediction=raw.copy();prediction[mask]=values;predictions[strategy]=prediction
                # scores() accepts the shared exclusion mask, so overwrite its
                # measurement-consistency diagnostic with the actual input mask.
                metrics=scores(prediction,depth,valid,excluded,edges)
                metrics['observed_max_error_m']=float(np.abs(prediction[mask]-depth[mask]).max())
                seconds=timing['coarse_seconds']+timing['fine_seconds']
                records.append(dict(dataset=row['dataset'],scene=row['scene'],frame=row['frame'],split=SPLIT[row['scene']],
                    points=count,method=strategy,sampling=strategy,seconds=seconds,seconds_with_mono=seconds+mono_seconds,
                    observed_points=int(mask.sum()),union_excluded_pixels=int(excluded.sum()),**metrics))
            if (row['scene'],count) not in visualized:
                save_plot(row,count,rgb,depth,valid,inputs,predictions);visualized.add((row['scene'],count))
                folder=OUT/'examples';folder.mkdir(exist_ok=True)
                np.savez_compressed(folder/f'{row["scene"]}_{count}.npz',gt=depth,valid=valid,
                    mask_grid=inputs['grid'][3],mask_random=inputs['random'][3],**predictions)
            print(f'Sampling/full PriorDA {row["scene"]}/{row["frame"]} N={count}',flush=True)
    summarize(records,output=OUT,methods=['grid','random'])
    from reconstruct import write_csv
    write_csv(OUT/'inputs.csv',input_manifest)
    assert original_hash==hashlib.sha256(random_source.read_bytes()).hexdigest()
    run=dict(frames=70,cases=210,evaluations=len(records),counts=[100,500,2000],sampling_seed=42,
        model='Unchanged complete official PriorDA v1.1 ViT-B with same frozen DA V2 Small cache',
        sampling=['Existing exact-N cell-center grid (invalid-cell fill retained)','Existing uniform random without replacement'],
        evaluation='Exactly common valid pixels excluding UNION of both measurement masks, at original resolution; scene-equal averages',
        sampling_id='Existing saved point sets, unchanged; same per-case official perturbation seed for grid and random',
        random_prediction_source='results/recon/cache: raw fine output with verified mono+coordinates+measurements hash',
        old_cs_frames_sha256=original_hash,cache_retained=keep_cache,new_training=False,seconds=time.perf_counter()-start_all)
    (OUT/'run.json').write_text(json.dumps(run,indent=2),encoding='utf-8')
    print(f'Finished sampling comparison: {len(records)} records, {run["seconds"]:.1f}s',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--keep-cache',action='store_true');args=parser.parse_args()
    main(keep_cache=args.keep_cache)
