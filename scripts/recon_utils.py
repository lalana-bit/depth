"""Shared reconstruction metrics, scene summaries, and basic preview rendering."""
import runtime
import csv,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from recon_data import ROOT
from sample import depth_edges
from prior_core import linear_depth,calibrate

METHODS=['linear','global','local','weighted']
METRICS=['mae_m','rmse_m','absrel_pct','delta1_pct','edge_mae_m','seconds','seconds_with_mono']
OUT=ROOT/'results/recon'


def scores(prediction,depth,valid,mask,edge):
    selected=valid&~mask
    truth=depth[selected].astype(np.float64);estimated=prediction[selected].astype(np.float64)
    error=np.abs(estimated-truth);boundary=edge&selected
    return dict(eval_pixels=int(selected.sum()),mae_m=float(error.mean()),rmse_m=float(np.sqrt(np.mean(error**2))),
        absrel_pct=float(np.mean(error/truth)*100),
        delta1_pct=float(np.mean(np.maximum(estimated/truth,truth/np.maximum(estimated,1e-6))<1.25)*100),
        edge_mae_m=float(np.abs(prediction[boundary]-depth[boundary]).mean()) if boundary.any() else float('nan'),
        observed_max_error_m=float(np.max(np.abs(prediction[mask]-depth[mask]))))


def summarize(records,output=OUT,methods=METHODS):
    scene_rows=[]
    for dataset,scene,split,count,method in sorted({(r['dataset'],r['scene'],r['split'],r['points'],r['method']) for r in records}):
        rs=[r for r in records if (r['dataset'],r['scene'],r['split'],r['points'],r['method'])==(dataset,scene,split,count,method)]
        scene_rows.append(dict(dataset=dataset,scene=scene,split=split,points=count,method=method,frames=len(rs),
                              **{m:float(np.nanmean([r[m] for r in rs])) for m in METRICS}))
    summary=[]
    for split in ['test','all']:
        for dataset in ['hypersim','vkitti']:
            for count in [100,500,2000]:
                for method in methods:
                    rs=[r for r in scene_rows if r['dataset']==dataset and r['points']==count and r['method']==method and (split=='all' or r['split']==split)]
                    summary.append(dict(split=split,dataset=dataset,points=count,method=method,scenes=len(rs),frames=sum(r['frames'] for r in rs),
                                        **{m:float(np.nanmean([r[m] for r in rs])) for m in METRICS}))
    for name,data in [('frames',records),('scenes',scene_rows),('summary',summary)]:
        fields=list(dict.fromkeys(key for r in data for key in r))
        with (output/f'{name}.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(data)


def save_visual(row,count,rgb,depth,valid,mask,mono,predictions,output=OUT,methods=METHODS):
    folder=output/'plots';folder.mkdir(exist_ok=True)
    lo,hi=np.percentile(depth[valid],[1,99])
    palette=np.array([[35,23,80],[35,125,170],[60,190,120],[250,230,45]])
    def color(array,relative=False,error=False):
        if error:
            t=np.clip(np.where(valid,array,0)/(.5 if row['dataset']=='hypersim' else 20),0,1)
            image=np.stack([255*t,80*(1-t),255*(1-t)],axis=-1).astype('uint8')
        else:
            low,high=np.percentile(array,[1,99]) if relative else (lo,hi)
            t=np.clip((np.where(valid,array,low)-low)/max(float(high-low),1e-6),0,1)
            image=np.stack([np.interp(t,np.linspace(0,1,4),palette[:,i]) for i in range(3)],axis=-1).astype('uint8')
        image[~valid]=0
        return Image.fromarray(image)
    sparse=Image.fromarray(np.zeros((*depth.shape,3),dtype='uint8'));draw=ImageDraw.Draw(sparse)
    for y,x in zip(*np.nonzero(mask)):draw.ellipse((x-2,y-2,x+2,y+2),fill='white')
    items=[('RGB',Image.fromarray(rgb)),('GT (metric depth)',color(depth)),('Sparse observations',sparse),
           ('Frozen monocular inverse depth (relative)',color(mono,relative=True))]
    items += [(m,color(predictions[m])) for m in methods]
    width=360;height=round(depth.shape[0]*width/depth.shape[1]);tile=height+26
    sheet=Image.new('RGB',(4*width,((len(items)+3)//4)*tile+34),'white')
    ImageDraw.Draw(sheet).text((8,8),f'{row["scene"]} | N={count} | metric display {lo:.2f}-{hi:.2f}m; monocular panel has separate scale',fill='black')
    for i,(label,image) in enumerate(items):
        x=(i%4)*width;y=(i//4)*tile+34
        sheet.paste(image.resize((width,height)),(x,y+26));ImageDraw.Draw(sheet).text((x+5,y+6),label,fill='black')
    name=f'{row["dataset"]}_{row["scene"]}_{count}'
    sheet.save(folder/f'{name}_depth.jpg',quality=94)
    errors=Image.new('RGB',(3*width,((len(methods)+2)//3)*tile+34),'white')
    ImageDraw.Draw(errors).text((8,8),f'Error: blue=0, red>={.5 if row["dataset"]=="hypersim" else 20}m | black: invalid GT',fill='black')
    for i,m in enumerate(methods):
        x=(i%3)*width;y=(i//3)*tile+34
        errors.paste(color(np.abs(predictions[m]-depth),error=True).resize((width,height)),(x,y+26))
        ImageDraw.Draw(errors).text((x+5,y+6),m,fill='black')
    errors.save(folder/f'{name}_error.jpg',quality=94)

