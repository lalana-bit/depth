"""Audit four fixed samplers; retain exact Z predictions and render current comparisons."""
import runtime
import json,hashlib,math
from collections import defaultdict
from pathlib import Path
import numpy as np
import z_data
from sampling import COUNTS,METHODS
from experiment import (ROOT,OUT,STORE,LABELS,sha,dump,read_csv,write_csv,relative,is_dev,
                        scores,depth_edges,paired_interval,aggregate)


def representatives(rows):
    selected=[]
    for kind in ['Kitchen','Office','Hallway']:
        selected.append(next(r for r in rows if r['dataset']=='hypersim' and r.get('scene_type')==kind))
    for scene in ['abandonedfactory','hospital','seasonsforest','Scene06','Scene18']:
        selected.append(next(r for r in rows if r['scene']==scene))
    return selected


def frame_plot(row,gt,valid,rgb,mono,z,records,n,target):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    chosen=[next(r for r in records if int(r['points'])==n and r['method']==m and int(r['seed'])==42) for m in METHODS]
    lo,hi=np.percentile(gt[valid],[1,99]);norm=Normalize(lo,hi,clip=True)
    error_limit=float(np.percentile(np.concatenate([np.abs(z[r['raw_key']][valid]-gt[valid]) for r in chosen]),95))
    error_limit=max(error_limit,.01)
    cmap=plt.get_cmap('turbo').copy();cmap.set_bad('black')
    error_cmap=plt.get_cmap('magma').copy();error_cmap.set_bad('black')
    figure_height=max(10.,(len(METHODS)+1)*3.4*min(1.,gt.shape[0]/gt.shape[1]/.75))
    fig,axs=plt.subplots(len(METHODS)+1,3,figsize=(15,figure_height),layout='constrained')
    fig.suptitle(f"{row['dataset']} / {row['scene']} / {row['frame']} | {n}个Z测距点 | 完整PriorDA\n"
        '采样仅读取DA预测与有效区域；完整GT中只提取N个测量值。下方指标为本帧seed42。',fontsize=13)
    axs[0,0].imshow(rgb);axs[0,0].set_title('完整RGB：所有方法均输入')
    axs[0,1].imshow(np.ma.masked_where(~valid,gt),cmap=cmap,norm=norm)
    axs[0,1].set_title('完整Z GT（米）：参考与仿真测距来源')
    p=axs[0,2].imshow(mono,cmap='viridis');axs[0,2].set_title('DA相对逆深度：所有方法均使用\n独立色标，不是米制深度')
    fig.colorbar(p,ax=axs[0,2],shrink=.65)
    for i,r in enumerate(chosen,1):
        prefix=r['sample_key'];x=z[prefix+'_x'];y=z[prefix+'_y'];v=z[prefix+'_z_m'];raw=z[r['raw_key']]
        a=axs[i,0];a.set_facecolor('black');a.set_aspect('equal');a.set_xlim(-.5,gt.shape[1]-.5);a.set_ylim(gt.shape[0]-.5,-.5)
        a.scatter(x,y,c=v,cmap=cmap,norm=norm,s=15,linewidths=0)
        a.set_title(f"{LABELS[r['method']]}\n输入恰好{n}点；点标记已放大，黑底为未测")
        axs[i,1].imshow(np.ma.masked_where(~valid,raw),cmap=cmap,norm=norm)
        axs[i,1].set_title(f"原始网络输出Z（米），未回填GT\nAbsRel {float(r['absrel_pct']):.2f}% / RMSE {float(r['rmse_m']):.3f}m")
        axs[i,2].imshow(np.ma.masked_where(~valid,np.abs(raw-gt)),cmap=error_cmap,vmin=0,vmax=error_limit)
        axs[i,2].set_title(f'绝对误差（米），显示饱和于{error_limit:.3g}m\n评分保留全部误差幅度，排除共同采样点')
    for a in axs.flat:a.set_xticks([]);a.set_yticks([])
    fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=list(axs[1:,:2].flat)+[axs[0,1]],shrink=.5,label='Z深度（米）；每帧同色标，显示截于GT的1%/99%分位')
    fig.colorbar(ScalarMappable(norm=Normalize(0,error_limit),cmap='magma'),ax=list(axs[1:,2]),shrink=.5,label='绝对误差（米）；仅显示截断')
    fig.savefig(target,dpi=125);plt.close(fig)


def curves(summary,target):
    import matplotlib.pyplot as plt
    for metric,label in [('absrel_pct','AbsRel（%，越低越好）'),('rmse_m','RMSE（米，越低越好）'),('delta1_pct','δ1（%，越高越好）')]:
        fig,axs=plt.subplots(1,3,figsize=(16,4.6),layout='constrained')
        for ax,ds in zip(axs,['hypersim','tartanair','vkitti']):
            for m in METHODS:
                rs=sorted([r for r in summary if r['subset']=='extra' and r['dataset']==ds and r['method']==m],key=lambda r:int(r['points']))
                ax.plot([r['points'] for r in rs],[float(r[metric]) for r in rs],marker='o',label=LABELS[m])
            ax.set_title(ds+'：新增场景，场景等权');ax.set_xticks(COUNTS);ax.set_xlabel('真实Z测量点数');ax.set_ylabel(label);ax.grid(alpha=.25)
        handles,labels=axs[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=2,fontsize=9)
        fig.savefig(target/f'{metric}.png',dpi=150);plt.close(fig)


def main():
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['font.family']='Microsoft YaHei'
    matplotlib.rcParams['axes.unicode_minus']=False
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'));digest=sha(OUT/'protocol.json')
    for path,expected in protocol['protected'].items():assert sha(path)==expected,path
    source=json.loads((OUT/'source.json').read_text(encoding='utf-8'))
    rows=[r for r in z_data.pairs() if not is_dev(r)]
    run=json.loads((OUT/'eval/run.json').read_text(encoding='utf-8'))
    assert run['complete'] and run['frames']==292 and run['cases']==7008 and run['protocol_sha256']==digest
    reps={str(relative(r)) for r in representatives([r for r in rows if r['subset']=='extra'])}
    plots=OUT/'plots';plots.mkdir(parents=True,exist_ok=True)
    counts=defaultdict(int);worst=0.;records=[];retained_lines=[];disk_bytes=0
    fields=['subset','dataset','scene','sequence','frame','points','method','seed','input_sha256','prediction_sha256']
    for i,row in enumerate(rows):
        gt,valid,rgb=z_data.load(row);edges=depth_edges(gt,valid)
        path=STORE/'eval'/relative(row);disk_bytes+=path.stat().st_size
        with np.load(STORE/'mono'/relative(row),allow_pickle=False) as m:
            mono=m['prediction'];assert str(m['rgb_sha256'])==sha(row['rgb'])
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata_json']));rs=meta['records']
            assert meta['protocol_sha256']==digest and meta['gt_sha256']==sha(row['depth']) and meta['rgb_sha256']==sha(row['rgb'])
            assert meta['mono_sha256']==hashlib.sha256(mono.tobytes()).hexdigest()
            assert len(rs)==24 and {r['method'] for r in rs}==set(METHODS)
            excluded=np.zeros(gt.shape,bool)
            for r in rs:
                s=r['sample_key'];x=z[s+'_x'];y=z[s+'_y'];v=z[s+'_z_m'];n=int(r['points'])
                assert len(x)==len(y)==len(v)==n and len(np.unique(y*gt.shape[1]+x))==n
                assert valid[y,x].all() and r['depth_definition']=='optical_axis_z'
                np.testing.assert_array_equal(v,gt[y,x]);excluded[y,x]=True
                assert hashlib.sha256(mono.tobytes()+x.tobytes()+y.tobytes()+v.tobytes()).hexdigest()==r['input_sha256']
                if r['method']!='random':retained_lines.append('|'.join(str(r[k]) for k in fields))
                counts[r['origin']]+=1
            np.testing.assert_array_equal(excluded,z['excluded'])
            for r in rs:
                raw=z[r['raw_key']]
                assert raw.dtype==np.float32 and raw.shape==gt.shape and np.isfinite(raw).all() and (raw>=0).all()
                assert hashlib.sha256(raw.tobytes()).hexdigest()==r['prediction_sha256']
                check=scores(raw,gt,valid,excluded,edges)
                assert check['eval_pixels']==int(r['eval_pixels'])
                for name in ['mae_m','rmse_m','absrel_pct','delta1_pct','edge_mae_m']:
                    a,b=float(r[name]),check[name]
                    if math.isnan(a):assert math.isnan(b)
                    else:
                        worst=max(worst,abs(a-b));assert np.isclose(a,b,rtol=1e-8,atol=1e-8)
                counts['cases']+=1
            if str(relative(row)) in reps:
                for n in COUNTS:frame_plot(row,gt,valid,rgb,mono,z,rs,n,plots/f"{row['dataset']}_{row['scene']}_{n}.png")
            records.extend(rs)
        counts['frames']+=1
        if (i+1)%20==0:print('Four-method audit',i+1,'/292',flush=True)
    assert counts['cases']==7008 and counts['frames']==292
    assert hashlib.sha256('\n'.join(sorted(retained_lines)).encode()).hexdigest()==source['retained_input_prediction_digest']
    scenes,summary=aggregate(records,OUT/'eval');intervals=[]
    for ds in ['hypersim','tartanair','vkitti']:
        for n in COUNTS:
            selected=[r for r in scenes if r['subset']=='extra' and r['dataset']==ds and int(r['points'])==n]
            grouped=defaultdict(dict)
            for r in selected:grouped[r['method']][r['scene']]=float(r['absrel_pct'])
            for m in METHODS:
                keys=sorted(grouped['stratified'])
                intervals.append(dict(dataset=ds,points=n,method=m,
                    **paired_interval([grouped[m][k] for k in keys],[grouped['stratified'][k] for k in keys]),
                    interpretation='仅描述，独立场景少于5个' if len(keys)<5 else '按场景配对bootstrap，95%区间'))
    write_csv(OUT/'confidence.csv',intervals);curves(summary,plots)
    lines=['# 四种固定采样：Z深度重建对比','',
        '**当前仅保留全图随机、分区随机、仅位置聚类、固定α=1的位置＋深度聚类。**','',
        '统一链路：RGB → DA V2相对逆深度 → 选测距位置 → 获取N个米制Z测量 → 完整PriorDA。模型冻结，无训练。',
        '全图随机从整张图的有效像素中无放回取N点，不保证每个区域都有点；分区随机先分N区，每区取一点，空区按有效像素回补。两个随机方法都使用42、43、44三个种子。聚类固定种子，α分别为0和1，不随点数改变。','',
        '数据共302对、82个场景/环境组。本报告评价原有60张与新增232张，共292张；原开发集10张保留作后续开发，当前不选参。新增数据分别含60个Hypersim场景、12个TartanAir环境、2个VKITTI地点。','',
        '本次保留三种方法的4,380组原始Z输入和网络预测，补算全图随机2,628次网络推理，共7,008组。保留数据的联合哈希与删项前完全一致。由于方法集合改变，已按当前四项重算共同评价区域和全部指标。来源见[source.json](source.json)。','',
        '## 新增场景指标','',
        'AbsRel单位%，越低越好。先平均种子和同场景图片，再按场景等权；不同数据集分开报告。其他指标见[汇总CSV](eval/summary.csv)。','']
    for ds in ['hypersim','tartanair','vkitti']:
        lines += [f'### {ds}','','| 采样方法 | 20点 | 50点 | 100点 |','|---|---:|---:|---:|']
        for m in METHODS:
            values=[next(r for r in summary if r['subset']=='extra' and r['dataset']==ds and r['method']==m and r['points']==n)['absrel_pct'] for n in COUNTS]
            lines.append('| '+LABELS[m]+' | '+' | '.join(f'{v:.3f}' for v in values)+' |')
        lines+=['']
    lines+=['## 结果解释','',
        '以下列出各预算最低的平均AbsRel，只代表当前数据。置信区间见[配对统计](confidence.csv)，相对分区随机的变化小于0表示误差降低，区间跨0表示证据不足。VKITTI只有2个新地点，仅作描述。','']
    for ds in ['hypersim','tartanair','vkitti']:
        winners=[]
        for n in COUNTS:
            candidates=[r for r in summary if r['subset']=='extra' and r['dataset']==ds and r['points']==n]
            best=min(r['absrel_pct'] for r in candidates)
            names=[LABELS[r['method']] for r in candidates if abs(r['absrel_pct']-best)<1e-9]
            winners.append(f"{n}点：{'／'.join(names)}（{best:.3f}%）")
        lines.append('- '+ds+'：'+'；'.join(winners)+'。')
    lines+=['',
        'AbsRel和米制RMSE可能给出不同排序，不能用单一指标认定全面最优。DA预测指导选点和重建；“仅位置聚类”也始终向PriorDA提供完整RGB与DA先验。20个点只代表20个绝对深度测量，图像细节同时来自已有视觉先验。',
        '每帧评价所有当前方法、全部种子和三个预算共同未测的有效像素。GT有效性用于候选区域，属于理想有效回波仿真；GT数值只在选中的N点作为测量，其余仅用于评分。',
        '原有数据已用于探索，预训练也可能有数据集重叠，本次不是全新盲测。执行时间来自实际运行，多进程调度影响seconds，只作记录。','',
        '## 对比图与原始结果','',
        '- [AbsRel曲线](plots/absrel_pct.png) · [RMSE曲线](plots/rmse_m.png) · [δ1曲线](plots/delta1_pct.png)',
        '- [逐图指标](eval/frames.csv) · [场景均值](eval/scenes.csv) · [审计](audit.json)',
        '- 原始float32预测、点坐标和Z测量：`E:/sth_interesting/depth_extra/reconstruction_z/eval/`。每图一个无损压缩NPZ，只含当前四项。','',
        '对比图包含RGB、完整Z GT、DA相对逆深度，以及四种方法各自的稀疏点阵、原始重建与误差。点标记为看清而放大，黑底表示未测；预测没有回填GT。',
        '同帧GT和重建共享米制色标，DA独立使用相对色标。每张对比图中的四种方法共享误差色标，具体上限标于图中；不同点数的显示上限可能不同，显示截断不影响评分。GT无效或远裁剪区域统一遮黑，接近零的误差也呈暗色。','']
    for row in representatives([r for r in rows if r['subset']=='extra']):
        lines.append(f"- {row['dataset']} / {row['scene']}："+' · '.join(f"[{n}点](plots/{row['dataset']}_{row['scene']}_{n}.png)" for n in COUNTS))
    lines+=['',f'当前292份结果包已无损压缩，总计{disk_bytes/1024**3:.2f}GiB。所有预测与Z测量均通过重新解码、哈希及数值检查。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    audit=dict(complete=True,geometry='optical_axis_z_metres',methods=METHODS,**counts,
        metric_max_absolute_recompute_difference=worst,retained_input_prediction_digest_matches_source=True,
        source_protocol_sha256=source['source_protocol_sha256'],protocol_sha256=digest,
        all_z_measurements_and_budgets_verified=True,common_mask_current_four_only=True,
        legacy_radial_predictions_reused=False,compressed_bytes=disk_bytes)
    dump(OUT/'audit.json',audit)
    dump(OUT/'storage.json',dict(files=292,compressed_bytes=disk_bytes,lossless_float32=True,only_current_methods=True))
    print(json.dumps(audit,indent=2),flush=True)


if __name__=='__main__':main()
