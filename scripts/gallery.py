"""Build one consistent eight-method gallery and the human-readable index."""
import runtime
import csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from recon_data import ROOT,rows,load
from prior_core import linear_depth,calibrate
from recon_utils import scores
from sample import depth_edges

OUT=ROOT/'results/recon'
LABELS={'linear':'线性插值','global':'单目全局对齐','local':'单目局部对齐','weighted':'单目局部加权对齐',
        'priorda_coarse':'PriorDA 粗重建','priorda_full':'PriorDA 完整重建',
        'cs_dct':'经典压缩感知（DCT）','priorda_cs':'PriorDA＋压缩感知修正'}
DETAILS={
    'linear':('仅稀疏深度','测距点形成三角网格，网格内线性插值，范围外取最近测量值。','提供不使用模型先验的参照。'),
    'global':('DA V2 先验＋稀疏深度','用全部测距点，拟合一组全图共用的逆深度尺度和偏移。','检查一组全局换算关系是否够用。'),
    'local':('同一 DA V2 先验＋稀疏深度','每个位置使用最近 5 个点，等权拟合局部逆深度关系。','检查不同位置分别校准的作用。'),
    'weighted':('同一 DA V2 先验＋稀疏深度','同样使用最近 5 个点，距离越近，拟合中的权重越大。','检查距离权重的作用；与前两项共用工程数值保护。'),
    'priorda_coarse':('同一 DA V2 先验＋稀疏深度','运行作者提供的第一阶段粗对齐，保留其原始拟合方式。','检查官方粗阶段；不额外加入手写回退或深度限幅。'),
    'priorda_full':('RGB＋同一先验＋稀疏深度','官方粗结果和相关条件，继续输入现成 ViT-B 精修网络。','当前完整模型基线，网络权重冻结。'),
    'cs_dct':('仅稀疏深度','假设深度在 DCT 中可稀疏表示，使用 PyLops FISTA 恢复系数。','传统压缩感知参考；固定 200 轮，不代表所有 CS 算法。'),
    'priorda_cs':('完整 PriorDA 原始输出＋同一测距','从已测位置计算模型误差，用 DCT 稀疏恢复误差图，再加回模型结果。','验证 CS 能否改善完整模型；原始模型输出先不覆盖已测值。')}


def font(size):
    path=Path('C:/Windows/Fonts/msyh.ttc')
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default()


def render(row,n,rgb,gt,valid,mask,mono,predictions,metrics):
    width=380;height=round(gt.shape[0]*width/gt.shape[1]);tile=height+46
    lo,hi=np.percentile(gt[valid],[1,99]);error_limit=.5 if row['dataset']=='hypersim' else 20.
    palette=np.array([[35,23,80],[35,125,170],[60,190,120],[250,230,45]])
    def color(array,error=False,relative=False):
        if error:
            t=np.clip(np.where(valid,array,0)/error_limit,0,1)
            colored=np.stack([255*t,80*(1-t),255*(1-t)],axis=-1).astype('uint8')
        else:
            low,high=np.percentile(array,[1,99]) if relative else (lo,hi)
            t=np.clip((np.where(valid,array,low)-low)/max(float(high-low),1e-6),0,1)
            colored=np.stack([np.interp(t,np.linspace(0,1,4),palette[:,i]) for i in range(3)],axis=-1).astype('uint8')
        colored[~valid]=0
        return Image.fromarray(colored).resize((width,height))
    rgb_image=Image.fromarray(rgb).resize((width,height))
    sparse=Image.new('RGB',(gt.shape[1],gt.shape[0]));sd=ImageDraw.Draw(sparse)
    for y,x in zip(*np.nonzero(mask)):sd.ellipse((int(x)-2,int(y)-2,int(x)+2,int(y)+2),fill='white')
    sparse=sparse.resize((width,height));truth=color(gt)
    def sheet(items,columns,title):
        result=Image.new('RGB',(columns*width,((len(items)+columns-1)//columns)*tile+54),'white')
        draw=ImageDraw.Draw(result);draw.text((8,5),title,font=font(15),fill='black')
        draw.text((8,29),f'GT/重建共用色标 {lo:.2f}–{hi:.2f} 米；误差蓝=0，红≥{error_limit:g} 米；黑=无效 GT',font=font(12),fill='black')
        for i,(label,img,detail) in enumerate(items):
            xx=(i%columns)*width;yy=54+(i//columns)*tile
            draw.text((xx+5,yy+3),label,font=font(14),fill='black')
            if detail:draw.text((xx+5,yy+24),detail,font=font(11),fill='black')
            result.paste(img,(xx,yy+46))
        return result
    heading=f'{row["scene"]}/{row["frame"]}，随机 {n} 点；模型/GT 均为原分辨率，图中缩放仅用于显示'
    items=[('RGB',rgb_image,''),('绝对深度 GT',truth,''),('共同随机测距点',sparse,'标记放大仅用于显示'),
        ('DA V2 相对逆深度',color(mono,relative=True),'本格使用独立色标，数值不是米')]
    errors=[]
    for method,label in LABELS.items():
        m=metrics[method];detail=f'MAE {m["mae_m"]:.4f} m | AbsRel {m["absrel_pct"]:.3f}%'
        items.append((label,color(predictions[method]),detail))
        errors.append((label,color(np.abs(predictions[method]-gt),error=True),detail))
    folder=OUT/'plots';folder.mkdir(exist_ok=True)
    basename=f'{row["dataset"]}_{row["scene"]}_{n}'
    sheet(items,4,heading).save(folder/f'{basename}_depth.jpg',quality=94)
    sheet(errors,4,heading+'：八项误差').save(folder/f'{basename}_error.jpg',quality=94)
    if n==500 and row['scene'] in ['ai_003_001','Scene20']:
        folder=OUT/'methods';folder.mkdir(exist_ok=True)
        for method,label in LABELS.items():
            m=metrics[method]
            items=[('RGB',rgb_image,''),('随机稀疏深度',sparse,'500 个真实米制测量值'),('绝对深度 GT',truth,''),
                (label,color(predictions[method]),f'MAE {m["mae_m"]:.4f} m | AbsRel {m["absrel_pct"]:.3f}%'),
                ('绝对误差',color(np.abs(predictions[method]-gt),True),'对应同一帧、同一批随机测距点')]
            sheet(items,5,heading+'：'+label).save(folder/f'{method}_{row["dataset"]}_500.jpg',quality=94)


def build():
    with (OUT/'frames.csv').open(encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
    index={(r['scene'],r['frame'],int(r['points']),r['method']):r for r in records}
    all_rows=rows();verified=0
    for path in sorted((OUT/'examples').glob('*.npz')):
        scene,n=path.stem.rsplit('_',1);n=int(n);row=next(r for r in all_rows if r['scene']==scene)
        gt,valid,rgb=load(row)
        with np.load(ROOT/'models/mono'/row['dataset']/scene/f'{row["frame"]}.npz') as z:mono=z['prediction']
        with np.load(path) as z:
            mask=z['mask'];y,x=np.nonzero(mask);values=gt[mask]
            predictions={m:z[m].copy() for m in ['priorda_coarse','priorda_full','cs_dct','priorda_cs']}
        initial=linear_depth(gt.shape,x,y,values);predictions['linear']=initial
        for method in ['global','local','weighted']:predictions[method],_=calibrate(mono,x,y,values,initial,method)
        metrics={}
        for method in LABELS:
            actual=scores(predictions[method],gt,valid,mask,depth_edges(gt,valid))
            saved=index[(scene,row['frame'],n,method)]
            for key in ['mae_m','rmse_m','absrel_pct','delta1_pct','edge_mae_m']:
                assert np.isclose(actual[key],float(saved[key]),rtol=0,atol=1e-12),(scene,n,method,key)
            metrics[method]=actual;verified+=1
        render(row,n,rgb,gt,valid,mask,mono,predictions,metrics)
        print(f'Gallery {scene} {n}: all eight methods verified',flush=True)
    assert verified==192
    write_index()
    (OUT/'gallery_audit.json').write_text(json.dumps(dict(recomputed_representative_scores=verified,
        depth_and_error_sheets=48,individual_method_sheets=16,metrics_unchanged=True),indent=2),encoding='utf-8')


def write_index():
    lines=['# 主要对比项与重建图索引','',
        '**先区分两类实验：重建方法对比固定随机采样；均匀与随机对比固定完整 PriorDA 模型。** 全部使用绝对米制深度，网络均冻结，不训练新模型。',
        '', '## 一、随机采样下的八项重建策略','',
        '共同设置：70 帧、8 场景、100/500/2000 点。有效像素中无放回随机选点，种子 42；同一帧同一点数，各方法使用完全相同的坐标和值。指标只在未测有效位置计算，场景等权。',
        '', '| 对比项 | 输入 | 重建策略 | 室内 500 点图 | 室外 500 点图 |','|---|---|---|---|---|']
    for method,label in LABELS.items():
        inputs,strategy,purpose=DETAILS[method]
        lines.append(f'| {label} | {inputs} | {strategy} | [查看](results/recon/methods/{method}_hypersim_500.jpg) | [查看](results/recon/methods/{method}_vkitti_500.jpg) |')
    lines += ['', '上述单方法图统一从左到右显示：**RGB → 稀疏测距点 → GT → 该方法重建 → 误差**。室内固定 ai_003_001/0000，室外固定 Scene20/00000；两者都是原先指定的代表帧，不按方法表现挑图。',
        '', '完整模型仍是 DA V2 Small 相对逆深度先验＋PriorDA v1.1 ViT-B 精修。尚未切换官方默认 Base，也没有运行 Marigold-DC；不能把它们列成已完成对比。',
        '', '### 各项主要回答什么','']
    for method,label in LABELS.items():
        lines.append(f'- **{label}**（CSV 标识 `{method}`）：{DETAILS[method][2]}')
    lines += ['', '线性与 CS 两项只使用测距。全局、局部和加权三项是基础参照，不再作为主要研究优化方向；它们的方差保护、回退和范围裁剪与官方粗阶段不同，不能把差距全部归因于权重。',
        '', 'PriorDA＋CS 的修正输入来自网络覆盖测距点之前的原始结果；它不等于新网络或 Sparse-Gen 的论文复现。本轮未获得整体提升，负结果保留。',
        '', '### 每个场景、三档点数的八项同屏图','',
        '重建图包含 RGB、GT、共同测距点、相对先验及全部八项；误差图将八项放在统一误差色标下。',
        '', '| 场景 | 100 点 | 500 点 | 2000 点 |','|---|---|---|---|']
    seen=set()
    for row in rows():
        if row['scene'] in seen:continue
        seen.add(row['scene']);cells=[]
        for n in [100,500,2000]:
            base=f'results/recon/plots/{row["dataset"]}_{row["scene"]}_{n}'
            cells.append(f'[重建]({base}_depth.jpg) / [误差]({base}_error.jpg)')
        lines.append('| '+row['scene']+' | '+' | '.join(cells)+' |')
    lines += ['', '[三档点数指标曲线](results/recon/comparison.png) · [500 点八项指标](results/recon/baseline500.png) · [全部数值与原理](results/recon/report.md)',
        '', '## 二、固定完整 PriorDA：均匀网格 vs 随机','',
        '同样 70 帧、三档点数，但模型固定，只改变测距位置。双方都没有测过的相同有效像素才评分，即排除两种测量点的并集。这些分数与上一类实验的评分区域略有差异，不能不加区分地混表。',
        '', '| 场景 | 100 点 | 500 点 | 2000 点 |','|---|---|---|---|']
    seen=set()
    for row in rows():
        if row['scene'] in seen:continue
        seen.add(row['scene'])
        cells=[f'[点位、重建与误差](results/grid_random/plots/{row["dataset"]}_{row["scene"]}_{n}.jpg)' for n in [100,500,2000]]
        lines.append('| '+row['scene']+' | '+' | '.join(cells)+' |')
    lines += ['', '[均匀与随机的指标图](results/grid_random/comparison.png) · [详细报告](results/grid_random/report.md)',
        '', '当前结果：网格的 AbsRel 更低为 2/6 组，MAE 更低为 3/6 组。室内三档 AbsRel 随机更低；室外 500/2000 点网格略低。单一种子与少量场景不构成普遍保证。CS 两项尚未与网格交叉测试。',
        '', '## 三、原四种选点策略','',
        '均匀网格、随机、分区随机、分区随机＋RGB 边缘四种选点的覆盖与最近邻补全对比，保留在 [采样报告](results/sampling/report.md)、[指标图](results/sampling/metrics.png)和[点位图](results/sampling/plots)。这里的最近邻排名不能代替完整网络排名。',
        '', '## 看图时需要知道','',
        '- GT 和各重建图使用相同米制色标；相对单目先验单独显示，其数值不是米。彩色图只是预览，没有修改原始深度。',
        '- 黑色区域是无效 GT 或 VKITTI 远裁剪区域的显示遮罩，不表示所有方法都在那里产生空洞。',
        '- 误差统一按室内 0.5 米、室外 20 米达到红色显示；超过显示上限的真实误差仍完整计入 CSV，没有按图像色标裁剪分数。',
        '- Hypersim 是到光心的欧氏距离，VKITTI 是相机 Z 深度，均为米；它们分开统计。',
        '- 全部原分辨率结果有 70 帧指标；同屏图选择每场景第一帧，共 24 组，不代表只评估了展示帧。',
        '', '原始数据见 [场景总览](data/scenes.jpg)，原理与本周流程见 [WEEKLY_REPORT.md](WEEKLY_REPORT.md)。']
    (ROOT/'COMPARISON.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':build()
