"""Explain measured sampling effects without conflating NN and model rankings."""
import runtime
import csv,json,re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from recon_data import ROOT

OUT=ROOT/'results/grid_random'


def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def main():
    summary=read(OUT/'summary.csv');frames=read(OUT/'frames.csv');scenes=read(OUT/'scenes.csv')
    old=read(ROOT/'results/sampling/summary.csv');run=json.loads((OUT/'run.json').read_text())
    def get(dataset,n,strategy,metric):
        return float(next(r for r in summary if r['split']=='all' and r['dataset']==dataset and int(r['points'])==n and r['method']==strategy)[metric])
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,d in enumerate(['hypersim','vkitti']):
        for j,(metric,label) in enumerate([('mae_m','MAE / 米 ↓'),('absrel_pct','AbsRel / % ↓')]):
            ax=axes[i,j]
            for strategy,title,color in [('grid','均匀网格','#315dad'),('random','随机采样','#d16b4c')]:
                ax.plot(range(3),[get(d,n,strategy,metric) for n in [100,500,2000]],marker='o',label=title,color=color)
            ax.set_xticks(range(3),['100','500','2000']);ax.set_xlabel('测距点数');ax.set_ylabel(label)
            ax.set_title('室内 Hypersim' if d=='hypersim' else '室外 Virtual KITTI 2');ax.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=2)
    fig.suptitle('同一个完整 PriorDA 模型：均匀网格 vs 随机采样\n70 帧、相同点数、相同评分位置；只改变测距位置')
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    wins_rel=sum(get(d,n,'grid','absrel_pct')<get(d,n,'random','absrel_pct') for d in ['hypersim','vkitti'] for n in [100,500,2000])
    wins_mae=sum(get(d,n,'grid','mae_m')<get(d,n,'random','mae_m') for d in ['hypersim','vkitti'] for n in [100,500,2000])
    lines=['# 均匀网格和随机采样：完整 PriorDA 重建对比','',
        '**只改变采样位置，保持现有完整预训练模型、RGB、单目预测、点数与处理方式相同。** 没有训练或调参，也没有改手写拟合规则。',
        '', f'共 70 帧、8 场景、100/500/2000 点、2 种采样，420 条重建评估。均匀网格在六个“数据集×点数”汇总中，AbsRel 更低 {wins_rel}/6，MAE 更低 {wins_mae}/6。该计数是当前小样本的描述，不是普遍保证。',
        '', '![采样与完整模型](comparison.png)',
        '', '## 实测结果','',
        '| 数据 | 点数 | 网格 MAE m↓ | 随机 MAE m↓ | 网格 AbsRel %↓ | 随机 AbsRel %↓ | 网格相对随机 AbsRel 变化 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for d in ['hypersim','vkitti']:
        for n in [100,500,2000]:
            gm,rm=[get(d,n,s,'mae_m') for s in ['grid','random']]
            gr,rr=[get(d,n,s,'absrel_pct') for s in ['grid','random']]
            lines.append(f'| {d} | {n} | {gm:.4f} | {rm:.4f} | {gr:.4f} | {rr:.4f} | {(gr/rr-1)*100:+.2f}% |')
    lines += ['', '负数表示均匀网格更好，正数表示随机更好。先平均每个场景内的帧，再在同一数据集内给场景相同权重；室内外不混合。',
        '', '## 逐场景的 500 点结果','',
        '| 场景 | 网格 AbsRel % | 随机 AbsRel % | 网格相对变化 |','|---|---:|---:|---:|']
    for scene in sorted({r['scene'] for r in scenes}):
        values={r['method']:float(r['absrel_pct']) for r in scenes if r['scene']==scene and r['points']=='500'}
        lines.append(f'| {scene} | {values["grid"]:.4f} | {values["random"]:.4f} | {(values["grid"]/values["random"]-1)*100:+.2f}% |')
    lines += ['', '## 与之前最近邻实验的关系','',
        '之前用最近邻补全，均匀网格在室内三档点数、室外 500/2000 点时 MAE 都低于随机；室外 100 点则随机更低。那项实验评价的是附近测量值的直接传播，不能代替完整模型实验。',
        '', '| 数据，500 点 | 网格最近邻 MAE m | 随机最近邻 MAE m | 网格相对变化 |','|---|---:|---:|---:|']
    for d in ['hypersim','vkitti']:
        values={r['strategy']:float(r['nn_mae_m']) for r in old if r['dataset']==d and r['points']=='500'}
        lines.append(f'| {d} | {values["grid"]:.4f} | {values["random"]:.4f} | {(values["grid"]/values["random"]-1)*100:+.2f}% |')
    lines += ['', '网格的直接优势是空间覆盖更均衡，随机可能有点扎堆或留下较大空白；但边界、小物体、遮挡和模型对输入分布的适应都会影响最终结果。因此采样优劣需要和重建器一起检验。',
        '', '## 怎样保证比较公平','',
        '- 沿用已经保存的 grid 和 random 稀疏图，坐标、测量值和总点数不修改。grid 是分成恰好 N 个小格后取中心附近有效像素；无效空格按原规则补点，因此是近似网格，不是严格固定间隔。',
        '- 随机为有效像素中无放回均匀抽样，种子 42。网格与随机使用同一有效区域；VKITTI 65535 远裁剪值排除。有效区域已知是当前合成数据协议，真实传感器不一定提前知道它。',
        '- 两者共用相同 DA V2 Small 原生分辨率预测，以及官方 PriorDA v1.1 ViT-B 精修权重。只替换测距坐标和值，官方拟合和细化保持不变。',
        '- 每个案例使用相同的官方微扰种子。实验时随机原始输出复用已核验的主重建缓存，网格单独推理；inputs.csv 保留输入及原始输出哈希。清理后重跑会自动重新推理缺失输出。',
        '- 评价位置固定为：有效 GT 中，去掉两种采样点的并集。因此每个被评分像素对两种方法都没有直接测量，两种结果评分像素完全相同。',
        '- 主指标只在上述共同未测区域计算；各自已测值恢复后，另行核对测量一致性。不能把另一种策略测过的位置当成本方法的输入。',
        '- 因为这里多排除了另一种采样的点，随机分数与旧报告最后几位可能不同。旧的 CS 和六项对照文件没有覆盖。',
        '', '## 结论范围','',
        '这次回答的是“同一个完整 PriorDA 下，现有均匀网格和随机点位哪个更好”。尚未把全部四种采样与所有重建器交叉测试；尤其不能把这里的排名直接当成 DCT 压缩感知的排名。',
        '', '每个随机预算仍只有一组种子 42，场景数量少、同场景帧相关，预训练也可能见过同来源数据。选择网格作为下一步候选可以参考本结果，但不能称已经证明对所有场景、模型或随机种子更好。',
        '', '## 文件与复现','',
        '- frames.csv / scenes.csv / summary.csv：逐帧、逐场景、数据集内场景等权的指标。这里 method 列是采样策略，网络始终相同。',
        '- plots/：每场景每档点数的 RGB、GT、网格点位、随机点位、两种重建和误差，共 24 张。',
        '- inputs.csv：网格输入和原始输出哈希。大体积原始网络输出缓存已清理，重跑默认不保留，需要时使用 --keep-cache。',
        '- examples/：代表帧深度、两种测量 mask 及重建，用于核验共同评分区域。',
        '', '```powershell',"& 'E:/pytorch_CUDA/Scripts/python.exe' scripts/compare_sampling.py",
        'python scripts/sampling_report.py','python scripts/audit.py','```','',
        f'完整运行耗时 {run["seconds"]:.1f} 秒。没有改旧结果、模型权重或采样文件。','']
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Sampling report: grid AbsRel wins {wins_rel}/6, MAE wins {wins_mae}/6')


if __name__=='__main__':main()
