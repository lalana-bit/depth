"""Report actual CS experiments and their relationship to published work."""
import runtime
import csv,json
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from recon_data import ROOT

OUT=ROOT/'results/recon'
from gallery import LABELS
FOCUS=['cs_dct','priorda_full','priorda_cs']
COLORS={'cs_dct':'#bd8734','priorda_full':'#249768','priorda_cs':'#315dad'}


def read(name):
    with (OUT/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def agg(records,dataset,count,method,metric,scope='all'):
    grouped=defaultdict(list)
    for r in records:
        if r['dataset']!=dataset or int(r['points'])!=count or r['method']!=method:continue
        if scope=='nondev' and r['split']=='dev':continue
        if scope=='test' and r['split']!='test':continue
        grouped[r['scene']].append(float(r[metric]))
    return float(np.mean([np.mean(v) for v in grouped.values()]))


def main(render_gallery=True):
    records=read('frames.csv');run=json.loads((OUT/'run.json').read_text());selection=run['selection']
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
    for i,dataset in enumerate(['hypersim','vkitti']):
        for j,(metric,label) in enumerate([('mae_m','MAE / 米 ↓'),('absrel_pct','AbsRel / % ↓')]):
            ax=axes[i,j]
            for method in FOCUS:
                ax.plot(range(3),[agg(records,dataset,n,method,metric) for n in [100,500,2000]],
                    marker='o',color=COLORS[method],label=LABELS[method])
            ax.set_xticks(range(3),['100','500','2000']);ax.set_xlabel('测距点数');ax.set_ylabel(label+'（对数坐标）')
            ax.set_yscale('log');ax.grid(alpha=.25);ax.set_title('室内 Hypersim' if i==0 else '室外 Virtual KITTI 2')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=3)
    fig.suptitle('压缩感知重建对比：纯稀疏恢复、现成完整模型、模型＋稀疏误差修正\n70 张图、同一份测距点、原分辨率评分；没有训练网络',fontsize=13)
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(16,5.5),layout='constrained')
    for ax,dataset in zip(axes,['hypersim','vkitti']):
        values=[agg(records,dataset,500,m,'absrel_pct') for m in LABELS]
        bars=ax.bar(range(8),values,color=['#9399a2']*6+[COLORS['cs_dct'],COLORS['priorda_cs']])
        ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=8)
        ax.set_xticks(range(8),list(LABELS.values()),rotation=30,ha='right',fontsize=8)
        ax.set_ylabel('AbsRel / % ↓');ax.grid(axis='y',alpha=.2)
        ax.set_title(('室内' if dataset=='hypersim' else '室外')+'，500 点，场景等权')
    fig.suptitle('原六项＋两项压缩感知：不能将传统稀疏恢复直接等同于学习先验')
    fig.savefig(OUT/'baseline500.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for ax,dataset in zip(axes,['hypersim','vkitti']):
        changes=[(agg(records,dataset,n,'priorda_cs','absrel_pct')/agg(records,dataset,n,'priorda_full','absrel_pct')-1)*100 for n in [100,500,2000]]
        bars=ax.bar(range(3),changes,color=['#315dad' if v<0 else '#b9634d' for v in changes])
        ax.bar_label(bars,fmt='%+.2f%%',padding=3);ax.set_xticks(range(3),['100','500','2000'])
        ax.axhline(0,color='black',linewidth=.8);ax.set_xlabel('测距点数');ax.set_ylabel('相对 PriorDA 的 AbsRel 变化 / %')
        ax.set_title('室内' if dataset=='hypersim' else '室外');ax.grid(axis='y',alpha=.2)
    fig.suptitle('误差修正是否有效：负数表示改善，正数表示变差')
    fig.savefig(OUT/'changes.png',dpi=160);plt.close(fig)

    if render_gallery:
        from gallery import build
        build()

    wins=0;wins_nondev=0
    for dataset in ['hypersim','vkitti']:
        for n in [100,500,2000]:
            wins+=agg(records,dataset,n,'priorda_cs','absrel_pct')<agg(records,dataset,n,'priorda_full','absrel_pct')
            wins_nondev+=agg(records,dataset,n,'priorda_cs','absrel_pct','nondev')<agg(records,dataset,n,'priorda_full','absrel_pct','nondev')
    lines=['# 压缩感知与现成模型先验：深度重建实验','',
        '本轮围绕完整深度重建，在已经跑通的官方 PriorDA 完整模型上，加入经典压缩感知参考和压缩感知误差修正。继续使用现有预训练网络与成熟求解器，不训练新模型，不扩展手写局部拟合保护。',
        '',f'已完成 70 张图、8 场景、100/500/2000 三档点数。原四项自写基础对照复用 840 条记录；官方粗/细重新推理或复用同输入原始输出缓存 420 条；新增两项压缩感知 420 条，形成 1680 条同协议对比。',
        '', '核验原六项全部 1260 条主误差指标，与此前结果逐项一致；旧文件保持不变。新增项和完整模型使用同一份原始网络输出进行配对比较。',
        '', '![压缩感知与模型先验](results/recon/comparison.png)',
        '', '## 1. 本轮增加了什么','',
        '| 方法 | 实际使用的已有工具 | 作用 |','|---|---|---|',
        '| 经典压缩感知（DCT） | PyLops FISTA＋正交 DCT | 从测距点恢复整张深度，是传统稀疏恢复参考 |',
        '| PriorDA 完整模型 | 原有 DA V2 Small 缓存＋官方 v1.1 ViT-B 精修权重 | 已有模型基线，不训练、不改权重 |',
        '| PriorDA＋压缩感知修正 | 相同完整 PriorDA＋相同 FISTA 求解器 | 保留模型结构，只对模型未解释的测距误差做稀疏恢复 |',
        '', '当前继续固定 Small，便于把变化归因于新增压缩感知步骤。本轮没有切换到官方默认 Base；Base 基线仍属于后续工作，不能写成已经完成。',
        '', '## 2. 压缩感知是什么意思','',
        '已知少量位置的深度，却需要恢复整张图，这是一个信息不足的问题。压缩感知增加一个假设：完整信号在某种表示下，可以由较少的非零系数近似描述。已测值负责限制答案，这个稀疏假设负责从许多可能答案中选择一个。',
        '', 'DCT 可以把图像拆成不同频率的成分。这里用 L1 惩罚鼓励较少的 DCT 系数。它是经典稀疏恢复模型，深度边界不一定满足这种假设，因此是否有效由实测判断。',
        '', '令 A 表示“取出已测像素”，Ψ 表示“把 DCT 系数还原为图像”，y 是米制测量。经典项求解：','',
        r'\[\min_\alpha \tfrac12\|A\Psi\alpha-y\|_2^2+\lambda\|\alpha\|_1\]',
        '', '实际先将 y 除以已测深度中位数以统一尺度，重建后乘回，GT 不归一化。A 只是坐标索引，Ψ 使用快速变换，不生成几千亿元素的大矩阵。',
        '', '## 3. 怎样接在现有 PriorDA 上','',
        '完整 PriorDA 先输出 D₀。我们保留这张图作为现成先验，设最终结果 D=D₀+r，只需要恢复误差 r。',
        '', '在已测位置，误差可以直接算出：b=y−AD₀。于是用同一个稀疏求解器恢复误差系数：','',
        r'\[\min_\alpha\tfrac12\|A\Psi\alpha-(y-AD_0)\|_2^2+\lambda\|\alpha\|_1,\qquad D=D_0+\Psi\alpha\]',
        '', '步骤是：RGB＋稀疏深度 → 原有完整 PriorDA → 原始米制结果 D₀ → 计算测距位置误差 → FISTA 恢复误差图 → 加回 D₀ → 非负处理和已测值恢复。',
        '', '**必须使用恢复已测值之前的原始模型输出。** 如果先把测距值写回 D₀，b 就会变成零，求解器返回零修正，不能据此声称做了有效的压缩感知重建。缓存保留了未覆盖的 fine 数组，输入误差大小单独记录。',
        '', '这一做法是标准变换域稀疏恢复与现成模型的组合实验，不是把 PriorDA 改成了 CSGM，也不是 Sparse-Gen 原论文的复现。',
        '', '## 4. 求解器与参数','',
        '使用未修改的 PyLops 2.6.0 FISTA。步长为 1：A 选择互不重复的像素、Ψ 为正交变换，因此 AΨ 的算子范数为 1。零系数初始化，正式实验固定 200 轮，不等同于证明收敛到精确最优解。',
        '', '实现核对了 PyLops 2.6.0 的软阈值约定：它使用 eps/2，因此传入 eps=2λ，使实际迭代对应上面的目标。我们独立计算目标值和近端梯度残差，不直接把库返回的另一种 cost 约定混用。已用具有解析解的完整采样例子验证。',
        '', f'λ=比例×max|ΨᵀAᵀb|。比例候选为 0.001、0.01、0.1；只在固定开发场景 ai_002_001、Scene02 的各前两帧选取，共 4 帧×3 档点数。目标为未测有效像素 AbsRel 的平均对数。经典项选 {selection["settings"]["cs_dct"]:g}，误差修正选 {selection["settings"]["priorda_cs"]:g}，随后固定。',
        '', '开发选参为 CPU SciPy，正式求解为 CUDA CuPy；在随机小问题上核对了两种后端的结果和目标值一致性。CUDA 依赖仅安装在工作区 .deps，复用 E:/pytorch_CUDA 的现有 DLL，未修改该环境。',
        '', '## 5. 实际结果：500 个随机测距点','',
        '两数据集分别统计，先平均每个场景内的帧，再给场景同等权重。GT 有效且未采样的位置才参与主评分。',
        '', '| 方法 | 室内 MAE m↓ | 室内 AbsRel %↓ | 室外 MAE m↓ | 室外 AbsRel %↓ |','|---|---:|---:|---:|---:|']
    for m in LABELS:
        vals=[agg(records,d,500,m,k) for d in ['hypersim','vkitti'] for k in ['mae_m','absrel_pct']]
        lines.append(f'| {LABELS[m]} | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    indoor_base=agg(records,'hypersim',500,'priorda_full','absrel_pct');indoor_new=agg(records,'hypersim',500,'priorda_cs','absrel_pct')
    outdoor_base=agg(records,'vkitti',500,'priorda_full','absrel_pct');outdoor_new=agg(records,'vkitti',500,'priorda_cs','absrel_pct')
    lines += ['', '**本轮结论：两个压缩感知对比项已完成，但未获得整体精度收益。**',
        '', f'500 点时，室内 AbsRel 从 {indoor_base:.4f}% 变为 {indoor_new:.4f}%，室外从 {outdoor_base:.4f}% 变为 {outdoor_new:.4f}%。目前不建议把这项 DCT 误差修正作为默认改进模块；完整 PriorDA 仍作为主要模型基线。',
        '', '一种可能解释是：网络已经融合测距信息，剩余误差未必适合按 DCT 稀疏模型传播。已测点拟合得更好，并不保证未测区域更准。这是待进一步验证的解释，实验没有证明所有压缩感知或生成先验方法都无效。']
    lines += ['', '![500 点完整对照](results/recon/baseline500.png)',
        '', '## 6. 压缩感知是否给现有完整模型带来增益','',
        '| 数据 | 点数 | PriorDA AbsRel % | 加 CS 后 AbsRel % | 相对变化 | 排除开发场景后的变化 |','|---|---:|---:|---:|---:|---:|']
    for d in ['hypersim','vkitti']:
        for n in [100,500,2000]:
            base=agg(records,d,n,'priorda_full','absrel_pct');new=agg(records,d,n,'priorda_cs','absrel_pct')
            base_nd=agg(records,d,n,'priorda_full','absrel_pct','nondev');new_nd=agg(records,d,n,'priorda_cs','absrel_pct','nondev')
            lines.append(f'| {d} | {n} | {base:.4f} | {new:.4f} | {(new/base-1)*100:+.2f}% | {(new_nd/base_nd-1)*100:+.2f}% |')
    lines += ['', f'六个数据集×点数组合中，加入 CS 后 AbsRel 改善 {wins}/6；排除开发场景后改善 {wins_nondev}/6。负数表示改善，正数表示变差。它是描述性实验，不是显著性结论。',
        '', '![相对完整模型的变化](results/recon/changes.png)',
        '', '## 7. 不能仅看已测点是否吻合','',
        '所有方法最终都恢复已测深度，但主指标排除这些点。因此误差下降必须来自对未测位置的改善。原始模型与测量的差、CS 优化后的测量残差、最终已测点误差是三个不同量。',
        '', '| 数据 | 点数 | 原模型已测点 MAE m | CS 后覆盖前已测点 MAE m | 修正图 RMS m |',
        '|---|---:|---:|---:|---:|']
    for d in ['hypersim','vkitti']:
        for n in [100,500,2000]:
            vals=[agg(records,d,n,'priorda_cs',k) for k in ['input_measurement_residual_mae_m','raw_observed_mae_m','correction_rms_m']]
            lines.append(f'| {d} | {n} | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    lines += ['', '## 8. 计算预算与求解精度','',
        '近端梯度相对残差用于检查离稀疏优化的驻点还有多远；它不是深度误差或置信概率。预算固定时，传统 CS 从零开始，模型项已有很强先验，不能把全部差距概括成压缩感知原理失效。',
        '', '| 数据 | 点数 | 经典 CS 残差指标 | 误差修正残差指标 | 经典 CS 含预处理 s | 模型＋CS 含单目 s |',
        '|---|---:|---:|---:|---:|---:|']
    for d in ['hypersim','vkitti']:
        for n in [100,500,2000]:
            vals=[agg(records,d,n,m,'prox_gradient_relative_norm') for m in ['cs_dct','priorda_cs']]
            vals += [agg(records,d,n,m,'seconds_with_mono') for m in ['cs_dct','priorda_cs']]
            lines.append(f'| {d} | {n} | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    convergence=OUT/'convergence.json'
    if convergence.exists():
        lines += ['', '另在两张开发帧、500 点上对比 200 与 800 轮，不改主表参数：','',
            '| 场景 | 方法 | 轮数 | AbsRel % | 目标值 | 近端梯度相对残差 |','|---|---|---:|---:|---:|---:|']
        for r in json.loads(convergence.read_text())['records']:
            lines.append(f'| {r["scene"]} | {LABELS[r["method"]]} | {r["iterations"]} | {r["absrel_pct"]:.4f} | {r["objective_final"]:.6f} | {r["prox_gradient_relative_norm"]:.6f} |')
        lines += ['', '更多迭代改善优化目标不保证改善 GT 误差。该表帮助区分迭代不足和稀疏表示假设不匹配，不能把 200 轮结果称作无限计算下的最优表现。']
    lines += ['', '## 9. 已有论文怎样接到这项工作上','',
        'Ma 等的 Sparse Depth Sensing 直接研究点测距下的深度恢复；CSGM 研究以生成模型替代固定稀疏先验；Sparse-Gen 允许生成模型结果之外的稀疏偏差；Marigold-DC 利用现成深度扩散先验和测距引导完成重建。四篇原文与来源记录已放入 references/cs。',
        '', '详细区分与复用状态见 [相关工作说明](references/cs/README.md)。本轮没有运行 Ma 的 MATLAB 方法、CSGM、Sparse-Gen 或 Marigold-DC，不能把它们列入实测表。',
        '', '参考：[CSGM，ICML 2017](https://proceedings.mlr.press/v70/bora17a.html)、[Sparse-Gen，ICML 2018](https://proceedings.mlr.press/v80/dhar18a.html)、[Sparse Depth Sensing](https://arxiv.org/abs/1703.01398)、[Marigold-DC，ICCV 2025](https://openaccess.thecvf.com/content/ICCV2025/html/Viola_Marigold-DC_Zero-Shot_Monocular_Depth_Completion_with_Guided_Diffusion_ICCV_2025_paper.html)。',
        '', '## 10. 结论的边界','',
        '- 本轮是完整预训练模型＋标准 CS 的实际组合验证，不是新的网络，也不宣称创新性或论文成绩复现。',
        '- A 是像素选择，不是随机高斯投影；不能把 CSGM 等论文的采样复杂度保证直接套到本实验。',
        '- DCT 稀疏误差是假设，不是已知事实；阴影、遮挡、深度断层和模型结构误差可能使它不适用。若结果变差，保留该结果，不能只展示有利场景。',
        '- 正式预算为 200 轮；经典 CS 是一种表示和求解预算下的参考，不能代表所有压缩感知算法。',
        '- 现有数据仍仅 8 场景、种子 42，未测场景已有历史结果；不是严格盲测或统计显著性验证。',
        '- Hypersim 保留米制光心距离，VKITTI 保留米制 Z 深度，分开统计。预训练数据来源可能重叠，不称严格零样本。',
        '- 先验仍为 Small＋官方 v1.1 ViT-B，未切换默认 Base，未修改官方源代码和权重。',
        '', '## 11. 全部方法与预算的指标','',
        '| 数据 | 点数 | 方法 | MAE m↓ | RMSE m↓ | AbsRel %↓ | δ1 %↑ | 边界 MAE m↓ |','|---|---:|---|---:|---:|---:|---:|---:|']
    for d in ['hypersim','vkitti']:
        for n in [100,500,2000]:
            for m in LABELS:
                vals=[agg(records,d,n,m,k) for k in ['mae_m','rmse_m','absrel_pct','delta1_pct','edge_mae_m']]
                lines.append(f'| {d} | {n} | {LABELS[m]} | '+' | '.join(f'{v:.4f}' for v in vals)+' |')
    lines += ['', '## 12. 文件与复现','',
        '```powershell',"& 'E:/pytorch_CUDA/Scripts/python.exe' scripts/reconstruct.py --pilot  # 仅开发选参，覆盖参数文件",
        "& 'E:/pytorch_CUDA/Scripts/python.exe' scripts/reconstruct.py          # 固定参数，完整 70 帧",
        "& 'E:/pytorch_CUDA/Scripts/python.exe' scripts/reconstruct.py --convergence # 可选预算检查",
        'python scripts/report.py         # 图表、报告和根目录周报',
        'python scripts/audit.py          # 核对评估一致性和来源',
        "& 'E:/pytorch_CUDA/Scripts/python.exe' -m unittest discover -s tests",'```','',
        '核心为 scripts/cs_core.py，使用现成 PyLops 求解器；scripts/reconstruct.py 负责固定输入、模型推理和评估。模型与原六项指标 reference.csv 保留，已移除退出主线的实验。',
        '', 'results/recon 下：frames.csv / scenes.csv / summary.csv 为八项结果；selection.json / pilot.csv 为开发选参；run.json 为配置；inputs.csv 保留输入及原始输出哈希；examples 保留 24 份代表数组；plots 为 48 张八项重建/误差图，methods 为 16 张单方法与 GT 的对照图。大体积网络输出缓存已清理，重跑默认不保留，必要时使用 --keep-cache。',
        '', '图中统一使用中文方法名，每项策略和图片入口见 [主要对比与重建图索引](COMPARISON.md)。预览颜色只用于显示，不改变米制数组。',
        '', f'本轮正式运行耗时 {run["seconds"]:.1f} 秒。CS 时间包含算子和数据准备；模型＋CS 计入完整粗/细阶段与单目时间。GPU 预热、缓存、两个运行阶段的系统状态不同，耗时仅作本机参考。','']
    report='\n'.join(lines)
    (ROOT/'WEEKLY_REPORT.md').write_text(report,encoding='utf-8')
    local=report
    for name in ['comparison.png','baseline500.png','changes.png']:
        local=local.replace(f'(results/recon/{name})',f'({name})')
    local=local.replace('(references/cs/README.md)','(../../references/cs/README.md)').replace('(COMPARISON.md)','(../../COMPARISON.md)')
    (OUT/'report.md').write_text(local,encoding='utf-8')
    print(f'CS report generated: overall AbsRel improvements {wins}/6, nondev {wins_nondev}/6.')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--skip-gallery',action='store_true');args=parser.parse_args()
    main(render_gallery=not args.skip_gallery)
