"""Build a Chinese comparison report from verified CSVs. Run from extracted bundle."""
from pathlib import Path
import csv, json, numpy as np

def read(path):
    with open(path,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def value(d,k):
    return json.loads((Path(d)/(k+'.json')).read_text())

def span(row,prefix=''):
    v,lo,hi=[float(row[prefix+key+'_m']) for key in ['mean','min','max']]
    return f'{v:.2f} [{lo:.2f}, {hi:.2f}]'

def loss(x):
    return f'{float(x):.3g}' if x else '—'

cv=read('cross_validation.csv')
ext={(x['case'],x['k'],x['extra_layers_each_side']):x for x in read('extension.csv')}
labels={'i':'仅界面','iu':'加层内点'}
r=read('recheck.csv')
diff=max(abs(float(x['current_m'])-float(x['legacy_m'])) for x in r)
assert len(r)==76 and len(cv)==8 and len(ext)==16
a=value('paper/iu','eval')
control=Path('cpu_check.csv').exists()
influence=read('influence.csv')
primary=[x for x in influence if x['layers']=='0']
assert len(primary)==8 and all(x['largest_index']=='3519' for x in primary)
doc=f"""# GeoINR 1.0 复现实验对照

**全量拟合接近论文。交叉验证未复现原文的均值与范围。** 共完成 74 折，每折 5,000 轮。两个全量模型和全部交叉验证权重都用 PyTorch 1.10.2、PyVista 0.33.2 和作者的测距函数重新评估过，单个模型的平均距离与主实现最多相差 {diff:.6f} 米。

## 表 2 与图 11

全量训练。损失取最后一轮，距离以米计。训练用时为秒/轮，推理为秒。论文使用 RTX 2080 Ti，本次使用 RTX 3090，训练程序包含计算合并和 CUDA Graph，部分实验在同一 GPU 上并行。时间不作为匹配训练效果的依据。

| 模型 | 来源 | 界面损失 | 单元损失 | 加权平滑损失 | 训练距离 | 训练用时 | 网格推理 |
|---|---|---:|---:|---:|---:|---:|---:|
"""
for key in ['i','iu']:
    label=labels[key]
    doc+=('| 仅界面 | 原文 | 0.0122 | — | 0.0046 | 6.7 | 0.2 | 1.4 |\n' if key=='i' else
          '| 加层内点 | 原文 | 0.0119 | 0.0010 | 0.0059 | 6.4 | 0.4 | 1.4 |\n')
    for folder,name in [('paper','主实验'),('grid5000','严格 5,000 点对照')]+([('results','原始 11,320 点')] if key=='iu' else []):
        m={**value(folder+'/'+key,'train'),**value(folder+'/'+key,'eval')}
        lu=f"{m['LU']:.6f}" if key=='iu' else '—'
        doc+=f"| {label} | {name} | {m['LI']:.6f} | {lu} | {m['Lglobal']:.6f} | {m['d_train_m']:.3f} | {m['seconds_epoch']:.4f} | {m['inference_s']:.3f} |\n"
doc+=f"""
主实验按作者网格采样函数传入 5,000，三轴取整后实际为 4,914。严格 5,000 点对照采用 10 × 25 × 20 的均匀采样。层内点原文件比论文多 50 点，重建版依据深层界面位置排除了四口井的 50 个深部记录，保留作者子集的每一条记录。未获得作者完整行号清单，不能确认重建集与原文完全相同。可查看 [排除清单](excluded.csv)。

图 11 的体积相似度为 **{100*a['similarity']:.2f}%**，原文为 **96%**。主实验与 [加拿大地质调查局 Open File 8969](https://doi.org/10.4095/331747) 的有效参考网格共比较 {a['n_compared']:,} 个点，{a['n_same']:,} 个单元标签一致。论文未公开完整比较掩膜和重采样代码。这里在原网格按最近邻对齐，排除参考模型无数据值，数值应视为独立估计。
"""
if Path('volume.json').exists():
    v=value('.','volume')
    doc+=f"""
另按体积加权，将两套网格中每个节点的标签赋给最近邻区域，在两套网格的共同范围内按交叠体积积分。参考模型无数据的区域不参与计算。[体积加权结果](volume.json)为 **{100*v['volume_similarity']:.2f}%**。两次计算使用同一个全量模型。
"""
doc+="""

## 表 2 与附录 C 的测试距离

单位为米。每格列出折均值和 [最小值, 最大值]。主实验沿用作者 README 的零缓冲设置。延伸两列是对同一组已训练权重的敏感性分析，分别在原网格上下各增加 10 层和 20 层，约 200 米和 400 米。两列均保留全部测试点。没有根据各折结果单独选网格。

| 模型 | k | 原文 | 默认网格 | 各延伸 10 层 | 各延伸 20 层 |
|---|---:|---:|---:|---:|---:|
"""
for row in cv:
    c,k=row['case'],row['k']
    doc+=f"| {labels[c]} | {k} | {span(row,'paper_')} | {span(row)} | {span(ext[c,k,'10'])} | {span(ext[c,k,'20'])} |\n"
doc+="""
- 原文表 2 的仅界面两折为 15.6 米，表 C2 写 15.7 米。本表按表 2。作者代码使用随机 KFold，没有公开完整分折索引。本次使用种子 42，两个模型逐折共享相同的界面留出集。每个点在各自的 k 折中恰好测试一次。每折按 7 个界面等权计算。
- 以仅界面五折的第 1 折为例，索引 3519 的观测高程约 404.8 米，预测面在该水平位置约为 693 米，超过默认网格上界 433.3 米。截断后的最近曲面距离达 81.34 公里。这一折的均值从默认的 281.88 米变为延伸 20 层后的 14.42 米。延伸网格能解释极端距离，无法据此确定原文的处理方式。附录 C 描述最近同层约束约 150 公里，本次在所给数据中测得约 264 公里。
- [分折明细](folds.csv)与[旧版程序复算](recheck.csv)可用于逐折核验。另做了[早期脚本两折对照](archive.csv)和[严格 5,000 点两折对照](grid5000.csv)，均未解决默认网格上的偏差。

### 哪些差异可以解释

按原有的分层、分折权重把每个测试点的距离加回组均值，[逐点复核](influence.csv)表明，默认网格上八组中贡献最大的都是第 3519 号点。加层内点的两折中，它对 67.95 米组均值贡献了 53.05 米。所有组都保留该点。

固定这些权重、分折和网格节点，只在上下两端逐层添加等值面时，最近距离只能减小或保持不变。因此统一延伸不超过 10 层时，加层内点两折均值至少为 21.95 米，原文为 13.00 米。统一延伸达到或超过 10 层时，仅界面二十折均值至多为 13.71 米，最大值至多为 17.74 米，原文分别为 21.70 米和 191.40 米。这个结论仅适用于保留原网格的延伸，不能推断其他训练分折下的误差。
"""
if Path('split_match.json').exists():
    assert not value('.','split_match')['exact_matches']
    doc+="""
根据公开子集与全量数据的坐标和标签，[可还原一组留出点](published_split.npz)，共 236 个界面点和 564 个层内点。第 3519 号点在其训练集内。子集大小与 20 折中的一折相容，无法确认属于论文哪次运行。对 4,708 点和原始编号覆盖的 4,712 点两种顺序均检验了种子 0 至 9,999 和另外 8 个常用数值，所有大小相容的折都未精确匹配。检验只比较行号，未根据测试距离筛选种子。
"""
if Path('published.csv').exists():
    public=read('published.csv')
    if public:
        doc+="""
### 公开子集的留出实验

使用作者提供的 4,472 个界面点训练，加层内点组再使用作者的 10,706 个层内点。测试集是全量界面中余下的 236 个点。两组都从同一平面预训练权重开始，每组运行 5,000 轮。这次留出没有将第 3519 号点排除在训练集之外，表中数值只代表一次划分，不能和 20 折均值直接比较。

| 模型 | 设备 | 留出点平均距离（米） |
|---|---|---:|
"""
        for row in public:
            device='RTX 3090' if row['source']=='published' else 'CPU 续训'
            doc+=f"| {labels[row['case']]} | {device} | {float(row['d_test_m']):.3f} |\n"
        doc+="\n[公开子集结果](published.csv)。CPU 仅界面组前 1,600 轮为单线程，恢复检查点后为六线程。GPU 组独立训练。\n"
if Path('buffer_cv.csv').exists():
    enlarged=read('buffer_cv.csv')
    if enlarged:
        doc+=f"""
### 训练与推理同时扩大范围

按三个坐标轴各自跨度的 5% 向每端延伸，使用作者的网格函数重新取样全局平滑约束。5% 是本次对照设置，论文没有指定这个比例。归一化仍按原观测范围计算。训练、测试索引均与主实验逐行核对。下表纳入已完成全部折的 {len(enlarged)} 组，距离单位为米。

| 模型 | k | 原文 | 默认网格 | 统一扩大 5% |
|---|---:|---:|---:|---:|
"""
        for row in enlarged:
            c,k=row['case'],row['k']
            original=next(x for x in cv if x['case']==c and x['k']==k)
            doc+=f"| {labels[c]} | {k} | {span(row,'paper_')} | {span(original)} | {span(row)} |\n"
        doc+="\n[扩大范围的全量拟合](buffer_full.csv) · [逐折明细](buffer_folds.csv) · [均值和范围](buffer_cv.csv)\n"
        replicated=read('seed0_cv.csv') if Path('seed0_cv.csv').is_file() else []
        if replicated:
            doc+="""
在同一范围内改用种子 0 生成随机分折，检验分折对重复训练的影响。下表纳入已完成全部折的组，单位为米。

| 模型 | k | 原文 | 种子 42 | 种子 0 |
|---|---:|---:|---:|---:|
"""
            for row in replicated:
                c,k=row['case'],row['k']
                matched=next((x for x in enlarged if x['case']==c and x['k']==k),None)
                if matched is not None:
                    doc+=f"| {labels[c]} | {k} | {span(row,'paper_')} | {span(matched)} | {span(row)} |\n"
            doc+="\n[种子 0 逐折明细](seed0_folds.csv) · [均值和范围](seed0_cv.csv)\n"
        if len(enlarged)==8 and Path('cv_dominant.csv').exists():
            breakdown={(r['source'],r['case'],r['k']):r for r in read('cv_dominant.csv')}
            unit=breakdown['buffer05','iu','20']
            interface=breakdown['buffer05','i','20']
            doc+=f"""
扩大范围后，两种模型在二十折中仍由第 3519 号点所在的折达到最大均值。该点的最近曲面距离在仅界面模型中为 {float(interface['distance_3519_m'])/1000:.2f} 公里，在加层内点模型中为 {float(unit['distance_3519_m'])/1000:.2f} 公里。后者对二十折组均值贡献 {float(unit['mean_contribution_3519_m']):.2f} 米。种子 0 的四组也均由该点所在的折达到最大均值。逐点贡献按原文距离指标的分层与分折权重计算。[最大误差折的逐点核对](cv_dominant.csv)
"""
if Path('topography_cv.csv').exists():
    clipped=read('topography_cv.csv')
    assert len(clipped)==8 and len(enlarged)==8
    doc+="""
### 用公开参考模型的地表裁切

对 5% 范围训练的同一批权重重新生成等值面。水平方向采用原始网格的范围和间距，垂直方向在保持原节点的基础上延伸到参考地表最高点。以公开 Gocad 网格中各列最高的有效地层点近似地表，先用最近有效列填充参考网格缺测列，再双线性插值进行裁切。使用同一批测试点与训练集等值面值，复算全部 74 折。距离以米计。

| 模型 | k | 原文 | 5% 范围直接测距 | 按参考地表裁切 |
|---|---:|---:|---:|---:|
"""
    for current in clipped:
        case,k=current['case'],current['k']
        prior=next(x for x in enlarged if x['case']==case and x['k']==k)
        doc+=f"| {labels[case]} | {k} | {span(prior,'paper_')} | {span(prior)} | {span(current)} |\n"
    doc+="\n本次复算中，八组的平均距离都高于直接测距，地表裁切没有解释论文与复现实验之间的差距。[参考地表裁切结果](topography_cv.csv)\n"
if Path('historical_cv.csv').exists():
    legacy_rows=[r for r in read('historical_cv.csv') if r['source'] in
                 ('legacy_graph','upstream/default','upstream/buffer05')]
    if legacy_rows:
        old_labels={'legacy_graph':'5% 范围，合并计算','upstream/default':'默认范围，分开反传',
                    'upstream/buffer05':'5% 范围，分开反传'}
        doc+="""
### 旧版 PyTorch 的两折对照

训练使用 PyTorch 1.10.2 和 CUDA 11.3。原作者脚本将数据约束和平滑约束分别反向传播，再更新参数。本轮同时采用该顺序和合并计算的版本，并使用相同的种子 42 分折索引与平面预训练权重。距离以米计。

| 模型 | 设置 | 原文 | 测试距离 |
|---|---|---:|---:|
"""
        for row in legacy_rows:
            case=row['case']
            ref=next(x for x in cv if x['case']==case and x['k']=='2')
            doc+=f"| {labels[case]} | {old_labels[row['source']]} | {span(ref,'paper_')} | {span(row)} |\n"
        doc+="\n[旧版训练结果](historical_cv.csv)\n"
    unit_check=[r for r in read('historical_cv.csv') if r['source']=='full_units_buffer05']
    if unit_check:
        doc+=f"""
### 层内点文件版本对照

保留种子 42 的界面分折与重建版已有层内点的分折，将多出的 50 条分别加入两个测试折，各 25 条。使用 RTX 3090 与三轴 5% 范围，11,320 点版本的两折距离为 **{span(unit_check[0])} 米**，11,270 点重建版为 **{span(next(x for x in enlarged if x['case']=='iu' and x['k']=='2'))} 米**。原文为 13.0 米，范围 12.8 至 13.1 米。
"""
    exact=[r for r in read('historical_cv.csv') if r['source']=='buffer05_5000']
    if exact:
        doc+="""
### 扩大范围后使用严格 5,000 个平滑点

保留三轴 5% 的范围、种子 42 的分折与推理体素间距，平滑约束改用严格 5,000 点的均匀格网。距离以米计。

| 模型 | 原文两折 | 作者函数实际 4,914 点 | 严格 5,000 点 |
|---|---:|---:|---:|
"""
        for row in exact:
            case=row['case']
            prior=next(x for x in enlarged if x['case']==case and x['k']=='2')
            doc+=f"| {labels[case]} | {span(prior,'paper_')} | {span(prior)} | {span(row)} |\n"
doc+="""

## 表 3

每组均为 6 个界面点和 352 个层内点。有产状组增加 23 个方向观测。均训练至第 2,000 轮。主实验与旧版对照使用同一组权重初始化。旧版环境的 CUDA 为 11.3，论文列出 10.2。

| 约束 | 来源 | 界面损失 | 单元损失 | 产状损失 | 秒/轮 |
|---|---|---:|---:|---:|---:|
"""
for flag,label in [(0,'无产状'),(1,'有产状')]:
    doc+=('| 无产状 | 原文 | 2.0e-7 | 3.4e-5 | — | 0.028 |\n' if not flag else
          '| 有产状 | 原文 | 4.8e-7 | 7.1e-5 | 4.2e-4 | 0.061 |\n')
    for tag,source in [('base','主实验'),('legacy','旧版环境')]:
        t=value(f'results/cbaf_6_{flag}_{tag}','metrics')
        doc+=f"| {label} | {source} | {loss(t['LI'])} | {loss(t['LU'])} | {loss(t.get('LO'))} | {t['seconds_epoch']:.4f} |\n"
    if control:
        for bits in (32,64):
            t=value(f'cpu_check/normal{flag}_loss{bits}','metrics')
            doc+=f"| {label} | CPU 标量 {bits} 位 | {loss(t['LI'])} | {loss(t['LU'])} | {loss(t.get('LO'))} | {t['seconds_epoch']:.4f} |\n"
    if Path('cpu_legacy.csv').is_file():
        t=value(f'cpu_legacy/normal{flag}_loss32','metrics')
        doc+=f"| {label} | CPU 旧版 32 位 | {loss(t['LI'])} | {loss(t['LU'])} | {loss(t.get('LO'))} | {t['seconds_epoch']:.4f} |\n"
if Path('cpu_legacy.csv').is_file():
    doc+="""
另在 PyTorch 1.10.2、Python 3.8 环境中各做一次 [CPU 旧版训练](cpu_legacy.csv)，使用相同的输入、预训练参数及优化器设置。服务器限制为半个 CPU 核，部分时间与试运行共享算力。
"""
if Path('legacy_threads.csv').is_file() and len(read('legacy_threads.csv'))==14:
    doc+="""
服务器重启后，使用同一旧版环境，对 2 至 8 个 CPU 线程逐一重新训练无产状和有产状两组。每次均训练至第 2,000 轮。[所有线程对照](legacy_threads.csv)按同一线程数成对列出。

| 线程数 | 无产状界面损失 | 无产状单元损失 | 有产状界面损失 | 有产状单元损失 | 有产状方向损失 |
|---:|---:|---:|---:|---:|---:|
| 原文 | 2.0e-7 | 3.4e-5 | 4.8e-7 | 7.1e-5 | 4.2e-4 |
"""
    for n in range(2,9):
        t,u=[x for x in read('legacy_threads.csv') if int(x['threads'])==n]
        doc+=f"| {n} | {loss(t['LI'])} | {loss(t['LU'])} | {loss(u['LI'])} | {loss(u['LU'])} | {loss(u['LO'])} |\n"
if control:
    terminal={(row['normal'],row['evaluation_bits']):row for row in read('terminal.csv') if row['model']=='base'}
    doc+=f"""
四组 [CPU 对照](cpu_check.csv)在原服务器完成。网络参数和输入均为 32 位，64 位对照仅将网络输出的标量转成双精度后计算损失，空间梯度仍通过原网络计算。两种精度均使用同一预训练权重和 2,000 轮余弦学习率计划。

另在最后一次更新后保持权重不变，[复算了 12 个模型的损失](terminal.csv)。主实验无产状模型用单精度和双精度分别得到界面损失 {loss(terminal['0','32']['LI'])} 和 {loss(terminal['0','64']['LI'])}，有产状模型分别得到 {loss(terminal['1','32']['LI'])} 和 {loss(terminal['1','64']['LI'])}。单独提高评估精度没有消除差异。复算值未替换最后一轮训练损失。
"""
doc+="""
界面损失与原文同为 10⁻⁷ 量级，主实验无产状组约高 69%，有产状组约高 25%。[不同数值实现的记录](cbaf_variants.csv)保留全部末轮结果。原文附录 D 还绘制了 16、26 和 45 点训练曲线，本次也保存了对应训练记录，原文没有给出这三组的数值目标。

[完整复现说明](../README.md) · [主实验对照 CSV](comparison.csv) · [交叉验证 CSV](cross_validation.csv) · [网格敏感性 CSV](extension.csv)
"""
Path('RESULTS.md').write_text(doc,encoding='utf-8')
