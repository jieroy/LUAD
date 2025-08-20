# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
import gseapy as gp
from scipy.stats import mannwhitneyu
import matplotlib.pyplot as plt
import seaborn as sns

def _to_clean_numeric(arr_like):
    """将任意数组/Series安全转换为纯float数组，剔除非数值与无穷大。"""
    s = pd.Series(arr_like).copy()
    s = pd.to_numeric(s, errors='coerce')          # 非数值→NaN（比如'NA'/'', 'abc'）
    s = s.replace([np.inf, -np.inf], np.nan)       # 去掉inf/-inf
    s = s.dropna()
    return s.astype(float).values                  # 1D float ndarray

def safe_mwu(x_raw, y_raw, alternative='two-sided', min_n_per_group=3):
    """对MWU做健壮包装：清洗数据、检查样本量，不满足条件就返回(None, None)。"""
    x = _to_clean_numeric(x_raw)
    y = _to_clean_numeric(y_raw)

    if len(x) < min_n_per_group or len(y) < min_n_per_group:
        return None, None

    # SciPy >=1.7 支持 method='auto'；更老版本可去掉这个参数
    stat, p = mannwhitneyu(x, y, alternative=alternative, method='auto')
    return stat, p
# --------------------------
# 配置区：文件路径（按需修改）
# --------------------------
EXPR_FILE = "TCGA-LUAD.symbol_expr.tsv"  # 基因×样本，行名为HGNC Symbol（建议全大写）
SUBTYPE_FILE = "TCGA_LUAD_clinical_with_kmeans_subtype.csv"  # 含 'subtype' 列，index=样本ID

# 输出图片名
BOXPLOT_PNG = "Immune_Infiltration_Boxplot.png"
BUBBLE_PNG  = "Immune_Infiltration_Bubble.png"

# --------------------------
# 1) 读取数据并做基础检查
# --------------------------
if not os.path.exists(EXPR_FILE):
    raise FileNotFoundError(f"未找到表达矩阵文件：{EXPR_FILE}\n"
                            "请提供基因×样本的HGNC符号表达矩阵（如你之前保存的 TCGA-LUAD.symbol_expr.tsv）。")

if not os.path.exists(SUBTYPE_FILE):
    raise FileNotFoundError(f"未找到亚型文件：{SUBTYPE_FILE}\n"
                            "该文件应包含一列 'subtype'，索引为样本ID（与表达矩阵列名一致）。")

# 读取表达矩阵（gene x sample）
expr = pd.read_csv(EXPR_FILE, sep="\t", index_col=0)
expr = expr[~expr.index.duplicated(keep='first')]
# 统一基因名为大写（防止大小写不一致造成匹配失败）
expr.index = expr.index.astype(str).str.upper()

# 读取亚型标签
subtype_df = pd.read_csv(SUBTYPE_FILE, index_col=0)
if "subtype" not in subtype_df.columns:
    raise ValueError("亚型文件中缺少 'subtype' 列。请确保包含该列。")

# 仅保留共有样本
common_samples = expr.columns.intersection(subtype_df.index)
if len(common_samples) < 10:
    raise ValueError(f"共有样本过少：{len(common_samples)}。请检查样本ID是否一致。")
expr = expr.loc[:, common_samples]
subtype_df = subtype_df.loc[common_samples]

# --------------------------
# 2) 定义免疫/基质细胞的 marker（可按需增删）
#    这里用通用 marker；若你有更权威清单，可替换。
# --------------------------
IMMUNE_MARKERS = {
    "CD8_T":      ["CD8A","CD8B","GZMB","PRF1","NKG7"],
    "CD4_T":      ["CD3D","CD3E","IL7R","CCR7","IL2RA"],
    "Treg":       ["FOXP3","IL2RA","CTLA4","IKZF2"],
    "NK":         ["NCR1","NKG7","KLRD1","GNLY","PRF1","GZMB"],
    "B_cell":     ["MS4A1","CD79A","CD79B","BANK1","TNFRSF13C"],
    "Plasma_B":   ["SDC1","MZB1","XBP1","DERL3","PRDM1"],
    "Monocyte":   ["LYZ","S100A8","S100A9","FCGR3A"],
    "Macrophage": ["CD68","CSF1R","MSR1","CD163","MRC1"],
    "Dendritic":  ["ITGAX","HLA-DRA","IRF8","CD1C"],
    "Neutrophil": ["S100A8","S100A9","FCGR3B","CXCR2","MPO"],
    # stromal / TME
    "Endothelial":["PECAM1","VWF","KDR","CD34","ENG"],
    "Fibroblast": ["COL1A1","COL1A2","ACTA2","POSTN","PDGFRB"]
}

# 过滤掉表达矩阵中不存在的基因
IMMUNE_MARKERS = {
    cell: [g for g in genes if g in expr.index]
    for cell, genes in IMMUNE_MARKERS.items()
}
# 去掉空基因集
IMMUNE_MARKERS = {k: v for k, v in IMMUNE_MARKERS.items() if len(v) >= 3}
if len(IMMUNE_MARKERS) == 0:
    raise ValueError("当前 marker 基因集在表达矩阵中均未匹配到。请检查基因名大小写或更换 marker 集。")

# --------------------------
# 3) 用 ssGSEA 计算样本×细胞类型分数
# --------------------------
# 注意：gseapy.ssgsea 需要 (gene x sample) 的 DataFrame
ss = gp.ssgsea(
    data=expr,                 # gene x sample
    gene_sets=IMMUNE_MARKERS,  # 直接传 dict
    sample_norm_method='rank',
    outdir=None,
    no_plot=True,
    min_size=1,                # ← 关键：把默认的 15 降低到 1（或 3）
    max_size=5000,             # ← 放宽上限，避免误过滤
    permutation_num=0
)

# 兼容不同 gseapy 版本的输出
def extract_ssgsea_matrix(ss_object):
    """
    兼容性提取：返回 sample x cell-type 的 DataFrame（使用 NES 或 ES）
    优先 NES，不存在则用 ES / enrichment score。
    """
    # 案例1：较新版本有 res2d，可 pivot
    if hasattr(ss_object, "res2d") and isinstance(ss_object.res2d, pd.DataFrame):
        df = ss_object.res2d.copy()
        cols = [c.lower() for c in df.columns]
        df.columns = cols
        # 常见字段：Term, Name, NES or ES
        value_col = "nes" if "nes" in cols else ("es" if "es" in cols else None)
        if value_col is None:
            raise ValueError("ssGSEA结果未包含 NES/ES 字段，无法提取。")
        # 期望有 'term' 和 'name'
        if "term" in cols and "name" in cols:
            mat = df.pivot(index="name", columns="term", values=value_col)
            return mat
        else:
            # 有些版本是 MultiIndex 或其他形式，这里做兜底
            # 尝试按 index/columns 推断
            raise ValueError("无法从 res2d 中识别 'term' 与 'name' 字段。请检查 gseapy 版本。")

    # 案例2：旧版本 results 是 dict：{pathway: {sample: {'nes':..,'es':..}}}
    if hasattr(ss_object, "results") and isinstance(ss_object.results, dict):
        pathways = list(ss_object.results.keys())
        samples = list(next(iter(ss_object.results.values())).keys())
        data = []
        for s in samples:
            row = {}
            for p in pathways:
                cell = ss_object.results[p][s]
                if isinstance(cell, dict):
                    score = cell.get("nes", cell.get("es", np.nan))
                else:
                    score = np.nan
                row[p] = score
            data.append(pd.Series(row, name=s))
        mat = pd.DataFrame(data)
        # 列名为 pathway / cell-type，行为 sample
        return mat

    raise ValueError("无法识别 ssGSEA 输出结构。请升级 gseapy 或调整解析。")

immune_scores = extract_ssgsea_matrix(ss)  # sample x cell-type
# 与 subtype 合并
immune_scores = immune_scores.loc[subtype_df.index]  # 对齐顺序
plot_df = immune_scores.copy()
plot_df["subtype"] = subtype_df["subtype"].astype(str)

# 仅支持 2 个亚型（你的场景）
n_groups = plot_df["subtype"].nunique()
if n_groups != 2:
    raise ValueError(f"当前检测到 {n_groups} 个亚型。该脚本仅执行2组比较，请确认 'subtype' 列内容。")

# --------------------------
# 4) 组间差异检验（Mann–Whitney U）
# --------------------------
group_labels = sorted(plot_df["subtype"].unique())
g1, g2 = group_labels[0], group_labels[1]

stats_rows = []
for cell in immune_scores.columns:
    x = plot_df.loc[plot_df["subtype"] == g1, cell].dropna()
    y = plot_df.loc[plot_df["subtype"] == g2, cell].dropna()
    if len(x) >= 3 and len(y) >= 3:
        stat, p = safe_mwu(x, y, alternative='two-sided', min_n_per_group=3)
        if stat is None:
            # 可选：记录一下被跳过的比较，以便排查数据质量
            # print(f"Skip MWU: insufficient numeric data (n1={len(pd.Series(x).dropna())}, n2={len(pd.Series(y).dropna())})")
            continue
        diff = y.mean() - x.mean()  # 方向：g2 - g1
        stats_rows.append({"cell": cell, "group1": g1, "group2": g2,
                           "pvalue": p, "mean_diff": diff})
    else:
        stats_rows.append({"cell": cell, "group1": g1, "group2": g2,
                           "pvalue": np.nan, "mean_diff": np.nan})

stats_df = pd.DataFrame(stats_rows).set_index("cell")

# --------------------------
# 5) 可视化：箱线图（每种细胞在两亚型中的分布）
# --------------------------
melt_df = plot_df.melt(id_vars="subtype", var_name="cell", value_name="score")
plt.figure(figsize=(14, 6))
sns.boxplot(data=melt_df, x="cell", y="score", hue="subtype", showfliers=False)
sns.stripplot(data=melt_df, x="cell", y="score", hue="subtype",
              dodge=True, alpha=0.25, color="black")
plt.title("Immune/Stromal Infiltration Scores by Subtype")
plt.xlabel("Cell Type")
plt.ylabel("ssGSEA Score (NES/ES)")
plt.xticks(rotation=40, ha="right")
# 避免重复图例
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys(), title="Subtype", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(BOXPLOT_PNG, dpi=300)
plt.close()
print(f"✅ 箱线图已保存：{BOXPLOT_PNG}")

# --------------------------
# 6) 可视化：气泡图（-log10(p) 作大小，均值差作颜色）
#    颜色：mean_diff = (group2 - group1)，>0 表示 g2 更高
# --------------------------
bubble = stats_df.copy()
bubble["neglog10_p"] = -np.log10(bubble["pvalue"].replace(0, np.nextafter(0, 1)))
bubble = bubble.replace([np.inf, -np.inf], np.nan).dropna(subset=["neglog10_p", "mean_diff"])

plt.figure(figsize=(6, 0.5 * len(bubble)))
sns.scatterplot(
    data=bubble.reset_index(),
    x="neglog10_p", y="cell",
    size="neglog10_p", sizes=(50, 600),
    hue="mean_diff", palette="coolwarm", edgecolor="black"
)
plt.axvline(x=-np.log10(0.05), color="gray", linestyle="--", linewidth=1)
plt.xlabel(r"-log$_{10}$(p-value)")
plt.ylabel("Cell Type")
plt.title(f"Subtype {g2} vs {g1}: Mean Difference (color) & Significance (size)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", title="")
plt.tight_layout()
plt.savefig(BUBBLE_PNG, dpi=300)
plt.close()
print(f"✅ 气泡图已保存：{BUBBLE_PNG}")

# --------------------------
# 7) 导出统计结果（可选）
# --------------------------
stats_df.to_csv("Immune_Infiltration_Group_Stats.tsv", sep="\t")
print("✅ 统计结果已保存：Immune_Infiltration_Group_Stats.tsv")
