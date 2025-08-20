# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind, spearmanr
from statsmodels.stats.multitest import multipletests

# =========================
# 配置：文件与输出名（按需修改）
# =========================
EXPR_FILE = "TCGA-LUAD.symbol_expr.tsv"              # 基因 x 样本（HGNC符号）
CLIN_FILE = "TCGA_LUAD_clinical_with_kmeans_subtype.csv"  # 至少包含 'subtype' 列
OUT_BAR   = "barplot_gene_expr_by_subtype.png"
OUT_HM_NUM= "heatmap_gene_numeric_corr.png"
OUT_HM_CAT= "heatmap_gene_category_means.png"
OUT_CORR  = "gene_numeric_correlations.tsv"

# 若你已有固定候选基因，请在此填写，例如：
# GENE_LIST = ["CXCL9", "CXCL10", "CCL5", "FOXP3", "CD8A", "CD8B", "PDCD1", "CTLA4", "VEGFA"]
GENE_LIST = []  # 留空则自动挑选差异显著的前10个基因

# =========================
# 1) 读取数据
# =========================
if not os.path.exists(EXPR_FILE):
    raise FileNotFoundError(f"找不到表达矩阵文件：{EXPR_FILE}")

if not os.path.exists(CLIN_FILE):
    raise FileNotFoundError(f"找不到临床文件：{CLIN_FILE}")

expr = pd.read_csv(EXPR_FILE, sep="\t", index_col=0)     # gene x sample
clin = pd.read_csv(CLIN_FILE, index_col=0)               # index=sample

# 统一基因名为大写，避免大小写导致无法匹配
expr.index = expr.index.astype(str).str.upper()

# 对齐样本
common_samples = expr.columns.intersection(clin.index)
if len(common_samples) < 20:
    raise ValueError(f"可对齐的样本过少：{len(common_samples)}。请检查样本ID是否一致。")
expr = expr.loc[:, common_samples]
clin = clin.loc[common_samples]

# 检查 subtype 列（两组）
if "subtype" not in clin.columns:
    raise ValueError("临床表缺少 'subtype' 列。请确保已生成聚类结果并保存到此文件。")
subtypes = clin["subtype"].astype(str)
if subtypes.nunique() < 2:
    raise ValueError(f"检测到的亚型数量为 {subtypes.nunique()}；本脚本需至少2组用于比较。")

groups_sorted = sorted(subtypes.unique())[:2]
g1, g2 = groups_sorted[0], groups_sorted[1]

# =========================
# 2) 选择分析基因
#    - 若提供 GENE_LIST：仅使用该列表
#    - 否则：对两亚型做 t 检验，自动选 top 10 差异基因
# =========================
def pick_top_diff_genes(expr_df, subtypes_series, k=10):
    labels = subtypes_series.loc[expr_df.columns].values
    g1_mask = labels == g1
    g2_mask = labels == g2
    pvals, lfc = [], []
    for gene in expr_df.index:
        x = expr_df.loc[gene, g1_mask]
        y = expr_df.loc[gene, g2_mask]
        # 允许存在0表达，ttest_ind(equal_var=False)更稳健
        stat, p = ttest_ind(x, y, equal_var=False, nan_policy='omit')
        pvals.append(p)
        lfc.append(np.log2((np.nanmean(y)+1e-8) / (np.nanmean(x)+1e-8)))
    df = pd.DataFrame({"gene": expr_df.index, "pval": pvals, "log2FC_g2_vs_g1": lfc})
    df["p_adj"] = multipletests(df["pval"], method="fdr_bh")[1]
    df = df.sort_values(["p_adj","pval"]).reset_index(drop=True)
    return df.head(k)["gene"].tolist(), df

if len(GENE_LIST) == 0:
    top_genes, deg_table = pick_top_diff_genes(expr, subtypes, k=10)
    gene_use = top_genes
else:
    gene_use = [g.upper() for g in GENE_LIST if g.upper() in expr.index]
    if len(gene_use) == 0:
        raise ValueError("提供的 GENE_LIST 在表达矩阵中均未找到。请检查基因符号。")

# 截取表达子矩阵（gene x sample）
expr_use = expr.loc[gene_use]

# =========================
# 3) 分组柱状图：两亚型基因表达均值 ± SEM
# =========================
plot_df = expr_use.T.join(subtypes.rename("subtype"))
melt_df = plot_df.melt(id_vars="subtype", var_name="gene", value_name="expr")

plt.figure(figsize=(1.2 * len(gene_use) + 4, 6))
ax = sns.barplot(
    data=melt_df,
    x="gene", y="expr", hue="subtype",
    errorbar=("se", 1.0),  # seaborn 0.12+：标准误
    dodge=True
)
sns.stripplot(
    data=melt_df, x="gene", y="expr", hue="subtype",
    dodge=True, alpha=0.2, color="black"
)
plt.title(f"Gene Expression by Subtype (mean ± SEM)  |  {g1} vs {g2}")
plt.xlabel("Gene"); plt.ylabel("Expression (FPKM-UQ)")
plt.xticks(rotation=30, ha="right")

# 合并重复图例
handles, labels = ax.get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys(), title="Subtype", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(OUT_BAR, dpi=300)
plt.close()
print(f"✅ 分组柱状图已保存：{OUT_BAR}")

# =========================
# 4) 基因表达 vs 临床数值型特征 的 Spearman 相关（热图）
#    自动识别数值列：age, OS.time, 以及纯数值列
# =========================
clin_num = clin.select_dtypes(include=[np.number]).copy()
# 常见数值列别名处理（如果是字符串但可转数值可尝试转换）
for alias in ["OS.time", "age", "AGE", "os_time"]:
    if alias in clin.columns and alias not in clin_num.columns:
        tmp = pd.to_numeric(clin[alias], errors="coerce")
        if tmp.notna().sum() > 0:
            clin_num[alias] = tmp

# 若没有数值列，跳过相关性热图
if clin_num.shape[1] > 0:
    # 对齐样本
    num_df = clin_num.loc[plot_df.index]
    # 计算 Spearman 相关：基因(列) vs 数值临床(列)
    corr_mat = pd.DataFrame(index=gene_use, columns=num_df.columns, dtype=float)
    pval_mat = pd.DataFrame(index=gene_use, columns=num_df.columns, dtype=float)
    for g in gene_use:
        for c in num_df.columns:
            r, p = spearmanr(plot_df[g], num_df[c], nan_policy="omit")
            corr_mat.loc[g, c] = r
            pval_mat.loc[g, c] = p

    # 导出相关性矩阵（补充材料）
    corr_mat.to_csv(OUT_CORR, sep="\t")
    print(f"✅ 相关性矩阵已保存：{OUT_CORR}")

    # 热图
    plt.figure(figsize=(1.2 * corr_mat.shape[1] + 4, 0.5 * corr_mat.shape[0] + 2))
    sns.heatmap(corr_mat, cmap="coolwarm", vmin=-1, vmax=1, center=0,
                annot=False, cbar_kws={"label": "Spearman r"})
    plt.title("Gene–Clinical (Numeric) Spearman Correlation")
    plt.xlabel("Clinical (numeric)"); plt.ylabel("Gene")
    plt.tight_layout()
    plt.savefig(OUT_HM_NUM, dpi=300)
    plt.close()
    print(f"✅ 数值临床相关性热图已保存：{OUT_HM_NUM}")
else:
    print("⚠️ 未识别到数值型临床特征，跳过数值相关性热图与导出。")

# =========================
# 5) 基因表达在临床分类型特征各水平的均值热图
#    自动识别类别列：如 stage, T, N, M, sex, subtype 等
#    （subtype 也算类别，但为了不与柱状图重复，可选择性排除或保留）
# =========================
# 识别类别列（排除全唯一或与样本等长的ID列）
cat_cols = []
for col in clin.columns:
    # 跳过数值列
    if pd.api.types.is_numeric_dtype(clin[col]):
        continue
    # 候选类别列
    nunq = clin[col].nunique()
    if 2 <= nunq <= 10:  # 过多水平不适合画热图
        cat_cols.append(col)

# 常见列优先排序
priority = ["stage", "Stage", "pathologic_stage", "T", "N", "M", "sex", "gender", "Subtype", "subtype"]
cat_cols = sorted(cat_cols, key=lambda x: (priority.index(x) if x in priority else 999))

if len(cat_cols) > 0:
    # 取前若干个类别列（避免过满）
    cat_cols_use = cat_cols[:4]  # 你可以改成更多
    # 构造：行=gene，列= 类别列:水平（多索引列）
    blocks = []
    for col in cat_cols_use:
        part = plot_df[gene_use].groupby(clin[col]).mean().T
        # 改列名为 f"{col}:{level}"
        part.columns = [f"{col}:{c}" for c in part.columns]
        blocks.append(part)
    heat_df = pd.concat(blocks, axis=1)

    plt.figure(figsize=(1.2 * heat_df.shape[1] + 4, 0.5 * heat_df.shape[0] + 2))
    sns.heatmap(heat_df, cmap="viridis", cbar_kws={"label": "Mean expression"})
    plt.title("Gene Expression Means across Clinical Categories")
    plt.xlabel("Clinical category levels"); plt.ylabel("Gene")
    plt.tight_layout()
    plt.savefig(OUT_HM_CAT, dpi=300)
    plt.close()
    print(f"✅ 分类型临床均值热图已保存：{OUT_HM_CAT}")
else:
    print("⚠️ 未识别到合适的分类型临床特征（2~10 水平），跳过类别均值热图。")

print("🎉 全部完成。")
