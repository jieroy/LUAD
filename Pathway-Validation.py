import pandas as pd
import mygene
import numpy as np
import gseapy as gp
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import NMF

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from itertools import combinations
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegressionCV
import shap
from scipy.stats import ttest_ind

clinical = pd.read_csv("TCGA_LUAD_clinical_with_kmeans_subtype_Validation.csv", index_col=0)
print(clinical["subtype"].value_counts())
print("类别总数：", clinical["subtype"].nunique())

# ========== Step 1: 加载数据 ==========
expr_path = "E:\\bioinformatics\data\\TCGA Lung Adenocarcinoma (LUAD)\\HiSeqV2_PANCAN.tsv"       # 表达矩阵（样本×基因）
clin_path = "E:\\bioinformatics\data\\TCGA Lung Adenocarcinoma (LUAD)\\survival_LUAD_survival.txt"     # 生存信息（包含 sample, OS_time, OS_event）

# 加载表达矩阵（行为基因，列为样本）
expr= pd.read_csv(expr_path, sep='\t', index_col=0)
print(expr.shape)   # 基因 × 样本
print(expr.head())
# expr.index = expr.index.astype(str).str.replace(r'\.\d+(_PAR_Y)?$', '', regex=True)
# # 假设你已经去掉了版本号
# print(expr.shape)   # 基因 × 样本
# print(expr.head())
# gene_ids = expr.index.tolist()
# # 查询 Ensembl → Symbol
# mg = mygene.MyGeneInfo()
# results = mg.querymany(gene_ids, scopes='ensembl.gene', fields='symbol', species='human')
#
# # 构建映射字典
# mapping = {item['query']: item.get('symbol') for item in results if 'symbol' in item}
#
# # 替换行名（丢弃无法映射的基因）
# expr= expr.loc[mapping.keys()]
# expr.index = [mapping[i] for i in expr.index]
# expr = expr[~expr.index.duplicated(keep='first')]
#
# # 转大写（有些symbol是小写的）
# expr.index = expr.index.str.upper()
# expr.to_csv("TCGA-LUAD.symbol_expr.tsv", sep="\t")

# expr= pd.read_csv("TCGA-LUAD.symbol_expr.tsv", sep="\t", index_col=0)

clin = pd.read_csv(clin_path, sep="\t").set_index("sample")


# ========== Step 2: ssGSEA 打分 ==========
def ssgsea():
    ss = gp.ssgsea(data=expr,
               gene_sets="h.all.v2025.1.Hs.symbols.gmt",  # MSigDB hallmark
               sample_norm_method='rank',
               outdir=None,
                permutation_num=0,
               no_plot=True)
    ss.run()

#结果为 sample × pathway 的 DataFrame
# 获取真正的打分矩阵

    df = pd.DataFrame(ss.results)
    pathway_nes_df = df.applymap(lambda x: x['nes'] if isinstance(x, dict) and 'nes' in x else None)
    pathway_nes_df=pathway_nes_df.T
    print(pathway_nes_df.shape)
    print(pathway_nes_df.head())
    pathway_nes_df.to_csv("pathway_scores_T_Validation.csv", sep="\t")
#ssgsea()
# 确认是 DataFrame
df_nes= pd.read_csv("pathway_scores_T_Validation.csv", sep="\t", index_col=0)

def kmeans():# # ========== Step 3: 聚类分析 ==========
    X_scaled = StandardScaler().fit_transform(df_nes)
    silhouette_scores = {}
    for k in range(2, 8):
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        silhouette_scores[k] = score
        print(f"Clusters={k} | Silhouette Score={score:.4f}")

    best_k = max(silhouette_scores, key=silhouette_scores.get)
    print(f"\n✅ Best cluster number: {best_k}")

    # === 4. 重新聚类并生成标签 ===
    kmeans_final = KMeans(n_clusters=best_k, random_state=42)
    final_labels = kmeans_final.fit_predict(X_scaled)

    # === 5. 合并聚类结果与临床数据 ===
    df_nes["subtype"] = final_labels
    merged = clin.join(df_nes["subtype"], how="inner")

    # === 6. 保存结果文件 ===
    merged.to_csv("TCGA_LUAD_clinical_with_kmeans_subtype_Validation.csv")
    print("✅ 聚类标签已保存：TCGA_LUAD_clinical_with_kmeans_subtype_Validation.csv")

    # === 7. 可视化轮廓系数 ===
    plt.figure(figsize=(6, 4))
    plt.plot(list(silhouette_scores.keys()), list(silhouette_scores.values()), marker='o')
    plt.title("Silhouette Scores for NMF Clustering(Validation Cohort)")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("NMF_silhouette_scores_validation.png")
    print("📊 轮廓系数图已保存：NMF_silhouette_scores_validation.png")


    # 1. 读取通路打分矩阵（样本 × 通路）
   # X_scaled = StandardScaler().fit_transform(df_nes)
    # 2. 标准化
    # from sklearn.preprocessing import MinMaxScaler
    #
    # scaler = MinMaxScaler()
    # X_scaled = scaler.fit_transform(df_nes)
    #
    # # 3. 执行 NMF（聚类数 k 可调）
    # n_components = 6  # 可尝试 k=2 到 k=6 比较结果
    # model = NMF(n_components=n_components, init='random', random_state=42)
    # W = model.fit_transform(X_scaled)
    #
    # # 4. 分配亚型标签
    # labels = W.argmax(axis=1)
    # df_nes['subtype_nmf'] = labels
    #
    # # 5. 聚类评估
    # sil_score = silhouette_score(X_scaled, labels)
    # print(f"轮廓系数（Silhouette Score）: {sil_score:.4f}")
    # print("亚型数量统计：")
    # print(df_nes['subtype_nmf'].value_counts())
    # merged_df = clin.join(df_nes[["subtype_nmf"]], how="inner")
    #
    # # 检查合并后维度与示例
    # print("合并后样本数：", merged_df.shape[0])
    # print(merged_df.head())
    #
    # # 保存用于生存分析的数据
    # merged_df.to_csv("TCGA_LUAD_clinical_with_nmf_subtype.csv")

#kmeans()
# 保存为 CSV



def survival_analysis():#生存分析
    df = pd.read_csv("TCGA_LUAD_clinical_with_kmeans_subtype_Validation.csv", index_col=0)
    print(df.shape)
    print(df.head())
    df = df.fillna(df.mean())
    # 2. 检查列名
    assert all(col in df.columns for col in ["OS.time", "OS", "subtype"])

    # 3. Kaplan-Meier 生存曲线
    plt.figure(figsize=(10, 6))
    kmf = KaplanMeierFitter()

    for subtype in df["subtype"].unique():
        mask = df["subtype"] == subtype
        kmf.fit(df.loc[mask, "OS.time"], event_observed=df.loc[mask, "OS"], label=f"Subtype {subtype}")
        kmf.plot_survival_function(ci_show=True)

    plt.title("Kaplan-Meier Survival Curves by Subtype(Validation Cohort)")
    plt.xlabel("Survival Time (days)")
    plt.ylabel("Survival Probability")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("Survival_Curves_Validation_Cohort.png")

    # 4. Log-rank 检验
    results = []
    subtypes = df["subtype"].unique()
    for s1, s2 in combinations(subtypes, 2):
        g1 = df[df["subtype"] == s1]
        g2 = df[df["subtype"] == s2]
        result = logrank_test(g1["OS.time"], g2["OS.time"], event_observed_A=g1["OS"], event_observed_B=g2["OS"])
        results.append({"Group1": s1, "Group2": s2, "p-value": result.p_value})

    logrank_df = pd.DataFrame(results)
    print("Log-rank Test Results:\n", logrank_df)

    # 5. Cox 多变量回归
    cox_data = pd.get_dummies(df[["OS.time", "OS", "subtype"]], drop_first=True)
    cph = CoxPHFitter()
    cph.fit(cox_data, duration_col="OS.time", event_col="OS")
    cph.print_summary()

    # 6. 可视化：Cox回归森林图
    summary_df = cph.summary.reset_index()


    # 设置HR和置信区间列（你也可以按你的格式改）
    summary_df["HR"] = summary_df["exp(coef)"]
    summary_df["CI_lower"] = summary_df["exp(coef) lower 95%"]
    summary_df["CI_upper"] = summary_df["exp(coef) upper 95%"]

    # 排序（可选）
    summary_df = summary_df.sort_values(by="HR", ascending=True)

    # 绘图
    plt.figure(figsize=(6, 0.5 * len(summary_df)))
    plt.errorbar(
        summary_df["HR"], summary_df["covariate"],
        xerr=[summary_df["HR"] - summary_df["CI_lower"], summary_df["CI_upper"] - summary_df["HR"]],
        fmt='o', color='black', ecolor='skyblue', elinewidth=3, capsize=5
    )

    plt.axvline(x=1, color='red', linestyle='--')  # HR=1参考线
    plt.xlabel("Hazard Ratio (95% CI)")
    plt.title("Forest Plot of Cox Regression(Validation Cohort)")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig("Cox_Regression_Validation_Cohort.png")
#survival_analysis()

# # ========== Step 5: 差异通路可视化（示例） ==========
def lasso():
    # === Step 1: 读取数据 ===
    pathway_scores = df_nes
    clinical = pd.read_csv("TCGA_LUAD_clinical_with_kmeans_subtype_Validation.csv", index_col=0)
    print(pathway_scores .shape)
    print(clinical .shape)
    # 确保样本对齐
    common_samples = pathway_scores.index.intersection(clinical.index)
    pathway_scores = pathway_scores.loc[common_samples]
    clinical = clinical.loc[common_samples]
    pathway_scores["subtype"] = clinical["subtype"]

    # === Step 2: 差异分析 ===
    grouped = pathway_scores.groupby("subtype")
    keys = list(grouped.groups.keys())
    group1 = grouped.get_group(keys[0])
    group2 = grouped.get_group(keys[1])

    diff_results = []
    for col in pathway_scores.columns[:-1]:  # 排除subtype列
        stat, pval = ttest_ind(group1[col], group2[col])
        diff_results.append({"pathway": col, "pval": pval})

    diff_df = pd.DataFrame(diff_results).sort_values("pval")
    top_pathways = diff_df.head(10)["pathway"].tolist()

    # === Step 3: 热图 ===
    plt.figure(figsize=(10, 6))
    sns.heatmap(pathway_scores[top_pathways].T, cmap="coolwarm", xticklabels=False)
    plt.title("Top 10 Differential Pathways(Validation Cohort)")
    plt.tight_layout()
    plt.savefig("Differential_Pathways_Validation_Cohort.png")

    # === Step 4: BoxPlot ===
    melted = pathway_scores.melt(id_vars="subtype", value_vars=top_pathways)
    plt.figure(figsize=(12, 6))
    sns.boxplot(data=melted, x="variable", y="value", hue="subtype")
    plt.xticks(rotation=45)
    plt.title("Boxplot of Differential Pathways(Validation Cohort)")
    plt.tight_layout()
    plt.savefig("Boxplot_Differential_Pathways_Validation_Cohort.png")

    # === Step 5: PCA 可视化 ===
    X = pathway_scores.drop("subtype", axis=1)
    X_scaled = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)
    pc_df = pd.DataFrame(components, columns=["PC1", "PC2"], index=X.index)
    pc_df["subtype"] = clinical["subtype"]

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=pc_df, x="PC1", y="PC2", hue="subtype", palette="Set2")
    plt.title("PCA of Pathway Scores by Subtype(Validation Cohort)")
    plt.tight_layout()
    plt.savefig("PCA of Pathway Scores_Validation_Cohort.png")

    # === Step 6: SHAP + Lasso ===
    y = clinical["subtype"].astype("category").cat.codes
    lasso = LogisticRegressionCV(cv=5, penalty="l1", solver="saga", max_iter=5000)
    lasso.fit(X_scaled, y)

    explainer = shap.Explainer(lasso, X)
    shap_values = explainer(X)

    shap.summary_plot(shap_values, X, plot_type="bar")
    # 获取当前图像对象
    fig = plt.gcf()
    plt.title("shap summary(Validation Cohort)")
    # 保存图像到指定文件夹，设置 dpi 为 400
    fig.savefig('shap_summary_plot_Validation_Cohort.jpg')
lasso()