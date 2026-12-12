# part1_PCA_clustering_LUAD.py
# BME 2315 Fall 2026, Module 4, Part 1: PCA and k-means clustering of TCGA RNA-seq data
# Team: Vincent LaGrua and Ashlee Hyun
#
# Project question: Can RNA-seq expression of genes from the "Tissue Invasion and Metastasis"
# hallmark separate early-stage (I-II) from late-stage (III-IV) lung adenocarcinoma (LUAD)?
#
# Adapted from the course template part1_PCA_clustering.py
#
# ---------------------------------------------------------------------------------------------
# PSEUDOCODE (big picture)
#   1. Load the expression data, the metadata, and the hallmark gene lists
#   2. Keep only the Tissue Invasion and Metastasis genes (columns)
#   3. Keep only LUAD patients with a usable tumor stage (rows), then label them Early or Late
#   4. Boxplot of the 10 most highly expressed genes
#   5. Z-score every gene, run PCA (10 PCs), and plot % variance explained (scree plot)
#   6. Scatter PC1 vs PC2, colored by stage group, then again by overall survival status
#   7. Bar plots of the top 5 positive and top 5 negative loadings for PC1 and PC2
#   8. K-means: elbow plot and silhouette plot for K = 2 to 10 to choose K
#   9. Final k-means model, cluster scatter plot on PC1 vs PC2 with centroids
#  10. Heatmaps showing what fraction of each cluster is Early/Late and Alive/Deceased
# ---------------------------------------------------------------------------------------------
#
# NOTE: The data .csv files are NOT in the GitHub repo (the expression file is too large).
# Keep them in a local folder and set DATA_FOLDER below to point to it.

#%% 0. Import packages ('pip install scikit-learn' if you don't have it yet)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_FOLDER = ""  # e.g. "../module4_data/" if the csv files live in a different folder

#%% 1. Load data
# PSEUDOCODE:
#   read the expression file -> rows = samples, columns = genes, values = log2(TPM + 1)
#   read the metadata file   -> rows = samples, columns = clinical info (stage, survival, ...)
#   read the hallmark file   -> one column per hallmark, each column is a list of gene names
#   using index_col=0 makes the sample barcode the row label in both files, so they line up
expression = pd.read_csv(DATA_FOLDER + "train_expression_log2TPM.csv", index_col=0)
metadata = pd.read_csv(DATA_FOLDER + "train_metadata.csv", index_col=0)
hallmarks = pd.read_csv(DATA_FOLDER + "hallmark_genes_core.csv")

print("Full expression data:", expression.shape[0], "samples x", expression.shape[1], "genes")

#%% 2. Filter genes (columns) to our hallmark
# PSEUDOCODE:
#   grab the "Tissue Invasion and Metastasis" column from the hallmark file
#   drop the blank (NA) cells (columns are different lengths, so shorter ones are padded with NA)
#   keep only those genes as columns of the expression data
HALLMARK = "Tissue Invasion and Metastasis"
genes = hallmarks[HALLMARK].dropna()
X = expression[genes]

print("Hallmarks used: 1 (" + HALLMARK + ")")
print("Genes in this hallmark:", len(genes))

#%% 3. Filter samples (rows) to LUAD patients with a usable stage, then label Early vs Late
# PSEUDOCODE:
#   keep metadata rows where cancer_type is LUAD
#   real stage values all start with "Stage" (Stage IA, Stage IIIB, ...)
#     -> blanks and placeholders like "[Discrepancy]" do not, so drop those rows
#   make a new column "stage_group":
#     if the stage has "III" or "IV" in it -> "Late (III-IV)", otherwise -> "Early (I-II)"
#   make a readable survival column from OS: 0 -> Alive (censored), 1 -> Deceased
#   match the expression rows to these same samples
CANCER_TYPE = "LUAD"
metadata = metadata[metadata["cancer_type"] == CANCER_TYPE]
print("\n" + CANCER_TYPE + " samples before stage filtering:", len(metadata))

has_stage = metadata["ajcc_pathologic_tumor_stage"].str.startswith("Stage", na=False)
print("Samples dropped (blank or [Discrepancy] stage):", (~has_stage).sum())
metadata = metadata[has_stage].copy()


def stage_to_group(stage_text):
    """Turn a detailed AJCC stage (e.g. 'Stage IIIA') into Early or Late."""
    if "III" in stage_text or "IV" in stage_text:
        return "Late (III-IV)"
    else:
        return "Early (I-II)"


metadata["stage_group"] = metadata["ajcc_pathologic_tumor_stage"].apply(stage_to_group)
metadata["OS_status"] = metadata["OS"].map({0: "Alive (censored)", 1: "Deceased"})

X = X.loc[metadata.index]  # same samples, same order, in both tables

print("Cancer types kept: 1 (" + CANCER_TYPE + ")")
print("Final dataset:", X.shape[0], "samples x", X.shape[1], "genes")
print("\nPatients per detailed stage:")
print(metadata["ajcc_pathologic_tumor_stage"].value_counts().sort_index())
print("\nPatients per stage group:")
print(metadata["stage_group"].value_counts())
print("\nPatients per overall survival status:")
print(metadata["OS_status"].value_counts())

#%% 4. Boxplot of the 10 most highly expressed genes
# PSEUDOCODE:
#   average each gene across all samples, take the 10 largest averages
#   draw one box per gene showing its spread across the 148 tumors
top10 = X.mean().nlargest(10).index
plt.figure(figsize=(9, 5))
sns.boxplot(data=X[top10], fliersize=2, color="lightsteelblue")
plt.xlabel("Gene")
plt.ylabel("Expression, log2(TPM + 1)")
plt.xticks(rotation=45)
plt.title(f"Top 10 most highly expressed invasion/metastasis genes in LUAD (n = {X.shape[0]})")
plt.tight_layout()
plt.show()

#%% 5. PCA on z-scored genes + scree plot
# PSEUDOCODE:
#   z-score each gene (subtract its mean, divide by its standard deviation)
#     -> every gene is on equal footing, so a few very highly expressed genes can't dominate
#   fit PCA with 10 components and get each sample's PC scores
#   get the % of total variance each PC explains, and plot it as a bar chart
N_PCS = 10
Z = StandardScaler().fit_transform(X)
pca = PCA(n_components=N_PCS)
pc_names = [f"PC{i+1}" for i in range(N_PCS)]
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=pc_names)
variance_explained = pca.explained_variance_ratio_ * 100

print(f"Total variance explained by the first {N_PCS} PCs: {variance_explained.sum():.1f}%")

plt.figure(figsize=(8, 4.5))
plt.bar(pc_names, variance_explained, color="steelblue")
for i, v in enumerate(variance_explained):            # write the % on top of each bar
    plt.text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=8)
plt.xlabel("Principal component")
plt.ylabel("Variance explained (%)")
plt.title("Scree plot: variance explained by each PC (LUAD, invasion/metastasis genes)")
plt.tight_layout()
plt.show()

#%% 6. PC1 vs PC2 scatter plots, colored by metadata
# PSEUDOCODE:
#   for each label we care about (stage group, then survival status):
#     scatter every sample at (PC1, PC2), colored by its label
#     put the % variance explained on each axis label
stage_colors = {"Early (I-II)": "tab:blue", "Late (III-IV)": "tab:red"}
os_colors = {"Alive (censored)": "tab:green", "Deceased": "dimgray"}

for label, colors, nice_name in [("stage_group", stage_colors, "tumor stage group"),
                                 ("OS_status", os_colors, "overall survival status")]:
    plt.figure(figsize=(7, 5.5))
    sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=metadata[label], palette=colors,
                    s=30, alpha=0.75)
    plt.xlabel(f"PC1 ({variance_explained[0]:.1f}% of variance)")
    plt.ylabel(f"PC2 ({variance_explained[1]:.1f}% of variance)")
    plt.legend(title=nice_name.capitalize())
    plt.title(f"PCA of LUAD invasion/metastasis genes, colored by {nice_name}")
    plt.tight_layout()
    plt.show()

#%% 7. Top 5 positive and top 5 negative loadings for PC1 and PC2
# PSEUDOCODE:
#   each PC is a weighted mix of the 596 genes; the weights are called loadings
#   sort the loadings, take the 5 most negative and the 5 most positive
#   bar plot them (red = positive, blue = negative)
#   genes with the same sign go up together; opposite signs move in opposite directions
for i in [0, 1]:  # 0 = PC1, 1 = PC2
    loadings = pd.Series(pca.components_[i], index=X.columns).sort_values()
    print(f"PC{i+1}: {(loadings > 0).sum()} of {len(loadings)} genes have a positive loading")
    top_loadings = pd.concat([loadings.head(5), loadings.tail(5)])
    bar_colors = ["tab:red" if value > 0 else "tab:blue" for value in top_loadings]
    plt.figure(figsize=(7, 4.5))
    top_loadings.plot.barh(color=bar_colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel(f"PC{i+1} loading (unitless weight)")
    plt.ylabel("Gene")
    plt.title(f"Top 5 positive and negative PC{i+1} loadings")
    plt.tight_layout()
    plt.show()

#%% 8. K-means: elbow and silhouette plots to choose K
# PSEUDOCODE:
#   for K = 2, 3, ..., 10:
#     fit k-means on the 10 PC scores
#     save the inertia (total squared distance from samples to their cluster center)
#     save the silhouette score (how much closer samples are to their own cluster than the next one)
#   plot both against K
#     elbow plot  -> look for the K where adding clusters stops helping much
#     silhouette  -> higher is better (max is 1)
ks = range(2, 11)
inertia = []
sil = []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(PCs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(PCs, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].plot(ks, inertia, "o-")
axes[0].set_xlabel("Number of clusters (K)")
axes[0].set_ylabel("Inertia (within-cluster sum of squares)")
axes[0].set_title("Elbow plot")
axes[1].plot(ks, sil, "o-", color="tab:orange")
axes[1].set_xlabel("Number of clusters (K)")
axes[1].set_ylabel("Mean silhouette score")
axes[1].set_title("Silhouette plot")
fig.suptitle("Choosing K for k-means on the top 10 PCs (LUAD)")
plt.tight_layout()
plt.show()

for k, s in zip(ks, sil):
    print(f"K = {k}: silhouette = {s:.3f}")

#%% 9. Final k-means model and cluster plot
# PSEUDOCODE:
#   fit k-means with the chosen K
#     (during fitting: put K centroids down, assign each sample to its nearest centroid,
#      move each centroid to the mean of its samples, repeat until nothing changes)
#   plot PC1 vs PC2 colored by cluster, with the final centroids marked as X
K = 2
kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
cluster_names = [f"Cluster {c + 1}" for c in kmeans.labels_]   # 1, 2, ... instead of 0, 1, ...
clusters = pd.Series(cluster_names, index=PCs.index, name="K-means cluster")
centroids = kmeans.cluster_centers_[:, :2]                      # PC1 and PC2 of each centroid

plt.figure(figsize=(7, 5.5))
sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=clusters, hue_order=sorted(clusters.unique()),
                palette=sns.color_palette("Set2", K), s=30, alpha=0.8)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=200, color="black",
            edgecolor="white", label="Centroid", zorder=3)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}% of variance)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}% of variance)")
plt.legend(title="K-means cluster")
plt.title(f"K-means clusters (K = {K}) of LUAD samples on PC1 vs PC2")
plt.tight_layout()
plt.show()

print("Samples per cluster:")
print(clusters.value_counts().sort_index())

#%% 10. What is inside each cluster? (stage group and survival)
# PSEUDOCODE:
#   for stage group, then survival status:
#     count samples in each cluster x label combination (crosstab)
#     turn counts into fractions so each cluster's row adds up to 1
#     draw a heatmap with the fraction written in each box
for label, nice_name in [("stage_group", "Tumor stage group"), ("OS_status", "Overall survival status")]:
    counts = pd.crosstab(clusters, metadata[label])
    print(f"\nCounts, cluster x {nice_name.lower()}:")
    print(counts)
    fractions = pd.crosstab(clusters, metadata[label], normalize="index")
    plt.figure(figsize=(6, 3.5))
    sns.heatmap(fractions, vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f",
                cbar_kws={"label": "Fraction of cluster"})
    plt.xlabel(nice_name)
    plt.ylabel("K-means cluster")
    plt.title(f"{nice_name} makeup of each k-means cluster")
    plt.tight_layout()
    plt.show()
