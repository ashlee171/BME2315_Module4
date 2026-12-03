# part1_PCA_clustering.py
# BME 2315 Fall 2026, Module 4, Part 1: PCA and clustering of TCGA RNA-seq data (example template)
# Example question: Do genes from the "Resisting Cell Death" hallmark separate cancer types?
# Modify this script based on your own project question (cancer type(s) and cancer hallmark of interest)

#%% Import required packages. 'pip install scikit-learn' if you don't have it yet.
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from matplotlib.lines import Line2D
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram

#%% 1. Load data
expression = pd.read_csv('train_expression_log2TPM.csv', index_col=0)  # training TCGA expression data
metadata = pd.read_csv("train_metadata.csv", index_col=0)  # training metadata
hallmarks = pd.read_csv("hallmark_genes_core.csv") # one column per hallmark

#%%  2. Filter genes based on hallmark and samples based on metadata
HALLMARK = "Resisting Cell Death"           # column name(s) in hallmark_genes_core.csv
genes = hallmarks[HALLMARK].dropna()        # drop the NA values in hallmark column
X = expression[genes]                       # expression data for selected hallmark
metadata = metadata.loc[X.index]               # match metadata rows to expression rows using the sample ID

print(f"{X.shape[1]} genes, {X.shape[0]} samples") # print the number of genes and samples

#%% 3. Plot the top 10 most highly expressed genes across samples
top10 = X.mean().nlargest(10).index 
sns.boxplot(data=X[top10], fliersize=0.5)
plt.xlabel("Gene")
plt.ylabel("Expression (log2(TPM))")
plt.xticks(rotation=45)
plt.title("Top 10 most highly expressed genes")
plt.tight_layout()
plt.show()

#%% 4. Perform PCA
Z = StandardScaler().fit_transform(X) # z-score each gene before PCA
pca = PCA(n_components=10) # create PCA model based on selected number of principal components 
PCs = pd.DataFrame(pca.fit_transform(Z), index=X.index, columns=[f"PC{i+1}" for i in range(10)]) # get the PCA scores for each sample and store in a DataFrame
variance_explained = pca.explained_variance_ratio_ * 100   # % variance explained by each PCA

# Bar plot of % variance explained by each PC
plt.bar(PCs.columns, variance_explained)
plt.xlabel("Principal component")
plt.ylabel("% variance explained")
plt.title("Variance explained by each PC")
plt.tight_layout()
plt.show()

#%% 5. Make scatterplot of PCA results, colored by metadata category
metadata_label = "cancer_type" # label by cancer_type
plt.figure(figsize=(8, 6))
sns.scatterplot(x=PCs["PC1"], y=PCs["PC2"], hue=metadata[metadata_label], s=12, palette="husl") # plotting PC1 vs. PC2
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title=metadata_label)
plt.title("PCA colored by " + metadata_label)
plt.tight_layout()
plt.show()

#%% 6. Plot the top 5 positive and top 5 negative PC1 loadings
loadings = pd.Series(pca.components_[0], index=X.columns).sort_values()
pd.concat([loadings.head(5), loadings.tail(5)]).plot.barh()
plt.xlabel("PC1 loading")
plt.ylabel("Gene")
plt.title("Genes contributing most to PC1")
plt.tight_layout()
plt.show()

#%% 6. Perform hierarchical clustering (euclidean distance, ward linkage)
K = 4 # initial number of clusters to try
tree = linkage(PCs, method="ward", metric="euclidean") # customize the method and metric if you choose
hier_labels = fcluster(tree, t=K, criterion="maxclust") 

# Dendrogram: the dashed line shows where the tree is cut into K clusters
cut = (tree[-K, 2] + tree[-(K - 1), 2]) / 2   # height at which the tree splits into K clusters
dendrogram(tree, truncate_mode="lastp", p=30, color_threshold=cut, leaf_rotation=90, leaf_font_size=7) # plot truncated dendrogram
plt.axhline(cut, color="k", linestyle="--", label=f"Cut at K = {K}") 
plt.legend()
plt.xlabel("Samples per branch (tree truncated to 30 branches)")
plt.ylabel("Ward distance")
plt.title(f"Hierarchical clustering dendrogram")
plt.tight_layout()
plt.show()

# Scatterplot colored by the hierarchical clusters
plot_df = PCs[["PC1", "PC2"]].assign(cluster=hier_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"Hierarchical clusters, K = {K}")
plt.tight_layout()
plt.show()

#%% 7. Perform K-means clustering: elbow and silhouette plots to choose K
ks = range(2, 11)
inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(PCs)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(PCs, km.labels_))

# Elbow plot
plt.plot(ks, inertia, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow plot")
plt.show()

# Silhouette plot
plt.plot(ks, sil, "o-")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("Silhouette plot")
plt.show()

# Final k-means model. During fitting, the centroids are updated repeatedly: samples are assigned to the nearest centroid,
# each centroid moves to the mean of its samples, and this repeats until the assignments stop changing.
# After fitting, the centroids are fixed (one row per cluster, one column per PC).
kmeans = KMeans(n_clusters=K, n_init=10, random_state=0).fit(PCs)
km_labels = kmeans.labels_
centroids = kmeans.cluster_centers_[:, :2]   # PC1 and PC2 coordinates of each centroid, for plotting

# Scatterplot colored by the k-means clusters
plot_df = PCs[["PC1", "PC2"]].assign(cluster=km_labels)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=plot_df, x="PC1", y="PC2", hue="cluster", palette=sns.color_palette("tab10", K), s=18, alpha=0.7)
plt.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=150, color="black", edgecolor="white", label="Centroid", zorder=3) # final centroids
plt.xlabel(f"PC1 ({variance_explained[0]:.1f}%)")
plt.ylabel(f"PC2 ({variance_explained[1]:.1f}%)")
plt.legend(title="Cluster")
plt.title(f"K-means clusters, K = {K}")
plt.tight_layout()
plt.show()

#%% Additonal exploration: plot fraction of cancer types in each cluster 
ct = pd.crosstab(km_labels, metadata[metadata_label], normalize="index")   # each row sums to 1
sns.heatmap(ct, vmin = 0, vmax = 1, cmap="viridis", cbar_kws={"label": "Fraction of cluster"})
plt.xlabel(metadata_label); plt.ylabel("Cluster")
plt.show()