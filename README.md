# BME 2315 Module 4: Predicting LUAD Stage from Invasion and Metastasis Genes

Ashlee Hyun and Vincent LaGrua

We tested whether RNA-seq expression of Tissue Invasion and Metastasis hallmark genes can classify early-stage (I-II) vs. late-stage (III-IV) lung adenocarcinoma (LUAD) using TCGA data. We used PCA and k-means clustering for exploration, then logistic regression with cross-validation as our classifier.

## Files
- `Module4_FinalProject.ipynb`: final notebook with all methods, results, and figures
- `Module4_ProjectCheckIn.ipynb`: project check-in (Part 1 only)
- `part1_PCA_clustering_LUAD.py`: Part 1 code (PCA and k-means)
- `part2_3_classify_LUAD.py`: Parts 2 and 3 code (classifier training and testing)

## Data
The course data files (`train_expression_log2TPM.csv`, `train_metadata.csv`, `test_expression_log2TPM.csv`, `test_metadata.csv`, `hallmark_genes_core.csv`) are not included because of file size. Put them in the same folder as the code, or set `DATA_FOLDER` at the top of each file.

## Main result
Our final model (top 10 PCs, balanced logistic regression) reached a test balanced accuracy of 0.51, so invasion gene expression alone did not reliably predict stage.
