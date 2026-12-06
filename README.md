## Scalable Product Duplicate Detection using Locality-Sensitive Hashing

Code for the individual paper of Sebastiaan van Helden (822236) for the course *Text Mining & Recommender Systems* (Erasmus University Rotterdam, FEM21037,2026/2027).

### What this project is about

Web shops sell the same TV under different titles and descriptions. Finding these duplicates by comparing every pair of products does not scale well, because the number of comparisons grows quadratically with the number of products. This project does the following:

1. It selects candidate pairs with Locality-Sensitive Hashing (LSH) on character
   K-shingles of the normalized product titles. The MinHash and LSH are implemented from
   scratch i.e. no LSH library is used. The shingle length K is chosen in the code (see below)
2. It classifies the candidate pairs with the Multi-component Similarity Method (MSM)
   (van Bezu et al., 2015), in which the plain cosine title similarity is replaced by a
   TF-IDF weighted cosine. This alternative weighting is the main contribution
3. Pairs from the same shop, of different brands or with a different screen size (within a certain tolerance) are never seen as
   duplicates
4. It evaluates the trade-off between the fraction of comparisons and pair quality (PQ),
   pair completeness (PC), F1\* and F1 over 30 bootstraps, for both the TF-IDF weighted version and
   the plain cosine version (the MSM benchmark)

The modelID of a product is only used to choose the clustering threshold ε on the training set
and to evaluate on the test set, never to find duplicates.

### Repository structure

| File | Content |
|---|---|
| `Code.py` | code with the pipeline: pre-processing, choice of K, shingling, MinHash, LSH, MSM, clustering, bootstrap evaluation, figures and error analysis |
| `lit_msmp.json` | F1 curve of MSMP (van Dam et al., 2016), digitized from the figure in the paper and used for the comparison in the main figure |
| `lit_msmpp.json` | F1 curve of MSMP+ (Hartveld et al., 2018), digitized from the figure in the paper. It is approximate and hence only used from 1% of the comparisons |
| `TVs-all-merged.json` | Dataset used in this paper |
| `README.md` | This file |

The data set `TVs-all-merged.json` is provided by the course and included in this repository.

### Structure of `Code.py`

| Step | Function(s) | What it does |
|---|---|---|
| Data | `load_products`, `true_duplicates` | Load the JSON into a DataFrame and build the true duplicate pairs from the modelID, used only for evaluation |
| Pre-processing | `preprocess_titles` | Normalize the titles, extract model words, the brand, the screen size and the IDF weight of every title word |
| Choice of K | `choose_k` | For K = 2, ..., 7: the mean share of the other titles in which a shingle occurs (Leskovec et al., Sect. 3.2.2: K should be large enough that a shingle occurs in few documents). The smallest K for which this share is below 0.2 is chosen|
| Representation | `shingle`, `vocabulary_sets` | Character K-shingles of the normalized titles, mapped to integer IDs |
| MinHash | `minhash` | 240 random hash functions h(x) = (ax + b) mod P, used for the signature matrix. P = 998244353, a sufficiently large prime number |
| LSH | `LSH` | Split the first b·r rows into b bands of r rows; products with an identical band become a candidate pair. Pairs from the same shop are assumed to not be possible and therefore excluded. The same shop would not sell the same TV twice |
| Duplicate detection | `msm_distances`, `predict_duplicates` | Pairs from the same shop, of different brands or with a screen size that differs more than 0.5 inch get an infinite dissimilarity; for the other pairs the MSM dissimilarity (key–value pairs, model words in the values, TF-IDF or plain cosine title similarity), followed by adapted single linkage clustering with threshold ε |
| Evaluation | `train_test_split`, `subset_pairs`, `evaluate_lsh`, `evaluate_pred`, `bootstrap_run` | Bootstrap that draws n products with replacement; train = drawn products (~63%), test = out-of-bag products. ε chosen on train; PQ / PC / F1\* / precision / recall / F1 and error counts on test |
| Output | `summarize`, `plot_tradeoff`, `load_literature`, `error_summary`, `error_table` | Figures, error analysis and a table of all false positives and false negatives |

The settings (maximum shingle share for choosing K, number of hash functions, the 13 (b, r) settings, the ε grid, the MSM
parameters α, γ, μ, δ, the number of bootstraps, screen-size tolerance and the seed) are at the top of `Code.py`.
The candidate values of K are given in the main part of `Code.py`.

###  How to use

Requirements: Python 3 with `numpy`, `pandas` and `matplotlib`.

```bash
pip install numpy pandas matplotlib
```

Put `Code.py`, `lit_msmp.json`, `lit_msmpp.json` and `TVs-all-merged.json` in one folder and run:

```bash
python Code.py
```

The run takes about 10 minutes, It runs both the TF-IDF weighted variant and the plain cosine variant with 30 bootstraps and the same seeds, so all results are reproducible.

###  Output

In the file names, K is the chosen shingle length (K4).

| File | Content |
|---|---|
| `choose_k.csv` | Per K: share of titles a shingle occurs in, PC at 1%, 5% and 10% of the comparisons, mean PC and its standard error over the 5 MinHash seeds |
| `results_all_bootstraps_MSM_tfidf{1,0}_K4.csv` | Results per bootstrap and per (b, r) setting (1 = TF-IDF, 0 = plain cosine); (b, r) = (0, 0) is the reference without LSH |
| `results_mean_MSM_tfidf{1,0}_K4.csv` | Mean over the 30 bootstraps per (b, r) setting (tables in the paper) |
| `errors_MSM_tfidf{1,0}_K4.csv` | Mean number of true positives, false negatives (per cause) and false positives per test set, without LSH and at (b, r) = (60, 4) |
| `errors_all_MSM_tfidf1_K4.csv` | Every false positive and false negative of all bootstraps for the TF-IDF version, with its cause, the MSM distance, whether the modelIDs only differ by a hyphen or capital, whether both titles contain a model number, and the shops, modelIDs and titles of both products |
| `lsh_tradeoff_main.pdf` / `.png` | PC and F1 against the fraction of comparisons, compared with MSMP, MSMP+ and MSM from the literature |
| `lsh_tradeoff_appendix.pdf` / `.png` | PQ and F1\* against the fraction of comparisons |

The console output additionally shows the table used to choose K and the chosen K, the share of false
negatives with a title without a model number, and the number of bootstraps in which the TF-IDF version
obtains a higher F1 than the plain cosine version per (b, r) setting (both reported in the paper).

The fraction of comparisons is relative to all pairs of products from different shops,
which are the comparisons MSM makes without LSH (as in van Dam et al., 2016).

### References

- van Bezu, R., Borst, S., Rijkse, R., Verhagen, J., Frasincar, F., Vandic, D.: Multi-component similarity method for Web product duplicate detection. SAC 2015, pp. 761–768.
- van Dam, I., van Ginkel, G., Kuipers, W., Nijenhuis, N., Vandic, D., Frasincar, F.: Duplicate detection in web shops using LSH to reduce the number of computations. SAC 2016, pp. 772–779.
- Hartveld, A., van Keulen, M., Mathol, D., van Noort, T., Plaatsman, T., Frasincar, F., Schouten, K.: An LSH-based model-words-driven product duplicate detection method. CAiSE 2018, LNCS 10816, pp. 149–161.
- Leskovec, J., Rajaraman, A., Ullman, J.D.: Mining of Massive Datasets, 3rd edn. Cambridge University Press (2020).
