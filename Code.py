
"""
Code for personal paper Sebastiaan van Helden (822236)

Course: Text Mining & Recommender Systems
Tutor: dr. F (Flavius) Frasincar, Erasmus University Rotterdam

Date: October-December 2026 (block 2, courseyear 2026/2027)

"""

#import packages
import json
import re   
import itertools
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


#Never changing variables
seed = 2026
data_file_name = 'TVs-all-merged.json'
MAX_SHARE = 0.2  #a shingle may occur on average in at most 20% of the other titles (MMDS rule)


N_hash = 240
br_grid = [(240, 1),                                  # t ≈ 0.004 (almost everything)
           (120, 2), (55, 2), (29, 2),                # t ≈ 0.09, 0.14, 0.19
           (76, 3), (42, 3),                          # t ≈ 0.24, 0.29
           (60, 4), (45, 4),                          # t ≈ 0.36, 0.39
           (48, 5), (37, 5),                          # t ≈ 0.46, 0.49
           (40, 6), (34, 7), (26, 9)]                 # t ≈ 0.54, 0.60, 0.70
eps_grid = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]   # clustering threshold (tuned on train)

# MSM parameters: alpha, gamma, mu from van Bezu. Delta own choice
ALPHA = 0.602    #title cosine above this -> title similarity = 1
GAMMA = 0.756    #key similarity threshold
DELTA = 0.4      #weight of model-word similarity in title similarity
MU    = 0.650    #weight of the title component
P = 998244353    #Prime number large enough to account for algorithm
N_boot=30        #number of bootstrap runs
SIZE_TOL = 0.5   #screen sizes tolerance to evade rounding errors --> 39,6 will be in the tolerance of 40





'''
=============
Functions
=============
'''




def load_products(file_name):
    #in: JSON file
    #out: dataframe for rest of file
    
    with open(file_name, "r", encoding="utf-8") as file:
        data = json.load(file)

    records = []
    for model_id, products in data.items():
        for product in products:
            records.append({
                "shop": product["shop"],
                "title": product["title"],
                "modelID": product["modelID"],          #only used for evaluation and train set
                "featuresMap": product["featuresMap"],  
            })

    df = pd.DataFrame(records)
    df.insert(0, "product_id", range(len(df)))  #unqiue identifier per record
    
    return df





def true_duplicates(df):
    #in: dataframe
    #out: true duplicates
            
    pairs = set()
    for model_id, group in df.groupby("modelID")["product_id"]:
        ids = list(group)                               #product_ids with this modelID
        for i, j in itertools.combinations(ids, 2):     #all unique pairs within the group
            pairs.add((min(i, j), max(i, j)))
            
    return pairs
            

    


def preprocess_titles(df):
    #in:  titles and featuresMap
    #out: norm_titles, model_words, brands, sizes, idf
    
    #part 1: normalize the titles
    #part 2: model words 
    #part 3: brand 
    #part 4: idf per word 

    shops = ["newegg.com", "newegg", "bestbuy.com", "best buy", 'bestbuy',
             "thenerds.net", 'the nerds','thenerds', "amazon.com", 'amazon']

    norm_titles, model_words, brands, sizes = [], [], [], []
    
    #normaluze the title
    for title, features in zip(df["title"], df["featuresMap"]):
        #part 1: normalization
        t = title.lower()
        t = re.sub(r'(\d+(?:\.\d+)?)\s*(?:"|inches|inch|-inch)', r'\1inch', t)  #all types for 'inch'
        t = re.sub(r'(\d+)\s*-?\s*(?:hertz|hz)\b', r'\1hz', t)                  #all types for hz
        for shop in shops:
            t = t.replace(shop, " ")                                            #delete shopname
        t = re.sub(r'(?<=[a-z0-9])[-/](?=[0-9])|(?<=[0-9])[-/](?=[a-z])', '', t)  #remove ''-'' or ''/'' next to a digit, "lc-70le650u" -> "lc70le650u"
        t = re.sub(r'[\d.]+inch\s*diag(?:onal)?\.?', ' ', t)                       #remove measured 'diag' or 'diagonal' ("54.6inch diag.", "45.9inch diagonal")
        t = re.sub(r'\b(hdtv|led|lcd|class|tv)\b', ' ', t)          #remove template words
        t = re.sub(r'[^a-z0-9 ]', ' ', t)                                       #keep letters, digits, spaces
        t = re.sub(r'\s+', ' ', t).strip()
        norm_titles.append(t)


        #part 2: model words: words with both letters and digits
        mw = set()
        for w in t.split():
            if re.search(r'[a-z]', w) and re.search(r'[0-9]', w):
                mw.add(w)
        model_words.append(mw)
        

        #part 3: brand
        brand_keys = {"brand", "brand name", "brandname", "brand/manufacturer",
              "manufacturer", "manufacturer name", "mfr", "mfg", "make", "maker",
              "producer", "vendor", "company", "trademark"}          #possible brand keys in featuresMap
        
        brand = None
        for key, value in features.items():
            if key.lower().strip(': ') in brand_keys and value.strip():             #all keys lower case and without ':'
                brand = re.sub(r"[^a-z0-9]", "", value.lower().split()[0])          #if multiple values, use first word only: "LG Electronics" -> "lg"
                break                                                               
        
        if brand is None:                                                           #if no brand key 
            brand = t.split()[0] if t else ""                                       #first word of the normalized title --> shop names already removed
        brands.append(brand)
        
        
        
        #part 4: screen size
        size_keys = {"screen size", "screen size (measured diagonally)", "screen size class",
                     "display size", "diagonal size", "diagonal image size"}     
        
        size = None
        for key, value in features.items():
            if key.lower().strip(': ') in size_keys and value.strip():               #all keys lower case and without ':'
                size_hit = re.search(r'\d{2,3}(?:\.\d+)?', value)                    #first number of 2-3 digits: "46.9 in" -> 46.9
                if size_hit:
                    size = float(size_hit.group())
                    break

        if size is None:                                                             #if no size key
            size_hit = re.search(r'(\d{2,3}(?:\.\d+)?)inch', t)                      #in normalized title befroe the word 'inch'
            if size_hit:
                size = float(size_hit.group(1))
        sizes.append(size)                                                           #None if no size is found -> never block
        

    #part 5: idf(w) = log2(N / df(w))
    N = len(norm_titles)
    doc_freq = defaultdict(int)
    for t in norm_titles:
        for w in set(t.split()):
            doc_freq[w] += 1
    idf = {w: np.log2(N / c) for w, c in doc_freq.items()}                      #log base 2 as in lecture notes IDF formula
    
    return norm_titles, model_words, brands, sizes, idf





def shingle(title,k):
    #in: normalized titles
    #out: set of characters k-shingles
    #example: shingle("abcd", 2) == {"ab", "bc", "cd"}
        
    if len(title) < k:                          #if title<k, return the title otherwise empty
        if title:
            return {title} 
        else:
            return set()      
    
    shingle_set = set()
    for i in range(len(title) - k + 1):
        shingle_set.add(title[i:i + k])

    return shingle_set






def vocabulary_sets(shingle_sets):
    #in: sets of shigles
    #out: set of integers representing the shingled title for input MinHash
    
    vocab = {}
    title_id = []
    for S in shingle_sets:
        for s in sorted(S):
            vocab.setdefault(s, len(vocab))          #new shingle -> next free integer ID, otherwise will keep the same ID since other shingle set has it too
        ids = []
        for s in S:
            ids.append(vocab[s])                     #same shingle items in the vocabulary set 
        title_id.append(np.array(ids, dtype=np.int64))

    return title_id, len(vocab), vocab




        
def minhash(title_ids, n_hash, seed):
    #in: title_id's from vocabulary_sets function
    #out: signatures
    #picks minimum value per hash function over all shingles --> min shingle value
    #over all title_id's --> hash fucntion 1 makes values --> pikc the minimal one 

    #random hash fucntions. Make n_hash random values for a and b ranging from 1 and 0 until P
    rng = np.random.default_rng(seed)
    a = rng.integers(1, P, size=n_hash, dtype=np.int64)
    b = rng.integers(0, P, size=n_hash, dtype=np.int64)
    

    n = len(title_ids)
    sig = np.full((n_hash, n), P, dtype=np.int64) #fill n_hash times n matrix with P for the time being
    for j, ids in enumerate(title_ids):
        if len(ids) == 0:
            continue
        hashed = (a[:, None] * ids[None, :] + b[:, None]) % P       #=ax+b mod P random permuations a and b
        sig[:, j] = hashed.min(axis=1) #minhash value over column
    return sig
        




def LSH(sig_matr, b, r, shops=None):
    #in: signature matrix, b,r
    #out: candidate pairs
    #get signatures, make bands
    
    candidates = set()
    
    for band_idx in range(b):   
        #define the different bands of shape band= (r, n_products)
        start = band_idx * r
        end = start + r
        band = sig_matr[start:end]
        buckets = defaultdict(list)             #dict per band
        for j in range(band.shape[1]):
            key = tuple(band[:, j])             #column j: all r values of product j  --> make key
            buckets[key].append(j)              #products with same key get put together --> one bucket the same --> pair
        
        
        #once we have the hashing in the buckets
        for bucket in buckets.values():
            if len(bucket)>1:                                   #at least 2 products in bucket to have candidate pair
                for i, j in itertools.combinations(bucket, 2):
                    
                    #same-shop filter: a shop does not sell the same TV twice (tool for efficiency to reduce total number of candidate pairs)
                    if shops is not None and shops[i] == shops[j]:
                        continue
                    candidates.add((min(i, j), max(i, j)))
    
    #return candidate pairs
    return candidates



def evaluate_lsh(candidates, df_boot):
    #in: candidate pairs, bootsstrap sample
    #out: PC, PQ, F1_star, frac_of_comparison
    #get fractions PQ, PQ, F1*
    
    true_bootstrap = true_duplicates(df_boot)     #all true pairs within the boostrap subset
    LSH_true = candidates & true_bootstrap        #ijtersect of all true pairs in the bootstrap sample and what LSH caught
    
    n = len(df_boot)                              #number of products in the bootstrap sample
    shop_counts = df_boot["shop"].value_counts()
    n_all_pairs = n * (n - 1) / 2 - sum(c * (c - 1) / 2 for c in shop_counts)   #all cross-shop pairs = comparisons MSM makes without LSH
    
    
    #PC-score= Found duplicates / all possible duplicates
    if len(true_bootstrap) > 0:
        PC = len(LSH_true) / len(true_bootstrap)
    else:
        PC = 0.0


    #PQ-score= found duplicates / all candidates
    if len(candidates) > 0:
        PQ = len(LSH_true) / len(candidates)
    else:
        PQ = 0.0


    #F1* = harmonic mean of PQ and PC
    if PQ + PC > 0:
        F1_star = 2 * PQ * PC / (PQ + PC)             #harmonic mean of PQ and PC
    else:
        F1_star = 0.0


    #Fraction of comparisons --> i.e. sort of how much LSH reduced the number of total comparisons
    if n_all_pairs > 0:
        frac_of_comparison = len(candidates) / n_all_pairs
    else:
        frac_of_comparison = 0.0


    #return statement 
    return PC, PQ, F1_star, frac_of_comparison




def msm_distances(pairs, df, titles, model_words, brands, idf, sizes):
    #in:  pairs = candidate pairs to score 
    #out: dict {(i, j): MSM distance}
    #MSM similarity = theta1*KVP-sim + theta2*KVP-model-words + mu*title-sim (Bezu et al. 2015)
    #own contribution: title-sim uses TF-IDF weighted cosine instead of plain cosine

    #q-gram similarity between two strings
    def qgram_sim(a, b, q=3):
        a, b = "#" * (q - 1) + a + "#" * (q - 1), "#" * (q - 1) + b + "#" * (q - 1)   #padding as in MSM
        A = [a[k:k + q] for k in range(max(1, len(a) - q + 1))]
        B = [b[k:k + q] for k in range(max(1, len(b) - q + 1))]
        common = sum(min(A.count(g), B.count(g)) for g in set(A))
        return 2 * common / (len(A) + len(B))


    #normalized Levenshtein similarity
    def lev_sim(a, b):
        prev = list(range(len(b) + 1))
        for x, ca in enumerate(a, 1):
            cur = [x]
            for y, cb in enumerate(b, 1):
                cur.append(min(prev[y] + 1, cur[y - 1] + 1, prev[y - 1] + (ca != cb)))
            prev = cur
        return 1 - prev[-1] / max(len(a), len(b), 1)


    #title similarity (TMWM with TF-IDF cosine)
    #title similarity (TMWM with TF-IDF cosine) -- own contribution
    def title_sim(i, j):
        wi, wj = set(titles[i].split()), set(titles[j].split())      #word sets of both titles (TF = 1 for every word)

        #TF-IDF weights
        num = 0.0
        for w in wi & wj:                                             #numerator: words in both titles
            num += idf[w] ** 2                                        #idf(w) * idf(w): rare shared words (model numbers) count most
        
        len_i = 0.0
        for w in wi:                                                  #length of the TF-IDF vector of title i
            len_i += idf[w] ** 2
        
        len_j = 0.0
        for w in wj:                                                  #length of the TF-IDF vector of title j
            len_j += idf[w] ** 2
        den = np.sqrt(len_i) * np.sqrt(len_j)
        
        if den > 0:
            cos = num / den
        else:
            cos = 0.0
        
        
        if cos > ALPHA:                                       #titles almost identical
            return 1.0
        sim, mw_sims = cos, []
        for a in model_words[i]:
            for b in model_words[j]:
                letters_a, letters_b = re.sub(r'\d', '', a), re.sub(r'\d', '', b)
                digits_a, digits_b = re.sub(r'\D', '', a), re.sub(r'\D', '', b)
                if lev_sim(letters_a, letters_b) > 0.5:       #approximately same letter part
                    if digits_a != digits_b:
                        return -1                             #same type, other number -> title is different
                    mw_sims.append(lev_sim(a, b))
        if mw_sims:                                           #matching model words -> boost
            sim = DELTA * np.mean(mw_sims) + (1 - DELTA) * sim
        return sim


    
#preparation: KVPs, key matches between all unique keys
    kvps = [{k.lower().strip(': '): str(v).lower() for k, v in f.items()} for f in df["featuresMap"]]
    all_keys = sorted({k for kv in kvps for k in kv})
    key_match = defaultdict(dict)
    for a, b in itertools.combinations_with_replacement(all_keys, 2):
        s = qgram_sim(a, b)                 #get q-gram distance between KVP's
        if s > GAMMA:
            key_match[a][b] = s
            key_match[b][a] = s
    
    value_cache = {}
    shops = df["shop"].to_numpy()


    #MSM per pair
    dist = {}
    for (i, j) in pairs:
        if shops[i] == shops[j] or brands[i] != brands[j] or (sizes[i] is not None and sizes[j] is not None and abs(sizes[i] - sizes[j]) > SIZE_TOL):
            continue                                            #if come from same shop: blocked, it has different brand, or screen size differers too much 
                                                                #--> distance infinity --> no pair

        #part 1: KVPs with matching keys
        sim, w, m = 0.0, 0.0, 0
        rest_i, rest_j = set(kvps[i]), set(kvps[j])
        for ki in kvps[i]:
            for kj, key_s in key_match[ki].items():
                if kj in kvps[j]:
                    vals = (kvps[i][ki], kvps[j][kj])
                    if vals not in value_cache:
                        value_cache[vals] = qgram_sim(*vals)   #get q-gram distance between KVP's
                    sim += key_s * value_cache[vals]
                    w += key_s
                    m += 1
                    rest_i.discard(ki)
                    rest_j.discard(kj)
        if w > 0:
            avg_sim = sim / w
        else:
            avg_sim=0.0


        #part 2: model words (numbers) in the values of the non-matching KVPs 
        #only get the numbers in these nion-matching KVP's and do Jaccard on them
        #only the number itself is kept ("120hz" -> "120")
        mw_i = set()
        for k in rest_i:                                        #keys of product i without a match in product j
            for v in kvps[i][k].split():                        #every word of the value
                if re.fullmatch(r'\d+(\.\d+)?[a-z]*', v):
                    mw_i.add(re.match(r'\d+(\.\d+)?', v).group())

        mw_j = set()
        for k in rest_j:                                        #keys of product j without a match in product i
            for v in kvps[j][k].split():
                if re.fullmatch(r'\d+(\.\d+)?[a-z]*', v):
                    mw_j.add(re.match(r'\d+(\.\d+)?', v).group())

        if (mw_i | mw_j):
            mw_perc = len(mw_i & mw_j) / len(mw_i | mw_j)       #shared numbers / all numbers (Jaccard)
        else:
            mw_perc = 0.0
            

        #part 3: title with TF-IDF
        t_sim = title_sim(i, j)


        #part 4:combination of measures above
        min_features = min(len(kvps[i]), len(kvps[j]))
        if t_sim == -1:
            theta1 = m / min_features if min_features > 0 else 0.0
            theta1 = min(theta1, 1.0)
            h_sim = theta1 * avg_sim + (1 - theta1) * mw_perc
        else:
            theta1 = (1 - MU) * m / min_features if min_features > 0 else 0.0
            theta1 = min(theta1, 1 - MU)                                          #cap theta_1 to net exceed number of kvp's
            h_sim = theta1 * avg_sim + (1 - MU - theta1) * mw_perc + MU * t_sim
        dist[(i, j)] = 1 - h_sim


    return dist




def predict_duplicates(candidates, dist, eps):
    #in:  candidates = candidate pairs in this subset; dist = MSM distances; eps = clustering threshold
    #out: predicted duplicate pairs = all pairs inside a cluster
    #adapted single linkage: merge closest clusters first, never merge if any cross pair is
    #infinite (blocked or not a candidate), stop at distance eps

    links = sorted((dist[p], p) for p in candidates if p in dist and dist[p] < eps)            #non-blocked candidate pairs with distance < eps, sort values 
    cluster = {}                                              #product -> list of members (shared object)
    for d, (i, j) in links:
        ci, cj = cluster.get(i, [i]), cluster.get(j, [j]) #get cluster of i and j. No proiduct in it, then cluster of itself
        if ci is cj:                                        #i and j are already in the same cluster
            continue
        allowed = all((min(a, b), max(a, b)) in dist and (min(a, b), max(a, b)) in candidates   #if found by LSH and not blocked, for every pair
                      for a in ci for b in cj)
        if allowed:
            merged = ci + cj
            for x in merged:
                cluster[x] = merged         #make one cluster with all items for the same model

    predicted = set()
    for members in {id(c): c for c in cluster.values()}.values():       #get memmber of every cluster
        for a, b in itertools.combinations(sorted(members), 2):         #all pairs within a cluster are predicted duplicates
            predicted.add((a, b))
    
    return predicted




def evaluate_pred(pred, true):
    #in: preductions, true pairs
    #out: performance statistics precision, recall, F1
    
    #true positive: intersect of pred and true
    true_pos = pred & true
    

    #precision
    if len(pred)>0:
        precision=len(true_pos)/len(pred)
    else:
        precision=0
    
    #recall
    if len(true)>0:
        recall=len(true_pos)/len(true)
    else:
        recall=0
    
    #F1
    if recall>0 and precision>0:
        F1=(2*precision*recall)/(precision+recall)
    else:
        F1=0
    
    return precision, recall, F1




def bootstrap_run(df, cand_full, dist, seed, br_grid, eps_grid):
    #in:  df           = full DataFrame
    #     cand_full    = dict {(b, r): candidate pairs on full data 
    #     dist         = MSM distances of all candidate pairs (computed once)
    #     seed         = seed for this bootstrap
    #     br_grid      = list of (b, r)
    #     eps_grid     = list of clustering thresholds to try on train
    #out: list of dicts, one per (b, r), with TEST results

    results = []

    #1. split (once per bootstrap)
    train_ids, test_ids = train_test_split(df, seed)             
    df_train = df.iloc[train_ids]                       #split on selfmade prod_id's
    df_test  = df.iloc[test_ids]                        #split on selfmade prod_id's
    true_train = true_duplicates(df_train)
    true_test  = true_duplicates(df_test)


    for (b, r) in br_grid:
        cand_train = subset_pairs(cand_full[(b, r)], train_ids)         #split on selfmade prod_id's
        cand_test  = subset_pairs(cand_full[(b, r)], test_ids)          #split on selfmade prod_id's


        #2.train: choose eps with highest F1 #keeps highest eps 
        best_eps, best_F1 = None, -1
        for eps in eps_grid:
            pred_train=predict_duplicates(cand_train, dist, eps)
            precision_train, recall_train, F1_train=evaluate_pred(pred_train, true_train)
            if F1_train>best_F1:            #only if higher we save and update  the eps
                best_eps=eps                #eps stays locally, hence pred_train and evaluative measures too only for best eps
                best_F1=F1_train
                
        
        #3.test: LSH quality
        PC, PQ, F1_star, frac_of_comparison=evaluate_lsh(cand_test, df_test)


        #4.test: detection with best_eps
        pred_test=predict_duplicates(cand_test, dist, best_eps)
        precision_test, recall_test, F1_test=evaluate_pred(pred_test, true_test)


        #5.test: error analysis
        
        true_cand = true_test & cand_test
        
        fn_lsh = len(true_test - cand_test)                             #never compared due to LSH or same-shop filter
        fn_block = sum(1 for p in true_cand if p not in dist)           #compared, but blocked due to different brand or size
        fn_eps = len(true_cand - pred_test) - fn_block                  #compared, but distance not below eps
        
        false_pos = pred_test - true_test
        fp_direct = sum(1 for p in false_pos if dist[p] < best_eps)     #distance below eps itself
        fp_MSM = len(false_pos) - fp_direct                           #only predicted via the MSM clustering
        
        model_norm = df["modelID"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True).to_numpy()
        fp_label = sum(1 for (i, j) in false_pos if model_norm[i] == model_norm[j])  #modelIDs differ only by hyphen/case



        #6.store results
        results.append({
            "seed": seed, "b": b, "r": r, "eps": best_eps, 
            "PC": PC ,"PQ": PQ, "F1_star": F1_star, "fraction": frac_of_comparison,
            "precision": precision_test, "recall": recall_test, "F1": F1_test,
            "n_true": len(true_test), "TP": len(pred_test & true_test),
            "FN_lsh": fn_lsh, "FN_block": fn_block, "FN_eps": fn_eps,
            "FP_direct": fp_direct, "fp_MSM": fp_MSM, "FP_label": fp_label
        })

    return results




def train_test_split(df, seed):
    #in:  full imported df, seed of this bootstrap
    #out: train and test set as product_ids
    #regular bootstrap: draw n products with replacement; train = every drawn product once (~63%),
    #test = all products never drawn (out-of-bag)

    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(df), size=len(df))
    train_set = np.unique(draw)
    test_set = np.setdiff1d(np.arange(len(df)), train_set)
    return train_set, test_set



def subset_pairs(pairs, ids):
    #in:  pairs = set of (product_id, product_id); ids = product_ids of the subset
    #out: only the pairs where both products are in ids
    
    full_set=set()
    for i in ids:
        full_set.add(i)
        
    subset=set()
    for (i,j) in pairs:
        if i in full_set and j in full_set:
            subset.add((i,j))
            
    return subset



    
def summarize(results):
    #in:  results = DataFrame with one row per (bootstrap, b, r); (0, 0) = no-LSH reference
    #out: mean, 10th and 90th percentile per (b, r) for the LSH settings (sorted on fraction) + no-LSH row

    metrics = ["fraction", "PQ", "PC", "F1_star", "F1"]
    grouped = results.groupby(["b", "r"])[metrics]
    mean, low, high = grouped.mean(), grouped.quantile(0.10), grouped.quantile(0.90) #get bootstrap quantiles

    ref = mean.loc[(0, 0)]                                   #no LSH reference
    keep = (mean.index != (0, 0)) & (mean["fraction"] > 0)   #LSH points with candidates
    order = mean[keep]["fraction"].sort_values().index
    
    return mean.loc[order], low.loc[order], high.loc[order], ref



def load_literature():
   #in:  lit_msmp.json and lit_msmpp.json --> F1 curves  digitized from Fig. 4 in van Dam et al. (2016) and Fig. 5 in Hartveld et al. (2018)
    #out: arrays with (fraction of comparisons, F1) for MSMP and MSMP+
    #MSMP+ figure is a raster image: below 1% of the comparisons the curve cannot be read reliably -> left out 

    with open("lit_msmp.json") as file:
        msmp = np.array(json.load(file)["MSMP"])
    with open("lit_msmpp.json") as file:
        msmpp = np.array(json.load(file)["MSMP+"])
    msmp = msmp[msmp[:, 0] >= 0]
    msmpp = msmpp[::3]
    msmpp = msmpp[msmpp[:, 0] >= 0.01]
    return msmp, msmpp




def plot_tradeoff(res_tfidf, res_plain, panels, filename, literature=False):
    #in:  results of both variants, panels = list of (column, axis label), filename (.pdf)
    #     literature = True: F1 panel also shows MSMP, MSMP+ and MSM from the papers (no-LSH lines left out)
    #out: saves a 1 x len(panels) figure against the fraction of comparisons
    #PQ, PC and F1* only depend on LSH -> one line F1 -> both variants

    #Get colours
    blue, orange, muted, grid = "#2a78d6", "#eb6834", "#6b6a64", "#e4e3df"
    green, purple = "#1baf7a", "#8a5cc2"
    
    #set settings and construct figure
    plt.rcParams.update({"font.size": 9})
    T, Pl = summarize(res_tfidf), summarize(res_plain)
    fig, axes = plt.subplots(1, len(panels), figsize=(8, 3.1))
    for ax, (col, label) in zip(axes, panels):
        if col == "F1" and literature:
            series = [(T, blue, "o", "MSM + TF-IDF"), (Pl, orange, "s", "MSM, plain cosine")]
        elif col == "F1":
            series = [(T, blue, "o", "MSM + TF-IDF"), (Pl, orange, "s", "MSM (plain cosine)")]
        else:
            series = [(T, blue, "o", "LSH (mean)")]

        for (mean, low, high, ref), color, marker, name in series:
            ax.fill_between(mean["fraction"], low[col], high[col], color=color, alpha=0.15, lw=0)
            ax.plot(mean["fraction"], mean[col], color=color, lw=2, marker=marker, ms=4.5, label=name)
            if col == "PC" or (col == "F1" and not literature):   #no-LSH reference as dashed line
                ax.axhline(ref[col], color=color if col == "F1" else muted, lw=1, ls="--",
                           label=f"{name}, no LSH" if col == "F1" else "No LSH")
        if col != "F1":
            ax.fill_between([], [], [], color=blue, alpha=0.15, label="10th–90th percentile")
        if col == "F1" and literature:                       #results as reported in the papers
            msmp, msmpp = load_literature()
            ax.plot(msmp[:, 0], msmp[:, 1], color=green, lw=1.8, ls="--", label="MSMP [3]")
            ax.plot(msmpp[:, 0], msmpp[:, 1], color=purple, lw=1.8, ls="-.", label="MSMP+ [4]")
            ax.axhline(0.475, color=muted, lw=1, ls=":", label="MSM [2]")

        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Fraction of comparisons")
        ax.set_ylabel(label)
        ax.grid(color=grid, lw=0.6, which="both")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if col == "F1" and literature:
            ax.set_xlim(left=5e-4)                           #same x-range as our LSH settings
            ax.legend(fontsize=7, frameon=False, loc="lower right", ncol=2)
        else:
            ax.legend(fontsize=7, frameon=False, loc="upper right" if col in ("PQ", "F1_star") else "lower right")

    fig.tight_layout()
    fig.savefig(filename)
    fig.savefig(filename.replace(".pdf", ".png"), dpi=220)
    plt.close(fig)





def error_summary(results, settings):
    #in:  results of one variant, 
    #settings = list of (b, r) with (0, 0) being no LSH
    #out: DataFrame with mean TP, FN and FP per test set

    rows = []
    for (b, r) in settings:
        d = results[(results["b"] == b) & (results["r"] == r)]
        row = {"(b, r)": "no LSH" if b == 0 else f"({b}, {r})"}
        for col in ["n_true", "TP", "FN_lsh", "FN_block", "FN_eps", "FP_direct", "fp_MSM", "FP_label"]:
            row[col] = d[col].mean()                         #mean over the bootstraps
        row["FN"] = row["FN_lsh"] + row["FN_block"] + row["FN_eps"]
        row["FP"] = row["FP_direct"] + row["fp_MSM"]
        rows.append(row)
        
    summary = pd.DataFrame(rows).set_index("(b, r)")
    return summary



def error_table(df, model_words, dist, results, cand_full, settings, filename):
    #in:  df, model words, MSM distances, results, candidate pairs per (b, r),
    #     settings = list of (b, r) with (0, 0) being no LSH; filename of the output CSV
    #out: CSV with every false positive (FP) and false negative (FN) of every bootstrap, with its cause
    #     FN cause: same shop / not a candidate (LSH) / blocked (brand, size) / distance >= eps
    #     FP cause: direct (distance < eps) / via clustering; label_issue = modelIDs only differ by hyphen/case

    unit = re.compile(r'^\d+(\.\d+)?(inch|hz|p|i|k|w|ms|d)$')               #model words that are only a unit
    has_code = [any(not unit.match(w) for w in mw) for mw in model_words]      #title contains a model number
    model_norm = df["modelID"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True).to_numpy()
    shops, titles, ids = df["shop"].to_numpy(), df["title"].to_numpy(), df["modelID"].to_numpy()

    rows = []
    for (b, r) in settings:
        for s in sorted(results["seed"].unique()):
            eps = results[(results["seed"] == s) & (results["b"] == b) & (results["r"] == r)]["eps"].iloc[0]
            train_ids, test_ids = train_test_split(df, s)
            cand_test = subset_pairs(cand_full[(b, r)], test_ids)
            true_test = true_duplicates(df.iloc[test_ids])
            pred_test = predict_duplicates(cand_test, dist, eps)

            errors = [("FN", p) for p in true_test - pred_test] + [("FP", p) for p in pred_test - true_test]
            for kind, (i, j) in errors:
                if kind == "FN":
                    if shops[i] == shops[j]:
                        cause = "same shop"
                    elif (i, j) not in cand_test:
                        cause = "not a candidate (LSH)"
                    elif (i, j) not in dist:
                        cause = "blocked (brand or size)"
                    else:
                        cause = "distance >= eps"
                else:
                    cause = "direct" if dist[(i, j)] < eps else "via clustering"
                
                rows.append({
                    "setting": "no LSH" if b == 0 else f"({b}, {r})", "seed": s, "eps": eps,
                    "type": kind, "cause": cause, "distance": dist.get((i, j), np.inf),
                    "label_issue": kind == "FP" and model_norm[i] == model_norm[j],
                    "model_number_both": has_code[i] and has_code[j],
                    "shop_i": shops[i], "shop_j": shops[j], "modelID_i": ids[i], "modelID_j": ids[j],
                    "title_i": titles[i], "title_j": titles[j]})

    table = pd.DataFrame(rows)
    table.to_csv(filename, index=False)

    #short summary: how often does a pair with distance >= eps miss a model number in one of the titles?
    fn_eps = table[(table["setting"] == "no LSH") & (table["cause"] == "distance >= eps")]
    print(f"\nAll errors written to {filename} ({len(table)} rows)")
    print(f"FN with distance >= eps (no LSH): {1 - fn_eps['model_number_both'].mean():.1%} have a title without "
          f"model number, compared to {1 - np.mean(has_code):.1%} of all titles")
    
    return table





def choose_k(titles, K_values, max_share):
    #in:  normalized titles, shingle lengths to try, maximum allowed shingle share
    #out: chosen K and a table per K with the mean share of the other titles a shingle occurs in
    #MMDS Sect. 3.2.2: K should be large enough that a shingle is unlikely to occur in many documents
    #rule: smallest K whose mean shingle share is below max_share: smallest -> keeps most similarity between titles)

    n = len(titles)
    rows = []
    for k in K_values:
        sets = [shingle(t, k) for t in titles]

        doc_freq = defaultdict(int)                          #number of titles in which each shingle occurs
        for S in sets:
            for s in S:
                doc_freq[s] += 1
        share = []
        for S in sets:
            for s in S:
                share.append((doc_freq[s] - 1) / (n - 1))    #share of the other titles containing s
        rows.append({"K": k, "shingle_share": np.mean(share)})

    table = pd.DataFrame(rows).set_index("K")

    K = None
    for k in K_values:                                       #K_values in increasing order
        if table.loc[k, "shingle_share"] < max_share:       #choose smallest K for which single_share is < 0.2
            K = k
            break
    return K, table



'''
=============
Main
=============
'''
if __name__ == "__main__":
    print('Import data')
    #data, shops, no-LSH part
    df = load_products(data_file_name)
    assert len(df) == 1624 and df["product_id"].is_unique
    titles, model_words, brands, sizes, idf_tfidf = preprocess_titles(df)
    shops = df["shop"].to_numpy()
    
    
    #Choice of the shingle length K
    K, k_table = choose_k(titles, [2, 3, 4, 5, 6, 7], MAX_SHARE)
    k_table.to_csv("choose_k.csv")
    print(k_table.round(3).to_string())
    print(f"Chosen K = {K}")
    
    n = len(df)
    ref_pairs = {(i, j) for i in range(n) for j in range(i + 1, n) if shops[i] != shops[j]}
    grid = br_grid + [(0, 0)]

    print('Start LSH process')
    #representation
    shingle_sets = [shingle(t, K) for t in titles]
    id_sets, vocab_size, vocab = vocabulary_sets(shingle_sets)
    sig = minhash(id_sets, N_hash, seed)

    #LSH once per (b, r), same for both variants
    cand_full = {}
    for b, r in br_grid:
        cand_full[(b, r)] = LSH(sig[:b * r], b, r, shops)
    cand_full[(0, 0)] = ref_pairs

    #cosine without (plain cosine) and with TF-IDF weights
    #MSM distances once per variant (do not depend on the split)
    all_dist = {}
    for use_tfidf in (True, False):
        idf = idf_tfidf if use_tfidf else {w: 1.0 for w in idf_tfidf}    #plain cosine = all words equal weight
        all_dist[use_tfidf] = msm_distances(ref_pairs, df, titles, model_words, brands, idf, sizes)
        print(f"TF-IDF = {use_tfidf}, MSM distances computed for {len(all_dist[use_tfidf])} non-blocked pairs")

    #regular bootstrap (out-of-bag test sets)
    all_res = {}
    for use_tfidf in (True, False):
        boot_results = []
        for boot in range(N_boot):
            boot_results += bootstrap_run(df, cand_full, all_dist[use_tfidf], seed + boot, grid, eps_grid)
            print(f"TF-IDF = {use_tfidf}: bootstrap {boot + 1}/{N_boot} done")

        results = pd.DataFrame(boot_results)
        results.to_csv(f"results_all_bootstraps_MSM_tfidf{int(use_tfidf)}_K{K}.csv", index=False)

        #results table
        metrics = ["fraction", "PQ", "PC", "F1_star", "precision", "recall", "F1", "eps"]
        mean = results.groupby(["b", "r"])[metrics].mean().sort_values("fraction")
        mean.to_csv(f"results_mean_MSM_tfidf{int(use_tfidf)}_K{K}.csv")
        print(mean.round(4).to_string())
        all_res[use_tfidf] = results

    #figures: main text (PC, F1 with literature) and appendix (PQ, F1*)
    plot_tradeoff(all_res[True], all_res[False], [("PC", "Pair completeness (PC)"), ("F1", "$F_1$")],
                  "lsh_tradeoff_main.pdf", literature=True)
    plot_tradeoff(all_res[True], all_res[False], [("PQ", "Pair quality (PQ)"), ("F1_star", "$F_1^*$")],
                  "lsh_tradeoff_appendix.pdf")

    #error analysis: mean counts per test set
    for use_tfidf in (True, False):
        errors = error_summary(all_res[use_tfidf], [(0, 0), (60, 4)])
        errors.to_csv(f"errors_MSM_tfidf{int(use_tfidf)}_K{K}.csv")
        print(f"\nMean errors per test set, TF-IDF = {use_tfidf}:")
        print(errors.round(1).to_string())
    error_table(df, model_words, all_dist[True], all_res[True], cand_full, [(0, 0), (60, 4)],
                f"errors_all_MSM_tfidf1_K{K}.csv")

    #paired comparison per bootstrap: number of bootstraps in which TF-IDF has a higher F1 than plain cosine
    paired = all_res[True].merge(all_res[False], on=["seed", "b", "r"], suffixes=("_tfidf", "_plain"))
    paired["tfidf_wins"] = paired["F1_tfidf"] > paired["F1_plain"]
    wins = paired.groupby(["b", "r"])["tfidf_wins"].sum()
    print(f"\nBootstraps in which TF-IDF beats plain cosine (out of {N_boot}):")
    print(wins.to_string())
    
    
    
    
