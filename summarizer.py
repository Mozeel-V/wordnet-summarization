import sys, os, re, math
from collections import defaultdict, Counter
import numpy as np

import nltk
from nltk.corpus import wordnet as wn, stopwords
from nltk import pos_tag, word_tokenize, sent_tokenize
from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures

# need to run only first time
# nltk.download('punkt'); nltk.download('averaged_perceptron_tagger') nltk.download('averaged_perceptron_tagger_eng')
# nltk.download('wordnet'); nltk.download('omw-1.4'); nltk.download('stopwords')

_get_synsets_cache = {} # to reduce wordnet calls

# small Helper Functions (preprocessing)
def read_text(path):
    with open(path, 'r', errors='ignore') as f:
        return f.read()

def normalize(txt):
    txt = re.sub(r'\s+',' ', txt)
    txt = txt.strip()
    return txt

def split_sentences(text):
    text = normalize(text)
    return sent_tokenize(text) # from nltk

def pos_tagging(sent):
    toks = word_tokenize(sent)
    return toks, pos_tag(toks)

def is_content(tag) -> bool:
    return tag.startswith(('N','V','J','R')) # Nouns, Verbs, Adjectives, and Adverbs

def detect_collocations(all_tokens_lower, min_freq=2, top_k=30): # for bigram phrases
    measures = BigramAssocMeasures()
    finder = BigramCollocationFinder.from_words(all_tokens_lower)
    finder.apply_freq_filter(min_freq)
    scored = finder.score_ngrams(measures.pmi)
    scored.sort(key=lambda x: x[1], reverse=True)
    phrases = set('_'.join(bg) for (bg, _) in scored[:top_k])
    return phrases

def apply_collocations(tokens, collocation_set):
    out, i = [], 0
    while i < len(tokens):
        if i+1 < len(tokens):
            pair = tokens[i].lower() + '_' + tokens[i+1].lower()
            if pair in collocation_set:
                out.append(pair)
                i += 2
                continue
        out.append(tokens[i])
        i += 1
    return out

def remove_stopwords(tokens):
    stopset = set(stopwords.words('english'))
    updated = [t for t in tokens if t.lower() not in stopset and re.search(r'\w', t)]
    return updated

# combined step 1
def preprocess(text):
    sentences = split_sentences(text)

    toks_per_sent, pos_per_sent = [], []
    for s in sentences:
        toks, tags = pos_tagging(s)
        toks_per_sent.append(toks)
        pos_per_sent.append(tags)

    all_tokens = [w for sent in toks_per_sent for w in sent]
    collocations = detect_collocations([w.lower() for w in all_tokens])

    toks_colloc = [apply_collocations(sent, collocations) for sent in toks_per_sent]
    tokens_updated = [remove_stopwords(sent) for sent in toks_colloc]

    pos_content = []
    for tagged in pos_per_sent:
        pos_content.append([(w, p) for (w, p) in tagged if is_content(p)])

    return sentences, tokens_updated, pos_content

# step 2 (wordnet) helpers

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wn.ADJ
    if tag.startswith('V'):
        return wn.VERB
    if tag.startswith('N'):
        return wn.NOUN
    if tag.startswith('R'):
        return wn.ADV
    return None

def get_synsets(token, pos_tag, top_k=3):
    wn_pos = get_wordnet_pos(pos_tag)
    ntoken = token.replace('_', ' ')  # to allow collocations

    key = (ntoken, wn_pos, top_k) # for cache (memoization)
    if key in _get_synsets_cache:
        return _get_synsets_cache[key]

    # trying first with mapped POS
    if wn_pos:
        syns = wn.synsets(ntoken, pos=wn_pos) # from wordnet library
        if syns:
            result = syns[:top_k]
            _get_synsets_cache[key] = result
            return result

    # else if any POS
    syns = wn.synsets(ntoken)
    if syns:
        result = syns[:top_k]
        _get_synsets_cache[key] = result
        return result

    # else head word of a biword phrase
    if '_' in token:
        head = token.split('_')[-1]
        syns = wn.synsets(head)
        if syns:
            result = syns[:max(1, top_k - 1)]
            _get_synsets_cache[key] = result
            return result

    _get_synsets_cache[key] = []
    return [] # not found

def synset_inventory(pos_content):
    synset_id = {}   # for mapping synset -> int id
    id_synset = []   
    tok_synset = []  # list of per-sentence sorted unique synset IDs

    for sentence in pos_content:
        s_ids = set()
        for (w, p) in sentence:
            for syn in get_synsets(w, p):
                if syn not in synset_id:
                    synset_id[syn] = len(id_synset)
                    id_synset.append(syn)
                s_ids.add(synset_id[syn])
        tok_synset.append(sorted(s_ids))

    return id_synset, tok_synset

def wn_sim(a, b):
    s1 = a.wup_similarity(b) or 0.0    # wu-palmer
    s2 = a.path_similarity(b) or 0.0
    return 0.6 * s1 + 0.4 * s2  # weighted-average

def build_graph(id_synset, sim_threshold=0.2): # assumed 0.2 threshold, can be added as an argument as well
    n = len(id_synset)
    adj = [[] for i in range(n)]
    for i in range(n):
        si = id_synset[i]
        for j in range(i+1, n):
            sj = id_synset[j]
            sim = wn_sim(si, sj)
            if sim >= sim_threshold:
                adj[i].append((j, sim))
                adj[j].append((i, sim))
    return adj

# step 3 helper

def rank_synsets(adj, token_synset, id_synset, iters=25, d=0.85):
    n = len(id_synset)
    if n == 0:
        return np.array([])

    deg = np.array([sum(w for _, w in adj[i]) for i in range(n)], dtype=float)
    deg = np.where(deg == 0, 1.0, deg)  # setting to 1 if no neighbours

    norm_freq = np.zeros(n, dtype=float)
    for s_ids in token_synset:
        for sid in s_ids:
            norm_freq[sid] += 1.0
    if norm_freq.sum() > 0:
        norm_freq /= norm_freq.sum()

    # random walk
    pr = np.full(n, 1.0 / n, dtype=float)
    for _ in range(iters):
        new = np.full(n, (1 - d) / n, dtype=float)

        new += (1 - d) * 0.1 * norm_freq    # small injection of prior frequency for stability

        for i in range(n):
            for j, w in adj[i]:
                new[j] += d * (pr[i] * (w / deg[i])) # distributing scores along weighted edges

        # normalization
        s = new.sum()
        if s > 0:
            pr = new / s
        else:
            pr = new

    return pr

# step 4 sentence selection functions
def build_sentence_synset_matrix(token_synset, syn_ranks, syncnt):
    S = len(token_synset)   
    M = np.zeros((S, syncnt))

    for s_idx, syn_ids in enumerate(token_synset):
        for sid in syn_ids:
            weight = math.log1p(syn_ranks[sid] + 1e-9)
            M[s_idx, sid] += weight

    return M

# step 5: principle component analysis

def pca(M, k=2):
    if M.size == 0:
        return np.array([])
    if M.shape[0] < 2:
        return np.zeros(M.shape[0])

    X = M - M.mean(axis=0, keepdims=True)
    C = np.cov(X, rowvar=False)
    vals, vecs = np.linalg.eigh(C)  # eigen decomposition
    idx = np.argsort(vals)[::-1]
    idx = idx[:min(k, len(idx))]
    U = vecs[:, idx]   
    proj = X @ U      # projecting sentences onto top k directions
    sal = np.linalg.norm(proj, axis=1)
    max_val = sal.max()
    if max_val > 0:
        sal = sal / max_val

    return sal  # normalized saliency score

def select_summary_sentences(sentences, token_synset, syn_ranks, pca_scores, summary_ratio=0.25, alpha=0.6):
    n = len(sentences)
    if n == 0:
        return []

    # coverage score
    cov = np.zeros(n)
    for i, syn_ids in enumerate(token_synset):
        cov[i] = sum(syn_ranks[sid] for sid in syn_ids)

    # normalization
    if cov.max() > 0:
        cov = cov / cov.max()
    if pca_scores.size == 0:
        pca_scores = np.zeros_like(cov)
    elif pca_scores.max() > 0:
        pca_scores = pca_scores / pca_scores.max()

    scores = alpha * cov + (1.0 - alpha) * pca_scores
    k = min(max(1, int(round(n * summary_ratio))), n)
    top_idx = np.argsort(-scores)[:k]
    top_idx = sorted(top_idx)
    
    selected_sentences = []
    for i in top_idx:
        clean_sentence = sentences[i].strip()
        selected_sentences.append(clean_sentence)
    return selected_sentences

#helper function which will be called for each document (1000 times) -> added earlier logic from main here after clarification
def summarize_document(content, summary_ratio=0.25, alpha=0.6, sim_thr=0.2, iters=25, damping=0.85, pca_k=2):
    sentences, tokens, pos_content = preprocess(content) 
    if not sentences:
        return []
    # print(tokens)
    # print(pos_content) step 1 done

    id_synset, token_synset = synset_inventory(pos_content)
    #print(id_synset)
    #print("no of unique synsets:", len(id_synset))
    #print(token_synset)
    adj = build_graph(id_synset, sim_threshold=0.2) # step 2 done

    syn_ranks = rank_synsets(adj, token_synset, id_synset, iters=25, d=0.85) # step 3
    synset_cnt = len(id_synset)
    M = build_sentence_synset_matrix(token_synset, syn_ranks, synset_cnt)
    pca_scores = pca(M, k=2) # step 5

    summary_sentences = select_summary_sentences(sentences, token_synset, syn_ranks, pca_scores, summary_ratio=0.25, alpha=0.6)
    return summary_sentences

# another wrapper
def summarize_file(in_path, out_path, summary_ratio=0.25, alpha=0.6):
    raw_text = read_text(in_path)
    # sentences = split_sentences(content)
    # print("sentences:", len(sentences)) # to check if sentence tokenizer is working properly
    summary_sentences = summarize_document(raw_text, summary_ratio, alpha)

    with open(out_path, "w") as f:
        for s in summary_sentences:
            f.write(s.strip() + "\n")
    # print(f"Wrote {len(summary_sentences)} sentences")

def main():
    if len(sys.argv) != 2:
        print("Usage: python summarizer.py <path_to_data_file_or_News_Articles_folder>")
        sys.exit(1)
    input_path = sys.argv[1]
    if not os.path.exists(input_path):
        print("Input path not found:", input_path)
        sys.exit(1)

    # if we want to run for single file
    if os.path.isfile(input_path):
        summarize_file(input_path, "summary.txt")
        print("Wrote summary to summary.txt")
        return
    
    #for the entire folder
    if os.path.isdir(input_path):
        root = input_path
        print(f"Processing folder: {root}")

        summaries_dir = os.path.join(root, "Summaries")
        os.makedirs(summaries_dir, exist_ok=True)
        print(f"Output folder: {summaries_dir}")

        # Iterating over category subfolders (business, entertainment, politics, sport, tech)
        for category in sorted(os.listdir(root)):
            cat_dir = os.path.join(root, category)
            if not os.path.isdir(cat_dir):
                continue

            print(f"Category: {category}")

            # all .txt files in this category
            for fname in sorted(os.listdir(cat_dir)):
                if not fname.lower().endswith(".txt"):
                    continue

                in_path = os.path.join(cat_dir, fname)
                doc_id = os.path.splitext(fname)[0] 

                out_name = os.path.join(summaries_dir, f"summary_{category}_{doc_id}.txt")
                summarize_file(in_path, out_name)

                # print(f"summarized {fname} -> {out_name}")

        print("Done")
        return

    print("Error! Path is neither a file nor a directory:", input_path)
    sys.exit(1) 

if __name__ == "__main__":
    main()