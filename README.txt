Roll Number: 23CS10047
Mozeel Pradip Vanwani, IR Assignment 3

Python and Library Requirements:
--------------------------------
- Python version: Python 3.8+ (tested on Python 3.10)
- Required Python libraries:
    • nltk
    • numpy
    • collections (built-in)
    • math (built-in)
    • os, sys (built-in)
    • re (built-in)
- NLTK datasets required:
    • punkt
    • averaged_perceptron_tagger
    • wordnet
    • omw-1.4
    • stopwords


Design Details (Summarizer):
--------------------------------

1. Preprocessing
   - Sentence segmentation using nltk.sent_tokenize
   - Tokenization and POS tagging using nltk.word_tokenize and nltk.pos_tag
   - Detection of collocations (bigram phrases) using NLTK’s BigramCollocationFinder with PMI
   - Collocations are joined using underscores and stopwords are removed
   - Only content words (nouns, verbs, adjectives, adverbs) are kept for WordNet processing

2. WordNet Synset Extraction
   - Each content token (or collocation) is mapped to a small set of candidate synsets
   - POS information is converted from Treebank POS tags to WordNet POS tags
   - For each token, we retrieve up to the top 3 synsets (a heuristic to avoid excessive noise)
   - All unique synsets across the document form the “synset inventory”
   - For each sentence, we store the set of synset IDs that appear in that sentence

3. Synset Graph Construction and Centrality Ranking (Random Walk)
   - We build an undirected weighted graph over synsets
   - Edges represent semantic similarity using a weighted combination of:
        0.6 * Wu–Palmer similarity + 0.4 * path similarity
     Provides stability by combining two complementary similarity measures 
   - A similarity threshold of 0.2 is applied to prune weak edges
   - A random-walk / PageRank-style algorithm (25 iterations, damping=0.85) computes an importance score for each synset
   - A frequency prior based on how many sentences contain a synset is added to stabilize ranking

4. Sentence Scoring and PCA-Based Salience
   - We build a sentence × synset matrix, where each entry reflects how strongly the sentence connects to a synset (using log-transformed synset ranks)
   - We perform PCA (using NumPy eigendecomposition) and keep the top 2 principal components (2 components capture the major semantic variance across sentences while avoiding noise from higher-order components)
   - Each sentence is assigned a PCA salience score based on the norm of its projection onto the top components
   - Final score per sentence is:
        alpha * (synset coverage score) + (1 - alpha) * (PCA salience)
     where alpha = 0.6 (chosen as a balanced heuristic)

5. Sentence Selection and Summary Generation
   - The top k sentences are selected based on final scores (k determined from a summary_ratio=0.25)
   - The selected sentences are sorted back into original textual order
   - The summary is written to the required output file(s)


Design Details (Evaluator):
--------------------------------

We implement ROUGE-1 and ROUGE-2 from scratch, without using any external libraries.

Evaluator workflow:
1. Read the reference file (original article) and the system-generated summary
2. Normalize text (lowercasing, whitespace cleanup)
3. Tokenize using nltk.word_tokenize
4. Construct unigrams (for ROUGE-1) and bigrams (for ROUGE-2)
5. Compute:
     - Overlap count
     - Precision
     - Recall
     - F1-score
6. Prints ROUGE-1 and ROUGE-2 scores for that pair and saves to json


