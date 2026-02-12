import sys, os, re, json
from collections import Counter
import nltk
from nltk import word_tokenize
# nltk.download('punkt')

def read_text(path):
    with open(path, "r", errors="ignore") as f:
        return f.read()


def normalize(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def make_ngrams(tokens, n):
    if len(tokens) < n:
        return []
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def rouge_n(reference_text, system_text, n):
    ref_tokens = word_tokenize(reference_text)
    sys_tokens = word_tokenize(system_text)

    ref_ngrams = make_ngrams(ref_tokens, n)
    sys_ngrams = make_ngrams(sys_tokens, n)

    ref_counts = Counter(ref_ngrams)
    sys_counts = Counter(sys_ngrams)

    overlap = 0
    for g, c_sys in sys_counts.items():
        c_ref = ref_counts.get(g, 0)
        overlap += min(c_sys, c_ref)

    ref_total = sum(ref_counts.values())
    sys_total = sum(sys_counts.values())

    precision = overlap / sys_total if sys_total > 0 else 0.0
    recall = overlap / ref_total if ref_total > 0 else 0.0
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    return precision, recall, f1

def evaluate_pair(ref_path, sys_path):
    ref_text = normalize(read_text(ref_path))
    sys_text = normalize(read_text(sys_path))

    p1, r1, f1_1 = rouge_n(ref_text, sys_text, n=1)
    p2, r2, f1_2 = rouge_n(ref_text, sys_text, n=2)

    print(f"Reference: {ref_path}")
    print(f"System:    {sys_path}")
    print(f"ROUGE-1: P={p1:.4f} R={r1:.4f} F1={f1_1:.4f}")
    print(f"ROUGE-2: P={p2:.4f} R={r2:.4f} F1={f1_2:.4f}")

    return {
        "reference": ref_path,
        "system": sys_path,
        "rouge1": {"precision": p1, "recall": r1, "f1": f1_1},
        "rouge2": {"precision": p2, "recall": r2, "f1": f1_2},
    }

def evaluate_corpus(news_root, summaries_root, out_json_path):
    results = []
    summary_stats = {
        "total_docs": 0,
        "macro_avg": {
            "rouge1": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            "rouge2": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
        },
        "per_category": {}
    }

    # iterating over category subfolders
    for category in sorted(os.listdir(news_root)):
        cat_dir = os.path.join(news_root, category)
        if not os.path.isdir(cat_dir):
            continue

        print(f"Category: {category}")
        cat_key = category
        summary_stats["per_category"].setdefault(
            cat_key,
            {
                "count": 0,
                "rouge1": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
                "rouge2": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            },
        )

        for fname in sorted(os.listdir(cat_dir)):
            if not fname.lower().endswith(".txt"):
                continue

            ref_path = os.path.join(cat_dir, fname)
            doc_id = os.path.splitext(fname)[0]  

            sys_name = f"summary_{category}_{doc_id}.txt"
            sys_path = os.path.join(summaries_root, sys_name)

            if not os.path.exists(sys_path):
                print(f"summary not found for {ref_path}: expected {sys_path}")
                continue

            ref_text = normalize(read_text(ref_path))
            sys_text = normalize(read_text(sys_path))

            p1, r1, f1_1 = rouge_n(ref_text, sys_text, n=1)
            p2, r2, f1_2 = rouge_n(ref_text, sys_text, n=2)

            # storing per-document result
            result = {
                "category": category,
                "doc_id": doc_id,
                "reference": ref_path,
                "system": sys_path,
                "rouge1": {"precision": p1, "recall": r1, "f1": f1_1},
                "rouge2": {"precision": p2, "recall": r2, "f1": f1_2},
            }
            results.append(result)

            # updating macro stats
            summary_stats["total_docs"] += 1
            summary_stats["macro_avg"]["rouge1"]["precision"] += p1
            summary_stats["macro_avg"]["rouge1"]["recall"] += r1
            summary_stats["macro_avg"]["rouge1"]["f1"] += f1_1
            summary_stats["macro_avg"]["rouge2"]["precision"] += p2
            summary_stats["macro_avg"]["rouge2"]["recall"] += r2
            summary_stats["macro_avg"]["rouge2"]["f1"] += f1_2

            # updating per-category stats
            cat_stats = summary_stats["per_category"][cat_key]
            cat_stats["count"] += 1
            cat_stats["rouge1"]["precision"] += p1
            cat_stats["rouge1"]["recall"] += r1
            cat_stats["rouge1"]["f1"] += f1_1
            cat_stats["rouge2"]["precision"] += p2
            cat_stats["rouge2"]["recall"] += r2
            cat_stats["rouge2"]["f1"] += f1_2

    total = summary_stats["total_docs"]
    if total > 0:
        for metric in ("precision", "recall", "f1"):
            summary_stats["macro_avg"]["rouge1"][metric] /= total
            summary_stats["macro_avg"]["rouge2"][metric] /= total

    for cat_key, cat_stats in summary_stats["per_category"].items():
        c = cat_stats["count"]
        if c > 0:
            for metric in ("precision", "recall", "f1"):
                cat_stats["rouge1"][metric] /= c
                cat_stats["rouge2"][metric] /= c

    # writing in JSON
    output = {"results": results, "summary": summary_stats}
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    # printing high-level summary
    print("\nCorpus-level ROUGE summary")
    print("Total documents evaluated:", summary_stats["total_docs"])
    ma = summary_stats["macro_avg"]
    print("Macro-average ROUGE-1:",
          f"P={ma['rouge1']['precision']:.4f}",
          f"R={ma['rouge1']['recall']:.4f}",
          f"F1={ma['rouge1']['f1']:.4f}")
    print("Macro-average ROUGE-2:",
          f"P={ma['rouge2']['precision']:.4f}",
          f"R={ma['rouge2']['recall']:.4f}",
          f"F1={ma['rouge2']['f1']:.4f}")

    print("\nPer-category averages:")
    for cat_key, cat_stats in summary_stats["per_category"].items():
        if cat_stats["count"] == 0:
            continue
        r1 = cat_stats["rouge1"]
        r2 = cat_stats["rouge2"]
        print(f"  {cat_key}:")
        print(f"    ROUGE-1: P={r1['precision']:.4f} R={r1['recall']:.4f} F1={r1['f1']:.4f}")
        print(f"    ROUGE-2: P={r2['precision']:.4f} R={r2['recall']:.4f} F1={r2['f1']:.4f}")
    print(f"\nDetailed scores written to: {out_json_path}")

def main():
    if len(sys.argv) != 3:
        print("Usage: python evaluator.py <path_to_data_file_or_folder> <path_to_generated_summary_file_or_folder>")
        sys.exit(1)

    data_path = sys.argv[1]
    summary_path = sys.argv[2]

    if os.path.isfile(data_path):
        if not os.path.isfile(summary_path):
            print("Error: when evaluating a single file, the second argument must also be a file.")
            sys.exit(1)

        result = evaluate_pair(data_path, summary_path)

    if os.path.isdir(data_path):
        if not os.path.isdir(summary_path):
            print("Error: when evaluating a folder, the second argument must also be a folder.")
            sys.exit(1)

        out_json = f"rouge_corpus.json"
        evaluate_corpus(data_path, summary_path, out_json)
        return
    
    print("Error: first argument is neither a file nor a directory:", data_path)
    sys.exit(1)


if __name__ == "__main__":
    main()
