import os
import nltk
import torch
import torch.nn.functional as F
import networkx as nx
from sentence_transformers import SentenceTransformer
from nltk.tokenize import sent_tokenize

nltk.download('punkt')
nltk.download('punkt_tab')

article_id   = "3"
article_path = f"article_{article_id}.txt"

def load_sentences_from_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    sentences = sent_tokenize(text)
    return [sent.strip() for sent in sentences if sent.strip()]

try:
    article_sentences = load_sentences_from_file(article_path)
except FileNotFoundError:
    article_sentences = []
    print(f"Warning: Article file not found: {article_path}")


sentences = article_sentences 
print(f"Total sentences: {len(sentences)}")

# 1) EMBEDDINGS
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model  = SentenceTransformer('all-mpnet-base-v2', device=device)
embeddings = model.encode(sentences, convert_to_tensor=True, show_progress_bar=True)

# 2) PAIRWISE COSINE-SIMILARITY MATRIX
emb_norm = F.normalize(embeddings, p=2, dim=1)
sim_matrix = emb_norm @ emb_norm.T  # shape [N, N]

# 3) BUILD WEIGHTED GRAPH
N = sim_matrix.size(0)
G = nx.Graph()
G.add_nodes_from(range(N))
for i in range(N):
    for j in range(i+1, N):
        weight = float(sim_matrix[i, j].item())
        if weight > 0:
            G.add_edge(i, j, weight=weight)

# 6) COMPUTE PageRank (TextRank)
scores = nx.pagerank(G, weight='weight')

# 7) FILTER TOP 20% SENTENCES
sorted_scores = sorted(scores.values())
cutoff_index  = int(0.80 * len(sorted_scores))
threshold     = sorted_scores[cutoff_index]
salient_idxs = [idx for idx, sc in scores.items() if sc >= threshold]
salient_sentences = [sentences[i] for i in sorted(salient_idxs)]

print(f"Selected {len(salient_sentences)} sentences (top 20%).\n")
for sent in salient_sentences:
    print("•", sent)
