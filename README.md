# Search Engine Phase 1

This project is a DSA-heavy core search engine built around an inverted index, positional postings, and BM25 ranking.

## Dataset choice

Phase 1 uses the [AG News](https://huggingface.co/datasets/ag_news) corpus.

- Scale: 120,000 labeled news articles total
- Phase 1 target: index the first 100,000 documents
- Why this dataset: it is non-trivial, text-heavy, and already large enough to satisfy the 50k to 1 lakh document requirement

## What is included

- Manual tokenization
- Lowercasing
- Stop-word removal
- Rule-based stemming and lemmatization
- Inverted index with word -> list of (docID, frequency)
- Positional index with word -> (docID, positions)
- Document length tracking
- Per-document term frequency maps
- Document frequency and BM25 scoring
- Custom ranking boosts
- Exact phrase matching for quoted queries
- Boolean queries with AND, OR, and NOT
- Autocomplete with a trie / prefix tree
- Spell correction with Levenshtein edit distance
- Semantic search with sentence embeddings
- Compressed on-disk index storage
- LRU caching for frequent queries
- Parallel query scoring across worker threads
- Evaluation metrics for search quality
- Benchmarking for TF-IDF vs BM25 vs semantic ranking
- Snippet generation for results
- Loader for a 100k-document AG News corpus

## Query processing

Search queries use the same preprocessing pipeline as documents:

- Manual tokenization
- Lowercasing
- Stop-word removal
- Rule-based stemming and lemmatization
Multi-word queries are supported directly. The engine normalizes all query terms, then ranks documents using the BM25 scorer over the processed query tokens.

Quoted phrases use the positional index, and boolean expressions support `AND`, `OR`, and `NOT` with implicit `AND` between adjacent terms.

## BM25 ranking

Search ranking now uses the BM25 formula:

```text
BM25(q, d) = sum over query terms of
IDF(t) * TF(t, d) * (k + 1)
--------------------------------------------
TF(t, d) + k * (1 - b + b * |d| / avgdl)
```

Where:

- `TF(t, d)` is the term frequency in the document
- `DF(t)` is the number of documents containing the term
- `N` is the total number of indexed documents
- `|d|` is the document length
- `avgdl` is the average document length
- `k` and `b` are BM25 tuning parameters

The engine computes a score for each query-document pair by summing the BM25 contribution of each query term and then ranks results in descending order.

## Custom ranking

The final ranking layer adds lightweight boosts on top of BM25:

```text
final_score = BM25 + 2 * title_match + 1.5 * exact_phrase + field_score
```

Where:

- `title_match` rewards query terms that appear in the title
- `exact_phrase` rewards consecutive multi-word matches in the title or body
- `field_score` adds a smaller title-field bonus for overlapping query terms
- `recency` rewards newer documents when a publication timestamp exists, and falls back to corpus order for datasets like AG News that do not expose a timestamp

## Autocomplete

The engine maintains a prefix tree for query suggestions.

- Document titles seed the trie so you get immediate suggestions
- Each search query is also recorded, so the engine learns top queries over time
- Suggestions are ranked by frequency and returned in descending order

Example:

```python
from search_engine import SearchEngine, load_ag_news_documents

engine = SearchEngine()
engine.build(load_ag_news_documents(limit=100_000))

print(engine.suggest_queries("new", limit=5))
```

## Spell correction

The engine also keeps a vocabulary-backed spell corrector.

- It computes Levenshtein edit distance from the input word to every indexed term
- It suggests the closest indexed word, breaking ties by higher term frequency and then lexicographic order
- Query-level helpers return corrections for each normalized query token

Example:

```python
from search_engine import SearchEngine, load_ag_news_documents

engine = SearchEngine()
engine.build(load_ag_news_documents(limit=100_000))

print(engine.suggest_correction("mikrosoft"))
print(engine.suggest_query_corrections("banck rate"))
```

## Semantic search

The engine now builds sentence embeddings for both documents and queries using a BERT-based sentence transformer model, then ranks by cosine similarity.

- Documents are encoded from title + body text
- Queries are encoded from the positive query terms and quoted phrases
- Cosine similarity is blended with text ranking in a hybrid score

Hybrid ranking:

```text
final_score = 0.7 * text_score + 0.3 * semantic_score
```

`text_score` is the existing text relevance layer built from BM25 and the current title / exact-phrase / field boosts.

Example:

```python
from search_engine import SearchEngine, load_ag_news_documents

engine = SearchEngine()
engine.build(load_ag_news_documents(limit=100_000))

results = engine.search("best smartphone under budget", limit=5)
```

## Persistent storage

The inverted index can be stored on disk instead of staying only in RAM.

- `SearchEngine.save(path)` writes a compressed binary snapshot by default
- `SearchEngine.load(path)` restores the index from disk
- The snapshot includes documents, postings, positions, term frequencies, and document lengths

Example:

```python
from search_engine import SearchEngine, load_ag_news_documents

engine = SearchEngine()
engine.build(load_ag_news_documents(limit=100_000))
engine.save("data/index.bin.gz")

restored = SearchEngine.load("data/index.bin.gz")
print(restored.search("apple launches", limit=5))
```

Compression is enabled by default with gzip, which keeps the stored index smaller on disk.

## Phase 6 UI + Backend

The repository now includes a FastAPI backend and a simple React search UI.

Backend:

```bash
uvicorn backend.main:app --reload --port 8000
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

The frontend proxies `/api` requests to the backend on port 8000.

Suggested deployment flow:

1. Build and persist the index with `SearchEngine.save(...)`.
2. Start the FastAPI backend so it loads the stored index snapshot.
3. Serve the React UI and connect it to the backend API.

## Caching

The engine uses LRU caching for repeated queries.

- Final search results are cached by query text and limit
- Semantic query embeddings are also cached to avoid recomputing vectors for frequent queries
- Adding new documents clears the result cache so stale rankings are not reused

## Parallel search

Candidate documents are scored in parallel when the candidate set is large enough.

- The engine uses a worker pool for document scoring
- This speeds up ranking work across BM25, boost features, and semantic similarity
- Results are still sorted deterministically after scoring

## Evaluation

The project includes metric helpers for classic information retrieval evaluation:

- Precision
- Recall
- F1 score
- MAP (Mean Average Precision)

## Benchmark

You can compare TF-IDF, BM25, and semantic ranking using the AG News label-based benchmark.

Example:

```python
from search_engine import BenchmarkRunner, build_label_queries, load_ag_news_documents

documents = load_ag_news_documents(limit=100_000)
runner = BenchmarkRunner(documents)
results = runner.compare(build_label_queries(), limit=10)

for item in results:
    print(item.strategy, item.metrics)
```

The benchmark uses label-aligned queries on AG News so the metrics are repeatable without external qrels.

## Setup

```bash
pip install -e .
```

## Example usage

```python
from search_engine import SearchEngine, load_ag_news_documents

engine = SearchEngine()
documents = load_ag_news_documents(limit=100_000)
engine.build(documents)

results = engine.search('"apple launches"', limit=5)
for result in results:
    print(result.score, result.title)
```

## Phase 1 scope

The current slice focuses on the core retrieval layer. The next natural additions are persistence, incremental indexing, and a small CLI for interactive search.
