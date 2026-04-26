# Stack Research — personality_ai POC

## Anti-Patterns

### Ollama Python Client
1. **Module-level calls on Windows** → `WinError 10049`: use `Client(host='http://localhost:11434')` not `ollama.chat()`
2. **No retry logic**: wrap in exponential backoff, catch `ollama.ResponseError`
3. **Raw score parsing**: always `.strip()` before `int()`, fallback regex `re.search(r'[1-5]', text)`

### sentence-transformers
1. **`convert_to_tensor=True`**: stays on GPU, memory issues — use `convert_to_numpy=True`
2. **No explicit device**: set `device='cpu'` explicitly; also `torch.set_num_threads(4)`
3. **batch_size too large**: use `batch_size=32` max on CPU

### JSONL
1. **No atomic writes**: use `tempfile` + `os.replace()` — never partial writes
2. **In-place edits**: append-only; rewrite whole file if update needed
3. **No recovery**: skip `json.JSONDecodeError` lines on read

### UMAP + KMeans
1. **Default `n_neighbors=15`** overfits 768-dim data: use `n_neighbors=40`
2. **Cluster in 2D UMAP space**: distorts density — reduce to 10-dim for clustering, 2D only for viz
3. **No `random_state`**: always set `random_state=42` + `n_init='auto'`

### Windows-specific
1. Ollama: use explicit `Client()`, check port 11434
2. UMAP multiprocessing: requires `if __name__ == '__main__'` guard or `n_jobs=1`
3. Long paths break sentence-transformers cache — keep `SENTENCE_TRANSFORMERS_HOME` on local drive

## Proven Patterns

```python
# Ollama — explicit client + retry + score fallback
from ollama import Client
import re, time
client = Client(host='http://localhost:11434')

def chat_with_retry(prompt, max_retries=3):
    for i in range(max_retries):
        try:
            r = client.chat(model='llama3.1:8b',
                            messages=[{'role':'user','content':prompt}],
                            stream=False)
            return r['message']['content'].strip()
        except Exception as e:
            if i == max_retries - 1: raise
            time.sleep(2 ** i)

def parse_score(text):
    try: return int(text.strip())
    except ValueError:
        m = re.search(r'[1-5]', text)
        return int(m.group()) if m else 3

# sentence-transformers
import torch
from sentence_transformers import SentenceTransformer
torch.set_num_threads(4)
model = SentenceTransformer('all-mpnet-base-v2', device='cpu')
embeddings = model.encode(sentences, batch_size=32, convert_to_numpy=True, show_progress_bar=True)

# JSONL safe append
import json, tempfile, os
from pathlib import Path
def safe_append_jsonl(path, record):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False, suffix='.tmp') as tmp:
        if path.exists():
            for line in open(path):
                try: json.loads(line); tmp.write(line)
                except json.JSONDecodeError: pass
        json.dump(record, tmp); tmp.write('\n')
        tmp.flush(); os.fsync(tmp.fileno())
    os.replace(tmp.name, path)

# UMAP — 10-dim for clustering, 2D for viz only
umap_cluster = umap.UMAP(n_neighbors=40, min_dist=0.0, n_components=10, metric='cosine', random_state=42)
umap_viz    = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=2,  metric='cosine', random_state=42)
kmeans = KMeans(n_clusters=5, init='k-means++', n_init='auto', random_state=42)
```

## Versions
- `ollama>=0.2.0`
- `sentence-transformers>=2.6.0`
- `torch>=2.1.0` (CPU wheel)
- `scikit-learn>=1.4.0`
- `umap-learn>=0.5.5`
- `numpy>=1.24.0`
