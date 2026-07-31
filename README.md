# 🧠 NeuroScholar — Neural Network Knowledge Collector

A neural network **built from scratch** (NumPy only, no pre-trained models) that
collects, classifies, and organizes educational content from across the internet —
YouTube transcripts, arXiv papers, books, images, and datasets — into five academic
domains: **Physics, Chemistry, Biology, Computer Science, and Psychology**.

![NeuroScholar Architecture](assets/architecture.png)

---

## What it does

- **Collects** content from 39+ educational channels (MIT, Harvard, Stanford,
  Oxford, Khan Academy, TED, …), arXiv (pre-2022), Open Library books (pre-2022),
  images, and public datasets
- **Classifies** every item into academic domains with a fully custom neural network
- **Organizes** everything into a structured knowledge base
  (`collected_knowledge.json`) keyed by domain, source, and topic
- **Scales** to large targets: 10K books each for Physics / Chemistry / Biology /
  CS, and 100K Psychology books — via threaded, paginated, domain-targeted collectors

![Data Collection Pipeline](assets/pipeline.png)

## Neural network from scratch

No frameworks, no pre-trained weights — every piece is hand-implemented:

| Component | Details |
|---|---|
| Layers | `Dense`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Dropout`, `BatchNorm`, `Embedding`, `GlobalAvgPool`, `Flatten` |
| Optimizers | `SGD`, `Momentum`, `Adam` (hand-written) |
| Text pipeline | Custom `Vocabulary` + tokenizer → Embedding → GlobalAvgPool |
| Classifier | `Dense(128)→BN→ReLU→Dropout→Dense(64)→BN→ReLU→Dropout→Dense(5)→Softmax` |
| Loss | Cross-entropy with weight decay, checkpoint save/load |

![Training Loss](assets/training.png)

## Quick start (Google Colab)

The fastest path is the pre-built notebook — **internet access works by default**
in Colab (no account verification required, unlike Kaggle kernels):

1. Open `neuro-scholar.ipynb` in Google Colab
2. **Runtime → Run all**
3. The pipeline collects transcripts, papers, books, images & datasets for ~1.5–2 h
   and downloads `collected_knowledge.json`

### Locally

```bash
pip install numpy requests beautifulsoup4 youtube-transcript-api
python research_nn.py            # full module: NN + collectors
```

### On Kaggle

See `kaggle_kernel/` — push with `kaggle kernels push -p kaggle_kernel`.
(Note: the Kaggle account must be **phone-verified** for the Internet toggle
to take effect; the API silently ignores the setting otherwise.)

## Output schema

```json
{
  "transcripts": [...],
  "papers": [...],
  "books": [...],
  "images": [...],
  "datasets": [...],
  "domain_distribution": {"physics": 10000, "chemistry": 10000, "biology": 10000,
                          "computer_science": 10000, "psychology": 100000}
}
```

A sample (currently empty) output shape from the first kernel run is in
`sample_output.json`.

## Repository layout

```
neuro-scholar.ipynb         Colab-ready notebook (Run all → collected_knowledge.json)
research_nn.py              Full module: NN + Vocabulary + 6 collectors + analyzer/organizer
kaggle_kernel/              Kaggle kernel metadata + notebook
assets/                     README diagrams
```

## License

MIT — use it, learn from it, build on it.
