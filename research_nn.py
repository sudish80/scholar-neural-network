"""
Research Neural Network — from scratch neural network for collecting,
classifying and organizing internet-sourced research content.

Built from scratch: no pre-trained models, all layers manually implemented.
Libraries used: numpy (tensors), requests/selenium (scraping), bs4 (parsing).
"""

import numpy as np
import json
import os
import re
import time
import hashlib
import urllib.parse
import threading
from collections import defaultdict, Counter
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Callable
from datetime import datetime

# ═══════════════════════════════════════════════════════════════════════════
#  NEURAL NETWORK — BUILT FROM SCRATCH
# ═══════════════════════════════════════════════════════════════════════════

class Layer:
    def forward(self, x: np.ndarray) -> np.ndarray: raise NotImplementedError
    def backward(self, grad: np.ndarray, lr: float): raise NotImplementedError

class Dense(Layer):
    def __init__(self, in_dim: int, out_dim: int):
        limit = np.sqrt(6.0 / (in_dim + out_dim))
        self.W = np.random.uniform(-limit, limit, (in_dim, out_dim)).astype(np.float64)
        self.b = np.zeros((1, out_dim), dtype=np.float64)
        self.x: Optional[np.ndarray] = None
        self.vW = np.zeros_like(self.W); self.vb = np.zeros_like(self.b)
        self.mW = np.zeros_like(self.W); self.mb = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad: np.ndarray, lr: float = 0.001, optimizer: str = 'adam',
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, t: int = 1):
        dW = self.x.T @ grad
        db = np.sum(grad, axis=0, keepdims=True)
        dx = grad @ self.W.T

        if optimizer == 'adam':
            self.mW = beta1 * self.mW + (1 - beta1) * dW
            self.mb = beta1 * self.mb + (1 - beta1) * db
            self.vW = beta2 * self.vW + (1 - beta2) * (dW ** 2)
            self.vb = beta2 * self.vb + (1 - beta2) * (db ** 2)
            mW_hat = self.mW / (1 - beta1 ** t)
            mb_hat = self.mb / (1 - beta1 ** t)
            vW_hat = self.vW / (1 - beta2 ** t)
            vb_hat = self.vb / (1 - beta2 ** t)
            self.W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
            self.b -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
        elif optimizer == 'sgd':
            self.W -= lr * dW
            self.b -= lr * db
        elif optimizer == 'momentum':
            self.vW = 0.9 * self.vW + lr * dW
            self.vb = 0.9 * self.vb + lr * db
            self.W -= self.vW
            self.b -= self.vb
        return dx

class ReLU(Layer):
    def __init__(self): self.x: Optional[np.ndarray] = None
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return np.maximum(0, x)
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        return grad * (self.x > 0).astype(np.float64)

class Sigmoid(Layer):
    def __init__(self): self.out: Optional[np.ndarray] = None
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.out = 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
        return self.out
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        return grad * self.out * (1 - self.out)

class Tanh(Layer):
    def __init__(self): self.out: Optional[np.ndarray] = None
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.out = np.tanh(x)
        return self.out
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        return grad * (1 - self.out ** 2)

class Softmax(Layer):
    def forward(self, x: np.ndarray) -> np.ndarray:
        ex = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return ex / np.sum(ex, axis=-1, keepdims=True)
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        return grad

class GlobalAvgPool(Layer):
    def __init__(self): self.x_shape: Optional[Tuple] = None
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x_shape = x.shape
        return np.mean(x, axis=1)
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        n, seq_len = self.x_shape[0], self.x_shape[1]
        return np.repeat(grad[:, np.newaxis, :], seq_len, axis=1) / seq_len

class Flatten(Layer):
    def __init__(self): self.x_shape: Optional[Tuple] = None
    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x_shape = x.shape
        return x.reshape(x.shape[0], -1)
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        return grad.reshape(self.x_shape)

class Dropout(Layer):
    def __init__(self, rate: float = 0.5):
        self.rate = rate; self.mask: Optional[np.ndarray] = None
    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        if not training:
            return x
        self.mask = (np.random.rand(*x.shape) > self.rate) / (1 - self.rate)
        return x * self.mask
    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        return grad * self.mask if self.mask is not None else grad

class BatchNorm(Layer):
    def __init__(self, dim: int, eps: float = 1e-5):
        self.eps = eps; self.gamma = np.ones((1, dim), dtype=np.float64)
        self.beta = np.zeros((1, dim), dtype=np.float64)
        self.x: Optional[np.ndarray] = None; self.xn: Optional[np.ndarray] = None
        self.m: Optional[np.ndarray] = None; self.v: Optional[np.ndarray] = None
        self.running_m = np.zeros((1, dim)); self.running_v = np.ones((1, dim))

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        self.x = x
        if training:
            self.m = np.mean(x, axis=0, keepdims=True)
            self.v = np.var(x, axis=0, keepdims=True)
            self.running_m = 0.9 * self.running_m + 0.1 * self.m
            self.running_v = 0.9 * self.running_v + 0.1 * self.v
        else:
            self.m = self.running_m; self.v = self.running_v
        self.xn = (x - self.m) / np.sqrt(self.v + self.eps)
        return self.gamma * self.xn + self.beta

    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        N = self.x.shape[0]
        dgamma = np.sum(grad * self.xn, axis=0, keepdims=True)
        dbeta = np.sum(grad, axis=0, keepdims=True)
        dxn = grad * self.gamma
        dv = np.sum(dxn * (self.x - self.m) * -0.5 * (self.v + self.eps) ** -1.5, axis=0, keepdims=True)
        dm = np.sum(dxn * -1 / np.sqrt(self.v + self.eps), axis=0, keepdims=True) + dv * np.mean(-2 * (self.x - self.m), axis=0, keepdims=True)
        dx = dxn / np.sqrt(self.v + self.eps) + dv * 2 * (self.x - self.m) / N + dm / N
        self.gamma -= lr * dgamma; self.beta -= lr * dbeta
        return dx

class Embedding(Layer):
    def __init__(self, vocab_size: int, embed_dim: int):
        self.embed_dim = embed_dim
        limit = np.sqrt(6.0 / embed_dim)
        self.W = np.random.uniform(-limit, limit, (vocab_size, embed_dim)).astype(np.float64)
        self.idx: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.idx = x.astype(np.int64)
        return self.W[self.idx]

    def backward(self, grad: np.ndarray, lr: float = 0.001, **kwargs) -> np.ndarray:
        dW = np.zeros_like(self.W)
        for i, idx in enumerate(self.idx.ravel()):
            dW[idx] += grad.reshape(-1, self.embed_dim)[i]
        self.W -= lr * dW / len(self.idx.ravel())
        return grad

# Loss Functions
class CrossEntropyLoss:
    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        pred = np.clip(pred, 1e-15, 1 - 1e-15)
        return -np.mean(np.sum(target * np.log(pred), axis=-1))
    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        return (pred - target) / pred.shape[0]

class MSELoss:
    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        return np.mean((pred - target) ** 2)
    def backward(self, pred: np.ndarray, target: np.ndarray) -> np.ndarray:
        return 2 * (pred - target) / pred.shape[0]

class NeuralNetwork:
    def __init__(self, name: str = "ResearchNN"):
        self.name = name; self.layers: List[Layer] = []
        self.t = 0; self.loss_history: List[float] = []

    def add(self, layer: Layer):
        self.layers.append(layer); return self

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        for layer in self.layers:
            if isinstance(layer, (Dropout, BatchNorm)):
                x = layer.forward(x, training=training)
            else:
                x = layer.forward(x)
        return x

    def backward(self, grad: np.ndarray, lr: float = 0.001, optimizer: str = 'adam'):
        for layer in reversed(self.layers):
            grad = layer.backward(grad, lr=lr, t=self.t)

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 100, lr: float = 0.001,
              batch_size: int = 32, optimizer: str = 'adam',
              verbose: bool = True, val_data: Optional[Tuple] = None,
              early_stop_patience: int = 10) -> Tuple[List[float], List[float]]:
        n = X.shape[0]
        best_loss = float('inf'); patience_counter = 0
        val_losses = []

        for epoch in range(1, epochs + 1):
            self.t += 1
            indices = np.random.permutation(n)
            epoch_loss = 0.0; batches = 0

            for start in range(0, n, batch_size):
                batch_idx = indices[start:start + batch_size]
                Xb, yb = X[batch_idx], y[batch_idx]

                pred = self.forward(Xb)
                loss_fn = CrossEntropyLoss()
                loss_val = loss_fn.forward(pred, yb)
                grad = loss_fn.backward(pred, yb)
                self.backward(grad, lr=lr, optimizer=optimizer)

                epoch_loss += loss_val; batches += 1

            avg_loss = epoch_loss / batches
            self.loss_history.append(avg_loss)

            if val_data:
                val_pred = self.forward(val_data[0], training=False)
                val_loss = CrossEntropyLoss().forward(val_pred, val_data[1])
                val_losses.append(val_loss)

                if val_loss < best_loss:
                    best_loss = val_loss; patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stop_patience:
                        if verbose: print(f"  Early stop at epoch {epoch}")
                        break

            if verbose and (epoch % 10 == 0 or epoch == 1):
                msg = f"  Epoch {epoch}/{epochs}  Loss: {avg_loss:.6f}"
                if val_data: msg += f"  Val: {val_loss:.6f}"
                print(msg)

        return self.loss_history, val_losses if val_data else val_losses

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X, training=False)

    def predict_classes(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict(X), axis=-1)

    def save(self, path: str):
        state = {'name': self.name, 'layers': []}
        for i, layer in enumerate(self.layers):
            if isinstance(layer, Dense):
                state['layers'].append({'type': 'Dense', 'W': layer.W.tolist(), 'b': layer.b.tolist()})
            elif isinstance(layer, BatchNorm):
                state['layers'].append({'type': 'BatchNorm', 'gamma': layer.gamma.tolist(), 'beta': layer.beta.tolist(),
                                        'running_m': layer.running_m.tolist(), 'running_v': layer.running_v.tolist()})
            elif isinstance(layer, Embedding):
                state['layers'].append({'type': 'Embedding', 'W': layer.W.tolist()})
        with open(path, 'w') as f:
            json.dump(state, f)

    def load(self, path: str):
        with open(path, 'r') as f:
            state = json.load(f)
        self.name = state['name']
        self.layers = []
        for ls in state['layers']:
            t = ls['type']
            if t == 'Dense':
                l = Dense(len(ls['W']), len(ls['W'][0]))
                l.W = np.array(ls['W']); l.b = np.array(ls['b'])
                self.layers.append(l)
            elif t == 'BatchNorm':
                l = BatchNorm(len(ls['gamma'][0]))
                l.gamma = np.array(ls['gamma']); l.beta = np.array(ls['beta'])
                l.running_m = np.array(ls['running_m']); l.running_v = np.array(ls['running_v'])
                self.layers.append(l)
            elif t == 'Embedding':
                l = Embedding(len(ls['W']), len(ls['W'][0]))
                l.W = np.array(ls['W']); self.layers.append(l)

    def summary(self):
        print(f"\n{'='*60}")
        print(f"  {self.name}")
        print(f"{'='*60}")
        total_params = 0
        for i, layer in enumerate(self.layers):
            name = type(layer).__name__
            if isinstance(layer, Dense):
                params = layer.W.size + layer.b.size
                print(f"  [{i}] {name}: {layer.W.shape[0]}x{layer.W.shape[1]}  params={params}")
                total_params += params
            elif isinstance(layer, Embedding):
                params = layer.W.size
                print(f"  [{i}] {name}: vocab={layer.W.shape[0]}, dim={layer.W.shape[1]}  params={params}")
                total_params += params
            elif isinstance(layer, BatchNorm):
                params = layer.gamma.size + layer.beta.size
                print(f"  [{i}] {name}: dim={layer.gamma.shape[1]}  params={params}")
                total_params += params
            else:
                print(f"  [{i}] {name}")
        print(f"  Total params: {total_params:,}")
        print(f"{'='*60}\n")


# ═══════════════════════════════════════════════════════════════════════════
#  TEXT PROCESSING — VOCABULARY BUILDER
# ═══════════════════════════════════════════════════════════════════════════

class Vocabulary:
    def __init__(self, max_size: int = 50000):
        self.max_size = max_size
        self.word2idx: Dict[str, int] = {'<PAD>': 0, '<UNK>': 1, '<BOS>': 2, '<EOS>': 3}
        self.idx2word: Dict[int, str] = {0: '<PAD>', 1: '<UNK>', 2: '<BOS>', 3: '<EOS>'}
        self.counts: Counter = Counter()

    def build(self, texts: List[str]):
        for text in texts:
            self.counts.update(re.findall(r'\w+', text.lower()))
        for word, _ in self.counts.most_common(self.max_size - 4):
            idx = len(self.word2idx)
            self.word2idx[word] = idx
            self.idx2word[idx] = word

    def encode(self, text: str, max_len: int = 128) -> np.ndarray:
        tokens = re.findall(r'\w+', text.lower())[:max_len - 2]
        ids = [self.word2idx.get(t, self.word2idx['<UNK>']) for t in tokens]
        ids = [self.word2idx['<BOS>']] + ids + [self.word2idx['<EOS>']]
        if len(ids) < max_len:
            ids += [self.word2idx['<PAD>']] * (max_len - len(ids))
        return np.array(ids[:max_len])

    def decode(self, ids: np.ndarray) -> str:
        return ' '.join(self.idx2word.get(int(i), '<UNK>') for i in ids if int(i) > 3)

    def size(self) -> int:
        return len(self.word2idx)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump({'word2idx': self.word2idx, 'idx2word': {str(k): v for k, v in self.idx2word.items()},
                        'counts': dict(self.counts)}, f)

    def load(self, path: str):
        with open(path, 'r') as f:
            data = json.load(f)
        self.word2idx = data['word2idx']
        self.idx2word = {int(k): v for k, v in data['idx2word'].items()}
        self.counts = Counter(data['counts'])


# ═══════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — YOUTUBE TRANSCRIPTS
# ═══════════════════════════════════════════════════════════════════════════

YOUTUBE_CHANNELS = {
    "MIT OpenCourseWare": "https://www.youtube.com/user/MIT",
    "Harvard University": "https://www.youtube.com/@harvard",
    "Stanford Online": "https://www.youtube.com/@stanfordonline",
    "Stanford GSB": "https://www.youtube.com/@stanfordgsb",
    "Yale University": "https://www.youtube.com/@yale",
    "University of Oxford": "https://www.youtube.com/oxford",
    "University of Cambridge": "https://www.youtube.com/user/CambridgeUniversity",
    "London Business School": "https://www.youtube.com/@londonbusinessschool",
    "CMU Database Group": "https://www.youtube.com/@cmudatabasegroup",
    "Harvard Innovation Labs": "https://www.youtube.com/@harvardinnovationlabs",
    "Khan Academy": "https://www.youtube.com/@khanacademy",
    "CrashCourse": "https://www.youtube.com/@crashcourse",
    "TED-Ed": "https://www.youtube.com/@TEDEd",
    "TED Talks": "https://www.youtube.com/@TED",
    "Veritasium": "https://www.youtube.com/@veritasium",
    "Vsauce": "https://www.youtube.com/@Vsauce",
    "Kurzgesagt": "https://www.youtube.com/@kurzgesagt",
    "MinutePhysics": "https://www.youtube.com/@minutephysics",
    "Numberphile": "https://www.youtube.com/@numberphile",
    "SciShow": "https://www.youtube.com/@scishow",
    "Applied Science": "https://www.youtube.com/@appliedscience",
    "freeCodeCamp": "https://www.youtube.com/@freecodecamp",
    "The Coding Train": "https://www.youtube.com/@thecodingtrain",
    "C.G.P. Grey": "https://www.youtube.com/@CGPGrey",
    "National Geographic": "https://www.youtube.com/@natgeo",
    "Smithsonian Channel": "https://www.youtube.com/@smithsonianchannel",
    "History Channel": "https://www.youtube.com/@history",
    "PBS": "https://www.youtube.com/@PBS",
    "ASAP Science": "https://www.youtube.com/@ASAPScience",
    "Philosophy Tube": "https://www.youtube.com/@philosophytube",
    "Big Think": "https://www.youtube.com/@bigthink",
    "The School of Life": "https://www.youtube.com/@theschooloflifetv",
    "Healthcare Triage": "https://www.youtube.com/@healthcaretriage",
    "Sorbonne Universite": "https://www.youtube.com/channel/UCJRfmVMO9acYDHDAJuEv6bw",
    "Sciences Po": "https://www.youtube.com/channel/UCjaCN9r_oylgyUwY7wgACkA",
    "Universite de Bordeaux": "https://www.youtube.com/channel/UCyix7kUjfRNVu-2q9Ve1OLg",
    "Universite de Lille": "https://www.youtube.com/channel/UCwQRR1SjMMfwdt0NgyFCTAg",
    "Bangor University": "https://www.youtube.com/@bangoruniversity",
    "NWUtv": "https://www.youtube.com/@nwutv",
}

@dataclass
class TranscriptEntry:
    channel: str
    video_id: str
    title: str
    text: str
    language: str = 'en'
    collected_at: str = field(default_factory=lambda: datetime.now().isoformat())

class YouTubeTranscriptCollector:
    def __init__(self, cache_dir: str = './cache/yt_transcripts'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.transcripts: List[TranscriptEntry] = []

    def extract_channel_handle(self, url: str) -> str:
        parts = url.rstrip('/').split('/')
        return parts[-1] if parts else ''

    def fetch_transcript(self, video_id: str, channel: str) -> Optional[TranscriptEntry]:
        cache_path = os.path.join(self.cache_dir, f"{video_id}.json")
        if os.path.exists(cache_path):
            with open(cache_path, 'r') as f:
                data = json.load(f)
                return TranscriptEntry(**data)

        try:
            from youtube_transcript_api import YouTubeTranscriptApi
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=['en'])
            text = ' '.join(item['text'] for item in transcript_list)
            entry = TranscriptEntry(
                channel=channel, video_id=video_id,
                title=f"Video {video_id}", text=text
            )
            with open(cache_path, 'w') as f:
                json.dump(asdict(entry), f)
            return entry
        except Exception as e:
            return None

    def search_channel_videos(self, channel_name: str, channel_url: str, max_videos: int = 5) -> List[str]:
        video_ids = []
        handle = self.extract_channel_handle(channel_url)

        if handle.startswith('@'):
            try:
                import requests
                search_url = "https://www.youtube.com/results"
                params = {'search_query': handle[1:], 'sp': 'CAISAhAB'}
                headers = {'User-Agent': 'Mozilla/5.0'}
                resp = requests.get(search_url, params=params, headers=headers, timeout=10)
                video_ids = re.findall(r'watch\?v=([a-zA-Z0-9_-]{11})', resp.text)
                video_ids = list(dict.fromkeys(video_ids))[:max_videos]
            except:
                pass
        return video_ids

    def collect(self, max_videos_per_channel: int = 3):
        total = 0
        for ch_name, ch_url in YOUTUBE_CHANNELS.items():
            try:
                vids = self.search_channel_videos(ch_name, ch_url, max_videos_per_channel)
                for vid in vids:
                    entry = self.fetch_transcript(vid, ch_name)
                    if entry:
                        self.transcripts.append(entry)
                        total += 1
            except Exception as e:
                pass
        print(f"  Collected {total} transcripts from {len(YOUTUBE_CHANNELS)} channels")
        return self.transcripts

    def get_texts(self) -> List[str]:
        return [t.text for t in self.transcripts]

    def get_domains(self) -> List[str]:
        domain_map = {
            'MIT': 'Computer Science', 'Stanford': 'Computer Science', 'CMU': 'Computer Science',
            'freeCodeCamp': 'Computer Science', 'Coding Train': 'Computer Science',
            'Harvard': 'General', 'Yale': 'General', 'Oxford': 'General', 'Cambridge': 'General',
            'Khan Academy': 'Mathematics', 'Numberphile': 'Mathematics', 'MinutePhysics': 'Physics',
            'Veritasium': 'Science', 'SciShow': 'Science', 'Kurzgesagt': 'Science',
            'Applied Science': 'Engineering',
            'National Geographic': 'Geography', 'Smithsonian': 'History', 'History': 'History',
            'TED': 'Philosophy', 'Philosophy Tube': 'Philosophy', 'School of Life': 'Philosophy',
            'CrashCourse': 'Education', 'PBS': 'Education',
        }
        domains = []
        for t in self.transcripts:
            matched = 'General'
            for key, dom in domain_map.items():
                if key.lower() in t.channel.lower():
                    matched = dom; break
            domains.append(matched)
        return domains


# ═══════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — RESEARCH PAPERS (arXiv)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class PaperEntry:
    title: str; authors: List[str]; abstract: str
    year: int; url: str; categories: List[str]; source: str = 'arxiv'
    collected_at: str = field(default_factory=lambda: datetime.now().isoformat())

class ArxivPaperCollector:
    def __init__(self, cache_dir: str = './cache/papers'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.papers: List[PaperEntry] = []

    def query(self, query: str, max_results: int = 30, max_year: int = 2022) -> List[PaperEntry]:
        cache_key = hashlib.md5(f"{query}:{max_results}".encode()).hexdigest()
        cache_path = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(cache_path):
            with open(cache_path, 'r') as f:
                data = json.load(f)
                return [PaperEntry(**p) for p in data]

        try:
            import urllib.request
            import xml.etree.ElementTree as ET
            url = f'http://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(query)}&start=0&max_results={max_results}&sortBy=submittedDate&sortOrder=descending'
            req = urllib.request.Request(url, headers={'User-Agent': 'ResearchNN/1.0'})
            resp = urllib.request.urlopen(req, timeout=30)
            tree = ET.parse(resp)
            root = tree.getroot()
            ns = {'a': 'http://www.w3.org/2005/Atom', 'arxiv': 'http://arxiv.org/schemas/atom'}

            for entry in root.findall('a:entry', ns):
                title = entry.find('a:title', ns).text.strip().replace('\n', ' ') if entry.find('a:title', ns) is not None else ''
                published = entry.find('a:published', ns).text[:4] if entry.find('a:published', ns) is not None else '0'
                year = int(published) if published.isdigit() else 0
                if year > max_year:
                    continue
                abstract = entry.find('a:summary', ns).text.strip().replace('\n', ' ') if entry.find('a:summary', ns) is not None else ''
                url = entry.find('a:link', ns).attrib.get('href', '') if entry.find('a:link', ns) is not None else ''
                authors = [a.find('a:name', ns).text for a in entry.findall('a:author', ns) if a.find('a:name', ns) is not None]
                cats = [c.attrib.get('term', '') for c in entry.findall('arxiv:primary_category', ns)]
                self.papers.append(PaperEntry(title=title, authors=authors, abstract=abstract,
                                              year=year, url=url, categories=cats))
            with open(cache_path, 'w') as f:
                json.dump([asdict(p) for p in self.papers], f)
        except Exception as e:
            pass
        return self.papers

    def collect_multiple(self, queries: List[str], max_per_query: int = 20):
        for q in queries:
            try:
                papers = self.query(q, max_per_query)
                print(f"  '{q}': {len(papers)} papers")
            except:
                pass
        return self.papers

    def get_texts(self) -> List[str]:
        return [f"{p.title} {p.abstract}" for p in self.papers]

    def get_domains(self) -> List[str]:
        return [p.categories[0] if p.categories else 'General' for p in self.papers]


# ═══════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — BOOKS (Project Gutenberg + Open Library)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class BookEntry:
    title: str; author: str; year: int; text_snippet: str
    subjects: List[str]; source: str; url: str = ''
    collected_at: str = field(default_factory=lambda: datetime.now().isoformat())

class BookCollector:
    def __init__(self, cache_dir: str = './cache/books'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.books: List[BookEntry] = []

    def search_gutenberg(self, query: str, max_results: int = 10, max_year: int = 2022) -> List[BookEntry]:
        books = []
        try:
            import urllib.request
            from xml.etree import ElementTree as ET
            search_url = f'https://www.gutenberg.org/ebooks/search/?query={urllib.parse.quote(query)}&format=xml'
            req = urllib.request.Request(search_url, headers={'User-Agent': 'ResearchNN/1.0'})
            resp = urllib.request.urlopen(req, timeout=15)
            html = resp.read().decode('utf-8', errors='ignore')
            titles = re.findall(r'<li[^>]*class="booklink"[^>]*>.*?<span class="title">(.*?)</span>', html, re.DOTALL)
            for title in titles[:max_results]:
                clean_title = re.sub(r'<[^>]+>', '', title).strip()
                if clean_title:
                    books.append(BookEntry(
                        title=clean_title, author='', year=1900,
                        text_snippet='', subjects=[], source='gutenberg',
                        url=f'https://www.gutenberg.org/ebooks/search/?q={urllib.parse.quote(query)}'
                    ))
        except:
            pass
        return books

    def search_openlibrary(self, query: str, max_results: int = 100, max_year: int = 2022) -> List[BookEntry]:
        books = []
        try:
            import urllib.request
            import json as j
            page = 0
            limit = min(100, max_results)
            while len(books) < max_results:
                offset = page * limit
                url = (f'https://openlibrary.org/search.json?q={urllib.parse.quote(query)}'
                       f'&limit={limit}&offset={offset}')
                req = urllib.request.Request(url, headers={'User-Agent': 'ResearchNN/1.0'})
                resp = urllib.request.urlopen(req, timeout=30)
                data = j.loads(resp.read().decode())
                docs = data.get('docs', [])
                if not docs:
                    break
                for doc in docs:
                    year = doc.get('first_publish_year', 0)
                    if year and isinstance(year, (int, float)) and year > max_year:
                        continue
                    title = doc.get('title', '')
                    if not title:
                        continue
                    books.append(BookEntry(
                        title=title,
                        author=', '.join(doc.get('author_name', ['Unknown'])),
                        year=year if year else 0,
                        text_snippet=doc.get('first_sentence', [''])[0] if doc.get('first_sentence') else '',
                        subjects=doc.get('subject', [])[:8],
                        source='openlibrary',
                        url=f'https://openlibrary.org{doc.get("key", "")}'
                    ))
                page += 1
        except:
            pass
        return books

    def search_gutenberg_bulk(self, queries: List[str], max_per_query: int = 20) -> List[BookEntry]:
        books = []
        try:
            import urllib.request
            from xml.etree import ElementTree as ET
            for query in queries:
                search_url = f'https://www.gutenberg.org/ebooks/search/?query={urllib.parse.quote(query)}&format=xml'
                req = urllib.request.Request(search_url, headers={'User-Agent': 'ResearchNN/1.0'})
                resp = urllib.request.urlopen(req, timeout=15)
                html = resp.read().decode('utf-8', errors='ignore')
                titles = re.findall(r'<li[^>]*class="booklink"[^>]*>.*?<span class="title">(.*?)</span>', html, re.DOTALL)
                for title in titles[:max_per_query]:
                    clean_title = re.sub(r'<[^>]+>', '', title).strip()
                    if clean_title:
                        books.append(BookEntry(
                            title=clean_title, author='', year=1900,
                            text_snippet='', subjects=[], source='gutenberg',
                            url=f'https://www.gutenberg.org/ebooks/search/?q={urllib.parse.quote(query)}'
                        ))
        except:
            pass
        return books

    def collect(self, queries: List[str], max_per_query: int = 50, target: int = 10000):
        all_books = []
        total_queries = len(queries)

        for i, q in enumerate(queries):
            if len(self.books) >= target:
                print(f"  Reached target of {target} books, stopping early.")
                break

            ob = self.search_openlibrary(q, max_per_query)
            all_books.extend(ob)
            if (i+1) % 20 == 0:
                print(f"  Progress: {i+1}/{total_queries} queries, {len(self.books)} unique books so far...")

        # Deduplicate by title (case-insensitive)
        seen = set()
        for b in all_books:
            key = b.title.lower().strip()
            if key not in seen:
                seen.add(key)
                self.books.append(b)

        print(f"  Collected {len(self.books)} unique books from {total_queries} queries" +
              f" (target: {target})")
        return self.books

    def get_texts(self) -> List[str]:
        texts = []
        for b in self.books:
            t = b.title
            if b.text_snippet: t += ' ' + b.text_snippet
            if b.subjects: t += ' ' + ' '.join(b.subjects)
            texts.append(t)
        return texts

    def get_domains(self) -> List[str]:
        domain_map = {
            'computer': 'Computer Science', 'programming': 'Computer Science', 'algorithm': 'Computer Science',
            'physics': 'Physics', 'quantum': 'Physics', 'mathemat': 'Mathematics',
            'biology': 'Biology', 'chemistry': 'Chemistry', 'psychology': 'Psychology',
            'philosophy': 'Philosophy', 'history': 'History', 'econom': 'Economics',
            'engineer': 'Engineering', 'medicine': 'Medicine', 'science': 'Science',
        }
        domains = []
        for b in self.books:
            text = (b.title + ' ' + ' '.join(b.subjects)).lower()
            matched = 'General'
            for key, dom in domain_map.items():
                if key in text:
                    matched = dom; break
            domains.append(matched)
        return domains


# ═══════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — IMAGES
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class ImageEntry:
    url: str; alt_text: str; source_page: str; source: str = 'web'
    width: int = 0; height: int = 0
    collected_at: str = field(default_factory=lambda: datetime.now().isoformat())

class ImageCollector:
    def __init__(self, cache_dir: str = './cache/images'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.images: List[ImageEntry] = []

    def collect_from_page(self, url: str, max_images: int = 5) -> List[ImageEntry]:
        collected = []
        try:
            import requests
            from bs4 import BeautifulSoup
            headers = {'User-Agent': 'ResearchNN/1.0'}
            resp = requests.get(url, headers=headers, timeout=15)
            soup = BeautifulSoup(resp.text, 'html.parser')
            imgs = soup.find_all('img')[:max_images]
            for img in imgs:
                src = img.get('src', '')
                if src and not src.startswith('data:'):
                    if not src.startswith('http'):
                        src = urllib.parse.urljoin(url, src)
                    alt = img.get('alt', '')
                    entry = ImageEntry(url=src, alt_text=alt, source_page=url)
                    collected.append(entry)
                    self.images.append(entry)
        except:
            pass
        return collected

    def collect(self, urls: List[str], max_per_page: int = 3):
        total = 0
        for url in urls[:5]:
            imgs = self.collect_from_page(url, max_per_page)
            total += len(imgs)
        print(f"  Collected {total} images from {len(urls)} pages")
        return self.images


# ═══════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — DATASETS (Kaggle)
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class DatasetEntry:
    title: str; description: str; url: str; size: str = ''
    tags: List[str] = field(default_factory=list); source: str = 'kaggle'
    collected_at: str = field(default_factory=lambda: datetime.now().isoformat())

class DatasetCollector:
    def __init__(self, cache_dir: str = './cache/datasets'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.datasets: List[DatasetEntry] = []

    def search_kaggle(self, query: str, max_results: int = 10) -> List[DatasetEntry]:
        datasets = []
        try:
            search_url = f'https://www.kaggle.com/datasets?search={urllib.parse.quote(query)}'
            import requests
            from bs4 import BeautifulSoup
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            resp = requests.get(search_url, headers=headers, timeout=15)
            titles = re.findall(r'<a[^>]*href="/datasets/([^"]+)"[^>]*>(.*?)</a>', resp.text, re.DOTALL)
            for path, title_html in titles[:max_results]:
                title = re.sub(r'<[^>]+>', '', title_html).strip()
                if title:
                    datasets.append(DatasetEntry(
                        title=title, description='',
                        url=f'https://www.kaggle.com/datasets/{path}',
                        tags=[query]
                    ))
        except:
            pass
        return datasets

    def collect(self, queries: List[str], max_per_query: int = 5):
        for q in queries:
            ds = self.search_kaggle(q, max_per_query)
            self.datasets.extend(ds)
        print(f"  Collected {len(self.datasets)} dataset references from {len(queries)} queries")
        return self.datasets


# ═══════════════════════════════════════════════════════════════════════════
#  CONTENT ANALYZER — CLASSIFICATION & ORGANIZATION
# ═══════════════════════════════════════════════════════════════════════════

DOMAIN_CATEGORIES = [
    'Computer Science', 'Mathematics', 'Physics', 'Biology', 'Chemistry',
    'Engineering', 'Medicine', 'Psychology', 'Philosophy', 'History',
    'Economics', 'Political Science', 'Education', 'General'
]

class ContentAnalyzer:
    def __init__(self, nn: NeuralNetwork, vocab: Vocabulary):
        self.nn = nn
        self.vocab = vocab
        self.trained = False

    def extract_features(self, texts: List[str], max_len: int = 128) -> np.ndarray:
        encoded = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, text in enumerate(texts):
            encoded[i] = self.vocab.encode(text, max_len)
        return encoded

    def train_classifier(self, texts: List[str], domains: List[str],
                         epochs: int = 50, lr: float = 0.001):
        X = self.extract_features(texts)
        domain_set = sorted(set(domains))
        domain_to_idx = {d: i for i, d in enumerate(domain_set)}
        y = np.array([domain_to_idx[d] for d in domains])
        y_onehot = np.zeros((len(y), len(domain_set)))
        y_onehot[np.arange(len(y)), y] = 1

        self.domain_set = domain_set

        split = int(0.8 * len(X))
        X_train, y_train = X[:split], y_onehot[:split]
        X_val, y_val = X[split:], y_onehot[split:]

        num_classes = len(domain_set)
        embed_dim = 64
        self.nn = NeuralNetwork("ContentClassifier")
        vocab_size = self.vocab.size()
        self.nn.add(Embedding(vocab_size, embed_dim))
        self.nn.add(GlobalAvgPool())

        # Dense layers
        self.nn.add(Dense(embed_dim, 128))
        self.nn.add(BatchNorm(128))
        self.nn.add(ReLU())
        self.nn.add(Dropout(0.3))
        self.nn.add(Dense(128, 64))
        self.nn.add(BatchNorm(64))
        self.nn.add(ReLU())
        self.nn.add(Dropout(0.2))
        self.nn.add(Dense(64, num_classes))
        self.nn.add(Softmax())

        # Train
        print(f"\n  Training classifier on {len(texts)} samples, {len(domain_set)} domains...")
        self.nn.train(X_train, y_train, epochs=epochs, lr=lr,
                      batch_size=16, val_data=(X_val, y_val))
        self.trained = True
        return self.nn

    def classify(self, text: str) -> Tuple[str, float]:
        if not self.trained or not hasattr(self, 'domain_set'):
            return 'General', 0.0
        X = self.extract_features([text])
        pred = self.nn.predict(X)[0]
        idx = np.argmax(pred)
        return self.domain_set[idx] if idx < len(self.domain_set) else 'General', float(pred[idx])

    def analyze_collection(self, collection) -> Dict:
        domains = Counter()
        sources = Counter()
        dates = []
        for item in collection:
            if hasattr(item, 'channel'):
                sources[item.channel] += 1
            if hasattr(item, 'source'):
                sources[item.source] += 1
        return {'total': len(collection), 'by_source': dict(sources)}


# ═══════════════════════════════════════════════════════════════════════════
#  CONTENT ORGANIZER — SORT, TAG, MANAGE
# ═══════════════════════════════════════════════════════════════════════════

class ContentOrganizer:
    def __init__(self):
        self.content: Dict[str, List] = {
            'transcripts': [], 'papers': [], 'books': [],
            'images': [], 'datasets': []
        }

    def add(self, content_type: str, items: List):
        if content_type in self.content:
            self.content[content_type].extend(items)

    def organize_by_domain(self, domain_labels: List[str]) -> Dict[str, Dict]:
        organized = defaultdict(lambda: defaultdict(list))
        for content_type, items in self.content.items():
            for i, item in enumerate(items):
                if i < len(domain_labels):
                    organized[domain_labels[i]][content_type].append(item)
        return dict(organized)

    def stats(self) -> Dict:
        return {k: len(v) for k, v in self.content.items()}

    def summary(self):
        print("\n" + "=" * 60)
        print("  CONTENT ORGANIZER SUMMARY")
        print("=" * 60)
        for k, v in self.content.items():
            print(f"  {k:15s}: {len(v)} items")
        total = sum(len(v) for v in self.content.values())
        print(f"  {'TOTAL':15s}: {total} items")
        print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════
#  DATA COLLECTOR — COMPREHENSIVE SEARCH QUERIES
# ═══════════════════════════════════════════════════════════════════════════

# ═══════════════════════════════════════════════════════════════════════════
#  MASSIVE SEARCH QUERIES — 250+ TOPICS ACROSS ALL DOMAINS
#  Target: 10,000+ books, 5,000+ papers, 1,000+ datasets
# ═══════════════════════════════════════════════════════════════════════════

PAPER_QUERIES = [
    # Computer Science / AI
    'machine learning', 'deep learning', 'neural networks', 'computer vision',
    'natural language processing', 'reinforcement learning', 'artificial intelligence',
    'data science', 'robotics', 'cybersecurity', 'software engineering',
    'algorithms', 'computational complexity', 'computer graphics', 'computer networks',
    'database systems', 'distributed computing', 'formal methods', 'human computer interaction',
    'information retrieval', 'knowledge representation', 'multiagent systems',
    'parallel computing', 'programming languages', 'semantic web', 'software testing',
    'theoretical computer science', 'ubiquitous computing', 'compiler design',
    'computer architecture', 'operating systems', 'cryptography',
    # Mathematics
    'mathematics', 'statistics', 'linear algebra', 'calculus', 'probability',
    'differential equations', 'number theory', 'topology', 'geometry',
    'algebra', 'combinatorics', 'graph theory', 'logic', 'optimization',
    'differential geometry', 'algebraic topology', 'category theory', 'measure theory',
    'functional analysis', 'numerical analysis', 'dynamical systems',
    # Physics
    'physics', 'quantum physics', 'quantum computing', 'classical mechanics',
    'electromagnetism', 'thermodynamics', 'fluid dynamics', 'astrophysics',
    'condensed matter physics', 'particle physics', 'nuclear physics', 'optics',
    'general relativity', 'quantum field theory', 'string theory', 'cosmology',
    'biophysics', 'chemical physics', 'geophysics', 'plasma physics',
    # Biology
    'biology', 'bioinformatics', 'genetics', 'genomics', 'molecular biology',
    'cell biology', 'evolutionary biology', 'ecology', 'neuroscience',
    'microbiology', 'biochemistry', 'developmental biology', 'systems biology',
    'computational biology', 'structural biology', 'immunology', 'virology',
    # Chemistry
    'chemistry', 'organic chemistry', 'inorganic chemistry', 'physical chemistry',
    'analytical chemistry', 'biochemistry', 'polymer chemistry', 'theoretical chemistry',
    'medicinal chemistry', 'environmental chemistry', 'materials chemistry',
    # Engineering
    'engineering', 'electrical engineering', 'mechanical engineering',
    'civil engineering', 'chemical engineering', 'aerospace engineering',
    'biomedical engineering', 'environmental engineering', 'materials science',
    'nanotechnology', 'signal processing', 'control systems', 'power systems',
    'telecommunications', 'microelectronics', 'photonics', 'acoustics',
    # Medicine
    'medicine', 'medical imaging', 'clinical research', 'pharmacology',
    'epidemiology', 'public health', 'surgery', 'cardiology', 'oncology',
    'neurology', 'pediatrics', 'psychiatry', 'radiology', 'pathology',
    # Psychology
    'psychology', 'cognitive science', 'behavioral science', 'clinical psychology',
    'developmental psychology', 'social psychology', 'cognitive psychology',
    'neuropsychology', 'positive psychology', 'educational psychology',
    # Philosophy
    'philosophy', 'ethics', 'logic', 'metaphysics', 'epistemology',
    'philosophy of mind', 'political philosophy', 'aesthetics', 'existentialism',
    'phenomenology', 'philosophy of science', 'moral philosophy',
    # Economics
    'economics', 'econometrics', 'macroeconomics', 'microeconomics',
    'behavioral economics', 'international economics', 'development economics',
    'financial economics', 'labor economics', 'public economics',
    # Social Sciences
    'sociology', 'anthropology', 'political science', 'geography',
    'linguistics', 'archaeology', 'demography', 'communication studies',
    'international relations', 'public policy', 'social work', 'criminology',
    # Education
    'education', 'educational technology', 'pedagogy', 'curriculum design',
    'special education', 'higher education', 'adult education', 'e learning',
    # Environmental
    'environmental science', 'climate science', 'sustainability',
    'environmental policy', 'conservation biology', 'renewable energy',
    'earth science', 'oceanography', 'atmospheric science', 'geology',
    # Business
    'business', 'management', 'marketing', 'finance', 'accounting',
    'entrepreneurship', 'organizational behavior', 'supply chain',
    'strategic management', 'operations research', 'human resources',
    # Law
    'law', 'constitutional law', 'criminal law', 'international law',
    'intellectual property', 'corporate law', 'environmental law',
    'legal theory', 'jurisprudence', 'human rights law',
    # Arts & Humanities
    'art history', 'music theory', 'literature', 'cultural studies',
    'religious studies', 'classical studies', 'medieval studies',
    'modern history', 'ancient history', 'renaissance studies',
    'film studies', 'theater', 'creative writing', 'journalism',
    # Interdisciplinary
    'data science', 'network science', 'complex systems', 'information theory',
    'game theory', 'decision theory', 'cognitive science', 'urban studies',
    'gender studies', 'ethnic studies', 'science and technology studies',
    'environmental humanities', 'digital humanities', 'bioethics',
]

BOOK_QUERIES = [
    # Computer Science (20)
    'machine learning', 'artificial intelligence', 'computer science',
    'python programming', 'algorithms', 'data structures', 'deep learning',
    'software engineering', 'computer networks', 'operating systems',
    'database systems', 'web development', 'cybersecurity', 'cloud computing',
    'programming languages', 'computer graphics', 'data science', 'linux',
    'java programming', 'c plus plus programming',
    # Mathematics (20)
    'mathematics', 'calculus', 'linear algebra', 'statistics',
    'probability theory', 'geometry', 'algebra', 'number theory',
    'differential equations', 'trigonometry', 'topology', 'combinatorics',
    'graph theory', 'real analysis', 'complex analysis', 'numerical analysis',
    'discrete mathematics', 'mathematical logic', 'set theory', 'category theory',
    # Physics (15)
    'physics', 'quantum mechanics', 'classical mechanics', 'electromagnetism',
    'thermodynamics', 'quantum physics', 'astrophysics', 'nuclear physics',
    'particle physics', 'optics', 'relativity', 'cosmology',
    'fluid dynamics', 'condensed matter', 'biophysics',
    # Biology (15)
    'biology', 'genetics', 'molecular biology', 'cell biology',
    'evolution', 'ecology', 'microbiology', 'biochemistry',
    'neuroscience', 'botany', 'zoology', 'marine biology',
    'immunology', 'virology', 'bioinformatics',
    # Chemistry (10)
    'chemistry', 'organic chemistry', 'inorganic chemistry', 'physical chemistry',
    'analytical chemistry', 'polymer chemistry', 'environmental chemistry',
    'medicinal chemistry', 'electrochemistry', 'thermochemistry',
    # Engineering (15)
    'engineering', 'electrical engineering', 'mechanical engineering',
    'civil engineering', 'chemical engineering', 'aerospace engineering',
    'biomedical engineering', 'materials science', 'nanotechnology',
    'structural engineering', 'robotics', 'control systems',
    'environmental engineering', 'industrial engineering', 'hydraulics',
    # Medicine (12)
    'medicine', 'anatomy', 'physiology', 'pharmacology',
    'epidemiology', 'cardiology', 'neurology', 'pathology',
    'pediatrics', 'psychiatry', 'surgery', 'public health',
    # Psychology (10)
    'psychology', 'cognitive psychology', 'social psychology',
    'clinical psychology', 'developmental psychology', 'behavioral psychology',
    'neuropsychology', 'personality psychology', 'abnormal psychology',
    'educational psychology',
    # Philosophy (10)
    'philosophy', 'ethics', 'logic', 'metaphysics',
    'epistemology', 'existentialism', 'phenomenology', 'political philosophy',
    'philosophy of mind', 'aesthetics',
    # Economics (10)
    'economics', 'macroeconomics', 'microeconomics', 'econometrics',
    'international economics', 'development economics', 'labor economics',
    'behavioral economics', 'financial economics', 'public finance',
    # History (12)
    'history', 'world history', 'american history', 'european history',
    'ancient history', 'medieval history', 'military history', 'art history',
    'cultural history', 'economic history', 'social history', 'political history',
    # Social Sciences (12)
    'sociology', 'anthropology', 'political science', 'geography',
    'linguistics', 'archaeology', 'international relations', 'public policy',
    'demography', 'criminology', 'social work', 'urban planning',
    # Education (8)
    'education', 'teaching', 'educational psychology', 'curriculum',
    'higher education', 'special education', 'educational technology',
    'adult education',
    # Environmental (8)
    'environmental science', 'climate change', 'ecology', 'sustainability',
    'conservation', 'oceanography', 'geology', 'meteorology',
    # Business (10)
    'business', 'management', 'marketing', 'finance',
    'accounting', 'entrepreneurship', 'leadership', 'organizational behavior',
    'supply chain management', 'strategic management',
    # Law (8)
    'law', 'constitutional law', 'criminal law', 'international law',
    'corporate law', 'human rights', 'legal philosophy', 'intellectual property',
    # Arts (8)
    'art', 'music', 'literature', 'architecture',
    'painting', 'sculpture', 'photography', 'film studies',
    # Religion (5)
    'religion', 'buddhism', 'christianity', 'islam', 'hinduism',
    # Language (5)
    'english grammar', 'spanish language', 'french language', 'german language',
    'latin language',
    # Interdisciplinary (7)
    'game theory', 'network science', 'complex systems', 'information theory',
    'cognitive science', 'data visualization', 'scientific computing',
]

DATASET_QUERIES = [
    'machine learning', 'computer vision', 'nlp', 'classification',
    'regression', 'image', 'text', 'time series', 'medical',
    'finance', 'education', 'science', 'tabular data',
    'audio', 'video', 'geospatial', 'social networks',
    'healthcare', 'ecommerce', 'sports', 'weather',
    'music', 'biomedical', 'satellite', 'recommender systems',
    'robotics', 'stock market', 'climate', 'traffic',
    'sentiment analysis', 'object detection', 'speech recognition',
]

# ═══════════════════════════════════════════════════════════════════════════
#  DOMAIN-SPECIFIC MASSIVE BOOK QUERY LISTS
#  Physics x 10K | Chemistry x 10K | Biology x 10K | CS x 10K | Psychology x 100K
# ═══════════════════════════════════════════════════════════════════════════

PHYSICS_BOOK_QUERIES = [
    'quantum mechanics', 'classical mechanics', 'thermodynamics', 'electromagnetism',
    'optics', 'astrophysics', 'nuclear physics', 'particle physics', 'relativity',
    'cosmology', 'fluid dynamics', 'condensed matter physics', 'biophysics',
    'geophysics', 'acoustics', 'statistical mechanics', 'quantum field theory',
    'string theory', 'solid state physics', 'plasma physics', 'atomic physics',
    'molecular physics', 'computational physics', 'mathematical physics',
    'medical physics', 'quantum electrodynamics', 'quantum chromodynamics',
    'superconductivity', 'semiconductor physics', 'magnetism', 'photonics',
    'laser physics', 'nonlinear dynamics', 'chaos theory', 'quantum optics',
    'gravitational physics', 'celestial mechanics', 'spectroscopy', 'crystallography',
    'neutrino physics', 'dark matter', 'dark energy', 'black holes',
    'neutron stars', 'quantum gravity', 'loop quantum gravity', 'supersymmetry',
    'brane cosmology', 'inflationary cosmology', 'stellar physics', 'solar physics',
    'heliophysics', 'magnetohydrodynamics', 'kinetic theory', 'transport phenomena',
    'quantum information', 'quantum thermodynamics', 'open quantum systems',
    'quantum chaos', 'adiabatic quantum computing', 'quantum error correction',
    'topological phases', 'fractons', 'spin liquids', 'quantum hall effect',
    'topological insulators', 'graphene physics', '2d materials', 'nanophotonics',
    'metamaterials', 'plasmonics', 'spintronics', 'calorimetry', 'radiometry',
    'photometry', 'interferometry', 'ellipsometry', 'polarimetry',
    'quantum scattering', 'partial waves', 's matrix theory', 'renormalization',
    'lattice gauge theory', 'monte carlo methods physics', 'density functional theory',
    'molecular dynamics', 'computational fluid dynamics', 'finite element method',
    'boundary layer theory', 'turbulence', 'aerodynamics', 'hydrodynamics',
    'wave propagation', 'elasticity theory', 'plasticity', 'fracture mechanics',
    'contact mechanics', 'tribology', 'rheology', 'granular matter',
    'soft matter physics', 'polymer physics', 'liquid crystals', 'colloids',
    'surface science', 'thin films', 'nanoscience', 'mesoscopic physics',
    'low temperature physics', 'cryogenics', 'high pressure physics', 'extreme physics',
    'statistical field theory', 'critical phenomena', 'phase transitions',
    'renormalization group', 'conformal field theory', 'lattice models',
    'ising model', 'potts model', 'heisenberg model', 'hubbard model',
    'fermionic systems', 'bosonic systems', 'bose einstein condensation',
    'superfluidity', 'quantum gases', 'ultracold atoms', 'optical lattices',
    'quantum simulation', 'quantum metrology', 'quantum sensing', 'quantum imaging',
]

CHEMISTRY_BOOK_QUERIES = [
    'organic chemistry', 'inorganic chemistry', 'physical chemistry', 'analytical chemistry',
    'biochemistry', 'polymer chemistry', 'environmental chemistry', 'medicinal chemistry',
    'electrochemistry', 'thermochemistry', 'quantum chemistry', 'spectroscopy',
    'crystallography', 'chemical kinetics', 'chemical thermodynamics', 'surface chemistry',
    'colloid chemistry', 'nuclear chemistry', 'food chemistry', 'geochemistry',
    'photochemistry', 'radiochemistry', 'sonochemistry', 'microwave chemistry',
    'combinatorial chemistry', 'green chemistry', 'supramolecular chemistry',
    'organometallic chemistry', 'heterocyclic chemistry', 'carbohydrate chemistry',
    'peptide chemistry', 'nucleic acid chemistry', 'natural products chemistry',
    'synthetic chemistry', 'computational chemistry', 'cheminformatics', 'chemometrics',
    'analytical spectroscopy', 'mass spectrometry', 'nmr spectroscopy', 'ir spectroscopy',
    'raman spectroscopy', 'uv vis spectroscopy', 'fluorescence spectroscopy',
    'atomic absorption spectroscopy', 'chromatography', 'gas chromatography',
    'liquid chromatography', 'hplc', 'electrophoresis', 'capillary electrophoresis',
    'titration methods', 'gravimetric analysis', 'electroanalytical methods',
    'voltammetry', 'potentiometry', 'coulometry', 'thermal analysis',
    'differential scanning calorimetry', 'thermogravimetric analysis',
    'chemical bonding', 'molecular orbital theory', 'valence bond theory',
    'crystal field theory', 'ligand field theory', 'coordination chemistry',
    'bioinorganic chemistry', 'bioorganic chemistry', 'chemical biology',
    'chemical engineering thermodynamics', 'reaction engineering', 'catalysis',
    'homogeneous catalysis', 'heterogeneous catalysis', 'enzyme catalysis',
    'phase equilibrium', 'chemical equilibrium', 'acid base chemistry',
    'redox chemistry', 'electrochemical cells', 'batteries', 'fuel cells',
    'corrosion chemistry', 'materials chemistry', 'ceramic chemistry',
    'glass chemistry', 'cement chemistry', 'metallurgical chemistry',
    'extractive metallurgy', 'physical metallurgy', 'corrosion science',
    'atmospheric chemistry', 'soil chemistry', 'water chemistry', 'marine chemistry',
    'chemical oceanography', 'astrochemistry', 'cosmochemistry', 'prebiotic chemistry',
    'click chemistry', 'flow chemistry', 'mechanochemistry', 'high pressure chemistry',
    'ionic liquids', 'deep eutectic solvents', 'supercritical fluids',
    'microfluidics', 'lab on a chip', 'sensor chemistry', 'biosensors',
    'chemical sensors', 'molecular recognition', 'host guest chemistry',
    'molecular machines', 'molecular switches', 'chemical logic gates',
    'systems chemistry', 'origins of life chemistry', 'chemical evolution',
]

BIOLOGY_BOOK_QUERIES = [
    'molecular biology', 'cell biology', 'genetics', 'genomics', 'evolution',
    'ecology', 'microbiology', 'biochemistry', 'neuroscience', 'botany',
    'zoology', 'marine biology', 'immunology', 'virology', 'bioinformatics',
    'developmental biology', 'structural biology', 'systems biology',
    'computational biology', 'evolutionary biology', 'conservation biology',
    'quantitative biology', 'synthetic biology', 'cancer biology', 'stem cell biology',
    'neurobiology', 'neuroanatomy', 'neurophysiology', 'neurochemistry',
    'neuropharmacology', 'behavioral neuroscience', 'cognitive neuroscience',
    'molecular neuroscience', 'cellular neuroscience', 'systems neuroscience',
    'developmental neuroscience', 'comparative neuroscience', 'computational neuroscience',
    'clinical neuroscience', 'translational neuroscience', 'neurogenetics',
    'neuroimaging', 'electrophysiology', 'patch clamp', 'calcium imaging',
    'optogenetics', 'chemogenetics', 'connectomics', 'brain mapping',
    'functional neuroanatomy', 'neural circuits', 'synaptic transmission',
    'synaptic plasticity', 'long term potentiation', 'long term depression',
    'neurotransmitters', 'receptors', 'ion channels', 'transporters',
    'signal transduction', 'gene expression', 'transcription factors',
    'epigenetics', 'chromatin biology', 'rna biology', 'proteomics',
    'metabolomics', 'lipidomics', 'glycomics', 'interactomics',
    'single cell biology', 'single cell genomics', 'single cell transcriptomics',
    'spatial transcriptomics', 'functional genomics', 'comparative genomics',
    'population genetics', 'quantitative genetics', 'molecular genetics',
    'developmental genetics', 'evolutionary genetics', 'ecological genetics',
    'microbial genetics', 'viral genetics', 'human genetics', 'medical genetics',
    'clinical genetics', 'genetic counseling', 'gene therapy', 'crispr',
    'genome editing', 'transgenics', 'knockout mice', 'model organisms',
    'c elegans', 'drosophila', 'zebrafish', 'xenopus', 'arabidopsis',
    'yeast genetics', 'bacterial genetics', 'phage genetics', 'plasmid biology',
    'cell cycle', 'cell division', 'mitosis', 'meiosis', 'apoptosis',
    'autophagy', 'cell signaling', 'growth factors', 'cytokines', 'hormones',
    'cell adhesion', 'cell migration', 'cytoskeleton', 'extracellular matrix',
    'membrane biology', 'organelles', 'mitochondria', 'chloroplasts',
    'endoplasmic reticulum', 'golgi apparatus', 'lysosomes', 'peroxisomes',
    'protein folding', 'protein misfolding', 'chaperones', 'proteostasis',
    'ubiquitin proteasome system', 'autophagy lysosome pathway',
    'protein trafficking', 'vesicle transport', 'endocytosis', 'exocytosis',
    'molecular motors', 'kinesin', 'dynein', 'myosin', 'dna replication',
    'dna repair', 'recombination', 'transcription', 'translation',
    'rna processing', 'splicing', 'alternative splicing', 'noncoding rna',
    'microrna', 'lncrna', 'circular rna', 'epitranscriptomics',
    'ribosome biogenesis', 'protein synthesis', 'protein degradation',
    'post translational modifications', 'phosphorylation', 'ubiquitination',
    'sumoylation', 'acetylation', 'methylation', 'glycosylation', 'lipidation',
    'developmental patterning', 'morphogenesis', 'organogenesis',
    'tissue engineering', 'regenerative medicine', 'wound healing',
    'aging biology', 'senescence', 'telomere biology', 'longevity',
    'circadian rhythms', 'biological clocks', 'sleep biology', 'chronobiology',
]

CS_BOOK_QUERIES = [
    'machine learning', 'artificial intelligence', 'deep learning', 'neural networks',
    'python programming', 'java programming', 'c programming', 'c plus plus',
    'algorithms', 'data structures', 'software engineering', 'computer networks',
    'database systems', 'operating systems', 'computer graphics', 'cybersecurity',
    'computer architecture', 'programming languages', 'compiler design',
    'distributed systems', 'parallel computing', 'computer vision', 'nlp',
    'reinforcement learning', 'data science', 'web development', 'mobile development',
    'cloud computing', 'devops', 'blockchain', 'quantum computing',
    'robotics', 'embedded systems', 'iot', 'computer security',
    'cryptography', 'network security', 'information security', 'ethical hacking',
    'penetration testing', 'digital forensics', 'privacy engineering',
    'software testing', 'software design patterns', 'clean code', 'refactoring',
    'object oriented programming', 'functional programming', 'logic programming',
    'concurrent programming', 'multithreading', 'async programming',
    'kubernetes', 'docker', 'microservices', 'rest api design',
    'graphql', 'system design', 'technical interview', 'competitive programming',
    'discrete mathematics', 'combinatorics', 'graph theory', 'automata theory',
    'computation theory', 'computational complexity', 'formal languages',
    'type theory', 'category theory programming', 'lambda calculus',
    'computer organization', 'digital logic', 'vhdl', 'verilog',
    'fpga design', 'vlsi design', 'microprocessors', 'computer arithmetic',
    'memory systems', 'cache design', 'storage systems', 'file systems',
    'database internals', 'sql', 'nosql', 'mongodb', 'redis', 'postgresql',
    'distributed databases', 'data warehousing', 'data mining', 'big data',
    'hadoop', 'spark', 'stream processing', 'real time systems',
    'computer vision algorithms', 'image processing', 'pattern recognition',
    'machine learning engineering', 'mlops', 'deep learning frameworks',
    'tensorflow', 'pytorch', 'scikit learn', 'natural language processing',
    'speech recognition', 'recommender systems', 'information retrieval',
    'search engines', 'web crawling', 'data compression', 'multimedia systems',
    'human computer interaction', 'user experience design', 'accessible computing',
    'augmented reality', 'virtual reality', 'computer animation', 'game development',
    'unity', 'unreal engine', 'computer networks protocols', 'tcp ip',
    'http', 'dns', 'routing protocols', 'wireless networks', 'sensor networks',
    'ad hoc networks', 'software defined networking', 'network function virtualization',
]

PSYCHOLOGY_BOOK_QUERIES = [
    'clinical psychology', 'cognitive psychology', 'social psychology', 'developmental psychology',
    'behavioral psychology', 'neuropsychology', 'abnormal psychology', 'personality psychology',
    'educational psychology', 'positive psychology', 'evolutionary psychology',
    'forensic psychology', 'health psychology', 'industrial organizational psychology',
    'sports psychology', 'child psychology', 'adolescent psychology', 'geriatric psychology',
    'cross cultural psychology', 'experimental psychology', 'applied psychology',
    'counseling psychology', 'school psychology', 'community psychology',
    'environmental psychology', 'consumer psychology', 'political psychology',
    'military psychology', 'engineering psychology', 'traffic psychology',
    'psychotherapy', 'cognitive behavioral therapy', 'psychoanalysis', 'humanistic psychology',
    'gestalt psychology', 'behaviorism', 'structuralism', 'functionalism',
    'psychodynamic therapy', 'acceptance commitment therapy', 'dialectical behavior therapy',
    'emotion focused therapy', 'family therapy', 'couples therapy', 'group therapy',
    'play therapy', 'art therapy', 'music therapy', 'dance therapy',
    'psychopharmacology', 'antidepressants', 'antipsychotics', 'anxiolytics',
    'mood stabilizers', 'stimulants', 'psychedelics therapy', 'ketamine therapy',
    'psychological assessment', 'intelligence testing', 'personality testing',
    'neuropsychological assessment', 'clinical interview', 'diagnostic criteria',
    'dsm 5', 'icd 11', 'mood disorders', 'anxiety disorders', 'psychotic disorders',
    'personality disorders', 'eating disorders', 'substance use disorders',
    'trauma and stressor disorders', 'dissociative disorders', 'somatic disorders',
    'sleep disorders', 'neurodevelopmental disorders', 'adhd', 'autism spectrum',
    'intellectual disabilities', 'learning disorders', 'communication disorders',
    'bipolar disorder', 'major depression', 'generalized anxiety disorder',
    'social anxiety disorder', 'panic disorder', 'agoraphobia', 'specific phobias',
    'ocd', 'ptsd', 'complex ptsd', 'schizophrenia', 'schizoaffective disorder',
    'borderline personality disorder', 'narcissistic personality disorder',
    'antisocial personality disorder', 'avoidant personality disorder',
    'dependent personality disorder', 'histrionic personality disorder',
    'obsessive compulsive personality disorder', 'anorexia nervosa',
    'bulimia nervosa', 'binge eating disorder', 'alcohol use disorder',
    'opioid use disorder', 'cannabis use disorder', 'gambling disorder',
    'human development', 'infant development', 'early childhood development',
    'middle childhood development', 'adolescent development', 'adult development',
    'aging and cognition', 'lifespan development', 'attachment theory',
    'parenting styles', 'temperament', 'theory of mind', 'moral development',
    'identity formation', 'socialization', 'peer relationships', 'bullying',
    'memory', 'working memory', 'long term memory', 'episodic memory',
    'semantic memory', 'procedural memory', 'autobiographical memory',
    'false memory', 'eyewitness memory', 'memory consolidation', 'forgetting',
    'learning', 'classical conditioning', 'operant conditioning', 'observational learning',
    'implicit learning', 'skill acquisition', 'habit formation', 'attention',
    'selective attention', 'divided attention', 'sustained attention', 'executive attention',
    'perception', 'visual perception', 'auditory perception', 'tactile perception',
    'olfactory perception', 'gustatory perception', 'multisensory integration',
    'depth perception', 'face perception', 'speech perception', 'object recognition',
    'pattern recognition', 'consciousness', 'altered states of consciousness',
    'sleep and dreaming', 'hypnosis', 'meditation', 'mindfulness',
    'language', 'language acquisition', 'bilingualism', 'reading development',
    'dyslexia', 'aphasia', 'language processing', 'psycholinguistics',
    'thinking', 'reasoning', 'decision making', 'problem solving', 'creativity',
    'cognitive biases', 'heuristics', 'judgment', 'critical thinking',
    'intelligence', 'fluid intelligence', 'crystallized intelligence',
    'emotional intelligence', 'multiple intelligences', 'cognitive load',
    'motivation', 'intrinsic motivation', 'extrinsic motivation', 'achievement motivation',
    'self determination theory', 'goal setting', 'self regulation', 'willpower',
    'emotion', 'basic emotions', 'emotion regulation', 'emotional development',
    'affective neuroscience', 'stress and coping', 'resilience', 'grit',
    'self concept', 'self esteem', 'self efficacy', 'self awareness',
    'social cognition', 'attribution theory', 'social identity', 'stereotypes',
    'prejudice', 'discrimination', 'implicit bias', 'group dynamics',
    'conformity', 'obedience', 'persuasion', 'attitude change',
    'interpersonal relationships', 'attraction', 'love', 'friendship',
    'altruism', 'aggression', 'violence', 'conflict resolution',
    'cultural psychology', 'individualism collectivism', 'cultural values',
    'acculturation', 'multicultural psychology', 'indigenous psychology',
    'gender psychology', 'sex differences', 'gender identity', 'sexual orientation',
    'psychology of women', 'psychology of men', 'masculinity', 'femininity',
    'positive psychology interventions', 'happiness', 'well being', 'flourishing',
    'gratitude', 'optimism', 'hope', 'compassion', 'empathy',
    'psychological flexibility', 'mindfulness based interventions',
    'stress management', 'burnout', 'compassion fatigue', 'self care',
    'addiction psychology', 'substance abuse treatment', 'relapse prevention',
    'motivational interviewing', 'harm reduction', 'behavioral addictions',
    'internet addiction', 'gaming disorder', 'social media addiction',
    'sport psychology', 'athletic performance', 'mental toughness',
    'flow state', 'visualization', 'team dynamics in sports',
    'organizational psychology', 'leadership', 'work motivation',
    'job satisfaction', 'organizational culture', 'team effectiveness',
    'personnel selection', 'training evaluation', 'performance appraisal',
    'consumer behavior', 'advertising psychology', 'brand loyalty',
    'decision making consumer', 'neuroeconomics', 'behavioral economics',
    'nudge theory', 'choice architecture', 'default effects', 'loss aversion',
    'prospect theory', 'mental accounting', 'intertemporal choice',
    'health psychology', 'illness behavior', 'patient adherence',
    'doctor patient communication', 'pain management psychology',
    'chronic illness psychology', 'health behavior change', 'smoking cessation',
    'weight management', 'exercise psychology', 'eating behavior',
    'sexual behavior', 'reproductive health', 'hiv psychology',
    'psychoneuroimmunology', 'mind body connection', 'placebo effect',
    'forensic psychology assessment', 'competency evaluation', 'insanity defense',
    'violence risk assessment', 'witness testimony', 'jury decision making',
    'criminal profiling', 'psychopathy', 'recidivism', 'rehabilitation psychology',
    'correctional psychology', 'victim psychology', 'trauma informed care',
    'developmental psychopathology', 'risk factors psychopathology',
    'protective factors', 'early intervention', 'prevention science',
    'research methods psychology', 'experimental design', 'quasi experimental design',
    'correlational research', 'longitudinal research', 'cross sectional research',
    'qualitative research', 'case study', 'survey methods', 'psychometrics',
    'scale development', 'reliability', 'validity', 'factor analysis',
    'structural equation modeling', 'multilevel modeling', 'meta analysis',
    'bayesian statistics psychology', 'effect sizes', 'power analysis',
    'history of psychology', 'freud', 'jung', 'skinner', 'piaget',
    'vygotsky', 'erikson', 'maslow', 'rogers', 'pavlov', 'watson',
    'james', 'wundt', 'hall', 'cattell', 'binet', 'kohlberg',
    'bandura', 'festinger', 'milgram', 'zimbardo', 'aschs conformity',
    'ethnopsychology', 'cultural neuroscience', 'social neuroscience',
    'developmental cognitive neuroscience', 'affective neuroscience methods',
    'brain imaging psychology', 'fmri', 'eeg', 'meg', 'pet psychology',
    'near infrared spectroscopy', 'transcranial magnetic stimulation',
    'tdcs', 'neurofeedback', 'biofeedback', 'cognitive rehabilitation',
    'neuropsychological rehabilitation', 'stroke rehabilitation psychology',
    'tbi psychology', 'dementia psychology', 'alzheimers psychology',
    'parkinsons psychology', 'multiple sclerosis psychology', 'epilepsy psychology',
    'psychosomatic medicine', 'consultation liaison psychiatry',
    'behavioral sleep medicine', 'insomnia treatment', 'nightmare therapy',
    'circadian rhythm disorders', 'pediatric psychology', 'adolescent health psychology',
    'geropsychology', 'palliative care psychology', 'end of life care',
    'bereavement', 'grief therapy', 'traumatic grief', 'complicated grief',
    'suicide prevention', 'self harm', 'crisis intervention', 'psychological first aid',
    'disaster psychology', 'emergency psychology', 'refugee mental health',
    'immigrant psychology', 'global mental health', 'low resource settings',
    'telepsychology', 'online therapy', 'digital mental health', 'mental health apps',
    'cultural competence mental health', 'lgbtq mental health', 'affirmative therapy',
    'racial trauma', 'intergenerational trauma', 'historical trauma',
    'community based mental health', 'peer support', 'mental health advocacy',
    'recovery model', 'strengths based approach', 'empowerment psychology',
    'intersectionality psychology', 'decolonizing psychology', 'critical psychology',
    'liberation psychology', 'community psychology interventions', 'participatory action research',
]

SEARCH_QUERIES = {
    'papers': PAPER_QUERIES,
    'books': BOOK_QUERIES,
    'datasets': DATASET_QUERIES,
}


DOMAIN_BOOK_QUERIES = {
    'physics': PHYSICS_BOOK_QUERIES,
    'chemistry': CHEMISTRY_BOOK_QUERIES,
    'biology': BIOLOGY_BOOK_QUERIES,
    'computer_science': CS_BOOK_QUERIES,
    'psychology': PSYCHOLOGY_BOOK_QUERIES,
}

DOMAIN_TARGETS = {
    'physics': 10000,
    'chemistry': 10000,
    'biology': 10000,
    'computer_science': 10000,
    'psychology': 100000,
}


# ═══════════════════════════════════════════════════════════════════════════
#  MASSIVE BOOK COLLECTOR — Threaded, Deep-Paginated, Domain-Targeted
# ═══════════════════════════════════════════════════════════════════════════

class MassiveBookCollector:
    """Collects books at massive scale using threaded parallel requests
    to Open Library with deep pagination, targeting domain-specific quotas."""

    def __init__(self, cache_dir: str = './cache/massive_books'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.books: Dict[str, List[BookEntry]] = {}
        self.all_books: List[BookEntry] = []
        self.lock = threading.Lock()

    def _fetch_page(self, query: str, page: int, limit: int = 100,
                     max_year: int = 2022) -> List[BookEntry]:
        """Fetch a single page of results from Open Library."""
        books = []
        try:
            import urllib.request
            import json as j
            offset = page * limit
            url = (f'https://openlibrary.org/search.json?q={urllib.parse.quote(query)}'
                   f'&limit={limit}&offset={offset}')
            req = urllib.request.Request(url, headers={'User-Agent': 'ResearchNN/1.0'})
            resp = urllib.request.urlopen(req, timeout=30)
            data = j.loads(resp.read().decode())
            docs = data.get('docs', [])
            for doc in docs:
                year = doc.get('first_publish_year', 0)
                if year and isinstance(year, (int, float)) and year > max_year:
                    continue
                title = doc.get('title', '')
                if not title:
                    continue
                books.append(BookEntry(
                    title=title,
                    author=', '.join(doc.get('author_name', ['Unknown'])),
                    year=year if year else 0,
                    text_snippet=doc.get('first_sentence', [''])[0] if doc.get('first_sentence') else '',
                    subjects=doc.get('subject', [])[:8],
                    source='openlibrary',
                    url=f'https://openlibrary.org{doc.get("key", "")}'
                ))
        except:
            pass
        return books

    def _fetch_query_worker(self, query: str, domain: str, pages: int,
                             seen: set, target: int, results: list,
                             domain_count: list):
        """Worker thread: fetch multiple pages for one query, deduplicate."""
        local_new = []
        for p in range(pages):
            with self.lock:
                if domain_count[0] >= target:
                    break
            batch = self._fetch_page(query, p)
            if not batch:
                break
            for book in batch:
                key = book.title.lower().strip()
                with self.lock:
                    if key not in seen and domain_count[0] < target:
                        seen.add(key)
                        domain_count[0] += 1
                        local_new.append(book)
        with self.lock:
            results.extend(local_new)

    def collect_domain(self, domain: str, queries: List[str],
                        target: int = 10000, max_threads: int = 5,
                        pages_per_query: int = 5) -> List[BookEntry]:
        """Collect books for a specific domain using threaded parallel queries."""
        print(f"    Domain: {domain}  Target: {target:,}  Queries: {len(queries)}  "
              f"Threads: {max_threads}  Pages/query: {pages_per_query}")

        seen = set(existing.title.lower().strip() for existing in self.all_books)
        results: List[BookEntry] = []
        domain_results: List[BookEntry] = []
        domain_count: List[int] = [len([b for b in self.all_books
                                         if any(d in b.title.lower() for d in [domain])])]
        total_queried = 0
        query_batches = [queries[i:i+max_threads] for i in range(0, len(queries), max_threads)]

        for batch_idx, batch in enumerate(query_batches):
            with self.lock:
                if domain_count[0] >= target:
                    break
            threads = []
            for q in batch:
                t = threading.Thread(
                    target=self._fetch_query_worker,
                    args=(q, domain, pages_per_query, seen, target, results, domain_count)
                )
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            total_queried += len(batch)

            current_count = domain_count[0]
            if (batch_idx + 1) % 5 == 0 or current_count >= target:
                print(f"      Progress: {total_queried}/{len(queries)} queries, "
                      f"{current_count} unique books so far...")

        domain_results = [b for b in results]
        self.books[domain] = domain_results
        self.all_books.extend(domain_results)
        print(f"    Collected {len(domain_results)} unique {domain} books"
              f" (target: {target:,})")
        return domain_results

    def collect_all(self, targets: Dict[str, int] = None,
                     max_threads: int = 5, pages_per_query: int = 5) -> Dict[str, List[BookEntry]]:
        """Collect books for all domains with specified targets."""
        if targets is None:
            targets = DOMAIN_TARGETS

        print(f"\n  [MassiveBookCollector] Starting collection for {len(targets)} domains:")
        print(f"    Targets: {', '.join(f'{k}:{v:,}' for k, v in targets.items())}")
        print(f"    Threads: {max_threads}, Pages/query: {pages_per_query}")

        for domain, target in targets.items():
            queries = DOMAIN_BOOK_QUERIES.get(domain, [])
            if not queries:
                print(f"    No queries for {domain}, skipping.")
                continue
            self.collect_domain(domain, queries, target, max_threads, pages_per_query)

        total = len(self.all_books)
        print(f"\n  [MassiveBookCollector] Total: {total:,} unique books across {len(targets)} domains")
        return self.books

    def get_texts(self, domain: str = None) -> List[str]:
        books = self.books.get(domain, []) if domain else self.all_books
        texts = []
        for b in books:
            t = b.title
            if b.text_snippet: t += ' ' + b.text_snippet
            if b.subjects: t += ' ' + ' '.join(b.subjects)
            texts.append(t)
        return texts

    def get_domains(self) -> List[str]:
        domains = []
        for d, books in self.books.items():
            domains.extend([d.replace('_', ' ').title()] * len(books))
        return domains


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════════════════

def main_pipeline(target_books: int = 10000,
                  stem_target: int = 10000,
                  psych_target: int = 100000,
                  use_massive_collector: bool = True):
    print("\n" + "=" * 70)
    print("  RESEARCH NEURAL NETWORK — INTERNET KNOWLEDGE COLLECTOR")
    print("=" * 70)
    targets = f"PSYCH={psych_target:,} | STEM({stem_target:,} each) | Papers | YT | Datasets"
    print(f"  Targets: {targets}")
    print("=" * 70)

    import time
    start_time = time.time()

    # Step 1: YouTube Transcripts
    print("\n[1/6] Collecting YouTube transcripts from 39+ channels...")
    yt = YouTubeTranscriptCollector()
    transcripts = yt.collect(max_videos_per_channel=2)

    # Step 2: Research Papers
    print(f"\n[2/6] Collecting research papers (arXiv, pre-2022) — {len(PAPER_QUERIES)} queries...")
    arxiv = ArxivPaperCollector()
    papers = arxiv.collect_multiple(PAPER_QUERIES, max_per_query=15)

    # Step 3: Books — MASSIVE DOMAIN-TARGETED COLLECTION
    print(f"\n[3/6] Massive book collection ({use_massive_collector})...")
    mbc = MassiveBookCollector()
    domain_targets = {
        'physics': stem_target,
        'chemistry': stem_target,
        'biology': stem_target,
        'computer_science': stem_target,
        'psychology': psych_target,
    }
    mbc.collect_all(domain_targets, max_threads=5, pages_per_query=5)
    all_books = mbc.all_books

    # Also collect general books for variety
    print(f"\n[3b/6] Collecting general cross-domain books...")
    bc = BookCollector()
    general_books = bc.collect(BOOK_QUERIES, max_per_query=30, target=5000)
    # Merge — deduplicate by title
    seen = set(b.title.lower().strip() for b in all_books)
    for b in general_books:
        if b.title.lower().strip() not in seen:
            seen.add(b.title.lower().strip())
            all_books.append(b)
    print(f"  Total unique books after merge: {len(all_books):,}")

    # Step 4: Images
    print("\n[4/6] Collecting images...")
    ic = ImageCollector()
    img_urls = [
        'https://www.wikipedia.org/',
        'https://www.nature.com/',
        'https://www.science.org/',
    ]
    images = ic.collect(img_urls, max_per_page=5)

    # Step 5: Datasets
    print(f"\n[5/6] Collecting dataset references — {len(DATASET_QUERIES)} queries...")
    dc = DatasetCollector()
    datasets = dc.collect(DATASET_QUERIES, max_per_query=8)

    # Step 5b: Build vocabulary
    print("\n[5b/6] Building vocabulary from collected texts...")
    all_texts = []
    all_texts.extend(yt.get_texts())
    all_texts.extend(arxiv.get_texts())
    all_texts.extend(mbc.get_texts())
    all_texts.extend([d.description or d.title for d in datasets])
    all_texts.extend([img.alt_text for img in images if img.alt_text])

    if not all_texts:
        print("  No texts collected, using sample texts for demonstration...")
        all_texts = [
            "machine learning is a subset of artificial intelligence",
            "neural networks are inspired by biological neurons",
            "deep learning uses multiple layers of neurons",
            "computer vision enables machines to understand images",
            "natural language processing helps computers understand text",
            "reinforcement learning trains agents through rewards",
            "quantum mechanics describes nature at atomic scales",
            "organic chemistry studies carbon based compounds",
            "cell biology examines the structure of living cells",
            "psychology explores the human mind and behavior",
        ]

    sample_texts = all_texts[:min(len(all_texts), 50000)]
    vocab = Vocabulary(max_size=100000)
    vocab.build(sample_texts)
    print(f"  Vocabulary size: {vocab.size():,} from {len(sample_texts):,} texts")

    # Step 6: Train Neural Network on all collected data
    print("\n[6/6] Building and training neural network from scratch...")
    domains = []
    domains.extend(yt.get_domains())
    domains.extend(arxiv.get_domains())
    domains.extend(mbc.get_domains())

    # Pad to match if needed
    total_needed = len(sample_texts)
    while len(domains) < total_needed:
        domains.append('General')

    all_domain_texts = list(sample_texts)
    if len(domains) > len(all_domain_texts):
        domains = domains[:len(all_domain_texts)]
    elif len(domains) < len(all_domain_texts):
        domains.extend(['General'] * (len(all_domain_texts) - len(domains)))

    # Subsample for training (max 10000 samples, stratified)
    train_size = min(len(all_domain_texts), 10000)
    if train_size < len(all_domain_texts):
        indices = np.random.choice(len(all_domain_texts), train_size, replace=False)
        all_domain_texts = [all_domain_texts[i] for i in indices]
        domains = [domains[i] for i in indices]

    analyzer = ContentAnalyzer(NeuralNetwork(), vocab)
    if len(set(domains)) >= 3 and len(all_domain_texts) >= 100:
        analyzer.train_classifier(all_domain_texts, domains, epochs=20, lr=0.001)
    else:
        print("  Not enough varied data to train classifier. Using pre-built domain mapping.")

    # Step 7: Organize
    print("\n[+] Organizing all collected content...")
    organizer = ContentOrganizer()
    organizer.add('transcripts', transcripts)
    organizer.add('papers', papers)
    organizer.add('books', all_books)
    organizer.add('images', images)
    organizer.add('datasets', datasets)
    organizer.summary()

    # Domain distribution
    print("\n[+] Domain distribution (top 25):")
    domain_counts = Counter(domains)
    for dom, count in domain_counts.most_common(25):
        print(f"  {dom:30s}: {count:>8,} items")

    # Per-domain book stats
    print("\n[+] Per-domain book collection:")
    for domain, books_list in mbc.books.items():
        print(f"  {domain:25s}: {len(books_list):>8,} books")

    # Save
    elapsed = time.time() - start_time
    print(f"\n[+] Saving state (elapsed: {elapsed:.0f}s)...")
    os.makedirs('./output', exist_ok=True)
    output = {
        'transcripts': [asdict(t) for t in transcripts],
        'papers': [asdict(p) for p in papers],
        'books': [asdict(b) for b in all_books],
        'images': [asdict(i) for i in images],
        'datasets': [asdict(d) for d in datasets],
        'vocab_size': vocab.size(),
        'domain_distribution': dict(domain_counts),
        'per_domain_books': {d: len(b) for d, b in mbc.books.items()},
        'total_books': len(all_books),
        'total_items': sum(len(v) for v in organizer.content.values()),
        'elapsed_seconds': elapsed,
    }
    with open('./output/collected_knowledge.json', 'w') as f:
        json.dump(output, f, indent=2, default=str)
    total = sum(len(v) for v in organizer.content.values())
    print(f"  Saved {total:,} total items to ./output/collected_knowledge.json")

    if analyzer.trained:
        analyzer.nn.save('./output/classifier_model.json')
        print("  Model saved to ./output/classifier_model.json")

    print("\n" + "=" * 70)
    print(f"  PIPELINE COMPLETE — {total:,} total items collected")
    print(f"  Books: {len(all_books):,} | Papers: {len(papers):,} | "
          f"YT: {len(transcripts)} | Images: {len(images)} | Datasets: {len(datasets)}")
    print(f"  Time: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print("=" * 70)

    return organizer, analyzer, vocab


if __name__ == '__main__':
    main_pipeline(stem_target=10000, psych_target=100000)
