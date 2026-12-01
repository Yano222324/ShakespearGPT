"""ShakespearGPT: a small character-level GPT trained on tinyshakespeare.

How to read this file (top to bottom):
  1. Data       - download the text, turn characters into numbers (tokens).
  2. Model      - a GPT: embeddings -> N transformer blocks -> predict the next character.
  3. Training   - show the model random chunks of text and teach it to guess the next character.
  4. Generation - feed the trained model a prompt and let it write the rest, one character at a time.

The core idea of a language model: given the characters so far, output a probability for
every possible next character. Training makes those probabilities match real Shakespeare.
"""
import argparse
import math
import os
import time
import urllib.request
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_PATH = os.path.join("data", "input.txt")


# ============================================================================
# 1. DATA
# ============================================================================
def download_data(path=DATA_PATH, url=DATA_URL):
    """Download the tinyshakespeare corpus if it is not already on disk."""
    # Only download once; later runs reuse the local copy in data/input.txt.
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


class CharTokenizer:
    """Maps each distinct character to an integer id and back.

    Neural networks only understand numbers, so every character ('a', ',', '\\n', ...)
    gets a unique integer. Tinyshakespeare has only 65 different characters, so the
    "vocabulary" is tiny. (Real GPTs use sub-word pieces instead of single characters.)
    """

    def __init__(self, text):
        self.chars = sorted(set(text))           # all distinct characters, in a fixed order
        self.vocab_size = len(self.chars)        # 65 for tinyshakespeare
        self.stoi = {c: i for i, c in enumerate(self.chars)}  # string -> integer
        self.itos = {i: c for i, c in enumerate(self.chars)}  # integer -> string

    def encode(self, s):
        """Text -> list of integers."""
        return [self.stoi[c] for c in s]

    def decode(self, ids):
        """List of integers -> text."""
        return "".join(self.itos[i] for i in ids)


def prepare_data(val_fraction=0.1):
    """Return (tokenizer, train_ids, val_ids) as 1-D int64 tensors."""
    text = download_data()
    tok = CharTokenizer(text)
    # The whole book becomes one long tensor of integers (~1.1 million of them).
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    # Keep the last 10% aside as a validation set. The model never trains on it, so its loss
    # there tells us whether the model really learned or just memorised the training text.
    n = int(len(data) * (1 - val_fraction))
    return tok, data[:n], data[n:]


# ============================================================================
# 2. MODEL
# ============================================================================
@dataclass
class GPTConfig:
    """All the size settings of the model in one place."""
    vocab_size: int = 65    # number of distinct characters
    block_size: int = 256   # context length: how many previous characters the model can look at
    n_layer: int = 12       # number of stacked transformer blocks (depth)
    n_head: int = 8         # attention heads per block (each looks for a different pattern)
    n_embd: int = 768       # size of the vector that represents each character (width)
    dropout: float = 0.2    # randomly switch off 20% of values while training to limit overfitting


class CausalSelfAttention(nn.Module):
    """Lets every character look at the characters before it and decide which ones matter.

    For each position the model builds three vectors:
      q (query): "what am I looking for?"
      k (key):   "what do I contain?"
      v (value): "what information do I give if you pay attention to me?"
    A position compares its query with the keys of earlier positions; the better the match,
    the more of that position's value it copies. "Causal" means a character may NOT look at
    characters that come after it (otherwise it could just copy the answer while training).
    """

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0  # the width is split evenly between the heads
        self.n_head = cfg.n_head
        # One linear layer produces q, k and v at once (3x the width).
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        # Mixes the results of all the heads back into one vector.
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout

    def forward(self, x):
        # x has shape (B, T, C): B = batch size, T = number of characters, C = embedding width.
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # Cut the width C into n_head slices so each head works independently:
        # (B, T, C) -> (B, n_head, T, C // n_head)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        # The actual attention computation (softmax(q.k / sqrt(d)) @ v). is_causal=True hides the
        # future characters. PyTorch runs this in a fast, memory-efficient fused kernel.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        # Glue the heads back together: (B, n_head, T, C // n_head) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return F.dropout(self.proj(y), self.dropout, self.training)


class MLP(nn.Module):
    """Small feed-forward network applied to each position on its own.

    Attention moves information BETWEEN characters; the MLP then "thinks" about the
    information gathered at each character. It expands the vector 4x, applies a non-linearity
    (GELU), and shrinks it back.
    """

    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)    # expand
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)  # shrink back
        self.dropout = cfg.dropout

    def forward(self, x):
        x = self.proj(F.gelu(self.fc(x)))
        return F.dropout(x, self.dropout, self.training)


class Block(nn.Module):
    """Pre-LayerNorm transformer block: attention then MLP, both residual.

    "Residual" means we ADD each sub-layer's output to its input (x = x + ...). This lets
    information and gradients flow straight through a deep stack of 12 blocks.
    LayerNorm rescales the values before each sub-layer, which keeps training stable.
    """

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # step 1: characters exchange information
        return x + self.mlp(self.ln2(x))  # step 2: each character processes it


class GPT(nn.Module):
    """The full model: characters in -> scores for the next character out."""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # Embedding tables turn integers into vectors the network can work with:
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # "which character is this?"
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.n_embd)  # "where in the text is it?"
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))  # the 12 blocks
        self.ln_f = nn.LayerNorm(cfg.n_embd)  # final normalisation
        # Output layer: turns each vector into 65 scores, one per possible next character.
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: the output layer reuses the input embedding table. Same meaning in
        # both directions, and it saves parameters.
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # Scale down the output projections of each block by the depth (GPT-2 trick), so the
        # sum of 12 residual contributions doesn't blow up at the start of training.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init_weights(m):
        """Start every layer with small random numbers (and zero biases)."""
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (B, T) integer characters. targets: the same text shifted by one character.

        Returns (logits, loss). logits has shape (B, T, 65): for every position, a score for
        each possible next character. loss is only computed when targets are given.
        """
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)  # 0, 1, 2, ... T-1
        # Each character's vector = what it is + where it is.
        x = F.dropout(self.tok_emb(idx) + self.pos_emb(pos), self.cfg.dropout, self.training)
        for block in self.blocks:  # run through the 12 transformer blocks in order
            x = block(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            # Cross-entropy: how surprised the model was by the real next character.
            # Lower is better. A random guess among 65 characters gives ln(65) = 4.17.
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()  # generating text needs no gradients: faster and uses less memory
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Autoregressively extend idx (B, T) by max_new_tokens tokens.

        Autoregressive = predict one character, append it to the text, feed the longer text
        back in, predict the next one, and so on.
        temperature: below 1 = safer/more repetitive, above 1 = more random/creative.
        top_k: only sample among the k most likely characters (cuts off nonsense).
        """
        self.eval()  # switch off dropout
        for _ in range(max_new_tokens):
            # The model can only see block_size characters, so crop to the most recent ones.
            logits, _ = self(idx[:, -self.cfg.block_size:])
            # We only care about the prediction after the LAST character.
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")  # forbid everything outside the top k
            # Scores -> probabilities (softmax), then draw one character at random from them.
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, dim=-1), 1)], dim=1)
        return idx


# ============================================================================
# 3. TRAINING
# ============================================================================
CKPT_PATH = os.path.join("checkpoints", "shakespeare_gpt.pt")  # where the best model is saved


def get_batch(data, block_size, batch_size, device):
    """Pick batch_size random chunks of text. y is x shifted one character to the right.

    Example with the chunk "Hello": x = "Hell", y = "ello". At every position the model must
    predict the character that comes next, so one chunk teaches it block_size predictions.
    """
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))  # random start positions
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, cfg, batch_size, device, amp_ctx, iters=50):
    """Average loss over `iters` random batches for both train and validation data.

    A single batch is noisy, so we average 50 of them to get a stable number to monitor.
    """
    model.eval()  # switch off dropout while measuring
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(iters)
        for k in range(iters):
            x, y = get_batch(data, cfg.block_size, batch_size, device)
            with amp_ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()  # back to training mode (dropout on)
    return out


def lr_at(step, args):
    """Linear warmup then cosine decay to 10% of the peak learning rate.

    The learning rate is the size of each update step. It starts tiny (warmup, avoids early
    instability), reaches its peak, then smoothly shrinks so the model settles into a good spot.
    """
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.max_steps - args.warmup)  # 0 -> 1
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train(args):
    # Use the GPU if there is one (Colab T4), otherwise the much slower CPU.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)  # fixed seed so runs are reproducible
    tok, train_ids, val_ids = prepare_data()
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(device)
    print(f"device: {device} | parameters: {model.num_params() / 1e6:.1f}M")

    # Mixed precision: do the maths in 16-bit floats on the GPU for speed and lower memory use.
    # T4 (free Colab) has no bfloat16 support -> fp16 autocast + loss scaling. The GradScaler
    # multiplies the loss by a big number so tiny fp16 gradients don't round down to zero.
    use_amp = device == "cuda"
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    # AdamW = the optimiser that updates the weights. weight_decay gently pulls weights toward
    # zero, another guard against overfitting.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    splits = {"train": train_ids, "val": val_ids}

    best_val = float("inf")
    t0 = time.time()
    for step in range(args.max_steps + 1):
        # Set this step's learning rate from the warmup + cosine schedule.
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)

        # Every eval_interval steps: measure train/val loss and save the model if it improved.
        if step % args.eval_interval == 0 or step == args.max_steps:
            losses = estimate_loss(model, splits, cfg, args.batch_size, device, amp_ctx)
            print(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                  f"| {time.time() - t0:.0f}s")
            if losses["val"] < best_val:  # keep best checkpoint (guards against overfitting)
                best_val = losses["val"]
                os.makedirs(os.path.dirname(CKPT_PATH), exist_ok=True)
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                            "chars": tok.chars, "step": step, "val_loss": best_val}, CKPT_PATH)
        if step == args.max_steps:
            break

        # ---- one training step ----
        x, y = get_batch(train_ids, cfg.block_size, args.batch_size, device)  # 1. get a batch
        with amp_ctx:
            _, loss = model(x, y)                      # 2. forward pass: predict and measure the error
        opt.zero_grad(set_to_none=True)                # 3. clear gradients from the previous step
        scaler.scale(loss).backward()                  # 4. backward pass: how should each weight change?
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # cap huge updates (stability)
        scaler.step(opt)                               # 5. update the weights
        scaler.update()
    print(f"best val loss: {best_val:.4f} (checkpoint: {CKPT_PATH})")


# ============================================================================
# 4. GENERATION
# ============================================================================
def generate_text(args):
    """Load the saved model and print text it writes, starting from the given prompt."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(CKPT_PATH, map_location=device)
    cfg = GPTConfig(**ckpt["cfg"])   # rebuild the exact same architecture that was trained
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])  # load the learned weights
    tok = CharTokenizer("".join(ckpt["chars"]))  # same character <-> number mapping as training
    start = args.prompt or "\n"  # an empty prompt starts from a newline
    idx = torch.tensor([tok.encode(start)], dtype=torch.long, device=device)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k)
    print(tok.decode(out[0].tolist()))


# ============================================================================
# COMMAND-LINE INTERFACE
# ============================================================================
def main():
    """Two sub-commands: `train` and `generate` (see the README for examples)."""
    p = argparse.ArgumentParser(description="ShakespearGPT: char-level GPT on tinyshakespeare")
    sub = p.add_subparsers(dest="cmd", required=True)

    # `python ShakespearGPT.py train ...` : model size and training settings
    t = sub.add_parser("train", help="train the model")
    t.add_argument("--n_layer", type=int, default=12)       # depth
    t.add_argument("--n_head", type=int, default=8)         # attention heads
    t.add_argument("--n_embd", type=int, default=768)       # width
    t.add_argument("--block_size", type=int, default=256)   # context length
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--batch_size", type=int, default=32)    # chunks of text per step
    t.add_argument("--lr", type=float, default=3e-4)        # peak learning rate
    t.add_argument("--warmup", type=int, default=100)       # steps of learning-rate warmup
    t.add_argument("--max_steps", type=int, default=3000)   # total training steps
    t.add_argument("--eval_interval", type=int, default=250)  # how often to print/save
    t.set_defaults(func=train)

    # `python ShakespearGPT.py generate ...` : how to sample text
    g = sub.add_parser("generate", help="sample text from the trained model")
    g.add_argument("--prompt", type=str, default="")        # text to start from
    g.add_argument("--tokens", type=int, default=500)       # how many characters to write
    g.add_argument("--temperature", type=float, default=0.8)  # randomness
    g.add_argument("--top_k", type=int, default=40)         # only sample among the 40 likeliest
    g.set_defaults(func=generate_text)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
