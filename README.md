# ShakespearGPT

A small GPT-style (decoder-only transformer) language model, written in PyTorch in a single file
(`ShakespearGPT.py`) and trained at character level on
[tinyshakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt).

## Architecture

| Setting | Value |
|---|---|
| Layers | 12 |
| Attention heads | 8 (head dim 96) |
| Embedding dim | 768 |
| Context length | 256 characters |
| Vocabulary | 65 characters |
| Parameters | ~85M (input/output embeddings tied) |
| Regularisation | dropout 0.2, weight decay 0.1, grad clipping 1.0 |

Pre-LayerNorm blocks, causal self-attention (`scaled_dot_product_attention`), GELU MLP,
AdamW with warmup + cosine decay, fp16 autocast on CUDA.

85M parameters is large for ~1M characters, so the model overfits. The training loop evaluates the
validation loss periodically and only saves the **best** checkpoint.

## Usage

```bash
pip install -r requirements.txt

# train (defaults = 12 layers / 8 heads / 768 dim); downloads the data automatically
python ShakespearGPT.py train

# quick CPU smoke test
python ShakespearGPT.py train --n_layer 2 --n_head 2 --n_embd 64 --block_size 64 --max_steps 100

# generate text from the best checkpoint
python ShakespearGPT.py generate --prompt "ROMEO:" --tokens 500
```

### Google Colab (free T4 GPU)

```python
!git clone <this-repo-url> && cd ShakespearGPT
%cd ShakespearGPT
!python ShakespearGPT.py train
!python ShakespearGPT.py generate --prompt "ROMEO:" --tokens 500
```

Select *Runtime > Change runtime type > T4 GPU* first. If you hit an out-of-memory error, lower
`--batch_size` (e.g. 16).

## Results

Trained for 3000 steps (batch 32, context 256) on a free Colab T4: about 23 minutes.

| Step | Train loss | Val loss |
|---|---|---|
| 0 | 4.2653 | 4.2610 |
| 500 | 1.7060 | 1.8860 |
| 1000 | 1.3700 | 1.5909 |
| 1500 | 1.2005 | 1.5143 |
| **2000** | 1.0781 | **1.4682** |
| 2500 | 0.9833 | 1.4840 |
| 3000 | 0.9261 | 1.5231 |

Validation loss is best at step 2000 (1.4682) and then rises while training loss keeps falling:
the 85M-parameter model starts memorising the ~1M-character corpus. The saved checkpoint is the
step-2000 one. A smaller model, more dropout or a shorter schedule would likely do as well.

### Sample (prompt `ROMEO:`, temperature 0.8, top-k 40)

```
ROMEO:
Not thy ground; that love you have my breast
And many mercy to the princes of this sea,
And bid my heart and sweet death my hand
To-morrow and my soul so wed to me;
And what the soul'st that? Look, and look'd up and great lie,
That I am weeping and to be made my and in that would;
For even sick my near for my father and thereot.

ROMEO:
Why, living me not, no more, than I am:
That remembers must be proved and then the earth,
Discovour'd up the jarel, and your adversaries well.

FRIAR LAURENCE:
```

The model learns the play format, character names, line structure and Shakespearean vocabulary,
but the sentences are not coherent, as expected for a character-level model of this size and data.
