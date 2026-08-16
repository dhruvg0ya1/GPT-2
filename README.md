# GPT-2 From Scratch

**A full GPT-2 implementation in PyTorch, built from first principles** - tokeniser,
attention, transformer blocks, training loop and sampling - then loaded with the
official OpenAI weights and fine-tuned on a personal WhatsApp chat corpus.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)](./LICENSE)

No `transformers`, no `GPT2LMHeadModel`. Every layer is written out.

---

## What is here

| | |
|---|---|
| **Architecture** | Multi-head causal self-attention, learned positional embeddings, pre-LayerNorm transformer blocks, GELU feed-forward, weight tying between embedding and output head |
| **Scale** | 124M-parameter model pretrained; 355M variant fine-tuned |
| **Weight loading** | Official OpenAI GPT-2 checkpoints mapped into the from-scratch module tree |
| **Fine-tuning** | Supervised fine-tuning on a WhatsApp-Alpaca instruction set |
| **Evaluation** | Automated LLM-as-judge loop scoring instruction-following on held-out prompts via Llama-3 through Ollama |
| **Sampling** | Greedy, temperature scaling and top-k decoding |

Parameter count check:

```
>>> from gpt2 import GPTModel, GPT_CONFIG_124M
>>> m = GPTModel(GPT_CONFIG_124M)
>>> sum(p.numel() for p in m.parameters())
163_037_184                 # 124,439,808 excluding the weight-tied output head
```

## Layout

```
src/gpt2/
├── model.py      LayerNorm, GELU, FeedForward, MultiHeadAttention,
│                 TransformerBlock, GPTModel
├── data.py       GPTDatasetV1 + create_dataloader_v1 (sliding-window targets)
├── train.py      loss computation, evaluation, train_model_simple
├── generate.py   text <-> token ids, greedy / temperature / top-k sampling
└── weights.py    load_weights_into_gpt - maps OpenAI checkpoints onto our tree

gpt2_whatsapp_finetuned.ipynb   the full build, step by step
```

The notebook is the derivation: it builds each component up in stages (a naive
self-attention, then causal, then multi-head; a dummy transformer block, then the
real one) so the reasoning is visible. `src/gpt2/` is the final version of each
component, extracted so it can actually be imported.

## Quick start

```bash
git clone https://github.com/dhruvg0ya1/GPT-2.git
cd GPT-2

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Build a model and generate:

```python
import torch, tiktoken
from gpt2 import GPTModel, GPT_CONFIG_124M, generate, text_to_token_ids, token_ids_to_text

tok = tiktoken.get_encoding("gpt2")
model = GPTModel(GPT_CONFIG_124M).eval()

ids = generate(
    model=model,
    idx=text_to_token_ids("Every effort moves you", tok),
    max_new_tokens=25,
    context_size=GPT_CONFIG_124M["context_length"],
    top_k=25,
    temperature=1.4,
)
print(token_ids_to_text(ids, tok))
```

Train on your own corpus:

```python
from gpt2 import create_dataloader_v1, train_model_simple

train_loader = create_dataloader_v1(text, batch_size=2, max_length=256, stride=256)
optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=0.1)
train_model_simple(model, train_loader, val_loader, optimizer, device,
                   num_epochs=10, eval_freq=5, eval_iter=5,
                   start_context="Every effort moves you", tokenizer=tok)
```

## Model configurations

| Config | Params | `emb_dim` | `n_heads` | `n_layers` |
|---|---|---|---|---|
| `GPT_CONFIG_124M` | 124M | 768 | 12 | 12 |
| `GPT_CONFIG_355M` | 355M | 1024 | 16 | 24 |

Both use a 50,257-token BPE vocabulary and a 1,024-token context window.

## Why build it by hand

Calling `AutoModel.from_pretrained` teaches you nothing about why attention is
masked, where the residual stream goes, or why the output head shares weights
with the token embedding. Writing it out means the failure modes during
fine-tuning are debuggable rather than mysterious.

## Credits

The architecture walkthrough follows Sebastian Raschka's
*[Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch)*,
which is the clearest treatment of GPT-2 internals available. The WhatsApp
corpus preparation, the instruction fine-tune and the Ollama-based evaluation
loop are my own additions.

Pretrained weights are OpenAI's original GPT-2 release.

## License

MIT
