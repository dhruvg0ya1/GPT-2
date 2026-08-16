"""GPT-2 implemented from scratch in PyTorch."""

from .model import GPTModel, TransformerBlock, MultiHeadAttention, LayerNorm, GELU, FeedForward
from .data import GPTDatasetV1, create_dataloader_v1
from .generate import generate, generate_text_simple, text_to_token_ids, token_ids_to_text
from .train import train_model_simple, calc_loss_batch, calc_loss_loader
from .weights import load_weights_into_gpt

GPT_CONFIG_124M = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    "drop_rate": 0.1,
    "qkv_bias": True,
}

GPT_CONFIG_355M = {**GPT_CONFIG_124M, "emb_dim": 1024, "n_heads": 16, "n_layers": 24}

__all__ = [
    "GPTModel", "TransformerBlock", "MultiHeadAttention", "LayerNorm", "GELU",
    "FeedForward", "GPTDatasetV1", "create_dataloader_v1", "generate",
    "generate_text_simple", "text_to_token_ids", "token_ids_to_text",
    "train_model_simple", "calc_loss_batch", "calc_loss_loader",
    "load_weights_into_gpt", "GPT_CONFIG_124M", "GPT_CONFIG_355M",
]
