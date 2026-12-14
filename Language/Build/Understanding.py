"""Experimental TPU training script for a "differential" context-aware
encoder-decoder transformer.

The idea explored here: treat attention scores and feed-forward activations as
functions of the token sequence and add finite-difference terms to them - a
central difference (first derivative) and a three-point Laplacian (second
derivative). Attention scores are additionally pushed through a truncated
exponential series. Those derivative signals are cached per layer, fed to the
decoder and penalised by the loss, while a rolling context memory lets later
steps attend over recent context.

This is a scratch/experiment collection: one flat file with the model blocks,
a TPU training wrapper, a checkpoint helper and an inference-server stub, with
no packaging, tests or argument parsing. Some parts are only sketched (the
FastAPI server at the bottom is commented out, and TPUTrainingWrapper re-runs
the encoder inside the train step).

Run with: python Understanding.py
That requires a TPU VM: torch_xla is imported at module level, so a CPU-only
host fails at import. A run also needs wandb (initialised in main before any
training), network access for the GPT-2 tokenizer and the
HuggingFaceH4/ultrachat_200k dataset, and it writes checkpoints to
./checkpoints. Note the module-level torch._dynamo.config.suppress_errors =
True, which hides compile failures.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple, List
import json
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2Tokenizer
from datasets import load_dataset
import time
from tqdm import tqdm
import wandb
import os
import glob
import pickle
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.xla_multiprocessing as xmp
import torch_xla.distributed.parallel_loader as pl
import torch_xla.utils.serialization as xser
from torch.utils.data.distributed import DistributedSampler
from safetensors.torch import save_file  # For TPUTrainingWrapper.save_model
from torch.utils.data.distributed import DistributedSampler  # For distributed training
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch_xla.debug.metrics as met
import torch._dynamo
torch._dynamo.config.suppress_errors = True

class PositionalEncoding(nn.Module):
    """Classic fixed sinusoidal positional encoding, added to a sequence-first
    (seq_len, batch, d_model) tensor and followed by dropout.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000):
        """Precompute the sin/cos table once and register it as a non-trainable buffer.
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Geometric frequency ladder: 1 / 10000^(2i/d_model) for the even dimensions.
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the positional table slice to x and apply dropout.
        """
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

class MultiHeadDifferentialAttention(nn.Module):
    """Multi-head self/cross attention whose weights are a learned blend of the
    softmax, a central-difference derivative of the scores and their Laplacian,
    followed by a truncated exponential series.

    The private helpers implement that single idea:
    _compute_differential_attention loops over heads and mixes the three terms,
    _compute_attention_derivative takes the central difference along the
    sequence, _compute_attention_laplacian takes the second difference, and
    _apply_series_convergence applies the truncated series.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        """Create the Q/K/V/O projections, the dropouts, the per-head alpha/beta/gamma
        blend weights and the per-head series-convergence factor.
        """
        super().__init__()
        assert d_model % n_heads == 0
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.attention_dropout = nn.Dropout(dropout)
        self.residual_dropout = nn.Dropout(dropout)
        
        self.scale = math.sqrt(self.d_k)
        
        self.differential_weights = nn.Parameter(torch.randn(n_heads, 3))
        self.convergence_factor = nn.Parameter(torch.ones(n_heads))
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project Q/K/V, replace the usual softmax with the differential attention
        weights, and return (output, attention weights).
        """
        batch_size, seq_len, _ = query.shape
        
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        attention_weights = self._compute_differential_attention(attention_scores)
        attention_weights = self.attention_dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.w_o(output)
        
        return output, attention_weights
    
    def _compute_differential_attention(self, attention_scores: torch.Tensor) -> torch.Tensor:
        batch_size, n_heads, seq_len, _ = attention_scores.shape
        
        enhanced_attention = torch.zeros_like(attention_scores)
        
        for head in range(n_heads):
            head_scores = attention_scores[:, head]
            
            # Per-head learned mix of softmax, first difference and Laplacian of the scores.
            alpha, beta, gamma = self.differential_weights[head]
            convergence = torch.sigmoid(self.convergence_factor[head])
            
            base_attention = F.softmax(head_scores, dim=-1)
            
            attention_derivative = self._compute_attention_derivative(head_scores)
            attention_laplacian = self._compute_attention_laplacian(head_scores)
            
            enhanced_scores = (
                alpha * base_attention +
                beta * attention_derivative +
                gamma * attention_laplacian
            )
            
            convergent_attention = self._apply_series_convergence(enhanced_scores, convergence)
            enhanced_attention[:, head] = convergent_attention
        
        return enhanced_attention
    
    def _compute_attention_derivative(self, scores: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = scores.shape
        derivative = torch.zeros_like(scores)
        
        for i in range(1, seq_len - 1):
            # Central difference along the sequence; the two edge positions stay at zero.
            derivative[:, i] = (scores[:, i + 1] - scores[:, i - 1]) / 2.0
            
        return F.softmax(derivative, dim=-1)
    
    def _compute_attention_laplacian(self, scores: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = scores.shape
        laplacian = torch.zeros_like(scores)
        
        for i in range(1, seq_len - 1):
            laplacian[:, i] = (
                scores[:, i + 1] - 
                2 * scores[:, i] + 
                scores[:, i - 1]
            )
            
        return F.softmax(laplacian, dim=-1)
    
    def _apply_series_convergence(self, scores: torch.Tensor, convergence: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = scores.shape
        
        converged_scores = scores.clone()
        # Truncated exponential series of the score matrix (first seven terms).
        for k in range(1, 8):
            power_scores = torch.matmul(converged_scores, scores) * (convergence ** k) / math.factorial(k)
            converged_scores = converged_scores + power_scores
            
        return F.softmax(converged_scores, dim=-1)

class ContextAwareAttention(nn.Module):
    """Multi-head attention over an external context stream, blended with previous
    contexts weighted by a learned recency decay and by cosine similarity to the
    current context. The private helper _enhance_with_context_history applies
    that blend per head.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        """Create the projections, the context-similarity scorer, the per-head temporal
        decay and the per-head context sensitivity.
        """
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.context_projection = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_heads),
            nn.Softmax(dim=-1)
        )
        
        self.temporal_decay = nn.Parameter(torch.ones(n_heads))
        self.context_sensitivity = nn.Parameter(torch.ones(n_heads))
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, current_context: torch.Tensor, context_history: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend from x to current_context, enrich the scores with context_history, and
        return (output, attention weights).
        """
        batch_size, seq_len, _ = x.shape
        
        Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(current_context).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(current_context).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        # K/V may have a different length than the query, so context keys are allowed.
        base_attention = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        contextual_attention = self._enhance_with_context_history(
            base_attention, current_context, context_history
        )
        
        attention_weights = F.softmax(contextual_attention, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.w_o(output)
        
        return output, attention_weights
    
    def _enhance_with_context_history(self, attention: torch.Tensor, current_context: torch.Tensor, context_history: List[torch.Tensor]) -> torch.Tensor:
        batch_size, n_heads, seq_len, ctx_len = attention.shape
        
        if not context_history:
            return attention
            
        enhanced_attention = attention.clone()
        
        for head in range(n_heads):
            head_attention = attention[:, head]
            
            context_influence = torch.zeros_like(head_attention)
            total_weight = 0.0
            
            for i, past_context in enumerate(context_history):
                # Older context entries contribute exponentially less.
                time_decay = torch.exp(-self.temporal_decay[head] * (i + 1))
                
                context_similarity = F.cosine_similarity(
                    current_context.mean(dim=1),
                    past_context.mean(dim=1),
                    dim=-1
                ).unsqueeze(-1).unsqueeze(-1)
                
                context_influence += time_decay * context_similarity * head_attention
                total_weight += time_decay * context_similarity
            
            if total_weight > 0:
                context_influence /= total_weight
            
            sensitivity = torch.sigmoid(self.context_sensitivity[head])
            enhanced_attention[:, head] = (1 - sensitivity) * head_attention + sensitivity * context_influence
        
        return enhanced_attention

class DifferentialFeedForward(nn.Module):
    """Feed-forward block that mixes the plain transform of the input with
    transforms of its central difference and of its Laplacian, using learnable
    alpha/beta/gamma weights. The private helpers _compute_derivative and
    _compute_laplacian produce those two finite-difference terms.
    """
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """Create the base, derivative and laplacian linear paths, the activation, the
        dropout and the three mixing scalars.
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.linear_derivative = nn.Linear(d_model, d_ff)
        self.linear_laplacian = nn.Linear(d_model, d_ff)
        
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor(0.1))
        self.gamma = nn.Parameter(torch.tensor(0.01))
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the three paths, combine them as alpha*base + beta*derivative +
        gamma*laplacian, and apply dropout.
        """
        base_output = self.linear2(self.activation(self.linear1(x)))
        
        x_derivative = self._compute_derivative(x)
        derivative_output = self.linear2(self.activation(self.linear_derivative(x_derivative)))
        
        x_laplacian = self._compute_laplacian(x)
        laplacian_output = self.linear2(self.activation(self.linear_laplacian(x_laplacian)))
        
        combined_output = (
            # Learned weighting of the base, derivative and laplacian paths.
            self.alpha * base_output +
            self.beta * derivative_output +
            self.gamma * laplacian_output
        )
        
        return self.dropout(combined_output)
    
    def _compute_derivative(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        derivative = torch.zeros_like(x)
        
        if seq_len > 2:
            for i in range(1, seq_len - 1):
                derivative[:, i] = (x[:, i + 1] - x[:, i - 1]) / 2.0
                
        return derivative
    
    def _compute_laplacian(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.shape
        laplacian = torch.zeros_like(x)
        
        if seq_len > 2:
            for i in range(1, seq_len - 1):
                laplacian[:, i] = (
                    x[:, i + 1] - 
                    2 * x[:, i] + 
                    x[:, i - 1]
                )
                
        return laplacian

class ContextDerivativeNetwork(nn.Module):
    """Summarises how the context is changing into a per-position derivative signal
    for one layer. Its private helper _compute_context_gradient takes the
    difference to the most recent history entry (zeros when the shapes differ).
    """
    def __init__(self, d_model: int):
        """Create the context-evolution, derivative-calculation and convergence-gating
        MLPs.
        """
        super().__init__()
        self.d_model = d_model
        
        self.context_evolution = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.derivative_calculator = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.convergence_controller = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor, current_context: torch.Tensor, context_history: List[torch.Tensor], layer_idx: int) -> torch.Tensor:
        """Compute the context gradient, evolve the context from x and the current
        context, gate the derivative by a learned convergence weight and broadcast it
        across all positions.
        """
        batch_size, seq_len, d_model = x.shape
        
        if context_history:
            context_gradient = self._compute_context_gradient(current_context, context_history)
        else:
            context_gradient = torch.zeros_like(current_context)
        
        x_context = torch.cat([x.mean(dim=1), current_context.mean(dim=1)], dim=-1)
        evolved_context = self.context_evolution(x_context)
        
        derivative_input = torch.cat([
            x.mean(dim=1),
            evolved_context,
            context_gradient.mean(dim=1)
        ], dim=-1)
        
        contextual_derivative = self.derivative_calculator(derivative_input)
        
        convergence_weight = self.convergence_controller(x.mean(dim=1))
        contextual_derivative = contextual_derivative * convergence_weight
        
        # One derivative vector per batch item, broadcast over the sequence positions.
        return contextual_derivative.unsqueeze(1).expand(-1, seq_len, -1)
    
    def _compute_context_gradient(self, current_context: torch.Tensor, context_history: List[torch.Tensor]) -> torch.Tensor:
        if not context_history:
            return torch.zeros_like(current_context)
        
        latest_past = context_history[-1]
        
        if latest_past.shape == current_context.shape:
            gradient = (current_context - latest_past)
        else:
            gradient = torch.zeros_like(current_context)
            
        return gradient

class ContextualDifferentialLayer(nn.Module):
    """One encoder layer: differential self-attention, context attention and
    differential feed-forward, each residual and layer-normed, plus a
    context-derivative network that reports how the context changed.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        """Instantiate the self-attention, context-attention and feed-forward modules,
        three layer norms and the context-derivative network.
        """
        super().__init__()
        self.self_attention = MultiHeadDifferentialAttention(d_model, n_heads, dropout)
        self.context_attention = ContextAwareAttention(d_model, n_heads, dropout)
        self.feed_forward = DifferentialFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.context_derivative_net = ContextDerivativeNetwork(d_model)
        
    def forward(self, x: torch.Tensor, context: torch.Tensor, context_history: List[torch.Tensor], layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the three residual sub-layers and return (layer output, contextual
        derivative for this layer).
        """
        residual = x
        
        attn_output, attention_weights = self.self_attention(x, x, x)
        x = self.norm1(residual + self.dropout(attn_output))
        
        residual = x
        context_output, context_weights = self.context_attention(x, context, context_history)
        x = self.norm2(residual + self.dropout(context_output))
        
        residual = x
        ff_output = self.feed_forward(x)
        x = self.norm3(residual + self.dropout(ff_output))
        
        contextual_derivative = self.context_derivative_net(x, context, context_history, layer_idx)
        
        return x, contextual_derivative

class ContextualDifferentialEncoder(nn.Module):
    """Stack of ContextualDifferentialLayer that also returns the per-layer
    contextual derivatives for the decoder and the loss.
    """
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        """Create the token embedding, the positional encoding, the layer stack and the
        final layer norm.
        """
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoding = PositionalEncoding(d_model, dropout)
        
        self.context_layers = nn.ModuleList([
            ContextualDifferentialLayer(d_model, n_heads, d_ff, dropout) 
            for _ in range(n_layers)
        ])
        
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, context: torch.Tensor, context_history: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Embed and position the tokens, run every layer against the shared context, and
        return (layer-normed output, derivatives stacked as [B, n_layers, T, D]).
        """
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.position_encoding(x)
        
        contextual_derivatives = []
        current_x = x
        
        for i, layer in enumerate(self.context_layers):
            current_x, ctx_deriv = layer(
                current_x, 
                context, 
                context_history,
                layer_idx=i
            )
            contextual_derivatives.append(ctx_deriv)
        
        encoded = self.layer_norm(current_x)
        # Stack per-layer derivatives as [batch, n_layers, seq_len, d_model] for the
        # decoder and the loss.
        contextual_derivatives = torch.stack(contextual_derivatives, dim=1)
        
        return encoded, contextual_derivatives

class DerivativeFusionNetwork(nn.Module):
    """Gated mix of the current hidden state and a transformed contextual
    derivative, with a learnable residual scale.
    """
    def __init__(self, d_model: int):
        """Create the fusion gate, the derivative transform and the residual scale.
        """
        super().__init__()
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.derivative_transform = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.residual_scale = nn.Parameter(torch.ones(1))
        
    def forward(self, x: torch.Tensor, contextual_derivative: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Gate between x and the transformed derivative, then rescale the result.
        """
        transformed_derivative = self.derivative_transform(contextual_derivative)
        
        fusion_input = torch.cat([x, transformed_derivative], dim=-1)
        gate_weights = self.fusion_gate(fusion_input)
        
        fused_output = gate_weights * transformed_derivative + (1 - gate_weights) * x
        fused_output = fused_output * self.residual_scale
        
        return fused_output

class ContextualCrossAttention(nn.Module):
    """Cross-attention whose scores are boosted per head by the contextual
    derivative, so layers whose context is changing faster can attend more
    sharply.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        """Create the projections, the derivative-to-head projection, the context gate
        and the dropout.
        """
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.derivative_projection = nn.Linear(d_model, n_heads)
        self.context_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, contextual_derivative: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute scaled cross-attention scores, multiply them by the derivative head
        gate when a derivative is supplied, and return (output, weights).
        """
        batch_size, seq_len, _ = query.shape
        
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if contextual_derivative is not None:
            derivative_weights = self.derivative_projection(contextual_derivative.mean(dim=1))
            derivative_weights = F.softmax(derivative_weights, dim=-1).unsqueeze(1).unsqueeze(1)
            
            # Multiplicative boost per head: scores can only grow, never flip sign.
            attention_scores = attention_scores * (1 + derivative_weights)
        
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.w_o(output)
        
        return output, attention_weights

class ContextualDecoderLayer(nn.Module):
    """One decoder layer: differential self-attention, derivative-weighted
    cross-attention, derivative fusion and differential feed-forward.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        """Instantiate self- and cross-attention, the feed-forward block, three layer
        norms and the derivative fusion network.
        """
        super().__init__()
        self.self_attention = MultiHeadDifferentialAttention(d_model, n_heads, dropout)
        self.cross_attention = ContextualCrossAttention(d_model, n_heads, dropout)
        self.feed_forward = DifferentialFeedForward(d_model, d_ff, dropout)
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.derivative_fusion = DerivativeFusionNetwork(d_model)
        
    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor, contextual_derivative: torch.Tensor, context: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Run the residual sub-layers, fusing the contextual derivative into the stream
        after cross-attention when one is supplied.
        """
        residual = x
        
        attn_output, _ = self.self_attention(x, x, x)
        x = self.norm1(residual + self.dropout(attn_output))
        
        residual = x
        cross_attn_output, _ = self.cross_attention(x, encoder_output, encoder_output, contextual_derivative)
        x = self.norm2(residual + self.dropout(cross_attn_output))
        
        if contextual_derivative is not None:
            x = self.derivative_fusion(x, contextual_derivative, context)
        
        residual = x
        ff_output = self.feed_forward(x)
        x = self.norm3(residual + self.dropout(ff_output))
        
        return x

class ContextAwareDecoder(nn.Module):
    """Decoder stack that consumes the encoder output together with the per-layer
    contextual derivatives.
    """
    def __init__(self, vocab_size: int, d_model: int, n_layers: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        """Create the token embedding, the positional encoding, the decoder layer stack,
        the final layer norm and the vocabulary projection.
        """
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_encoding = PositionalEncoding(d_model, dropout)
        
        self.decoder_layers = nn.ModuleList([
            ContextualDecoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.output_projection = nn.Linear(d_model, vocab_size)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x: torch.Tensor, encoder_output: torch.Tensor, contextual_derivatives: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Embed the targets, run every decoder layer with its own derivative slice and
        project the result to vocabulary logits.
        """
        x = self.token_embedding(x) * math.sqrt(self.d_model)
        x = self.position_encoding(x)
        
        for i, layer in enumerate(self.decoder_layers):
            x = layer(
                x, 
                encoder_output, 
                contextual_derivatives[:, i] if contextual_derivatives is not None else None,
                context,
                layer_idx=i
            )
        
        x = self.layer_norm(x)
        output = self.output_projection(x)
        
        return output

class ContextMemory(nn.Module):
    """Rolling buffer of the last max_history context tensors, with learnable
    per-slot weights and a recency bias.
    """
    def __init__(self, d_model: int, max_history: int = 20):
        """Set the history length and create the (optional) weighting parameters.
        """
        super().__init__()
        self.d_model = d_model
        self.max_history = max_history
        self.history: List[torch.Tensor] = []
        
        self.history_weights = nn.Parameter(torch.ones(max_history))
        self.recency_bias = nn.Parameter(torch.ones(1))
        
    def update(self, context: torch.Tensor):
        """Append a detached copy of context, dropping the oldest entry once max_history
        is exceeded.
        """
        # detach() keeps the growing history out of the autograd graph.
        self.history.append(context.detach())
        if len(self.history) > self.max_history:
            self.history.pop(0)
            
    def get_history(self) -> List[torch.Tensor]:
        """Return a shallow copy of the stored history.
        """
        return self.history.copy()
    
    def get_weighted_history(self) -> torch.Tensor:
        """Return the softmax-weighted sum of the stored history, or None when the
        history is empty.
        """
        if not self.history:
            return None
            
        weights = F.softmax(self.history_weights[:len(self.history)], dim=0)
        weighted_history = sum(w * ctx for w, ctx in zip(weights, self.history))
        
        return weighted_history

class ContextProcessor(nn.Module):
    """Projects a context sequence to model width and injects a scalar per-step time
    index, so the model can tell recent context from older context.
    """
    def __init__(self, d_model: int):
        """Create the context encoder (with layer norm) and the temporal-encoding MLP.
        """
        super().__init__()
        self.d_model = d_model
        
        self.context_encoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        self.temporal_encoding = nn.Sequential(
            nn.Linear(d_model + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )
        
    def forward(self, context: torch.Tensor) -> torch.Tensor:
        """Encode the context, concatenate a per-step position index and return the
        temporally encoded context.
        """
        batch_size, seq_len, d_model = context.shape
        
        encoded_context = self.context_encoder(context)
        
        temporal_info = torch.arange(seq_len, device=context.device).float().unsqueeze(0).unsqueeze(-1)
        temporal_info = temporal_info.expand(batch_size, seq_len, 1)
        
        temporal_context = torch.cat([encoded_context, temporal_info], dim=-1)
        processed_context = self.temporal_encoding(temporal_context)
        
        return processed_context

class DifferentialContextTransformer(nn.Module):
    """Full encoder-decoder model: context processing, the differential encoder, the
    derivative-aware decoder and a rolling context memory. The private helper
    _init_weights applies Xavier-uniform initialisation to every tensor with more
    than one dimension.
    """
    def __init__(self, vocab_size: int, d_model: int = 2048, n_layers: int = 24, n_heads: int = 32, d_ff: int = 8192, dropout: float = 0.1):
        """Build the encoder, decoder, context memory and context processor, then
        initialise the weights.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        
        self.encoder = ContextualDifferentialEncoder(vocab_size, d_model, n_layers, n_heads, d_ff, dropout)
        self.decoder = ContextAwareDecoder(vocab_size, d_model, n_layers, n_heads, d_ff, dropout)
        
        self.context_memory = ContextMemory(d_model, max_history=20)
        self.context_processor = ContextProcessor(d_model)
        
        self._init_weights()
        
    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
                
    def forward(self, src: torch.Tensor, tgt: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Process the context, encode src against the stored context history, decode tgt
        from that encoding, and finally push the processed context into memory.
        """
        processed_context = self.context_processor(context)
        
        # Read the history before update() so the current step cannot attend to itself.
        context_history = self.context_memory.get_history() if hasattr(self, 'context_memory') else []
        
        encoder_output, contextual_derivatives = self.encoder(src, processed_context, context_history)
        
        decoder_output = self.decoder(tgt, encoder_output, contextual_derivatives, processed_context)
        
        self.context_memory.update(processed_context)
        
        return decoder_output
    
    def generate(self, prompt: torch.Tensor, context: torch.Tensor, max_length: int = 100) -> torch.Tensor:
        """Greedily decode up to max_length tokens (stopping early on the last
        vocabulary id), then update the context memory.
        """
        self.eval()
        generated = prompt.clone()
        
        processed_context = self.context_processor(context)
        context_history = self.context_memory.get_history()
        
        for _ in range(max_length):
            encoder_output, contextual_derivatives = self.encoder(
                generated, processed_context, context_history
            )
            
            next_token_logits = self.decoder(
                generated[:, -1:], 
                encoder_output, 
                contextual_derivatives,
                processed_context
            )
            
            next_token = torch.argmax(next_token_logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=-1)
            
            # Treat the last vocabulary id as end-of-sequence and stop early.
            if next_token.item() == self.vocab_size - 1:
                break
                
        self.context_memory.update(processed_context)
        return generated

class DifferentialContextualLoss(nn.Module):
    """Task loss plus two derivative regularisers: a consistency term (adjacent
    layers should produce similar derivatives) and a smoothness term (small
    second differences along the sequence). The private helpers
    _compute_consistency_loss and _compute_derivative_smoothness compute those
    two terms.
    """
    def __init__(self, vocab_size: int, alpha: float = 0.7, beta: float = 0.2, gamma: float = 0.1):
        """Store the alpha/beta/gamma loss weights and create the component criteria.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        self.ce_loss = nn.CrossEntropyLoss()
        self.consistency_loss = nn.MSELoss()
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor, contextual_derivatives: torch.Tensor) -> torch.Tensor:
        """Cross-entropy on the logits, combined with the two derivative regularisers
        when contextual_derivatives is provided, and plain cross-entropy otherwise.
        """
        # The two regularisers below are only added when derivatives are supplied.
        task_loss = self.ce_loss(logits.view(-1, self.vocab_size), targets.view(-1))
        
        if contextual_derivatives is not None:
            consistency_loss = self._compute_consistency_loss(contextual_derivatives)
            derivative_smoothness = self._compute_derivative_smoothness(contextual_derivatives)
            
            total_loss = (
                self.alpha * task_loss +
                self.beta * consistency_loss +
                self.gamma * derivative_smoothness
            )
        else:
            total_loss = task_loss
            
        return total_loss
    
    def _compute_consistency_loss(self, contextual_derivatives: torch.Tensor) -> torch.Tensor:
        batch_size, n_layers, seq_len, d_model = contextual_derivatives.shape
        
        layer_consistency = 0.0
        for i in range(1, n_layers):
            layer_diff = torch.mean(
                (contextual_derivatives[:, i] - contextual_derivatives[:, i-1]) ** 2
            )
            layer_consistency += layer_diff
            
        return layer_consistency / (n_layers - 1)
    
    def _compute_derivative_smoothness(self, contextual_derivatives: torch.Tensor) -> torch.Tensor:
        batch_size, n_layers, seq_len, d_model = contextual_derivatives.shape
        
        smoothness_loss = 0.0
        for layer in range(n_layers):
            layer_derivatives = contextual_derivatives[:, layer]
            
            if seq_len > 2:
                for i in range(1, seq_len - 1):
                    second_derivative = (
                        layer_derivatives[:, i+1] - 
                        2 * layer_derivatives[:, i] + 
                        layer_derivatives[:, i-1]
                    )
                    smoothness_loss += torch.mean(second_derivative ** 2)
        
        return smoothness_loss / (n_layers * max(seq_len - 2, 1))

class ChatDataset(Dataset):
    """Tokenises a slice of HuggingFaceH4/ultrachat_200k into fixed-length
    (input, target, context) triplets; the private helper _load_dataset performs
    the one-off download and tokenisation.
    """
    def __init__(self, tokenizer, max_length=1024):
        """Keep the tokenizer and max length, then tokenise the dataset eagerly.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.data = self._load_dataset()
        
    def _load_dataset(self):
        dataset = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:100000]")
        processed_data = []
        
        for example in tqdm(dataset, desc="Loading dataset"):
            messages = example['messages']
            if len(messages) >= 2:
                conversation = ""
                for msg in messages:
                    role = msg['role']
                    content = msg['content']
                    conversation += f"{role}: {content}\n"
                
                tokens = self.tokenizer.encode(conversation, truncation=True, max_length=self.max_length)
                # Discard conversations that tokenise to (almost) nothing.
                if len(tokens) > 10:
                    processed_data.append(tokens)
                    
        return processed_data
    
    def __len__(self):
        """Number of conversations that survived tokenisation.
        """
        return len(self.data)
    
    def __getitem__(self, idx):
        """Pad or truncate one conversation and return (input_ids, target_ids shifted by
        one token, first-64-token context).
        """
        tokens = self.data[idx]
        if len(tokens) < self.max_length:
            tokens = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        else:
            tokens = tokens[:self.max_length]
            
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        target_ids = torch.tensor(tokens[1:], dtype=torch.long)
        # The first 64 tokens of the same conversation double as the context stream.
        context_ids = torch.tensor(tokens[:64], dtype=torch.long)
        
        return input_ids, target_ids, context_ids

class TPUCheckpointManager:
    """Saves and restores XLA checkpoints and prunes old ones so that at most
    max_checkpoints remain; the private helper _cleanup_old_checkpoints performs
    the pruning.
    """
    def __init__(self, checkpoint_dir: str, model, optimizer, scheduler, max_checkpoints: int = 10):
        """Keep the training objects and create the checkpoint directory.
        """
        self.checkpoint_dir = checkpoint_dir
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.max_checkpoints = max_checkpoints
        os.makedirs(checkpoint_dir, exist_ok=True)
        
    def save_checkpoint(self, epoch: int, step: int, loss: float, is_best: bool = False):
        """Write a checkpoint (model/optimiser/scheduler states plus torch and XLA RNG
        states), optionally also as best_model.pt, then prune old files and return the
        new path.
        """
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'loss': loss,
            'rng_state': torch.get_rng_state(),
            'xla_rng_state': xm.get_rng_state(),
            'timestamp': time.time()
        }
        
        filename = f"checkpoint_epoch_{epoch}_step_{step}.pt"
        filepath = os.path.join(self.checkpoint_dir, filename)
        
        # Not master-only: every ordinal writes its own shard of the checkpoint.
        xm.save(checkpoint, filepath, master_only=False)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            xm.save(checkpoint, best_path, master_only=False)
        
        self._cleanup_old_checkpoints()
        
        return filepath
    
    def load_checkpoint(self, checkpoint_path: str):
        """Restore every saved state and return (epoch, step, loss).
        """
        checkpoint = xm.load(checkpoint_path)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        torch.set_rng_state(checkpoint['rng_state'])
        xm.set_rng_state(checkpoint['xla_rng_state'])
        
        return checkpoint['epoch'], checkpoint['step'], checkpoint['loss']
    
    def _cleanup_old_checkpoints(self):
        checkpoints = glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_*.pt"))
        if len(checkpoints) > self.max_checkpoints:
            checkpoints.sort(key=os.path.getmtime)
            for old_checkpoint in checkpoints[:-self.max_checkpoints]:
                os.remove(old_checkpoint)
    
    def get_latest_checkpoint(self):
        """Return the path of the most recently modified checkpoint, or None when there
        is none.
        """
        checkpoints = glob.glob(os.path.join(self.checkpoint_dir, "checkpoint_*.pt"))
        if not checkpoints:
            return None
        checkpoints.sort(key=os.path.getmtime)
        return checkpoints[-1]

class TPUTrainingWrapper:
    """Runs one TPU training step: bf16 autocast, gradient accumulation,
    xm.optimizer_step and optional multi-format model export. The private helper
    _step_closure logs the step from the master ordinal.
    """
    def __init__(self, model, optimizer, scheduler, loss_fn, checkpoint_dir="./checkpoints"):
        """Keep the training objects, create the checkpoint manager and set the
        accumulation, clipping and autocast defaults.
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.checkpoint_manager = TPUCheckpointManager(checkpoint_dir, model, optimizer, scheduler)
        
        self.grad_accumulation_steps = 4
        self.max_grad_norm = 1.0
        self.autocast_enabled = True
        
    def train_step(self, src, tgt, context, step):
        """Forward and backward one micro-batch, stepping the optimiser only every
        grad_accumulation_steps steps, and return the scaled loss value.
        """
        self.model.train()
        
        with torch.autocast('xla', enabled=self.autocast_enabled, dtype=torch.bfloat16):
            logits = self.model(src, tgt, context)
            # The encoder runs a second time (outside model.forward) only to obtain
            # the derivatives the loss needs.
            encoder_output, contextual_derivatives = self.model.encoder(src, context, [])
            loss = self.loss_fn(logits, tgt, contextual_derivatives)
            loss = loss / self.grad_accumulation_steps
        
        loss.backward()
        
        # Optimiser steps happen once every grad_accumulation_steps micro-batches.
        if (step + 1) % self.grad_accumulation_steps == 0:
            xm.optimizer_step(self.optimizer, barrier=True)
            self.scheduler.step()
            self.optimizer.zero_grad()
            
            xm.add_step_closure(self._step_closure, args=(step, loss))
        
        return loss.item()
    
    def _step_closure(self, step, loss):
        if xm.is_master_ordinal():
            print(f"Step {step}, Loss: {loss.item():.4f}")
            wandb.log({"loss": loss.item(), "step": step})
    
    def save_model(self, path, formats=['pytorch', 'onnx', 'safetensors']):
        """Export the state dict in the requested formats (pytorch, safetensors, onnx)
        from the master ordinal only.
        """
        if xm.is_master_ordinal():
            if 'pytorch' in formats:
                torch.save(self.model.state_dict(), path + '.pt')
            if 'safetensors' in formats:
                from safetensors.torch import save_file
                save_file(self.model.state_dict(), path + '.safetensors')
            if 'onnx' in formats:
                # ONNX tracing needs concrete example inputs; encoder and decoder
                # share them here.
                dummy_input = torch.randint(0, self.model.vocab_size, (1, 128)).to(xm.xla_device())
                dummy_context = torch.randint(0, self.model.vocab_size, (1, 64)).to(xm.xla_device())
                torch.onnx.export(self.model, (dummy_input, dummy_input, dummy_context), path + '.onnx')

class DistributedTPUTrainer:
    """Builds and trains DifferentialContextTransformer on XLA with AdamW, a cosine
    schedule, a DistributedSampler and periodic checkpoints.
    """
    def __init__(self, model_config, training_config):
        """Record the model and training configs plus the XLA ordinals, then build the
        training stack.
        """
        self.model_config = model_config
        self.training_config = training_config
        
        self.world_size = xm.xrt_world_size()
        self.local_ordinal = xm.get_local_ordinal()
        self.global_ordinal = xm.get_ordinal()
        
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.loss_fn = None
        self.trainer = None
        
        self.setup_training()
        
    def setup_training(self):
        """Construct the model, optimiser, scheduler, differential loss and training
        wrapper, and move the model onto the XLA device.
        """
        self.model = DifferentialContextTransformer(**self.model_config)
        
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.training_config['learning_rate'],
            weight_decay=self.training_config['weight_decay']
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.training_config['total_steps']
        )
        
        self.loss_fn = DifferentialContextualLoss(self.model_config['vocab_size'])
        
        self.trainer = TPUTrainingWrapper(
            self.model,
            self.optimizer,
            self.scheduler,
            self.loss_fn,
            checkpoint_dir=self.training_config['checkpoint_dir']
        )
        
        self.model = self.model.to(xm.xla_device())
        
    def train(self, dataloader, start_epoch=0, start_step=0):
        """Run epochs from (start_epoch, start_step), checkpointing on the configured
        interval and exporting the final model once total_steps is reached.
        """
        self.model.train()
        
        for epoch in range(start_epoch, self.training_config['epochs']):
            sampler = DistributedSampler(
                dataloader.dataset,
                num_replicas=self.world_size,
                rank=self.global_ordinal,
                shuffle=True
            )
            
            dataloader.sampler = sampler
            
            for step, (src, tgt, context) in enumerate(dataloader):
                # Skip the steps already covered by the checkpoint being resumed from.
                if step < start_step and epoch == start_epoch:
                    continue
                    
                src = src.to(xm.xla_device())
                tgt = tgt.to(xm.xla_device())
                context = context.to(xm.xla_device())
                
                loss = self.trainer.train_step(src, tgt, context, step)
                
                current_step = epoch * len(dataloader) + step
                
                if current_step % self.training_config['checkpoint_interval'] == 0:
                    is_best = False
                    self.trainer.checkpoint_manager.save_checkpoint(
                        epoch, step, loss, is_best
                    )
                
                if current_step >= self.training_config['total_steps']:
                    if xm.is_master_ordinal():
                        self.trainer.save_model("final_model")
                    return

def main():
    """Entry point: initialise wandb, build the model/training configs and the
    dataset, then spawn one XLA worker per device (resuming from the newest
    checkpoint when one exists).
    """
    wandb.init(project="differential-transformer-tpu")
    
    model_config = {
        'vocab_size': 50257,
        'd_model': 2048,
        'n_layers': 24,
        'n_heads': 32,
        'd_ff': 8192,
        'dropout': 0.1
    }
    
    training_config = {
        'learning_rate': 1e-4,
        'weight_decay': 0.01,
        'total_steps': 100000,
        'epochs': 10,
        'batch_size': 8,
        'checkpoint_dir': './checkpoints',
        'checkpoint_interval': 1000
    }
    
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    dataset = ChatDataset(tokenizer)
    
    # Per-worker entry point for xmp.spawn; rank is unused because each worker
    # reads its own XLA ordinal.
    def train_fn(rank):
        torch.set_default_tensor_type('torch.FloatTensor')
        
        trainer = DistributedTPUTrainer(model_config, training_config)
        
        dataloader = DataLoader(
            dataset,
            batch_size=training_config['batch_size'],
            num_workers=0,
            pin_memory=True
        )
        
        checkpoint_manager = trainer.trainer.checkpoint_manager
        latest_checkpoint = checkpoint_manager.get_latest_checkpoint()
        
        start_epoch, start_step = 0, 0
        if latest_checkpoint:
            print(f"Resuming from checkpoint: {latest_checkpoint}")
            start_epoch, start_step, _ = checkpoint_manager.load_checkpoint(latest_checkpoint)
        
        trainer.train(dataloader, start_epoch, start_step)
    
    # nprocs=None uses every available TPU core; fork is the supported start method on TPU.
    xmp.spawn(train_fn, args=(), nprocs=None, start_method='fork')

class InferenceServer:
    """Minimal greedy-decoding wrapper around a saved DifferentialContextTransformer
    and the GPT-2 tokenizer.
    """
    def __init__(self, model_path, model_config):
        """Build the model from model_config, load the saved weights and switch to eval
        mode.
        """
        self.model = DifferentialContextTransformer(**model_config)
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()
        
        self.tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
    def generate_response(self, prompt, context, max_length=100):
        """Tokenise prompt and context, greedily generate, and decode the output back to
        text.
        """
        input_ids = self.tokenizer.encode(prompt, return_tensors='pt')
        context_ids = self.tokenizer.encode(context, return_tensors='pt')
        
        with torch.no_grad():
            output_ids = self.model.generate(input_ids, context_ids, max_length=max_length)
        
        response = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return response

# Disabled FastAPI chat server kept for reference; InferenceServer above is the
# usable entry point.
# from fastapi import FastAPI
# from pydantic import BaseModel

# app = FastAPI()

# class ChatRequest(BaseModel):
#     prompt: str
#     context: str = ""
#     max_length: int = 100

# inference_server = None

# @app.on_event("startup")
# async def startup_event():
#     global inference_server
#     model_config = {
#         'vocab_size': 50257,
#         'd_model': 2048,
#         'n_layers': 24,
#         'n_heads': 32,
#         'd_ff': 8192,
#         'dropout': 0.1
#     }
#     inference_server = InferenceServer("final_model.pt", model_config)

# @app.post("/chat")
# async def chat_endpoint(request: ChatRequest):
#     response = inference_server.generate_response(
#         request.prompt, 
#         request.context, 
#         request.max_length
#     )
#     return {"response": response}

if __name__ == "__main__":
    main()
    
    
    
# # # Install required dependencies
#  !pip install datasets transformers wandb safetensors

# # # For TPU support (if available on Kaggle)
#  !pip install torch_xla -f https://storage.googleapis.com/libtpu-releases/index.html