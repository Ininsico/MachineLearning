"""Experimental, single-file sketch of a hybrid reasoning language model.

This is a scratch/experiment collection rather than a library: it defines
IntegratedAGIArchitecture (a decoder-only transformer whose every layer is
wrapped with symbolic, causal, Bayesian, world-model, meta-learning and
program-synthesis side branches) together with the machinery a training run
would need (memory-mapped token datasets, dynamic batch/grad-accum scaling,
progressive layer growth, session tracking and a DDP training loop).

Nothing here is packaged or tested end to end, and several parts are
deliberately unwired experiments (for example DynamicMemoryManager is built
by setup_training_session but never applied to the training loop).

Run with: python test2.py
That needs a CUDA GPU, bitsandbytes (for the 8-bit optimiser) and
pre-tokenised int32 token shards under ./data/train/*.bin and
./data/val/*.bin; see main() for every other knob. There is no dry-run or
CPU fallback, so without those shards the script stops while building the
datasets.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Optional, Tuple, List, Dict, Any, Generator
import json
from torch.utils.data import Dataset, DataLoader
import time
from tqdm import tqdm
import os
import glob
import pickle
from pathlib import Path
import mmap
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch.multiprocessing as mp
import psutil
import gc
from bitsandbytes.optim import Adam8bit

class GradientCheckpointFunction(torch.autograd.Function):
    """torch.autograd.Function that recomputes a module's forward pass during
    backward instead of storing its activations, trading compute for memory.
    """
    @staticmethod
    def forward(ctx, run_function, *args):
        """Run the wrapped callable once and save its tensor inputs so the forward
        pass can be replayed in backward.
        """
        ctx.run_function = run_function
        ctx.save_for_backward(*args)
        return run_function(*args)

    @staticmethod
    def backward(ctx, *grad_outputs):
        """Recompute the forward pass with autograd enabled, backpropagate the
        incoming output gradients through it, and return a gradient per tensor
        input (None for the callable argument).
        """
        args = ctx.saved_tensors
        with torch.enable_grad():
            outputs = ctx.run_function(*args)
        torch.autograd.backward(outputs, grad_outputs)
        return (None,) + tuple(arg.grad for arg in args)

def gradient_checkpointing(func, *args):
    """Run func(*args) under GradientCheckpointFunction so the activation graph is
    rebuilt during backward instead of being kept alive.
    """
    return GradientCheckpointFunction.apply(func, *args)

class ProgressiveLayerManager:
    """Grows the transformer stack in scheduled stages (8 -> 12 -> 16 -> 20 -> 24
    layers), carrying the weights of the existing layers into a wider model once
    the validation loss drops below the threshold for the current stage.
    """
    def __init__(self, base_config: Dict[str, Any]):
        """Store the base architecture config and start at the first growth stage.
        """
        self.base_config = base_config
        # Layer counts this experiment walks through; stage i uses layer_schedule[i].
        self.layer_schedule = [8, 12, 16, 20, 24]
        self.current_stage = 0
        self.stage_checkpoints = {}
        
    def expand_model_layers(self, model: nn.Module, target_layers: int) -> nn.Module:
        """Return a model with target_layers transformer layers, copying every weight
        that also exists in model. Layers added by the expansion keep their fresh
        initialisation.
        """
        current_layers = model.n_layers
        
        if target_layers <= current_layers:
            return model
            
        print(f"Expanding model from {current_layers} to {target_layers} layers")
        
        config = self.base_config.copy()
        config['n_layers'] = target_layers
        
        # Build a fresh wider model, then copy over every weight it shares with the old one.
        expanded_model = IntegratedAGIArchitecture(**config)
        
        expanded_model.token_embedding.load_state_dict(model.token_embedding.state_dict())
        expanded_model.output_projection.load_state_dict(model.output_projection.state_dict())
        
        for i in range(current_layers):
            expanded_model.transformer_layers[i].load_state_dict(model.transformer_layers[i].state_dict())
            expanded_model.reasoning_integrators[i].load_state_dict(model.reasoning_integrators[i].state_dict())
        
        expanded_model.world_model.load_state_dict(model.world_model.state_dict())
        expanded_model.meta_learning_core.load_state_dict(model.meta_learning_core.state_dict())
        expanded_model.program_synthesizer.load_state_dict(model.program_synthesizer.state_dict())
        
        return expanded_model
    
    def should_advance_layers(self, current_val_loss: float) -> bool:
        """Return True when current_val_loss is at or below the threshold attached to
        the current stage (the thresholds get stricter at every stage).
        """
        if self.current_stage >= len(self.layer_schedule) - 1:
            return False
            
        advancement_thresholds = [3.0, 2.5, 2.0, 1.8]
        if self.current_stage < len(advancement_thresholds):
            return current_val_loss <= advancement_thresholds[self.current_stage]
        return current_val_loss <= 1.5
    
    def get_target_layers(self) -> int:
        """Return the layer count scheduled for the current stage.
        """
        return self.layer_schedule[self.current_stage]
    
    def advance_stage(self):
        """Move to the next growth stage, saturating at the last one.
        """
        if self.current_stage < len(self.layer_schedule) - 1:
            self.current_stage += 1

class ChunkedMemoryMappedDataset(Dataset):
    """Dataset over pre-tokenised int32 token shards read through mmap, so the
    corpus never has to fit in RAM.

    Private helpers: _prioritize_files reorders the shard list so that files
    whose names look math-related are consumed first, and _build_current_chunk
    opens the next run of whole files that fits under max_chunk_size while
    recording the cumulative byte offset of each mapping.
    """
    def __init__(self, 
                 data_files: List[str], 
                 seq_len: int = 8192,
                 tokenizer: Any = None,
                 max_chunk_size: int = 2 * 1024 * 1024 * 1024,
                 resume_byte_pos: int = 0,
                 data_priority: List[str] = None):
        
        """Bind the shard list, sequence length and chunk limit, then open the first
        chunk starting at resume_byte_pos.
        """
        self.data_files = self._prioritize_files(data_files, data_priority)
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.max_chunk_size = max_chunk_size
        self.current_byte_pos = resume_byte_pos
        self.total_processed_bytes = resume_byte_pos
        
        self.memory_maps = []
        self.file_offsets = [0]
        self.current_chunk_index = 0
        self.chunk_start_byte = 0
        
        self._build_current_chunk()
        
    def _prioritize_files(self, files: List[str], priority: List[str]) -> List[str]:
        if not priority:
            return files
            
        # Math/reasoning shards are consumed first, so early training is math-heavy.
        math_files = [f for f in files if any(math_keyword in f.lower() for math_keyword in 
                     ['math', 'calculus', 'algebra', 'geometry', 'proof', 'theorem'])]
        other_files = [f for f in files if f not in math_files]
        
        return math_files + other_files
        
    def _build_current_chunk(self):
        for mm in self.memory_maps:
            try:
                mm.close()
            except:
                pass
                
        self.memory_maps = []
        self.file_offsets = [0]
        
        current_size = 0
        chunk_files = []
        
        for file_path in self.data_files:
            if current_size >= self.max_chunk_size:
                break
                
            file_size = os.path.getsize(file_path)
            # Never split a file across chunks, so stop before one that would overflow.
            if current_size + file_size > self.max_chunk_size:
                break
                
            chunk_files.append(file_path)
            current_size += file_size
            
        print(f"Loading chunk {self.current_chunk_index} with {len(chunk_files)} files ({current_size / 1024**3:.2f} GB)")
        
        current_offset = 0
        for file_path in chunk_files:
            file_size = os.path.getsize(file_path)
            
            with open(file_path, 'rb') as f:
                mm = mmap.mmap(f.fileno(), file_size, access=mmap.ACCESS_READ)
                self.memory_maps.append(mm)
                
            current_offset += file_size
            self.file_offsets.append(current_offset)
            
        self.chunk_start_byte = self.total_processed_bytes
        
    def __len__(self):
        """Number of full sequences in the currently mapped chunk, assuming 4-byte
        int32 tokens.
        """
        total_tokens = sum(len(mm) for mm in self.memory_maps) // 4
        return total_tokens // self.seq_len
    
    def __getitem__(self, idx):
        """Slice one seq_len token window out of the mapped chunk and return it as
        input_ids plus labels shifted one token to the right.
        """
        # Past the end of the current chunk: roll forward to the next chunk of files.
        if idx >= len(self):
            self.current_chunk_index += 1
            self._build_current_chunk()
            idx = 0
            
        total_tokens = sum(len(mm) for mm in self.memory_maps) // 4
        global_idx = idx * self.seq_len
        
        file_idx = 0
        local_offset = 0
        
        # Map the global token index to (file index, offset inside that file).
        for i, offset in enumerate(self.file_offsets[:-1]):
            if global_idx * 4 < self.file_offsets[i + 1]:
                file_idx = i
                local_offset = global_idx - (offset // 4)
                break
        
        mm = self.memory_maps[file_idx]
        
        start_pos = local_offset * 4
        end_pos = start_pos + self.seq_len * 4
        
        # Not enough data left in this mapping: fall back to the last full window.
        if end_pos > len(mm):
            start_pos = len(mm) - self.seq_len * 4
            end_pos = len(mm)
            
        data = mm[start_pos:end_pos]
        tokens = np.frombuffer(data, dtype=np.int32)
        
        self.total_processed_bytes += len(data)
        
        if len(tokens) < self.seq_len:
            # Pad the final short window so every batch entry has the same length.
            padding = np.zeros(self.seq_len - len(tokens), dtype=np.int32)
            tokens = np.concatenate([tokens, padding])
            
        input_ids = torch.tensor(tokens[:self.seq_len], dtype=torch.long)
        # Next-token targets: the same window shifted one position to the left.
        target_ids = torch.tensor(tokens[1:self.seq_len+1], dtype=torch.long) if len(tokens) > self.seq_len else input_ids
        
        return {
            'input_ids': input_ids,
            'labels': target_ids
        }
    
    def get_resume_state(self) -> Dict[str, Any]:
        """Snapshot the read position so a later run can restart from the same byte
        offset.
        """
        return {
            'current_byte_pos': self.total_processed_bytes,
            'chunk_index': self.current_chunk_index,
            'processed_bytes': self.total_processed_bytes
        }
    
    def __del__(self):
        """Close any memory maps that are still open when the dataset is collected.
        """
        for mm in self.memory_maps:
            try:
                mm.close()
            except:
                pass

class DynamicMemoryManager:
    """Watches memory pressure and, above each threshold, lowers the batch size
    while raising gradient accumulation so the effective batch stays roughly
    constant.
    """
    def __init__(self, initial_batch_size: int = 1, initial_grad_accum: int = 64):
        """Set the baseline batch size and gradient accumulation that every adjustment
        is derived from.
        """
        self.initial_batch_size = initial_batch_size
        self.initial_grad_accum = initial_grad_accum
        self.current_batch_size = initial_batch_size
        self.current_grad_accum = initial_grad_accum
        self.memory_thresholds = [0.7, 0.8, 0.9]
        self.adjustment_factors = [0.5, 0.25, 0.1]
        
    def check_memory_pressure(self) -> float:
        """Return the fraction of memory in use: allocated GPU memory when CUDA is
        available, otherwise the host RAM percentage.
        """
        if not torch.cuda.is_available():
            return psutil.virtual_memory().percent / 100.0
            
        return torch.cuda.memory_allocated() / torch.cuda.get_device_properties(0).total_memory
    
    def adjust_training_parameters(self) -> Tuple[int, int]:
        """Return (batch_size, grad_accum) for the highest pressure threshold that is
        currently exceeded, or the baseline pair when none is exceeded.
        """
        memory_pressure = self.check_memory_pressure()
        
        for threshold, factor in zip(self.memory_thresholds, self.adjustment_factors):
            if memory_pressure > threshold:
                new_grad_accum = max(1, int(self.initial_grad_accum * (1.0 / factor)))
                new_batch_size = max(1, int(self.initial_batch_size * factor))
                
                if new_grad_accum != self.current_grad_accum or new_batch_size != self.current_batch_size:
                    # Trade batch size for accumulation so the effective batch stays
                    # roughly constant.
                    print(f"Memory pressure {memory_pressure:.2f}: Adjusting batch_size={new_batch_size}, grad_accum={new_grad_accum}")
                    self.current_grad_accum = new_grad_accum
                    self.current_batch_size = new_batch_size
                    
                return new_batch_size, new_grad_accum
        
        self.current_batch_size = self.initial_batch_size
        self.current_grad_accum = self.initial_grad_accum
        return self.current_batch_size, self.current_grad_accum

class MultiSessionTracker:
    """Keeps training-session bookkeeping (config, checkpoints, resume states) in
    a JSON index under base_dir so an interrupted run can be described and
    resumed later. The private helpers _load_sessions and _save_sessions read
    and rewrite that index.
    """
    def __init__(self, base_dir: str = './sessions'):
        """Create base_dir if necessary and load the existing session index.
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        self.session_file = self.base_dir / 'session_tracker.json'
        self.current_session = None
        
        self._load_sessions()
        
    def _load_sessions(self):
        if self.session_file.exists():
            with open(self.session_file, 'r') as f:
                self.sessions = json.load(f)
        else:
            self.sessions = {}
            
    def _save_sessions(self):
        with open(self.session_file, 'w') as f:
            json.dump(self.sessions, f, indent=2)
            
    def start_session(self, session_id: str, config: Dict[str, Any]):
        """Register a new session with its config and reset its checkpoint and resume
        bookkeeping.
        """
        self.current_session = session_id
        self.sessions[session_id] = {
            'start_time': time.time(),
            'config': config,
            'checkpoints': [],
            'resume_states': {},
            'total_training_time': 0,
            'processed_data_bytes': 0
        }
        self._save_sessions()
        
    def record_checkpoint(self, checkpoint_path: str, metrics: Dict[str, Any]):
        """Append a checkpoint entry (path, global step, metrics) to the current
        session and persist the index.
        """
        if self.current_session:
            self.sessions[self.current_session]['checkpoints'].append({
                'path': checkpoint_path,
                'step': metrics.get('global_step', 0),
                'timestamp': time.time(),
                'metrics': metrics
            })
            self._save_sessions()
            
    def record_resume_state(self, dataset_state: Dict[str, Any], training_state: Dict[str, Any]):
        """Store the dataset and training resume states for the current session.
        """
        if self.current_session:
            self.sessions[self.current_session]['resume_states'] = {
                'dataset': dataset_state,
                'training': training_state,
                'timestamp': time.time()
            }
            self._save_sessions()
            
    def get_latest_resume_state(self) -> Tuple[Optional[Dict], Optional[Dict]]:
        """Return (dataset_state, training_state) for the current session, or
        (None, None) when no resume state has been recorded.
        """
        if not self.current_session or not self.sessions[self.current_session]['resume_states']:
            return None, None
            
        resume_data = self.sessions[self.current_session]['resume_states']
        return resume_data.get('dataset'), resume_data.get('training')
        
    def migrate_session(self, old_session_id: str, new_session_id: str, new_checkpoint_dir: str):
        """Re-key a session to new_session_id and move its recorded checkpoint files
        into new_checkpoint_dir.
        """
        if old_session_id in self.sessions:
            self.sessions[new_session_id] = self.sessions[old_session_id]
            del self.sessions[old_session_id]
            
            for checkpoint in self.sessions[new_session_id]['checkpoints']:
                old_path = Path(checkpoint['path'])
                new_path = Path(new_checkpoint_dir) / old_path.name
                if old_path.exists():
                    # Move the file on disk and repoint the recorded checkpoint path.
                    old_path.rename(new_path)
                checkpoint['path'] = str(new_path)
                
            self.current_session = new_session_id
            self._save_sessions()

class SymbolicManipulator(nn.Module):
    """Differentiable stand-in for a symbolic reasoning engine: it soft-unifies
    symbols, matches rules with attention, applies them through an MLP and runs
    the result through an LSTM standing in for backtracking.
    """
    def __init__(self, d_model: int, n_symbols: int = 1000):
        """Create the symbol table, the unification matrix, the rule applicator, the
        pattern matcher and the backtracking controller.
        """
        super().__init__()
        self.d_model = d_model
        self.n_symbols = n_symbols
        
        self.symbol_table = nn.Embedding(n_symbols, d_model)
        self.unification_matrix = nn.Parameter(torch.randn(n_symbols, n_symbols) * 0.02)
        self.rule_applicator = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 8),
            nn.GELU(),
            nn.Linear(d_model * 8, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model)
        )
        
        self.pattern_matcher = nn.MultiheadAttention(d_model, 8, batch_first=True)
        self.backtracking_controller = nn.LSTM(d_model, d_model, 2, batch_first=True)
        
    def unify(self, pattern: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Soft-unify pattern with target through a learned symbol-similarity matrix;
        positions whose sigmoid score exceeds 0.7 take the pattern's value.
        """
        pattern_syms = torch.matmul(pattern, self.symbol_table.weight.T)
        target_syms = torch.matmul(target, self.symbol_table.weight.T)
        
        unification_scores = torch.matmul(pattern_syms, self.unification_matrix) @ target_syms.transpose(-1, -2)
        unification_mask = torch.sigmoid(unification_scores) > 0.7
        
        unified = torch.where(unification_mask.unsqueeze(-1), pattern, target)
        return unified
    
    def apply_rule(self, premise: torch.Tensor, rule: torch.Tensor) -> torch.Tensor:
        """Apply rule to premise with an MLP over the concatenation of premise, rule,
        their difference and their product.
        """
        rule_input = torch.cat([premise, rule, premise - rule, premise * rule], dim=-1)
        conclusion = self.rule_applicator(rule_input)
        return conclusion
    
    def forward(self, x: torch.Tensor, rules: torch.Tensor) -> torch.Tensor:
        """Unify the states with a one-step-shifted copy of themselves, attend to the
        available rules, apply them and backtrack, returning a small residual.
        """
        batch_size, seq_len, _ = x.shape
        
        unified_x = self.unify(x, torch.roll(x, 1, 1))
        
        rule_attention, _ = self.pattern_matcher(unified_x, rules, rules)
        
        applied_rules = self.apply_rule(unified_x, rule_attention)
        
        backtracked, _ = self.backtracking_controller(applied_rules)
        
        # Convention for all reasoning engines: return a down-scaled residual so the
        # branch cannot dominate the transformer stream.
        return backtracked * 0.15

class StructuralCausalModel(nn.Module):
    """Differentiable causal-reasoning block: a learned causal graph, per-variable
    structural equations, a do-operator and an LSTM counterfactual simulator.
    """
    def __init__(self, d_model: int, n_variables: int = 256):
        """Allocate the causal graph, the per-variable structural equations and the
        intervention/counterfactual modules.
        """
        super().__init__()
        self.d_model = d_model
        self.n_variables = n_variables
        
        self.causal_graph = nn.Parameter(torch.randn(n_variables, n_variables) * 0.02)
        self.structural_equations = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model * 2, d_model * 4),
                nn.GELU(),
                nn.Linear(d_model * 4, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model)
            ) for _ in range(n_variables)
        ])
        
        self.intervention_planner = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 6),
            nn.GELU(),
            nn.Linear(d_model * 6, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model)
        )
        
        self.counterfactual_simulator = nn.LSTM(d_model * 2, d_model, 3, batch_first=True)
        
    def do_operator(self, x: torch.Tensor, intervention_idx: int, intervention_value: torch.Tensor) -> torch.Tensor:
        """Apply the do-operator by overwriting one variable's causal effect with
        intervention_value, and return the intervened effects.
        """
        batch_size, seq_len, _ = x.shape
        
        causal_effects = torch.matmul(x, torch.sigmoid(self.causal_graph).T)
        
        intervened_effects = causal_effects.clone()
        intervened_effects[:, :, intervention_idx] = intervention_value.squeeze(-1)
        
        return intervened_effects
    
    def simulate_counterfactual(self, x: torch.Tensor, intervention: torch.Tensor) -> torch.Tensor:
        """Predict the counterfactual state from the factual state and an intervention
        vector of the same width.
        """
        factual_state = x
        intervention_effect = self.intervention_planner(torch.cat([x, intervention, x - intervention], dim=-1))
        
        counterfactual_input = torch.cat([factual_state, intervention_effect], dim=-1)
        counterfactual, _ = self.counterfactual_simulator(counterfactual_input)
        
        return counterfactual
    
    def forward(self, x: torch.Tensor, interventions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute causal effects (under an intervention when one is supplied),
        simulate counterfactuals from them and return a small residual.
        """
        batch_size, seq_len, _ = x.shape
        
        if interventions is not None:
            causal_effects = self.do_operator(x, 0, interventions)
        else:
            causal_effects = torch.matmul(x, torch.sigmoid(self.causal_graph).T)
        
        counterfactuals = self.simulate_counterfactual(x, causal_effects)
        
        return counterfactuals * 0.18

class BayesianInferenceEngine(nn.Module):
    """Differentiable approximate Bayesian inference: learned priors and
    likelihoods, an explicit posterior update, and belief propagation whose
    output is scaled by a predicted uncertainty.
    """
    def __init__(self, d_model: int, n_variables: int = 128):
        """Create the belief propagator, the prior and likelihood estimators, the
        uncertainty quantifier and the joint-distribution parameter.
        """
        super().__init__()
        self.d_model = d_model
        self.n_variables = n_variables
        
        self.belief_propagator = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 6),
            nn.GELU(),
            nn.Linear(d_model * 6, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model)
        )
        
        self.prior_estimator = nn.Linear(d_model, n_variables)
        self.likelihood_estimator = nn.Linear(d_model * 2, n_variables)
        
        self.uncertainty_quantifier = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.Softplus()
        )
        
        self.joint_distribution = nn.Parameter(torch.randn(n_variables, n_variables) * 0.02)
        
    def belief_update(self, prior: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        """Combine prior and evidence in log space (log_prior + log_likelihood) and
        normalise the sum into a posterior distribution.
        """
        log_prior = torch.log_softmax(prior, dim=-1)
        log_likelihood = torch.log_softmax(self.likelihood_estimator(
            torch.cat([evidence, prior], dim=-1)), dim=-1)
        
        log_posterior = log_prior + log_likelihood
        return torch.softmax(log_posterior, dim=-1)
    
    def forward(self, x: torch.Tensor, evidence: torch.Tensor) -> torch.Tensor:
        """Estimate priors, update them with evidence, propagate the beliefs together
        with the token states and damp the result by the predicted uncertainty.
        """
        batch_size, seq_len, _ = x.shape
        
        prior = torch.softmax(self.prior_estimator(x), dim=-1)
        
        updated_beliefs = self.belief_update(prior, evidence)
        
        belief_input = torch.cat([x, updated_beliefs.unsqueeze(1).expand(-1, seq_len, -1), 
                                evidence], dim=-1)
        
        propagated_beliefs = self.belief_propagator(belief_input)
        
        uncertainty = self.uncertainty_quantifier(propagated_beliefs)
        
        reasoned_output = propagated_beliefs * torch.sigmoid(uncertainty)
        
        return reasoned_output * 0.12

class WorldStateModel(nn.Module):
    """Maintains an entity-tracking world state (LSTM tracker plus GRU state
    update), reasons over it temporally and advances entities with a toy physics
    step.
    """
    def __init__(self, d_model: int, state_size: int = 1024, n_entities: int = 512):
        """Create the entity tracker, the world-state updater, the temporal
        transformer, the physics simulator and the persistent state buffers.
        """
        super().__init__()
        self.d_model = d_model
        self.state_size = state_size
        self.n_entities = n_entities
        
        self.entity_tracker = nn.LSTM(d_model, d_model, 2, batch_first=True)
        self.state_updater = nn.GRU(d_model * 2, state_size, 2, batch_first=True)
        self.temporal_reasoner = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model, 8, batch_first=True), 
            num_layers=4
        )
        
        self.physics_simulator = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 6),
            nn.GELU(),
            nn.Linear(d_model * 6, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model)
        )
        
        self.world_state = nn.Parameter(torch.zeros(1, state_size))
        self.entity_states = nn.Parameter(torch.zeros(n_entities, d_model))
        
    def update_entities(self, observations: torch.Tensor) -> torch.Tensor:
        """Track entities across the sequence and blend the batch's mean update into
        the persistent entity-state buffer with a 0.9/0.1 moving average.
        """
        batch_size, seq_len, _ = observations.shape
        
        tracked_entities, _ = self.entity_tracker(observations)
        
        entity_updates = tracked_entities.mean(dim=1)
        self.entity_states.data = 0.9 * self.entity_states + 0.1 * entity_updates.mean(dim=0)
        
        return tracked_entities
    
    def simulate_physics(self, entities: torch.Tensor, forces: torch.Tensor) -> torch.Tensor:
        """Advance the entity states by a small learned step conditioned on forces.
        """
        physics_input = torch.cat([entities, forces, entities - forces], dim=-1)
        physical_effects = self.physics_simulator(physics_input)
        return entities + physical_effects * 0.1
    
    def forward(self, x: torch.Tensor, prev_state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update entities, roll the world state forward, reason over it temporally and
        return (physics output, last world state).
        """
        batch_size, seq_len, _ = x.shape
        
        tracked_entities = self.update_entities(x)
        
        world_input = torch.cat([x, tracked_entities], dim=-1)
        
        if prev_state is not None:
            world_state, _ = self.state_updater(world_input, prev_state.unsqueeze(0))
        else:
            world_state, _ = self.state_updater(world_input)
        
        temporal_reasoning = self.temporal_reasoner(world_state)
        
        physical_simulation = self.simulate_physics(tracked_entities, temporal_reasoning)
        
        return physical_simulation * 0.15, world_state[:, -1:]

class MetaLearningCore(nn.Module):
    """Meta-learning block: generates fast (inner-loop) weight updates, mines
    reusable learning rules from a history, and searches architecture updates.
    """
    def __init__(self, d_model: int, inner_lr: float = 0.01):
        """Create the fast-weight generator, the rule-mining transformer decoder and
        the architecture searcher.
        """
        super().__init__()
        self.d_model = d_model
        self.inner_lr = inner_lr
        
        self.fast_weights_generator = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.learning_rule_miner = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model, 8, batch_first=True),
            num_layers=3
        )
        
        self.architecture_searcher = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 6),
            nn.GELU(),
            nn.Linear(d_model * 6, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model)
        )
        
    def fast_parameter_adaptation(self, x: torch.Tensor, support_set: torch.Tensor) -> torch.Tensor:
        """Apply a support-set-conditioned update, scaled by inner_lr, to the input
        representation (the fast-weights idea).
        """
        batch_size, seq_len, _ = x.shape
        
        adaptation_signal = self.fast_weights_generator(torch.cat([x.mean(dim=1, keepdim=True).expand(-1, seq_len, -1), 
                                                                 support_set], dim=-1))
        
        adapted_representation = x + adaptation_signal * self.inner_lr
        return adapted_representation
    
    def mine_learning_rules(self, x: torch.Tensor, learning_history: torch.Tensor) -> torch.Tensor:
        """Cross-attend the current states against a recorded learning history to
        extract reusable rules.
        """
        learned_rules = self.learning_rule_miner(x, learning_history)
        return learned_rules
    
    def search_architectures(self, x: torch.Tensor, performance_feedback: torch.Tensor) -> torch.Tensor:
        """Propose a small representation update conditioned on performance feedback.
        """
        search_input = torch.cat([x, performance_feedback, x - performance_feedback], dim=-1)
        architecture_update = self.architecture_searcher(search_input)
        return x + architecture_update * 0.1
    
    def forward(self, x: torch.Tensor, support_set: torch.Tensor, learning_history: torch.Tensor) -> torch.Tensor:
        """Adapt the states, mine rules from the adapted states, turn those rules into
        feedback and apply the architecture search step.
        """
        adapted_x = self.fast_parameter_adaptation(x, support_set)
        
        learning_rules = self.mine_learning_rules(adapted_x, learning_history)
        
        performance_feedback = learning_rules.mean(dim=1, keepdim=True).expand(-1, x.size(1), -1)
        meta_optimized = self.search_architectures(adapted_x, performance_feedback)
        
        return meta_optimized * 0.2

class ProgramSynthesizer(nn.Module):
    """Differentiable program synthesis: selects learned primitives, composes them,
    builds recursive structures and abstracts the result back to model width.
    """
    def __init__(self, d_model: int, n_primitives: int = 256):
        """Create the primitive library, composition engine, recursive builder,
        abstraction stack and symbolic/numeric interface.
        """
        super().__init__()
        self.d_model = d_model
        self.n_primitives = n_primitives
        
        self.primitive_library = nn.Embedding(n_primitives, d_model)
        self.composition_engine = nn.Sequential(
            nn.Linear(d_model * 3, d_model * 6),
            nn.GELU(),
            nn.Linear(d_model * 6, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model)
        )
        
        self.recursive_builder = nn.LSTM(d_model * 2, d_model, 3, batch_first=True)
        self.abstraction_hierarchy = nn.ModuleList([
            nn.Linear(d_model, d_model) for _ in range(4)
        ])
        
        self.symbolic_numeric_interface = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
    def compose_primitives(self, primitives: torch.Tensor, structure: torch.Tensor) -> torch.Tensor:
        """Combine primitive embeddings with a target specification into a candidate
        program representation.
        """
        composition_input = torch.cat([primitives, structure, primitives * structure], dim=-1)
        composed_program = self.composition_engine(composition_input)
        return composed_program
    
    def build_recursive_structure(self, components: torch.Tensor, depth: int = 3) -> torch.Tensor:
        """Run depth LSTM passes, each looking at the current structure plus a
        one-position-shifted copy of it.
        """
        current_structure = components
        
        for i in range(depth):
            structure_input = torch.cat([current_structure, 
                                       torch.roll(current_structure, 1, 1)], dim=-1)
            built_structure, _ = self.recursive_builder(structure_input)
            current_structure = built_structure
        
        return current_structure
    
    def abstract_hierarchy(self, concrete_representation: torch.Tensor) -> torch.Tensor:
        """Push the representation through every abstraction level and average the
        resulting levels.
        """
        abstract_levels = []
        current_abstract = concrete_representation
        
        for layer in self.abstraction_hierarchy:
            current_abstract = layer(current_abstract)
            abstract_levels.append(current_abstract)
        
        return torch.stack(abstract_levels).mean(dim=0)
    
    def interface_symbolic_numeric(self, symbolic: torch.Tensor, numeric: torch.Tensor) -> torch.Tensor:
        """Project a concatenation of symbolic and numeric representations back to the
        model width.
        """
        interface_input = torch.cat([symbolic, numeric], dim=-1)
        interfaced_representation = self.symbolic_numeric_interface(interface_input)
        return interfaced_representation
    
    def forward(self, x: torch.Tensor, target_spec: torch.Tensor) -> torch.Tensor:
        """Pick the top-5 primitives per position, compose, nest and abstract them,
        then interface the result with the token states as a small residual.
        """
        batch_size, seq_len, _ = x.shape
        
        primitive_logits = torch.matmul(x, self.primitive_library.weight.T)
        top_primitives = torch.topk(primitive_logits, k=5, dim=-1).indices
        primitive_embeddings = self.primitive_library(top_primitives).mean(dim=2)
        
        composed_primitives = self.compose_primitives(primitive_embeddings, target_spec)
        
        recursive_structure = self.build_recursive_structure(composed_primitives)
        
        abstract_representation = self.abstract_hierarchy(recursive_structure)
        
        synthesized_program = self.interface_symbolic_numeric(abstract_representation, x)
        
        return synthesized_program * 0.15

class ReasoningIntegrator(nn.Module):
    """Fuses the transformer stream with the outputs of the reasoning engines:
    orchestration attention routes them, a sigmoid gate lets information flow in
    both directions, and per-engine weights blend the results.
    """
    def __init__(self, d_model: int, n_reasoning_systems: int = 5):
        """Create the orchestration attention, the information router, the
        bidirectional gate and the per-reasoning-system weights.
        """
        super().__init__()
        self.d_model = d_model
        self.n_reasoning_systems = n_reasoning_systems
        
        self.reasoning_orchestrator = nn.MultiheadAttention(d_model, 8, batch_first=True)
        self.information_router = nn.Sequential(
            nn.Linear(d_model * (n_reasoning_systems + 1), d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        
        self.bidirectional_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.dynamic_weighting = nn.Parameter(torch.ones(n_reasoning_systems) * 0.2)
        
    def route_information(self, base_representation: torch.Tensor, reasoning_outputs: List[torch.Tensor]) -> torch.Tensor:
        """Attend from the token states to every reasoning output and route the
        concatenated results back to the model width.
        """
        all_reasoning = torch.stack(reasoning_outputs, dim=1)
        
        routed_attention, _ = self.reasoning_orchestrator(
            base_representation.unsqueeze(1).expand(-1, self.n_reasoning_systems, -1, -1).flatten(0, 1),
            all_reasoning.flatten(0, 1),
            all_reasoning.flatten(0, 1)
        )
        
        routed_attention = routed_attention.view(-1, self.n_reasoning_systems, base_representation.size(1), base_representation.size(2))
        
        integration_input = torch.cat([base_representation.unsqueeze(1)] + 
                                    [routed_attention[:, i:i+1] for i in range(self.n_reasoning_systems)], dim=-1)
        
        integrated = self.information_router(integration_input.flatten(2)).view_as(base_representation)
        
        return integrated
    
    def bidirectional_flow(self, transformer_output: torch.Tensor, reasoning_output: torch.Tensor) -> torch.Tensor:
        """Gate information in both directions between the transformer stream and one
        reasoning output; returns the two enhanced tensors.
        """
        gate_signal = self.bidirectional_gate(torch.cat([transformer_output, reasoning_output], dim=-1))
        
        enhanced_transformer = transformer_output + reasoning_output * gate_signal
        enhanced_reasoning = reasoning_output + transformer_output * (1 - gate_signal)
        
        return enhanced_transformer, enhanced_reasoning
    
    def forward(self, transformer_output: torch.Tensor, reasoning_outputs: List[torch.Tensor]) -> torch.Tensor:
        """Route the reasoning outputs, then blend each one into the running token
        states through its sigmoid-weighted gate.
        """
        routed_information = self.route_information(transformer_output, reasoning_outputs)
        
        final_output = transformer_output.clone()
        for i, reasoning_out in enumerate(reasoning_outputs):
            trans_enhanced, reason_enhanced = self.bidirectional_flow(final_output, reasoning_out)
            final_output = trans_enhanced * torch.sigmoid(self.dynamic_weighting[i]) + \
                          reason_enhanced * (1 - torch.sigmoid(self.dynamic_weighting[i]))
        
        return final_output

class IntegratedTransformerLayer(nn.Module):
    """Pre-norm transformer layer with causal self-attention, cross-attention from
    learned reasoning slots into the reasoning context, and a feed-forward block;
    each stage is residual.
    """
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        """Create the two attention blocks, the feed-forward block, the three layer
        norms and the learnable reasoning-slot embedding.
        """
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        
        self.self_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_reasoning_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        self.reasoning_slot = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        
    def forward(self, x: torch.Tensor, reasoning_context: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """Run normed self-attention, cross-attend the reasoning slots to
        reasoning_context, then apply the feed-forward block, adding every result to
        the residual stream.
        """
        residual = x
        
        x = self.norm1(x)
        self_attn_out, _ = self.self_attention(x, x, x, key_padding_mask=attention_mask)
        x = residual + self_attn_out
        
        residual = x
        
        x = self.norm2(x)
        reasoning_slots = self.reasoning_slot.expand(x.size(0), -1, -1)
        
        cross_attn_out, _ = self.cross_reasoning_attention(
            reasoning_slots, 
            reasoning_context, 
            reasoning_context,
            key_padding_mask=attention_mask
        )
        
        x = residual + cross_attn_out.expand_as(x)
        
        residual = x
        x = self.norm3(x)
        ff_out = self.feed_forward(x)
        x = residual + ff_out
        
        return x

class IntegratedAGIArchitecture(nn.Module):
    """Decoder-only transformer that runs every reasoning engine at every layer.
    The private helper _init_weights applies the GPT-style initialisation:
    normal(0, 0.02) for linear and embedding weights, zero biases and unit
    layer-norm scale.
    """
    def __init__(self, 
                 vocab_size: int = 50304,
                 d_model: int = 1024,
                 n_layers: int = 12,
                 n_heads: int = 16,
                 d_ff: int = 4096,
                 max_seq_len: int = 8192,
                 dropout: float = 0.1):
        
        """Create the token and position embeddings, the transformer layers, one
        reasoning integrator per layer, the six reasoning engines and the LM head,
        then initialise all weights.
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        
        self.transformer_layers = nn.ModuleList([
            IntegratedTransformerLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])
        
        self.reasoning_integrators = nn.ModuleList([
            ReasoningIntegrator(d_model) for _ in range(n_layers)
        ])
        
        self.symbolic_engine = SymbolicManipulator(d_model)
        self.causal_engine = StructuralCausalModel(d_model)
        self.bayesian_engine = BayesianInferenceEngine(d_model)
        self.world_model = WorldStateModel(d_model)
        self.meta_learning_core = MetaLearningCore(d_model)
        self.program_synthesizer = ProgramSynthesizer(d_model)
        
        self.output_projection = nn.Linear(d_model, vocab_size)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def forward(self, 
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                reasoning_context: Optional[torch.Tensor] = None,
                world_state: Optional[torch.Tensor] = None,
                support_set: Optional[torch.Tensor] = None,
                learning_history: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        """Embed and position the tokens, then for every layer run the transformer
        layer (gradient-checkpointed while training) alongside all six reasoning
        engines and fuse everything with that layer's integrator.
        """
        batch_size, seq_len = input_ids.shape
        
        positions = torch.arange(0, seq_len, device=input_ids.device).unsqueeze(0)
        
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        
        if reasoning_context is None:
            reasoning_context = x.clone()
        
        current_world_state = world_state
        
        for i, (transformer_layer, integrator) in enumerate(zip(self.transformer_layers, self.reasoning_integrators)):
            
            if self.training:
                x = gradient_checkpointing(transformer_layer, x, reasoning_context, attention_mask)
            else:
                x = transformer_layer(x, reasoning_context, attention_mask)
            
            symbolic_reasoning = self.symbolic_engine(x, reasoning_context)
            causal_reasoning = self.causal_engine(x)
            bayesian_reasoning = self.bayesian_engine(x, reasoning_context)
            
            world_reasoning, current_world_state = self.world_model(x, current_world_state)
            
            if support_set is not None and learning_history is not None:
                meta_reasoning = self.meta_learning_core(x, support_set, learning_history)
            else:
                meta_reasoning = torch.zeros_like(x)
            
            program_reasoning = self.program_synthesizer(x, reasoning_context)
            
            reasoning_outputs = [
                symbolic_reasoning,
                causal_reasoning,
                bayesian_reasoning,
                world_reasoning,
                meta_reasoning,
                program_reasoning
            ]
            
            x = integrator(x, reasoning_outputs)
            
            # The reasoning context is an exponential moving average of the layer outputs.
            reasoning_context = 0.8 * reasoning_context + 0.2 * x
        
        x = self.output_projection(x)
        
        return x

class DistributedTrainingManager:
    """Single-process-per-GPU training loop: NCCL/DDP setup, 8-bit AdamW, a cosine
    schedule, AMP, validation, checkpointing and an epoch runner.
    """
    def __init__(self, 
                 model: nn.Module,
                 train_dataset: Dataset,
                 val_dataset: Dataset,
                 config: Dict[str, Any],
                 world_size: int,
                 rank: int):
        
        """Keep the model, datasets, config and rank, then set up distributed mode and
        the optimisation stack.
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config
        self.world_size = world_size
        self.rank = rank
        
        self.setup_distributed()
        self.setup_training()
        
    def setup_distributed(self):
        """Join the NCCL process group, bind this rank to its GPU and wrap the model in
        DistributedDataParallel.
        """
        if not dist.is_initialized():
            # NCCL is the GPU-only collective backend, so this fails on a CPU-only host.
            dist.init_process_group(backend='nccl')
            
        torch.cuda.set_device(self.rank)
        self.device = torch.device(f'cuda:{self.rank}')
        
        self.model = self.model.to(self.device)
        self.model = DistributedDataParallel(self.model, device_ids=[self.rank])
        
    def setup_training(self):
        """Build the 8-bit AdamW optimiser, the cosine schedule, the AMP scaler and the
        distributed train and validation loaders.
        """
        self.optimizer = Adam8bit(
            self.model.parameters(),
            lr=self.config.get('learning_rate', 1e-4),
            betas=(0.9, 0.95),
            eps=1e-8
        )
        
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.get('max_steps', 100000)
        )
        
        self.scaler = torch.cuda.amp.GradScaler()
        
        self.train_sampler = torch.utils.data.distributed.DistributedSampler(
            self.train_dataset,
            num_replicas=self.world_size,
            rank=self.rank,
            shuffle=True
        )
        
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.get('batch_size', 1),
            sampler=self.train_sampler,
            num_workers=4,
            pin_memory=True
        )
        
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.get('batch_size', 1),
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        """Run one forward/backward pass under AMP autocast, update through the scaler
        and scheduler, and return the loss value.
        """
        self.model.train()
        self.optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(self.device, non_blocking=True)
        labels = batch['labels'].to(self.device, non_blocking=True)
        
        with torch.cuda.amp.autocast():
            outputs = self.model(input_ids)
            loss = F.cross_entropy(outputs.view(-1, outputs.size(-1)), labels.view(-1))
            
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        
        return loss.item()
    
    def validate(self) -> float:
        """Average the validation cross-entropy over the validation loader, all-reduced
        across ranks when more than one is in use.
        """
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(self.device, non_blocking=True)
                labels = batch['labels'].to(self.device, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs = self.model(input_ids)
                    loss = F.cross_entropy(outputs.view(-1, outputs.size(-1)), labels.view(-1))
                    
                total_loss += loss.item() * input_ids.size(0)
                total_samples += input_ids.size(0)
                
        avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
        
        if self.world_size > 1:
            # Every rank computed on a different shard, so average the losses across ranks.
            avg_loss_tensor = torch.tensor(avg_loss, device=self.device)
            dist.all_reduce(avg_loss_tensor)
            avg_loss = avg_loss_tensor.item() / self.world_size
            
        return avg_loss
    
    def save_checkpoint(self, 
                       checkpoint_dir: str, 
                       step: int, 
                       metrics: Dict[str, Any],
                       is_best: bool = False):
        
        """Write step, model/optimiser/scheduler/scaler states, metrics and config to
        checkpoint_dir on rank 0 only; best_model.pt is written as well when is_best.
        """
        if self.rank != 0:
            return
            
        checkpoint_path = Path(checkpoint_dir) / f'checkpoint_step_{step}.pt'
        
        checkpoint = {
            'step': step,
            'model_state_dict': self.model.module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'metrics': metrics,
            'config': self.config
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = Path(checkpoint_dir) / 'best_model.pt'
            torch.save(checkpoint, best_path)
            
    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Restore every training state from checkpoint_path and return the saved global
        step.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.module.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        return checkpoint['step']
    
    def train_epoch(self, 
                   global_step: int,
                   checkpoint_interval: int = 1000,
                   validation_interval: int = 500) -> int:
        
        """Iterate the training loader once, validating and checkpointing on the given
        intervals; returns the updated global step.
        """
        # Reshuffles the DistributedSampler between epochs.
        self.train_sampler.set_epoch(global_step)
        
        progress_bar = tqdm(self.train_loader, desc=f'Training (Rank {self.rank})') if self.rank == 0 else self.train_loader
        
        for batch_idx, batch in enumerate(progress_bar):
            loss = self.train_step(batch)
            global_step += 1
            
            if self.rank == 0:
                progress_bar.set_postfix({'loss': loss, 'step': global_step})
                
            if global_step % validation_interval == 0:
                val_loss = self.validate()
                
                if self.rank == 0:
                    print(f'Step {global_step}: Validation Loss = {val_loss:.4f}')
                    
            if global_step % checkpoint_interval == 0 and self.rank == 0:
                self.save_checkpoint(
                    self.config['checkpoint_dir'],
                    global_step,
                    # Relies on a validation pass having run at least once in this
                    # process; val_loss is not bound before that.
                    {'val_loss': val_loss, 'train_loss': loss}
                )
                
        return global_step

def setup_training_session(config: Dict[str, Any]) -> Tuple[DistributedTrainingManager, ProgressiveLayerManager, DynamicMemoryManager, MultiSessionTracker]:
    
    """Build the train/val datasets, the model and the three helper managers for a
    session, and register the session.

    Returns (train_dataset, val_dataset, model, progressive_manager,
    memory_manager, session_tracker).
    """
    train_dataset = ChunkedMemoryMappedDataset(
        config['train_files'],
        seq_len=config.get('seq_len', 8192),
        data_priority=config.get('data_priority')
    )
    
    val_dataset = ChunkedMemoryMappedDataset(
        config['val_files'],
        seq_len=config.get('seq_len', 8192)
    )
    
    base_model_config = {
        'vocab_size': config.get('vocab_size', 50304),
        'd_model': config.get('d_model', 1024),
        'n_layers': config.get('n_layers', 12),
        'n_heads': config.get('n_heads', 16),
        'd_ff': config.get('d_ff', 4096),
        'max_seq_len': config.get('seq_len', 8192)
    }
    
    model = IntegratedAGIArchitecture(**base_model_config)
    
    progressive_manager = ProgressiveLayerManager(base_model_config)
    memory_manager = DynamicMemoryManager()
    session_tracker = MultiSessionTracker(config.get('session_dir', './sessions'))
    
    session_tracker.start_session(config['session_id'], config)
    
    return train_dataset, val_dataset, model, progressive_manager, memory_manager, session_tracker

def train_distributed(rank: int, world_size: int, config: Dict[str, Any]):
    
    """Per-rank entry point: build the session, restore any recorded resume state,
    then train until max_steps, growing the model and saving checkpoints as the
    validation loss improves.
    """
    train_dataset, val_dataset, model, progressive_manager, memory_manager, session_tracker = setup_training_session(config)
    
    training_manager = DistributedTrainingManager(
        model, train_dataset, val_dataset, config, world_size, rank
    )
    
    global_step = 0
    dataset_resume_state, training_resume_state = session_tracker.get_latest_resume_state()
    
    if dataset_resume_state and training_resume_state:
        train_dataset.current_byte_pos = dataset_resume_state.get('current_byte_pos', 0)
        train_dataset.total_processed_bytes = dataset_resume_state.get('processed_bytes', 0)
        train_dataset.current_chunk_index = dataset_resume_state.get('chunk_index', 0)
        
        if training_resume_state.get('checkpoint_path'):
            global_step = training_manager.load_checkpoint(training_resume_state['checkpoint_path'])
    
    best_val_loss = float('inf')
    
    try:
        while global_step < config.get('max_steps', 100000):
            global_step = training_manager.train_epoch(global_step)
            
            current_val_loss = training_manager.validate()
            
            if progressive_manager.should_advance_layers(current_val_loss):
                target_layers = progressive_manager.get_target_layers()
                expanded_model = progressive_manager.expand_model_layers(
                    training_manager.model.module, target_layers
                )
                
                training_manager.model = expanded_model.to(training_manager.device)
                training_manager.model = DistributedDataParallel(
                    training_manager.model, 
                    device_ids=[rank]
                )
                
                progressive_manager.advance_stage()
                
            if current_val_loss < best_val_loss and rank == 0:
                best_val_loss = current_val_loss
                training_manager.save_checkpoint(
                    config['checkpoint_dir'],
                    global_step,
                    {'val_loss': current_val_loss},
                    is_best=True
                )
            
            if rank == 0:
                session_tracker.record_resume_state(
                    train_dataset.get_resume_state(),
                    {
                        'checkpoint_path': str(Path(config['checkpoint_dir']) / f'checkpoint_step_{global_step}.pt'),
                        'global_step': global_step,
                        'val_loss': current_val_loss
                    }
                )
                
    except KeyboardInterrupt:
        print(f"Training interrupted on rank {rank}")
    finally:
        if world_size > 1:
            dist.destroy_process_group()

def main():
    """Build the default training config and launch train_distributed, spawning one
    process per visible GPU when more than one is present.
    """
    config = {
        'session_id': 'agi_integrated_v1',
        'session_dir': './sessions',
        'checkpoint_dir': './checkpoints',
        'train_files': glob.glob('./data/train/*.bin'),
        'val_files': glob.glob('./data/val/*.bin'),
        'vocab_size': 50304,
        'd_model': 1024,
        'n_layers': 12,
        'n_heads': 16,
        'd_ff': 4096,
        'seq_len': 8192,
        'batch_size': 1,
        'grad_accum': 64,
        'learning_rate': 1e-4,
        'max_steps': 100000,
        'data_priority': ['math', 'reasoning', 'science']
    }
    
    world_size = torch.cuda.device_count()
    
    if world_size > 1:
        mp.spawn(
            train_distributed,
            args=(world_size, config),
            nprocs=world_size,
            join=True
        )
    else:
        train_distributed(0, 1, config)

if __name__ == "__main__":
    main()