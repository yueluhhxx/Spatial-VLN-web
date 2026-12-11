"""Numerically stable torch SDPA adapter for SpatialBot's original Phi-2.

Only inference kernel scheduling changes: weights, masks, rotary positions and
key/value caches remain unchanged. No external FlashAttention package is needed.
"""
import sys
import types
import weakref
from contextlib import contextmanager


def fixed_kv_cache_from_legacy(legacy, reserve_tokens, expected_layers=None, stats=None,
                             fp32_keys=False):
    """Copy a completed prefill into bounded append-only storage.

    Imports remain lazy so importing perception does not initialize torch. Each
    returned Cache belongs to exactly one generation. Only its valid prefix is
    ever exposed to Phi or Bunny; unused capacity is never part of attention.
    """
    import torch
    from transformers.cache_utils import Cache
    if type(fp32_keys) is not bool:
        raise TypeError("fp32_keys must be a boolean")
    if torch.is_grad_enabled() or type(reserve_tokens) is not int or not 1 <= reserve_tokens <= 90:
        raise RuntimeError("Fixed KV cache requires inference and a 1..90 token reserve")
    if (not isinstance(legacy, tuple) or not legacy
            or (expected_layers is not None and len(legacy) != expected_layers)):
        raise RuntimeError("Fixed KV cache requires the complete original legacy prefill")
    shape, dtype, device = None, None, None
    for pair in legacy:
        if (not isinstance(pair, tuple) or len(pair) != 2
                or any(not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 for tensor in pair)
                or pair[0].shape != pair[1].shape or pair[0].dtype != pair[1].dtype
                or pair[0].device != pair[1].device or any(tensor.requires_grad for tensor in pair)):
            raise RuntimeError("Malformed original KV tensor pair")
        key = pair[0]
        if shape is None:
            shape, dtype, device = tuple(key.shape), key.dtype, key.device
        if (tuple(key.shape) != shape or key.dtype != dtype or key.device != device
                or min(shape) < 1 or dtype not in (torch.float16, torch.bfloat16, torch.float32)):
            raise RuntimeError("Fixed KV cache requires uniform nonempty layer shapes, dtype and device")

    class FixedKVCache(Cache):
        def __init__(self, original):
            self.capacity = shape[2]+reserve_tokens
            self.prefix_length = shape[2]
            self.seen_tokens = shape[2]
            self.lengths = [shape[2]]*len(original)
            self.key_buffers, self.value_buffers = [], []
            self.fp32_keys = fp32_keys
            self.input_dtype = dtype
            self._next_layer = 0
            self.stats = stats if stats is not None else {}
            for key, value in original:
                buffer_shape = (shape[0], shape[1], self.capacity, shape[3])
                # Widen only the original, already-rotated key values. V and
                # all projection/RoPE arithmetic retain the original dtype.
                key_buffer = key.new_empty(buffer_shape, dtype=torch.float32 if fp32_keys else dtype)
                value_buffer = value.new_empty(buffer_shape)
                key_buffer[:, :, :shape[2], :].copy_(key)
                value_buffer[:, :, :shape[2], :].copy_(value)
                self.key_buffers.append(key_buffer)
                self.value_buffers.append(value_buffer)
            self._count("prefill_conversions")
            self._count("prefix_bytes_copied", sum(t.numel()*t.element_size() for pair in original for t in pair))
            self._count("reserved_bytes_allocated", sum(t.numel()*t.element_size()
                        for t in self.key_buffers+self.value_buffers))
            if fp32_keys:
                self._count("fp32_key_generations")
                self._count("fp32_key_prefix_elements", sum(pair[0].numel() for pair in original))
                self._count("fp32_key_bytes_allocated", sum(t.numel()*t.element_size() for t in self.key_buffers))

        def _count(self, name, amount=1):
            self.stats[name] = self.stats.get(name, 0)+amount

        def __len__(self):
            return len(self.key_buffers)

        def __getitem__(self, layer_idx):
            if type(layer_idx) is not int or not -len(self) <= layer_idx < len(self):
                raise KeyError("Invalid fixed KV layer index")
            length = self.lengths[layer_idx]
            return (self.key_buffers[layer_idx][:, :, :length, :],
                    self.value_buffers[layer_idx][:, :, :length, :])

        def __iter__(self):
            for layer_idx in range(len(self)):
                yield self[layer_idx]

        def get_seq_length(self, layer_idx=0):
            if type(layer_idx) is not int or not 0 <= layer_idx < len(self):
                raise KeyError("Invalid fixed KV layer index")
            return self.lengths[layer_idx]

        def get_max_length(self):
            # Preserve DynamicCache's no-eviction generation semantics. The
            # bounded physical reserve is checked explicitly before any write.
            return None

        def to_legacy_cache(self):
            return tuple(self)

        def reorder_cache(self, beam_idx):
            raise RuntimeError("Fixed KV cache does not support beam/cache reordering")

        def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
            if torch.is_grad_enabled() or type(layer_idx) is not int or layer_idx != self._next_layer:
                raise RuntimeError("Fixed KV updates require inference in original layer order")
            expected = (shape[0], shape[1], 1, shape[3])
            if any(not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != expected
                   or tensor.dtype != dtype or tensor.device != device or tensor.requires_grad
                   for tensor in (key_states, value_states)):
                raise RuntimeError("Fixed KV decode must append one same-shape, same-dtype token")
            start = self.lengths[layer_idx]
            if start >= self.capacity:
                self._count("capacity_failures")
                raise RuntimeError("Fixed KV capacity exhausted; refusing to evict or truncate history")
            if start != self.seen_tokens-(layer_idx != 0):
                raise RuntimeError("Fixed KV layer lengths diverged")
            self.key_buffers[layer_idx][:, :, start:start+1, :].copy_(key_states)
            self.value_buffers[layer_idx][:, :, start:start+1, :].copy_(value_states)
            self.lengths[layer_idx] = start+1
            self._next_layer = (layer_idx+1) % len(self)
            self._count("layer_updates")
            if fp32_keys:
                self._count("fp32_key_decode_elements", key_states.numel())
            if layer_idx == 0:
                self.seen_tokens += 1
                self._count("decode_tokens")
            return self[layer_idx]

    return FixedKVCache(legacy)


def _fp32_keys_eager_decode_supported(model):
    """Verify the actual bound wrapper, not only a caller's backend string."""
    implementation = sys.modules.get(type(model).__module__)
    original = getattr(getattr(implementation, "PhiAttention", None), "forward", None)
    layers = getattr(getattr(model, "model", None), "layers", ())
    if original is None or not layers:
        return False
    for layer in layers:
        attention = getattr(layer, "self_attn", None)
        if (getattr(attention, "_flash_safe_prefill_only", False) is not True
                or getattr(getattr(attention, "forward", None), "__func__", None)
                is not getattr(attention, "_flash_safe_forward_function", None)
                or getattr(getattr(attention, "_flash_safe_original_forward", None), "__func__", None)
                is not original):
            return False
    return True


@contextmanager
def fixed_kv_cache_context(model, generation_kwargs, enabled=False, fp32_keys=False):
    """Keep HF greedy/EOS logic while replacing only post-prefill cache growth.

    The model is already exclusively owned by SpatialPerception's model lock.
    No global Cache constructors, attention arithmetic, weights or prefill code
    are patched. The local hook is removed on both success and failure.
    """
    if type(fp32_keys) is not bool:
        raise TypeError("fp32_keys must be a boolean")
    if fp32_keys and not enabled:
        raise RuntimeError("FP32 K storage requires an enabled fixed KV context")
    if not enabled:
        yield
        return
    import torch
    allowed = {"attention_mask", "images", "do_sample", "max_new_tokens", "use_cache",
               "logits_processor", "pad_token_id", "repetition_penalty", "num_beams",
               "num_return_sequences", "output_attentions", "output_hidden_states",
               "return_dict_in_generate"}
    reserve = generation_kwargs.get("max_new_tokens")
    if (type(model).__name__ != "BunnyPhiForCausalLM" or model.training or torch.is_grad_enabled()
            or set(generation_kwargs)-allowed or generation_kwargs.get("do_sample") is not False
            or generation_kwargs.get("num_beams") != 1 or generation_kwargs.get("num_return_sequences") != 1
            or generation_kwargs.get("use_cache") is not True
            or generation_kwargs.get("output_attentions") is not False
            or generation_kwargs.get("output_hidden_states") is not False
            or generation_kwargs.get("return_dict_in_generate") is not False
            or type(reserve) is not int or not 1 <= reserve <= 90):
        raise RuntimeError("Fixed KV cache requires the known greedy inference contract")
    if fp32_keys and not _fp32_keys_eager_decode_supported(model):
        raise RuntimeError("FP32 K storage requires flash_prefill with the original Phi eager decode")
    if getattr(model, "_fixed_kv_context_active", False):
        raise RuntimeError("Fixed KV contexts cannot overlap on one model")
    cache, handles = [None], []
    stats = getattr(model, "_fixed_kv_stats", None)
    if stats is None:
        stats = model._fixed_kv_stats = {}
    layers = len(model.model.layers)

    def validate_forward(module, args, kwargs):
        ids, embeds = kwargs.get("input_ids"), kwargs.get("inputs_embeds")
        value = ids if ids is not None else embeds
        expected_ndim = 2 if ids is not None else 3
        if (args or module.training or torch.is_grad_enabled() or kwargs.get("labels") is not None
                or kwargs.get("output_attentions") is not False
                or kwargs.get("output_hidden_states") is not False or kwargs.get("use_cache") is not True
                or kwargs.get("return_dict") is not True or not isinstance(value, torch.Tensor)
                or value.ndim != expected_ndim):
            raise RuntimeError("Fixed KV forward escaped the known inference contract")
        if fp32_keys and not _fp32_keys_eager_decode_supported(module):
            raise RuntimeError("FP32 K storage requires flash_prefill with the original Phi eager decode")
        past = kwargs.get("past_key_values")
        if cache[0] is None:
            if past is not None or value.shape[1] < 2:
                raise RuntimeError("Fixed KV context must begin with the original multi-token prefill")
        elif past is not cache[0] or value.shape[1] != 1:
            raise RuntimeError("Fixed KV decode must use this generation's cache and one token")

    def accept_cache(module, args, kwargs, output):
        if cache[0] is None:
            cache[0] = fixed_kv_cache_from_legacy(getattr(output, "past_key_values", None),
                                                reserve, expected_layers=layers, stats=stats,
                                                fp32_keys=fp32_keys)
            output.past_key_values = cache[0]
        elif (getattr(output, "past_key_values", None) is not cache[0]
              or cache[0]._next_layer != 0 or any(length != cache[0].seen_tokens for length in cache[0].lengths)):
            raise RuntimeError("Fixed KV decode did not finish every original layer")
        return output

    model._fixed_kv_context_active = True
    try:
        handles.append(model.register_forward_pre_hook(validate_forward, with_kwargs=True))
        handles.append(model.register_forward_hook(accept_cache, with_kwargs=True))
        yield
    finally:
        for handle in reversed(handles):
            handle.remove()
        cache[0] = None
        model._fixed_kv_context_active = False


def _vision_last_features(tower, images):
    """Compute the original tower's final PRE-normalization encoder features.

    Upstream asks for every encoder hidden state but returns only the last one;
    its public last_hidden_state instead includes post_layernorm and is NOT an
    equivalent substitute. Calling the same embeddings and encoder without the
    history tuple preserves every token and skips the unused post-normalization.
    """
    import torch
    if (type(tower).__name__ != "SigLipVisionTower" or tower.training
            or torch.is_grad_enabled() or not isinstance(images, torch.Tensor)
            or images.ndim != 4):
        raise RuntimeError("Last-vision-feature optimization only supports the known tensor inference path")
    transformer = tower.vision_tower.vision_model
    if type(transformer).__name__ != "SigLipVisionTransformer":
        raise RuntimeError("Unsupported vision transformer topology")
    hidden = transformer.embeddings(images.to(device=tower.device, dtype=tower.dtype))
    output = transformer.encoder(inputs_embeds=hidden, output_attentions=False,
                                 output_hidden_states=False, return_dict=True).last_hidden_state
    if (output.ndim != 3 or output.shape[0] != images.shape[0]
            or output.shape[1] != tower.num_patches or output.shape[2] != tower.hidden_size):
        raise RuntimeError("Unexpected final vision-feature shape")
    return output.to(images.dtype)


@contextmanager
def generation_memory_context(model, generation_kwargs, enabled=False):
    """Remove unused outputs only inside the descriptor's greedy generation.

    This leaves model.forward, training, labels and the full-logit interface
    untouched outside the context. Unsupported modes fail before any patch.
    Keeping the same final hidden vector is mathematically equivalent; changing
    lm_head GEMM shape can still affect floating-point rounding, so actual
    captions require paired validation and a separate evidence-cache identity.
    """
    if not enabled:
        yield
        return
    import torch
    allowed = {"attention_mask", "images", "do_sample", "max_new_tokens", "use_cache",
               "logits_processor", "pad_token_id", "repetition_penalty", "num_beams",
               "num_return_sequences", "output_attentions", "output_hidden_states",
               "return_dict_in_generate"}
    if (type(model).__name__ != "BunnyPhiForCausalLM" or model.training or torch.is_grad_enabled()
            or set(generation_kwargs)-allowed or generation_kwargs.get("do_sample") is not False
            or generation_kwargs.get("num_beams") != 1
            or generation_kwargs.get("num_return_sequences") != 1
            or generation_kwargs.get("use_cache") is not True
            or generation_kwargs.get("output_attentions") is not False
            or generation_kwargs.get("output_hidden_states") is not False
            or generation_kwargs.get("return_dict_in_generate") is not False
            or type(model.lm_head) is not torch.nn.Linear):
        raise RuntimeError("Generation memory optimization requires the known greedy inference contract")
    if getattr(model, "_generation_memory_context_active", False):
        raise RuntimeError("Generation memory contexts cannot overlap on one model")
    tower = model.get_vision_tower()
    if (type(tower).__name__ != "SigLipVisionTower" or tower.training
            or type(tower.vision_tower.vision_model).__name__ != "SigLipVisionTransformer"):
        raise RuntimeError("Unsupported SpatialBot vision topology")
    active_forward = [False]
    handles = []
    original_vision_forward = tower.forward

    def validate_forward(module, args, kwargs):
        if (args or module.training or torch.is_grad_enabled() or kwargs.get("labels") is not None
                or kwargs.get("output_attentions") is not False
                or kwargs.get("output_hidden_states") is not False
                or kwargs.get("use_cache") is not True):
            raise RuntimeError("Full-sequence/training forward is not permitted inside optimized generation")
        active_forward[0] = True

    def finish_forward(module, args, output):
        active_forward[0] = False

    def final_token_only(module, args):
        if (not active_forward[0] or model.training or torch.is_grad_enabled()
                or len(args) != 1 or not isinstance(args[0], torch.Tensor)
                or args[0].ndim != 3 or args[0].shape[1] < 1):
            raise RuntimeError("LM-head optimization escaped its validated inference forward")
        return (args[0][:, -1:, :],)

    def vision_forward(self, images):
        if not active_forward[0]:
            raise RuntimeError("Vision optimization escaped its validated inference forward")
        return _vision_last_features(self, images)

    model._generation_memory_context_active = True
    try:
        handles.append(model.register_forward_pre_hook(validate_forward, with_kwargs=True))
        handles.append(model.register_forward_hook(finish_forward))
        handles.append(model.lm_head.register_forward_pre_hook(final_token_only))
        tower.forward = types.MethodType(vision_forward, tower)
        yield
    finally:
        tower.forward = original_vision_forward
        for handle in reversed(handles):
            handle.remove()
        active_forward[0] = False
        model._generation_memory_context_active = False


def _classify_phi_mask(attention_mask, query_length, key_length):
    """Recognize only masks representable without a CUDA flash attention mask.

    None means an unsupported mask; strings distinguish unmasked attention from
    square causal prefill. In particular cached single-token decoding is NOT
    causal=True: PyTorch's upper-left causal alignment would hide past tokens.
    """
    import torch
    if attention_mask is None:
        return "unmasked"
    if (attention_mask.ndim != 4 or attention_mask.shape[1] != 1
            or tuple(attention_mask.shape[-2:]) != (query_length, key_length)
            or not attention_mask.is_floating_point()):
        return None
    if bool(torch.all(attention_mask == 0)):
        return "unmasked"
    if query_length != key_length or query_length < 2:
        return None
    upper = torch.ones((query_length, key_length), device=attention_mask.device,
                       dtype=torch.bool).triu(1)
    minimum = torch.finfo(attention_mask.dtype).min
    hidden = torch.isneginf(attention_mask) | (attention_mask == minimum)
    matches = torch.where(upper, hidden, attention_mask == 0)
    return "causal" if bool(torch.all(matches)) else None


class _MaskModeCache:
    """Share one mask inspection across Phi layers in a model forward pass.

    The original Phi model constructs one immutable 4D mask per forward call.
    Weak references avoid retaining its large prefill allocation. Versioned
    tensors also invalidate this cache after mutation; inference tensors have no
    version counter, and rely on the original model's immutable-mask contract.
    """
    def __init__(self):
        self.reference = None
        self.key = None
        self.mode = None

    def classify(self, mask, query_length, key_length):
        if mask is None:
            return "unmasked"
        try:
            version = mask._version
        except RuntimeError:
            version = None
        key = (query_length, key_length, version)
        if self.reference is not None and self.reference() is mask and self.key == key:
            return self.mode
        self.mode = _classify_phi_mask(mask, query_length, key_length)
        self.reference, self.key = weakref.ref(mask), key
        return self.mode


def _flash_eligible(hidden_states, head_dim):
    """Avoid CUDA initialization entirely for CPU tests and CPU fallbacks."""
    import torch
    if (hidden_states.device.type != "cuda" or hidden_states.dtype != torch.float16
            or head_dim > 128 or head_dim % 8):
        return False
    return torch.cuda.get_device_capability(hidden_states.device)[0] >= 8


def _call_flash(query, key, value, causal):
    import torch
    # Never silently use the half-precision math kernel: original Phi explicitly
    # upcasts QK to float32 because its real activations can overflow FP16.
    with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False,
                                       enable_mem_efficient=False):
        return torch.nn.functional.scaled_dot_product_attention(
            query.contiguous(), key.contiguous(), value.contiguous(),
            attn_mask=None, dropout_p=0.0, is_causal=causal)


def _unsupported_flash(error):
    # Unexpected execution failures and out-of-memory must remain visible.
    message = str(error).lower()
    return any(fragment in message for fragment in (
        "no available kernel", "no viable backend", "no suitable kernel",
        "not compiled with flash attention", "flash attention only supports",
        "flashattention only supports"))


def _phi_eager_attention(query, key, value, attention_mask):
    """Original Phi arithmetic after the KV cache has already been updated."""
    import math
    import torch
    scores = torch.matmul(query.float(), key.float().transpose(2, 3)) / math.sqrt(query.shape[-1])
    if attention_mask is not None:
        scores = scores + attention_mask
    probabilities = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(value.dtype)
    return torch.matmul(probabilities, value)


def enable_flash_safe(model, phi=True, vision=True, prefill_only=False):
    """Opt-in fused CUDA attention with conservative original-eager fallbacks.

    Model weights, projections, rotary positions and masks are unchanged.
    The kernel changes floating-point accumulation, so real-caption equivalence
    and latency must still be measured on the actual CUDA installation. Existing
    descriptor finite-logit checks reject nonfinite results before caching.
    """
    import torch
    implementation = sys.modules[type(model).__module__]
    mask_modes = _MaskModeCache()
    stats = {"phi_flash_calls": 0, "vision_flash_calls": 0, "phi_eager_decode_calls": 0,
             "unsupported_kernel_fallbacks": 0}
    model._flash_safe_stats = stats

    def phi_forward(self, hidden_states, attention_mask=None, position_ids=None,
                    past_key_value=None, output_attentions=False, use_cache=False):
        original = self._flash_safe_original_forward
        if prefill_only and hidden_states.shape[1] == 1:
            # Torch 2.0's fused flash kernel primarily targets long prefill.
            # Keep decode on the original path before mask checks, projections,
            # CUDA capability queries or any KV-cache mutation by this adapter.
            stats["phi_eager_decode_calls"] += 1
            return original(hidden_states, attention_mask, position_ids,
                            past_key_value, output_attentions, use_cache)
        if (self.training or output_attentions or getattr(self, "_flash_safe_disabled", False)
                or not _flash_eligible(hidden_states, self.head_dim)):
            return original(hidden_states, attention_mask, position_ids,
                            past_key_value, output_attentions, use_cache)
        batch, length, _ = hidden_states.shape
        sequence_length = length
        if past_key_value is not None:
            sequence_length += past_key_value.get_usable_length(length, self.layer_idx)
        mode = mask_modes.classify(attention_mask, length, sequence_length)
        if mode is None:
            return original(hidden_states, attention_mask, position_ids,
                            past_key_value, output_attentions, use_cache)
        query, key, value = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        if self.qk_layernorm:
            query, key = self.q_layernorm(query), self.k_layernorm(key)
        query = query.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        cos, sin = self.rotary_emb(value, seq_len=sequence_length)
        rotary = self.rotary_emb.dim
        query_rot, key_rot = implementation.apply_rotary_pos_emb(
            query[..., :rotary], key[..., :rotary], cos, sin, position_ids)
        query = torch.cat((query_rot, query[..., rotary:]), dim=-1)
        key = torch.cat((key_rot, key[..., rotary:]), dim=-1)
        if past_key_value is not None:
            key, value = past_key_value.update(key, value, self.layer_idx,
                                              {"sin": sin, "cos": cos, "partial_rotation_size": rotary})
        key = implementation.repeat_kv(key, self.num_key_value_groups)
        value = implementation.repeat_kv(value, self.num_key_value_groups)
        try:
            output = _call_flash(query, key, value, causal=(mode == "causal"))
            stats["phi_flash_calls"] += 1
        except RuntimeError as error:
            if not _unsupported_flash(error):
                raise
            self._flash_safe_disabled = True
            stats["unsupported_kernel_fallbacks"] += 1
            # Calling original again would append this token to the KV cache
            # twice. Reuse the already-updated tensors with original arithmetic.
            output = _phi_eager_attention(query, key, value, attention_mask)
        output = output.transpose(1, 2).contiguous().reshape(batch, length, self.hidden_size)
        return self.dense(output), None, past_key_value

    def vision_forward(self, hidden_states, attention_mask=None, output_attentions=False):
        original = self._flash_safe_original_forward
        if (self.training or output_attentions or attention_mask is not None
                or getattr(self, "_flash_safe_disabled", False)
                or not _flash_eligible(hidden_states, self.head_dim)):
            return original(hidden_states, attention_mask, output_attentions)
        batch, length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = self.k_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.v_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        try:
            output = _call_flash(query, key, value, causal=False)
            stats["vision_flash_calls"] += 1
        except RuntimeError as error:
            if not _unsupported_flash(error):
                raise
            self._flash_safe_disabled = True
            stats["unsupported_kernel_fallbacks"] += 1
            return original(hidden_states, attention_mask, output_attentions)
        output = output.transpose(1, 2).contiguous().reshape(batch, length, self.embed_dim)
        return self.out_proj(output), None

    if phi:
        for layer in model.model.layers:
            attention = layer.self_attn
            if not hasattr(attention, "_flash_safe_original_forward"):
                attention._flash_safe_original_forward = attention.forward
            attention.forward = types.MethodType(phi_forward, attention)
            attention._flash_safe_prefill_only = bool(prefill_only)
            attention._flash_safe_forward_function = phi_forward
    if vision:
        for layer in model.get_vision_tower().vision_tower.vision_model.encoder.layers:
            attention = layer.self_attn
            if not hasattr(attention, "_flash_safe_original_forward"):
                attention._flash_safe_original_forward = attention.forward
            attention.forward = types.MethodType(vision_forward, attention)


def enable_phi_sdpa(model):
    import torch
    implementation = sys.modules[type(model).__module__]

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_value=None, output_attentions=False, use_cache=False):
        if output_attentions:
            return self._original_forward(hidden_states, attention_mask, position_ids,
                                          past_key_value, output_attentions, use_cache)
        batch, length, _ = hidden_states.size()
        query, key, value = self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)
        if self.qk_layernorm:
            query, key = self.q_layernorm(query), self.k_layernorm(key)
        query = query.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch, length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        sequence_length = key.shape[-2]
        if past_key_value is not None:
            sequence_length += past_key_value.get_usable_length(sequence_length, self.layer_idx)
        cos, sin = self.rotary_emb(value, seq_len=sequence_length)
        rotary = self.rotary_emb.dim
        query_rot, key_rot = implementation.apply_rotary_pos_emb(
            query[..., :rotary], key[..., :rotary], cos, sin, position_ids)
        query = torch.cat((query_rot, query[..., rotary:]), dim=-1)
        key = torch.cat((key_rot, key[..., rotary:]), dim=-1)
        if past_key_value is not None:
            key, value = past_key_value.update(key, value, self.layer_idx,
                                              {"sin": sin, "cos": cos, "partial_rotation_size": rotary})
        key = implementation.repeat_kv(key, self.num_key_value_groups)
        value = implementation.repeat_kv(value, self.num_key_value_groups)
        # Phi-2 requires FP32 QK accumulation; torch 2.0's half SDPA can
        # overflow on real checkpoints even if small random-input tests pass.
        output = torch.nn.functional.scaled_dot_product_attention(
            query.float().contiguous(), key.float().contiguous(), value.float().contiguous(),
            attn_mask=attention_mask.float() if attention_mask is not None else None,
            dropout_p=0.0, is_causal=False).to(hidden_states.dtype)
        output = output.transpose(1, 2).contiguous().reshape(batch, length, self.hidden_size)
        return self.dense(output), None, past_key_value

    for layer in model.model.layers:
        attention = layer.self_attn
        if not hasattr(attention, "_original_forward"):
            attention._original_forward = attention.forward
        attention.forward = types.MethodType(forward, attention)


def disable_phi_sdpa(model):
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "_original_forward"):
            layer.self_attn.forward = layer.self_attn._original_forward
