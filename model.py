"""
Attention Is All You Need: Build the Transformer From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_token_to_id_vocab
def build_token_to_id_vocab(sentences, specials=('<pad>', '<bos>', '<eos>', '<unk>')):
    import torch
    import torch.nn.functional as F
    vocab = {token: i for i, token in enumerate(specials)}
    for sentence in sentences:
        for token in sentence.split():
            vocab.setdefault(token, len(vocab))
    return vocab

# Step 2 - build_id_to_token_vocab
def build_id_to_token_vocab(token_to_id):
    import torch
    import torch.nn.functional as F
    return {idx: token for token, idx in token_to_id.items()}

# Step 3 - encode_sentence_to_ids
def encode_sentence_to_ids(sentence, token_to_id, unk_token='<unk>'):
    import torch
    import torch.nn.functional as F
    return [token_to_id[t] if t in token_to_id else token_to_id[unk_token] for t in sentence.split()]

# Step 4 - decode_ids_to_tokens
def decode_ids_to_tokens(ids, id_to_token):
    import torch
    import torch.nn.functional as F
    return [id_to_token[int(i)] for i in ids]

# Step 5 - pad_id_sequence
def pad_id_sequence(ids, max_len, pad_id):
    import torch
    import torch.nn.functional as F
    return list(ids[:max_len]) + [pad_id] * max(0, max_len - len(ids))

# Step 6 - stack_padded_sequences_to_batch
import torch

def stack_padded_sequences_to_batch(padded_sequences):
    return torch.tensor(padded_sequences, dtype=torch.long)

# Step 7 - scale_embeddings_by_sqrt_d_model
import math
import torch

def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    return embeddings * math.sqrt(d_model)

# Step 8 - compute_positional_div_term
import torch

def compute_positional_div_term(d_model):
    import math
    i = torch.arange(d_model // 2, dtype=torch.float32)
    return torch.exp(i * (-2.0 * math.log(10000.0) / d_model))

# Step 9 - build_position_index_column
import torch

def build_position_index_column(max_len):
    return torch.arange(max_len, dtype=torch.float32).unsqueeze(1)

# Step 10 - fill_even_indices_with_sin
import torch

def fill_even_indices_with_sin(pe, position, div_term):
    pe[:, 0::2] = torch.sin(position * div_term)
    return pe

# Step 11 - fill_odd_indices_with_cos
import torch

def fill_odd_indices_with_cos(pe, position, div_term):
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# Step 12 - build_sinusoidal_positional_encoding
import torch

def build_sinusoidal_positional_encoding(max_len, d_model):
    import math
    positions = torch.arange(max_len, dtype=torch.float32)[:, None]
    frequencies = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = positions * frequencies
    pe = torch.empty(max_len, d_model)
    pe[:, 0::2] = angles.sin()
    pe[:, 1::2] = angles[:, :d_model // 2].cos()
    return pe

# Step 13 - add_positional_encoding_to_embeddings
import torch

def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    return embedded_batch + positional_encoding[:embedded_batch.size(1)]

# Step 14 - build_padding_mask
import torch

def build_padding_mask(token_ids, pad_id):
    return token_ids.ne(pad_id)[:, None, None, :]

# Step 15 - build_causal_mask
import torch

def build_causal_mask(seq_len):
    return torch.ones(1, 1, seq_len, seq_len, dtype=torch.bool).tril()

# Step 16 - combine_padding_and_causal_masks
import torch

def combine_padding_and_causal_masks(padding_mask, causal_mask):
    return padding_mask & causal_mask

# Step 17 - compute_raw_attention_scores
import torch

def compute_raw_attention_scores(query, key):
    return query @ key.transpose(-2, -1)

# Step 18 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_k):
    return scores / math.sqrt(d_k)

# Step 19 - mask_attention_scores_with_neg_inf
import torch

def mask_attention_scores_with_neg_inf(scores, mask):
    return scores.masked_fill(~mask, float('-inf'))

# Step 20 - softmax_attention_weights
import torch

def softmax_attention_weights(masked_scores):
    empty = torch.isneginf(masked_scores).all(dim=-1, keepdim=True)
    safe = masked_scores.masked_fill(empty, 0.0)
    return safe.softmax(dim=-1).masked_fill(empty, 0.0)

# Step 21 - apply_attention_weights_to_values
import torch

def apply_attention_weights_to_values(attention_weights, value):
    return attention_weights @ value

# Step 22 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(query, key, value, mask=None):
    scores = compute_raw_attention_scores(query, key)
    scores = scale_attention_scores(scores, query.size(-1))
    if mask is not None:
        scores = mask_attention_scores_with_neg_inf(scores, mask)
    weights = softmax_attention_weights(scores)
    return apply_attention_weights_to_values(weights, value), weights

# Step 23 - split_last_dim_into_heads
import torch

def split_last_dim_into_heads(tensor, num_heads):
    batch, length, width = tensor.shape
    if num_heads < 1 or width % num_heads:
        raise ValueError('num_heads must divide d_model')
    return tensor.reshape(batch, length, num_heads, width // num_heads)

# Step 24 - transpose_heads_before_sequence
import torch

def transpose_heads_before_sequence(split_tensor):
    return split_tensor.transpose(1, 2)

# Step 25 - merge_heads_back_to_model_dim
import torch

def merge_heads_back_to_model_dim(multi_head_tensor):
    return multi_head_tensor.transpose(1, 2).contiguous().flatten(2)

# Step 26 - apply_linear_projection
def apply_linear_projection(x, weight, bias):
    output = x @ weight.transpose(-2, -1)
    return output if bias is None else output + bias

# Step 27 - project_to_query_key_value
def project_to_query_key_value(x, w_q, b_q, w_k, b_k, w_v, b_v):
    q = apply_linear_projection(x, w_q, b_q)
    k = apply_linear_projection(x, w_k, b_k)
    v = apply_linear_projection(x, w_v, b_v)
    return q, k, v

# Step 28 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    return tuple(transpose_heads_before_sequence(split_last_dim_into_heads(t, num_heads))
                 for t in (q, k, v))

# Step 29 - multi_head_scaled_dot_product_attention
import torch

def multi_head_scaled_dot_product_attention(q_h, k_h, v_h, mask=None):
    return scaled_dot_product_attention(q_h, k_h, v_h, mask)

# Step 30 - merge_heads_and_project_output
import torch

def merge_heads_and_project_output(context, w_o, b_o):
    return apply_linear_projection(merge_heads_back_to_model_dim(context), w_o, b_o)

# Step 31 - assemble_multi_head_attention_forward
def assemble_multi_head_attention_forward(query, key, value, w_q, w_k, w_v, w_o, num_heads, mask=None):
    q = apply_linear_projection(query, w_q, None)
    k = apply_linear_projection(key, w_k, None)
    v = apply_linear_projection(value, w_v, None)
    heads = split_qkv_into_heads(q, k, v, num_heads)
    context, _ = scaled_dot_product_attention(*heads, mask=mask)
    return merge_heads_and_project_output(context, w_o, None)

# Step 32 - apply_ffn_first_linear_and_relu
def apply_ffn_first_linear_and_relu(x, w1, b1):
    return (x @ w1 + b1).relu()

# Step 33 - apply_ffn_second_linear
import torch

def apply_ffn_second_linear(hidden, w2, b2):
    return hidden @ w2 + b2

# Step 34 - position_wise_feed_forward_network
def position_wise_feed_forward_network(x, w1, b1, w2, b2):
    hidden = apply_ffn_first_linear_and_relu(x, w1, b1)
    return apply_ffn_second_linear(hidden, w2, b2)

# Step 35 - compute_layer_norm_mean_and_variance
import torch

def compute_layer_norm_mean_and_variance(x):
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, unbiased=False, keepdim=True)
    return mean, variance

# Step 36 - normalize_and_scale_with_gamma_beta
import torch

def normalize_and_scale_with_gamma_beta(x, gamma, beta, eps=1e-5):
    mean, variance = compute_layer_norm_mean_and_variance(x)
    return (x - mean) * torch.rsqrt(variance + eps) * gamma + beta

# Step 37 - apply_residual_add_and_norm
import torch

def apply_residual_add_and_norm(residual_input, sublayer_output, gamma, beta, eps=1e-5):
    return normalize_and_scale_with_gamma_beta(residual_input + sublayer_output, gamma, beta, eps)

# Step 38 - apply_dropout_with_keep_mask
def apply_dropout_with_keep_mask(x, keep_mask, keep_prob):
    return x * keep_mask.to(x.dtype) / keep_prob

# Step 39 - encoder_layer_self_attention_sublayer
def encoder_layer_self_attention_sublayer(x, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    attended = assemble_multi_head_attention_forward(x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask)
    return apply_residual_add_and_norm(x, attended, gamma, beta)

# Step 40 - encoder_layer_feed_forward_sublayer
def encoder_layer_feed_forward_sublayer(x, w1, b1, w2, b2, gamma, beta):
    transformed = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    return apply_residual_add_and_norm(x, transformed, gamma, beta)

# Step 41 - assemble_encoder_layer
def assemble_encoder_layer(x, layer_params, num_heads, src_mask):
    p = layer_params
    x = encoder_layer_self_attention_sublayer(
        x, p['w_q'], p['w_k'], p['w_v'], p['w_o'],
        p['attn_gamma'], p['attn_beta'], num_heads, src_mask)
    return encoder_layer_feed_forward_sublayer(
        x, p['w1'], p['b1'], p['w2'], p['b2'], p['ffn_gamma'], p['ffn_beta'])

# Step 42 - stack_encoder_layers
def stack_encoder_layers(x, encoder_layer_params_list, num_heads, src_mask):
    for params in encoder_layer_params_list:
        x = assemble_encoder_layer(x, params, num_heads, src_mask)
    return x

# Step 43 - decoder_layer_masked_self_attention_sublayer
import torch

def decoder_layer_masked_self_attention_sublayer(y, w_q, w_k, w_v, w_o, gamma, beta, num_heads, tgt_mask):
    attended = assemble_multi_head_attention_forward(y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask)
    return apply_residual_add_and_norm(y, attended, gamma, beta)

# Step 44 - decoder_layer_cross_attention_sublayer
import torch

def decoder_layer_cross_attention_sublayer(y, encoder_output, w_q, w_k, w_v, w_o, gamma, beta, num_heads, src_mask):
    if src_mask is not None:
        if src_mask.ndim == 2:
            src_mask = src_mask[:, None, None, :]
        elif src_mask.ndim == 3:
            src_mask = src_mask[:, None, :, :]
    attended = assemble_multi_head_attention_forward(
        y, encoder_output, encoder_output, w_q, w_k, w_v, w_o, num_heads, src_mask)
    return apply_residual_add_and_norm(y, attended, gamma, beta)

# Step 45 - decoder_layer_feed_forward_sublayer
import torch

def decoder_layer_feed_forward_sublayer(y, w1, b1, w2, b2, gamma, beta):
    transformed = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    return apply_residual_add_and_norm(y, transformed, gamma, beta)

# Step 46 - assemble_decoder_layer
def assemble_decoder_layer(y, encoder_output, layer_params, num_heads, src_mask, tgt_mask):
    p = layer_params
    y = decoder_layer_masked_self_attention_sublayer(
        y, p['w_q_self'], p['w_k_self'], p['w_v_self'], p['w_o_self'],
        p['self_gamma'], p['self_beta'], num_heads, tgt_mask)
    y = decoder_layer_cross_attention_sublayer(
        y, encoder_output, p['w_q_cross'], p['w_k_cross'], p['w_v_cross'], p['w_o_cross'],
        p['cross_gamma'], p['cross_beta'], num_heads, src_mask)
    return decoder_layer_feed_forward_sublayer(
        y, p['w1'], p['b1'], p['w2'], p['b2'], p['ffn_gamma'], p['ffn_beta'])

# Step 47 - stack_decoder_layers
def stack_decoder_layers(y, encoder_output, decoder_layer_params_list, num_heads, src_mask, tgt_mask):
    for params in decoder_layer_params_list:
        y = assemble_decoder_layer(y, encoder_output, params, num_heads, src_mask, tgt_mask)
    return y

# Step 48 - apply_final_output_projection
def apply_final_output_projection(decoder_output, output_projection_weight, output_projection_bias=None):
    return apply_linear_projection(decoder_output, output_projection_weight, output_projection_bias)

# Step 49 - tie_output_projection_to_token_embeddings
import torch

def tie_output_projection_to_token_embeddings(token_embedding_weight):
    return token_embedding_weight.t()

# Step 50 - apply_log_softmax_over_vocab
def apply_log_softmax_over_vocab(logits):
    return logits.log_softmax(dim=-1)

# Step 51 - run_transformer_forward
def run_transformer_forward(src_ids, tgt_ids, model_params, num_heads, pad_id):
    p = model_params
    d = p['src_embedding'].size(1)
    pe = build_sinusoidal_positional_encoding(max(src_ids.size(1), tgt_ids.size(1)), d)
    def embed(ids, table):
        tokens = scale_embeddings_by_sqrt_d_model(table[ids], d)
        return add_positional_encoding_to_embeddings(tokens, pe.to(tokens))
    x = embed(src_ids, p['src_embedding'])
    y = embed(tgt_ids, p['tgt_embedding'])
    src_mask = build_padding_mask(src_ids, pad_id)
    causal = build_causal_mask(tgt_ids.size(1)).to(tgt_ids.device)
    tgt_mask = combine_padding_and_causal_masks(build_padding_mask(tgt_ids, pad_id), causal)
    memory = stack_encoder_layers(x, p['encoder_layers'], num_heads, src_mask)
    decoded = stack_decoder_layers(y, memory, p['decoder_layers'], num_heads, src_mask, tgt_mask)
    logits = apply_final_output_projection(decoded, p['output_projection'])
    return apply_log_softmax_over_vocab(logits)

# Step 52 - init_encoder_layer_parameters
import torch
import math

def init_encoder_layer_parameters(d_model, num_heads, d_ff):
    def weight(rows, cols):
        matrix = torch.empty(rows, cols, dtype=torch.float32)
        return torch.nn.init.xavier_uniform_(matrix).requires_grad_()
    
    def bias(width):
        return torch.zeros(width, dtype=torch.float32, requires_grad=True)
    
    params = {name: weight(d_model, d_model) for name in ('w_q', 'w_k', 'w_v', 'w_o')}
    params.update(w1=weight(d_model, d_ff), b1=bias(d_ff),
                  w2=weight(d_ff, d_model), b2=bias(d_model))
    for prefix in ('attn', 'ffn'):
        params[prefix + '_gamma'] = torch.ones(d_model, dtype=torch.float32, requires_grad=True)
        params[prefix + '_beta'] = bias(d_model)
    return params

# Step 53 - init_decoder_layer_parameters
import torch

def init_decoder_layer_parameters(d_model, num_heads, d_ff):
    def weight(rows, cols):
        matrix = torch.empty(rows, cols, dtype=torch.float32)
        return torch.nn.init.xavier_uniform_(matrix).requires_grad_()
    
    def bias(width):
        return torch.zeros(width, dtype=torch.float32, requires_grad=True)
    
    params = {name: weight(d_model, d_model) for name in ('w_q_self', 'w_k_self', 'w_v_self', 'w_o_self',
                                                            'w_q_cross', 'w_k_cross', 'w_v_cross', 'w_o_cross')}
    params.update(w1=weight(d_model, d_ff), b1=bias(d_ff),
                  w2=weight(d_ff, d_model), b2=bias(d_model))
    for prefix in ('self', 'cross', 'ffn'):
        params[prefix + '_gamma'] = torch.ones(d_model, dtype=torch.float32, requires_grad=True)
        params[prefix + '_beta'] = bias(d_model)
    return params

# Step 54 - init_embedding_and_projection_parameters
import torch

def init_embedding_and_projection_parameters(vocab_size, d_model, tie_weights=True):
    def table():
        weights = torch.randn(vocab_size, d_model, dtype=torch.float32) / d_model**0.5
        return weights.requires_grad_()
    src, tgt = table(), table()
    return {'src_embedding': src, 'tgt_embedding': tgt,
            'output_projection': tgt if tie_weights else table()}

# Step 55 - collect_model_parameters_into_list
import torch

def collect_model_parameters_into_list(encoder_layer_params, decoder_layer_params, embedding_params):
    seen = set()
    params = []
    for group in [*encoder_layer_params, *decoder_layer_params, embedding_params]:
        for value in group.values():
            if isinstance(value, torch.Tensor) and value.requires_grad and id(value) not in seen:
                params.append(value)
                seen.add(id(value))
    return params

# Step 56 - shift_targets_right_with_start_token
def shift_targets_right_with_start_token(target_ids, start_token_id):
    shifted = target_ids.new_full(target_ids.shape, start_token_id)
    shifted[:, 1:] = target_ids[:, :-1]
    return shifted

# Step 57 - compute_noam_learning_rate
def compute_noam_learning_rate(step, d_model, warmup_steps):
    if step == 0:
        return 0.0
    return float(d_model ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5))

# Step 58 - build_uniform_smoothing_distribution
import torch

def build_uniform_smoothing_distribution(shape, vocab_size, epsilon):
    return torch.full(shape, epsilon / (vocab_size - 2), dtype=torch.float32)

# Step 59 - set_confidence_on_gold_tokens
import torch

def set_confidence_on_gold_tokens(smoothed_distribution, gold_token_ids, confidence):
    return smoothed_distribution.scatter(-1, gold_token_ids.unsqueeze(-1), float(confidence))

# Step 60 - zero_pad_column_and_pad_token_rows
import torch

def zero_pad_column_and_pad_token_rows(smoothed_distribution, gold_token_ids, pad_id):
    targets = smoothed_distribution.clone()
    targets[..., pad_id] = 0
    return targets.masked_fill((gold_token_ids == pad_id).unsqueeze(-1), 0)

# Step 61 - compute_label_smoothed_kl_loss
import torch

def compute_label_smoothed_kl_loss(log_probabilities, smoothed_distribution):
    # The exercise scores smoothed cross-entropy, which differs from KL
    # by the target entropy, a constant with respect to the model.
    active = smoothed_distribution > 0
    return (smoothed_distribution[active] * -log_probabilities[active]).sum()

# Step 62 - average_loss_over_non_pad_tokens
import torch

def average_loss_over_non_pad_tokens(total_loss, gold_token_ids, pad_id):
    # A fully padded batch has zero summed loss after pad masking.
    count = (gold_token_ids != pad_id).sum()
    return total_loss / count.clamp_min(1)

# Step 63 - compute_token_accuracy_ignoring_pad
import torch

def compute_token_accuracy_ignoring_pad(log_probabilities, gold_token_ids, pad_id):
    valid = gold_token_ids != pad_id
    correct = log_probabilities.argmax(-1).eq(gold_token_ids) & valid
    return correct.sum().float() / valid.sum().clamp_min(1)

# Step 64 - initialize_adam_optimizer_state
import torch

def initialize_adam_optimizer_state(parameter_list):
    return {'m': [torch.zeros_like(p) for p in parameter_list],
            'v': [torch.zeros_like(p) for p in parameter_list], 't': 0}

# Step 65 - update_adam_first_moment
import torch

def update_adam_first_moment(m_prev, grad, beta1):
    with torch.no_grad():
        return beta1 * m_prev + (1 - beta1) * grad

# Step 66 - update_adam_second_moment
import torch

def update_adam_second_moment(v_prev, grad, beta2):
    with torch.no_grad():
        return beta2 * v_prev + (1 - beta2) * grad.square()

# Step 67 - apply_adam_bias_correction
import torch

def apply_adam_bias_correction(m_t, v_t, beta1, beta2, step):
    with torch.no_grad():
        return m_t / (1 - beta1 ** step), v_t / (1 - beta2 ** step)

# Step 68 - compute_adam_parameter_update
import torch

def compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon):
    with torch.no_grad():
        return learning_rate * m_hat / (v_hat.sqrt() + epsilon)

# Step 69 - apply_adam_step_to_all_parameters
import torch

def apply_adam_step_to_all_parameters(parameter_list, optimizer_state, learning_rate, beta1=0.9, beta2=0.98, epsilon=1e-9):
    state = optimizer_state
    state['t'] += 1
    with torch.no_grad():
        for i, p in enumerate(parameter_list):
            if p.grad is None:
                continue
            m = update_adam_first_moment(state['m'][i], p.grad, beta1)
            v = update_adam_second_moment(state['v'][i], p.grad, beta2)
            state['m'][i], state['v'][i] = m, v
            mh, vh = apply_adam_bias_correction(m, v, beta1, beta2, state['t'])
            p.sub_(compute_adam_parameter_update(mh, vh, learning_rate, epsilon))
    return state

# Step 70 - zero_all_parameter_gradients
import torch

def zero_all_parameter_gradients(parameter_list):
    for parameter in parameter_list:
        parameter.grad = None

# Step 71 - compute_batch_training_loss
def compute_batch_training_loss(src_batch, tgt_batch, model_params, config):
    pad, eps = config['pad_id'], config['smoothing']
    decoder_input = shift_targets_right_with_start_token(tgt_batch, config['start_id'])
    logp = run_transformer_forward(src_batch, decoder_input, model_params, config['num_heads'], pad)
    probs = build_uniform_smoothing_distribution(logp.shape, config['vocab_size'], eps).to(logp)
    probs = set_confidence_on_gold_tokens(probs, tgt_batch, 1.0 - eps)
    probs = zero_pad_column_and_pad_token_rows(probs, tgt_batch, pad)
    total = compute_label_smoothed_kl_loss(logp, probs)
    return average_loss_over_non_pad_tokens(total, tgt_batch, pad)

# Step 72 - run_training_step_with_backprop
import torch

def run_training_step_with_backprop(src_batch, tgt_batch, parameter_list, model_params, optimizer_state, step_number, config):
    zero_all_parameter_gradients(parameter_list)
    loss = compute_batch_training_loss(src_batch, tgt_batch, model_params, config)
    loss.backward()
    lr = compute_noam_learning_rate(step_number, config['d_model'], config['warmup_steps'])
    options = {key: config[key] for key in ('beta1', 'beta2', 'epsilon') if key in config}
    apply_adam_step_to_all_parameters(parameter_list, optimizer_state, lr, **options)
    return float(loss.detach().item())

# Step 73 - run_training_loop_for_steps
def run_training_loop_for_steps(batches, parameter_list, model_params, optimizer_state, num_steps, config):
    history = []
    for i in range(num_steps):
        src, tgt = batches[i % len(batches)]
        loss = run_training_step_with_backprop(
            src, tgt, parameter_list, model_params, optimizer_state, i + 1, config)
        history.append(loss)
    return history

# Step 74 - pick_next_token_by_argmax
import torch

def pick_next_token_by_argmax(final_step_logits):
    return final_step_logits.argmax(dim=-1)

# Step 75 - compute_length_penalty
def compute_length_penalty(sequence_length, alpha):
    return float(((5.0 + sequence_length) / 6.0) ** alpha)

# Step 76 - compute_candidate_scores
import torch

def compute_candidate_scores(beam_scores, next_token_log_probs):
    return beam_scores[:, None] + next_token_log_probs

# Step 77 - select_top_k_candidates
import torch

def select_top_k_candidates(candidate_scores, k):
    scores, flat = torch.topk(candidate_scores.flatten(), k)
    vocab_size = candidate_scores.size(-1)
    return {'beam_indices': flat // vocab_size, 'token_ids': flat % vocab_size, 'scores': scores}

# Step 78 - append_tokens_to_beam_sequences
import torch

def append_tokens_to_beam_sequences(beam_sequences, beam_indices, token_ids):
    parents = beam_sequences.index_select(0, beam_indices)
    return torch.cat((parents, token_ids[:, None]), dim=1)

# Step 79 - mark_finished_beams
import torch

def mark_finished_beams(token_ids, finished_flags, end_token_id):
    return finished_flags | (token_ids == end_token_id)

# Step 80 - select_best_finished_beam
def select_best_finished_beam(finished_sequences, finished_scores, alpha):
    scores = [float(score) / compute_length_penalty(len(seq), alpha)
              for seq, score in zip(finished_sequences, finished_scores)]
    best = max(range(len(scores)), key=scores.__getitem__)
    return {'sequence': finished_sequences[best], 'score': scores[best]}

