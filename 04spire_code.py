import re
import tensorflow as tf
import json
import pdb
import sys
from collections import OrderedDict

from models.model_ops import *
from models.bert_modeling import *

def row_dense(inputs, num_columns, output_dim, scope, use_bias=True):
    input_dim = inputs.get_shape().as_list()[-1]
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        kernel = tf.get_variable("kernel", shape=[num_columns, input_dim, output_dim], initializer=tf.glorot_uniform_initializer())
        inputs_t = tf.transpose(inputs, [1, 0, 2])
        outputs_t = tf.matmul(inputs_t, kernel) # (C, N, Dout)
        if use_bias:
            bias = tf.get_variable("bias", shape=[num_columns, output_dim], initializer=tf.zeros_initializer())
            outputs_t += tf.expand_dims(bias, axis=1)
        return tf.transpose(outputs_t, [1, 0, 2]) # (N, C, Dout)

def col_dense(inputs, num_columns, output_dim, scope, use_bias=True):
    input_dim = inputs.get_shape().as_list()[-1]
    local_batch_size = tf.shape(inputs)[0]
    local_seq_len = tf.shape(inputs)[2]
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        kernel = tf.get_variable("kernel", shape=[num_columns, input_dim, output_dim], initializer=tf.glorot_uniform_initializer())
        inputs_t = tf.transpose(inputs, [1, 0, 2, 3])
        inputs_t = tf.reshape(inputs_t, [num_columns, -1, input_dim])
        outputs_t = tf.matmul(inputs_t, kernel) # (C, B*N, Dout)
        if use_bias:
            bias = tf.get_variable("bias", shape=[num_columns, output_dim], initializer=tf.zeros_initializer())
            outputs_t += tf.expand_dims(bias, axis=1)
        outputs_t = tf.reshape(outputs_t, [num_columns, local_batch_size, local_seq_len, output_dim])
        return tf.transpose(outputs_t, [1, 0, 2, 3]) # (B, C, N, Dout)

def get_raw_seq_feature(config, total_feature_dict, is_training=True):
    # 1. Tokenization
    total_feature_dict, all_mask, all_types, live_mask, photo_mask, global_order = tokenization(config, total_feature_dict, is_training=is_training)
    total_feature_dict, cand_carrier_type = pdrm(config, total_feature_dict, is_training=is_training)  
    total_feature_dict = generate_query_token(total_feature_dict, is_training=is_training)  

    # 2. Block
    # 2-1. Row attn
    total_feature_dict = row_attn(config, live_mask, photo_mask, total_feature_dict, is_training=is_training)
    # 2-2. Time/Pos Emb
    total_feature_dict = add_time_position_embedding(live_mask, photo_mask, total_feature_dict)
    # 2-3. Col attn
    total_feature_dict, all_mask, all_types = col_attn(config, all_mask, all_types, global_order, total_feature_dict, is_training=is_training)
    # 2-4. Query attn
    total_feature_dict = query_cross_attn(config, all_mask, all_types, total_feature_dict, cand_carrier_type, is_training=is_training)
    # 2-5. Token Enhancing
    total_feature_dict = token_enhancing(config, total_feature_dict, is_training=is_training)

    # 3. Final Rep
    with tf.variable_scope('Final_Rep', reuse=tf.AUTO_REUSE):
        projected_tokens = row_dense(inputs=total_feature_dict["enhanced_tokens"], num_columns=14, output_dim=64, use_bias=True, scope='final_token_proj')  # (B, 14, 64)
        pooled = tf.reduce_mean(projected_tokens, axis=1, name='mean_pool')  # (B, 64)
        raw_seq_emb = KaiLayerNorm(pooled, begin_norm_axis=-1, begin_params_axis=-1, scope='Output_LayerNorm')  # (B, 64)
    total_feature_dict["raw_seq_emb"] = raw_seq_emb
    return total_feature_dict

def tokenization(config, total_feature_dict, is_training=True):
    # 1. Sequence parameters
    live_max_len = 100
    photo_max_len = 100
    total_len = live_max_len + photo_max_len

    num_tokens, token_dim = 6, 16

    # 2. Token generation: (B, max_len, 6, 16); keep the two sequences separate for now
    with tf.variable_scope('Tokenization', reuse=tf.AUTO_REUSE):
        # 2-1. Generate shared tokens
        def create_common_tokens(author_id, goods_id, cate1, cate2, cate3, lag):
            # Token 1: author
            author_hidden = tf.layers.dense(author_id, 32, activation=tf.nn.relu, name='shared_author_fc1')
            token_1 = tf.layers.dense(author_hidden, 16, activation=None, name='shared_author_fc2')
            # Token 2: goods
            goods_hidden = tf.layers.dense(goods_id, 32, activation=tf.nn.relu, name='shared_goods_fc1')
            token_2 = tf.layers.dense(goods_hidden, 16, activation=None, name='shared_goods_fc2')
            # Token 3: cate
            cate_concat = tf.concat([cate1, cate2, cate3], axis=-1)
            cate_hidden = tf.layers.dense(cate_concat, 48, activation=tf.nn.relu, name='shared_cate_fc1')
            token_3 = tf.layers.dense(cate_hidden, 16, activation=None, name='shared_cate_fc2')
            # Time embedding
            time_hidden = tf.layers.dense(lag, 16, activation=tf.nn.relu, name='shared_time_fc1')
            time_emb = tf.layers.dense(time_hidden, token_dim, activation=None, name='shared_time_fc2')
            return token_1, token_2, token_3, time_emb
        
        # 2-2. Live-stream sequence
        live_token_1, live_token_2, live_token_3, live_time_emb = create_common_tokens(
            total_feature_dict['raw_live_author_id'],
            total_feature_dict['raw_live_goods_id'],
            total_feature_dict['raw_live_cate1'],
            total_feature_dict['raw_live_cate2'],
            total_feature_dict['raw_live_cate3'],
            total_feature_dict['raw_live_lag_list']
        )
        
        with tf.variable_scope('live_private'):
            live_label = total_feature_dict['raw_live_label']
            live_live_id = total_feature_dict['raw_live_live_id']
            live_cluster = total_feature_dict['raw_live_cluster_id']
            live_play = total_feature_dict['raw_live_play_time']
            live_auto_play = total_feature_dict['raw_live_auto_play_time']
            
            live_token_4 = tf.layers.dense(tf.layers.dense(live_label, 16, activation=tf.nn.relu, name='label_fc1'), 16, activation=None, name='label_fc2')
            live_token_5 = tf.layers.dense(tf.layers.dense(tf.concat([live_live_id, live_cluster], axis=-1), 16, activation=tf.nn.relu, name='id_fc1'), 16, activation=None, name='id_fc2')
            live_token_6 = tf.layers.dense(tf.layers.dense(tf.concat([live_play, live_auto_play], axis=-1), 8, activation=tf.nn.relu, name='play_fc1'), 16, activation=None, name='play_fc2')
        
        live_tokens = tf.stack([live_token_1, live_token_2, live_token_3, live_token_4, live_token_5, live_token_6], axis=2) # Each token has shape (B, len, 16) -> (B, len, 6, 16)
        
        # 2-3. Short-video sequence tokens
        photo_token_1, photo_token_2, photo_token_3, photo_time_emb = create_common_tokens(
            total_feature_dict['raw_photo_author_id'],
            total_feature_dict['raw_photo_goods_id'],
            total_feature_dict['raw_photo_cate1'],
            total_feature_dict['raw_photo_cate2'],
            total_feature_dict['raw_photo_cate3'],
            total_feature_dict['raw_photo_lag_list']
        )
        
        with tf.variable_scope('photo_private'):
            photo_label = total_feature_dict['raw_photo_label']
            photo_photo_id = total_feature_dict['raw_photo_photo_id']
            photo_spu = total_feature_dict['raw_photo_spu_id']
            photo_channel = total_feature_dict['raw_photo_channel']
            photo_play = total_feature_dict['raw_photo_play_time']
            photo_duration = total_feature_dict['raw_photo_duration']
            
            photo_token_4 = tf.layers.dense(tf.layers.dense(photo_label, 16, activation=tf.nn.relu, name='label_fc1'), 16, activation=None, name='label_fc2')
            photo_token_5 = tf.layers.dense(tf.layers.dense(tf.concat([photo_photo_id, photo_spu, photo_channel], axis=-1), 16, activation=tf.nn.relu, name='id_fc1'), 16, activation=None, name='id_fc2')
            photo_token_6 = tf.layers.dense(tf.layers.dense(tf.concat([photo_play, photo_duration], axis=-1), 8, activation=tf.nn.relu, name='play_fc1'), 16, activation=None, name='play_fc2')
        
        photo_tokens = tf.stack([photo_token_1, photo_token_2, photo_token_3, photo_token_4, photo_token_5, photo_token_6], axis=2) # Each token has shape (B, len, 16) -> (B, len, 6, 16)

    # 3. Indices sorted by timestamp in descending order
    if not is_training:
        live_ts = config.get_extra_param("raw_live_timestamp_float_list", size=live_max_len, reversed=False, default_value=0.0, compress_group='USER')
        photo_ts = config.get_extra_param("raw_photo_timestamp_float_list", size=photo_max_len, reversed=False, default_value=0.0, compress_group='USER')
    else:
        live_ts = config.get_extra_param("raw_live_timestamp_float_list", size=live_max_len, reversed=False, default_value=0.0)
        photo_ts = config.get_extra_param("raw_photo_timestamp_float_list", size=photo_max_len, reversed=False, default_value=0.0)

    live_mask = tf.greater(live_ts, 0.0)
    photo_mask = tf.greater(photo_ts, 0.0)
    batch_size = tf.shape(live_tokens)[0]

    # 4. Global rank
    all_selected_ts = tf.concat([live_ts, photo_ts], axis=1)  # (B, total_len); physical order is fixed as [live, photo]
    _, global_order = tf.nn.top_k(all_selected_ts, k=total_len, sorted=True)
    # Invert global_order (rank -> original position) to obtain global_rank (original position -> rank)
    rank_batch_indices = tf.tile(tf.expand_dims(tf.range(batch_size), 1), [1, total_len])
    rank_values = tf.tile(tf.expand_dims(tf.range(total_len), 0), [batch_size, 1])
    rank_scatter_indices = tf.stack([rank_batch_indices, global_order], axis=2)
    global_rank = tf.scatter_nd(
        tf.reshape(rank_scatter_indices, [-1, 2]),
        tf.reshape(rank_values, [-1]),
        tf.stack([batch_size, tf.constant(total_len, dtype=tf.int32)])
    )  # (B, total_len); 0 denotes the most recent behavior globally
    live_global_rank = global_rank[:, :live_max_len]
    photo_global_rank = global_rank[:, live_max_len:]

    # 5. Add the time and global position embeddings to all 6 tokens of each behavior
    with tf.variable_scope('Time_Position_Embedding', reuse=tf.AUTO_REUSE):
        position_table = tf.get_variable('global_position_embedding', shape=[total_len, token_dim], initializer=tf.glorot_uniform_initializer())
        live_position_emb = tf.nn.embedding_lookup(position_table, live_global_rank)
        photo_position_emb = tf.nn.embedding_lookup(position_table, photo_global_rank)

        total_feature_dict["live_time_pos_emb"] = live_position_emb + live_time_emb
        total_feature_dict["photo_time_pos_emb"] = photo_position_emb + photo_time_emb

    # 6. Store the sequences separately; concatenation only provides a unified KV/downstream interface, not global chronological order
    all_tokens = tf.concat([live_tokens, photo_tokens], axis=1)  # (B, total_len, 6, 16)
    all_mask = tf.concat([live_mask, photo_mask], axis=1)           # (B, total_len)
    live_types = tf.zeros([batch_size, live_max_len], dtype=tf.int32)
    photo_types = tf.ones([batch_size, photo_max_len], dtype=tf.int32)
    all_types = tf.concat([live_types, photo_types], axis=1)        # (B, total_len)

    total_feature_dict['live_tokens'] = live_tokens
    total_feature_dict['photo_tokens'] = photo_tokens

    # 7. seq_features: mean-pool token 1 (idx=0) and token 2 (idx=1)
    mask_f = tf.cast(all_mask, tf.float32)
    mask_exp = tf.expand_dims(mask_f, axis=-1)
    valid_cnt = tf.maximum(tf.reduce_sum(mask_f, axis=1, keepdims=True), 1.0)
    token1_mean = tf.reduce_sum(all_tokens[:, :, 0, :] * mask_exp, axis=1) / valid_cnt
    token2_mean = tf.reduce_sum(all_tokens[:, :, 1, :] * mask_exp, axis=1) / valid_cnt
    total_feature_dict['seq_features'] = tf.concat([token1_mean, token2_mean], axis=-1) # (B, 32)

    # 8. Monitoring metrics
    if is_training:
        live_valid_f = tf.cast(live_mask, tf.float32)
        photo_valid_f = tf.cast(photo_mask, tf.float32)
        live_kept_len = tf.reduce_sum(live_valid_f, axis=1)
        photo_kept_len = tf.reduce_sum(photo_valid_f, axis=1)
        valid_total = tf.maximum(tf.reduce_sum(live_valid_f) + tf.reduce_sum(photo_valid_f), 1.0)

        tf.summary.scalar('raw_seq/data/mean_valid_len', tf.reduce_mean(live_kept_len + photo_kept_len))
        tf.summary.scalar('raw_seq/data/mean_live_valid_len', tf.reduce_mean(live_kept_len))
        tf.summary.scalar('raw_seq/data/mean_photo_valid_len', tf.reduce_mean(photo_kept_len))
        tf.summary.scalar('raw_seq/data/live_ratio', tf.reduce_sum(live_valid_f) / valid_total)
        tf.summary.scalar('raw_seq/data/photo_ratio', tf.reduce_sum(photo_valid_f) / valid_total)

    return total_feature_dict, all_mask, all_types, live_mask, photo_mask, global_order

def pdrm(config, total_feature_dict, is_training=True):
    # 1. Generate user domain features
    with tf.variable_scope('User_Preference_Features', reuse=tf.AUTO_REUSE):
        # 1-1. Load each group of user features
        # User activity
        u_active_feats = [
            total_feature_dict['u_valid_active_day_cnt_7d_d'],    # (B, 4)
            total_feature_dict['u_valid_active_day_cnt_30d_d'],   # (B, 4)
        ]
        # E-commerce content preferences
        u_preference_feats = [
            total_feature_dict['raw_live_u_play_7d'],             # (B, 4)
            total_feature_dict['raw_live_u_play_30d'],            # (B, 4)
            total_feature_dict['raw_live_u_play_dur_7d'],         # (B, 4)
            total_feature_dict['raw_live_u_play_dur_30d'],        # (B, 4)
            total_feature_dict['raw_photo_u_play_7d'],            # (B, 4)
            total_feature_dict['raw_photo_u_play_30d'],           # (B, 4)
            total_feature_dict['raw_photo_u_play_dur_7d'],        # (B, 4)
            total_feature_dict['raw_photo_u_play_dur_30d'],       # (B, 4)
        ]
        # Conversion
        u_conversion_feats = [
            total_feature_dict['u_last_30d_click_item_cnt_d'],    # (B, 4)
            total_feature_dict['u_last_30d_create_order_cnt_d'],  # (B, 4)
            total_feature_dict['u_last_30d_pay_order_cnt_d'],     # (B, 4)
            total_feature_dict['u_last_30d_item_cvr_d'],          # (B, 4)
            total_feature_dict['u_last_30d_pay_order_avg_amt_d'], # (B, 4)
        ]

        # 1-2. Group-wise compression
        # User activity: (B, 2*4=8) -> (B, 8)
        u_active_concat = tf.concat(u_active_feats, axis=-1)
        u_active_h = tf.layers.dense(u_active_concat, 8, activation=tf.nn.relu, name='u_active_fc1')
        u_active_emb = tf.layers.dense(u_active_h, 8, activation=None, name='u_active_fc2') # (B, 8)

        # E-commerce content preferences: (B, 8*4=32) -> (B, 16)
        u_pref_concat = tf.concat(u_preference_feats, axis=-1) # (B, 32)
        u_pref_h = tf.layers.dense(u_pref_concat, 32, activation=tf.nn.relu, name='u_pref_fc1')
        u_pref_emb = tf.layers.dense(u_pref_h, 16, activation=None, name='u_pref_fc2') # (B, 16)

        # Conversion: (B, 5*4=20) -> (B, 8)
        u_conv_concat = tf.concat(u_conversion_feats, axis=-1) # (B, 20)
        u_conv_h = tf.layers.dense(u_conv_concat, 16, activation=tf.nn.relu, name='u_conv_fc1')
        u_conv_emb = tf.layers.dense(u_conv_h, 8, activation=None, name='u_conv_fc2')       # (B, 8)

        # 1-3. Fusion: concatenate the three embedding groups and apply an MLP -> (B, 16) as the final user representation u
        u_concat = tf.concat([total_feature_dict["user_id"], u_active_emb, u_pref_emb, u_conv_emb], axis=-1) # (B, 64)
        u_h = tf.layers.dense(u_concat, 32, activation=tf.nn.relu, name='u_fusion_fc1')
        u = tf.layers.dense(u_h, 16, activation=None, name='u_fusion_fc2') # (B, 16)
        total_feature_dict['user_features'] = u
        batch_size = tf.shape(u)[0]
    
    # 2. Learn static sequence-type embeddings for live-stream and short-video.
    # No personalized weight-generation module is required by SPIRE.
    type_emb_dim = 16
    with tf.variable_scope('Sequence_Type_Embedding', reuse=tf.AUTO_REUSE):
        type_table = tf.get_variable('seq_type_emb', shape=[2, type_emb_dim],
                                     initializer=tf.glorot_uniform_initializer())
        seq_type_table = tf.tile(tf.expand_dims(type_table, 0), [batch_size, 1, 1])

    # 3. Candidate scenario embedding: (B, 16), 0=live, 1=photo
    is_photo = config.get_extra_param("is_photo", size=1, reversed=False, default_value=0.0)
    cand_carrier_type = tf.cast(is_photo, tf.int32) # (B, 1)
    cand_carrier_type = tf.reshape(cand_carrier_type, [-1])
    batch_idx = tf.range(batch_size) # (B,)
    gather_idx = tf.stack([batch_idx, cand_carrier_type], axis=1)  # (B, 2)
    cand_type_emb = tf.gather_nd(seq_type_table, gather_idx)   # (B, 16)

    total_feature_dict["cand_type_emb"] = cand_type_emb
    total_feature_dict["seq_type_table"] = seq_type_table
    
    return total_feature_dict, cand_carrier_type

def row_attn(config, live_mask, photo_mask, total_feature_dict, is_training=True):
    # 1. Parameter settings
    num_tokens, token_dim, num_heads = 6, 16, 2
    d_head = token_dim // num_heads
    assert token_dim % num_heads == 0

    # 2. Helper functions
    def split_heads(x):
        """
        (N, T, D) -> (N, T, H, d) -> (N, H, T, d)
        """
        n = tf.shape(x)[0]
        x = tf.reshape(x, [n, num_tokens, num_heads, d_head])
        x = tf.transpose(x, [0, 2, 1, 3])
        return x
    
    def merge_heads(x):
        """
        (N, H, T, d) -> (N, T, H, d) -> (N, T, D)
        """
        n = tf.shape(x)[0]
        x = tf.transpose(x, [0, 2, 1, 3])
        x = tf.reshape(x, [n, num_tokens, token_dim])
        return x


    # 3. MHA
    def row_attn_impl(tokens, token_mask, scope):
        tokens_shape = tf.shape(tokens)
        batch_size, seq_len = tokens_shape[0], tokens_shape[1]
        with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
            # 3-1. Multi-head QKV projection + LayerNorm
            x = tf.reshape(tokens, [-1, num_tokens, token_dim]) # (B*L, 6, 16)
            x_norm = KaiLayerNorm(x, begin_norm_axis=-1, begin_params_axis=-1, scope='Input_LayerNorm')

            QKV = row_dense(inputs=x_norm, num_columns=num_tokens, output_dim=3 * token_dim, use_bias=True, scope='QKV')
            Q, K, V = tf.split(QKV, num_or_size_splits=3, axis=-1)

            Q_ = split_heads(Q)
            K_ = split_heads(K)
            V_ = split_heads(V)

            # 3-2. Scaled dot-product attention scores
            attn_scores = tf.matmul(Q_, K_, transpose_b=True) * (d_head ** -0.5) # (B*L, H, 6, 6)
            # Eq. (8): shared -> private information flow only.
            # Rows are queries and columns are keys.
            row_mask = tf.constant(
                [[0.0] * 3 + [-1e9] * 3] * 3 + [[0.0] * 6] * 3,
                dtype=attn_scores.dtype)
            attn_scores = attn_scores + row_mask
            attn = tf.nn.softmax(attn_scores, axis=-1)

            # 3-3. Merge attention heads and project the output
            out = merge_heads(tf.matmul(attn, V_))  # (B*L, 6, 16)
            out = row_dense(inputs=out, num_columns=num_tokens, output_dim=token_dim, use_bias=False, scope='O')
            out = out + x # residual (B*L, 6, 16)

            # 3-4. Masking: zero out outputs at padding positions (mask=False)
            out = tf.reshape(out, [batch_size, seq_len, num_tokens, token_dim])
            mask = tf.cast(tf.reshape(token_mask, [batch_size, seq_len, 1, 1]), out.dtype)
            return out * mask
    
    # 4. Apply row-wise attention
    live_tokens = row_attn_impl(total_feature_dict['live_tokens'], live_mask, scope='Row_wise_Token_Attention_Live')
    photo_tokens = row_attn_impl(total_feature_dict['photo_tokens'], photo_mask, scope='Row_wise_Token_Attention_Photo')
    total_feature_dict['live_tokens'] = live_tokens
    total_feature_dict['photo_tokens'] = photo_tokens
    return total_feature_dict

def add_time_position_embedding(live_mask, photo_mask, total_feature_dict):
    # 0. Inputs
    live_tokens = total_feature_dict["live_tokens"]
    photo_tokens = total_feature_dict["photo_tokens"]

    live_time_pos_emb = total_feature_dict["live_time_pos_emb"]
    photo_time_pos_emb = total_feature_dict["photo_time_pos_emb"]

    batch_size = tf.shape(live_tokens)[0]
    live_len = tf.shape(live_tokens)[1]
    photo_len = tf.shape(photo_tokens)[1]

    # 1. Add relative embeddings
    live_tokens = live_tokens + tf.expand_dims(live_time_pos_emb, axis=2)  # (B,100,6,16)
    photo_tokens = photo_tokens + tf.expand_dims(photo_time_pos_emb, axis=2)

    # 2. mask
    live_mask_4d = tf.cast(tf.reshape(live_mask, [batch_size, live_len, 1, 1]), live_tokens.dtype)
    photo_mask_4d = tf.cast( tf.reshape(photo_mask, [batch_size, photo_len, 1, 1]), photo_tokens.dtype)
    live_tokens = live_tokens * live_mask_4d
    photo_tokens = photo_tokens * photo_mask_4d

    total_feature_dict['live_tokens'] = live_tokens
    total_feature_dict['photo_tokens'] = photo_tokens
    total_feature_dict["tokens"] = tf.concat([live_tokens, photo_tokens], axis=1)
    return total_feature_dict
    
def col_attn(config, all_mask, all_types, global_order, total_feature_dict, is_training=True):
    # 0. Inputs
    kv_tokens = total_feature_dict['tokens']  # (B, 200, 6, 16)

    shape = tf.shape(kv_tokens)
    batch_size, seq_len = shape[0], shape[1]
    token_mask = all_mask # (B, 200)
    kv_types = all_types

    # 1. Parameter settings
    num_tokens, num_shared, num_private, token_dim = 6, 3, 3, 16 # Tokens 1-3: shared; tokens 4-6: private
    num_heads = 2 # Number of attention heads
    d_head = token_dim // num_heads
    total_q_len = 100 # Number of query behaviors

    # 2. Query tokens
    # global_order is ranked by descending timestamp. Select the first 50
    # positions of each sequence, retaining padding masks for short histories.
    order_batch = tf.tile(tf.expand_dims(tf.range(batch_size), 1), [1, seq_len])
    ordered_types = tf.gather_nd(kv_types, tf.stack([order_batch, global_order], axis=-1))
    ranks = tf.tile(tf.expand_dims(tf.range(seq_len), 0), [batch_size, 1])
    query_parts = []
    for seq_type in range(2):
        priority = tf.where(tf.equal(ordered_types, seq_type),
                            seq_len - ranks, tf.zeros_like(ranks))
        _, top_positions = tf.nn.top_k(priority, k=total_q_len // 2, sorted=True)
        query_batch = tf.tile(tf.expand_dims(tf.range(batch_size), 1),
                              [1, total_q_len // 2])
        query_parts.append(tf.gather_nd(global_order,
                           tf.stack([query_batch, top_positions], axis=-1)))
    query_indices = tf.concat(query_parts, axis=1)  # (B, 100)
    batch_indices = tf.tile(tf.expand_dims(tf.range(batch_size), axis=1), [1, total_q_len])
    gather_indices = tf.stack([batch_indices, query_indices], axis=-1)

    query_tokens = tf.gather_nd(kv_tokens, gather_indices)
    q_types = tf.gather_nd(kv_types, gather_indices)
    out_mask = tf.gather_nd(token_mask, gather_indices)

    if is_training:
        query_len = tf.reduce_sum(tf.cast(out_mask, tf.float32), axis=1)  # (B,)
        tf.summary.scalar(
            'raw_seq/col_attn/mean_query_len',
            tf.reduce_mean(query_len)
        )

    # 3. Helper functions
    def split_heads(x, num_columns):
        """
        x: (B, C, N, D) -> (B, C, H, N, d_head)
        """
        x_len = tf.shape(x)[2]
        x = tf.reshape(x, [batch_size, num_columns, x_len, num_heads, d_head])
        x = tf.transpose(x, [0, 1, 3, 2, 4])
        return x

    def merge_heads(x, num_columns):
        """
        x: (B, C, H, N, d_head) -> (B, C, N, D)
        """
        x_len = tf.shape(x)[3]
        x = tf.transpose(x, [0, 1, 3, 2, 4])
        x = tf.reshape(x, [batch_size, num_columns, x_len, token_dim])
        return x

    with tf.variable_scope("Col_wise_Token_Attention", reuse=tf.AUTO_REUSE):
        # 4. Pre-normalization + multi-head projections
        kv_tokens_norm = KaiLayerNorm(kv_tokens, begin_norm_axis=-1, begin_params_axis=-1, scope="Input_LayerNorm") # (B, L, 6, 16)
        query_tokens_norm = tf.gather_nd(kv_tokens_norm, gather_indices) # (B, Q, 6, 16)

        q_x = tf.transpose(query_tokens, [0, 2, 1, 3])

        x_norm = tf.transpose(kv_tokens_norm, [0, 2, 1, 3]) # (B, 6, L, 16)
        q_norm = tf.transpose(query_tokens_norm, [0, 2, 1, 3]) # (B, 6, Q, 16)

        q_all = col_dense(inputs=q_norm, num_columns=num_tokens, output_dim=token_dim, scope='Q_all')  # (B, 6, Q, 16)
        kv_all = col_dense(inputs=x_norm, num_columns=num_tokens, output_dim=2 * token_dim, scope='KV_all')  # (B, 6, L, 32)
        k_all, v_all = tf.split(kv_all, num_or_size_splits=2, axis=-1) # k_all/v_all: (B, 6, L, 16)

        # 5. Shared tokens attn
        # 5-1. Extract shared tokens
        q_shared = q_all[:, :num_shared]
        k_shared = k_all[:, :num_shared]
        v_shared = v_all[:, :num_shared]
        q_shared = split_heads(q_shared, num_shared) # (B, 3, H, Q, d)
        k_shared = split_heads(k_shared, num_shared)  # (B, 3, H, L, d)
        v_shared = split_heads(v_shared, num_shared)  # (B, 3, H, L, d)
        # 5-2. attn scores
        shared_scores = tf.matmul(q_shared, k_shared, transpose_b=True) * (d_head ** -0.5) # (B, 3, H, Q, L)
        key_mask_s = tf.cast(token_mask, shared_scores.dtype)
        key_mask_s = tf.reshape(key_mask_s, [batch_size, 1, 1, 1, seq_len])
        shared_scores = shared_scores + (1.0 - key_mask_s) * (-1e9)
        shared_attn = tf.nn.softmax(shared_scores, axis=-1) * key_mask_s # (B, 3, H, Q, L)
        # 5-3. context
        shared_out = tf.matmul(shared_attn, v_shared)  # (B, 3, H, Q, d_head)
        shared_out = merge_heads(shared_out, num_shared) # (B, 3, Q, 16)

        # 6. Private tokens attn
        # 6-1. Extract private tokens
        q_private = q_all[:, num_shared:]
        k_private = k_all[:, num_shared:]
        v_private = v_all[:, num_shared:]
        q_private = split_heads(q_private, num_private)  # (B, 3, H, Q, d)
        k_private = split_heads(k_private, num_private)  # (B, 3, H, L, d)
        v_private = split_heads(v_private, num_private)  # (B, 3, H, L, d)
        # 6-2. attn scores
        priv_scores = tf.matmul(q_private, k_private, transpose_b=True) * (d_head ** -0.5) # (B, 3, H, Q, L)
        # 6-3. mask
        same_type_mask = tf.equal(tf.expand_dims(q_types, axis=2), tf.expand_dims(kv_types, axis=1)) # (B, Q, L), bool
        key_valid_mask = tf.expand_dims(token_mask, axis=1)  # (B, 1, L), bool                                   
        combined_mask_bool = tf.logical_and(same_type_mask, key_valid_mask) # (B, Q, L), bool
        combined_mask = tf.cast(combined_mask_bool, priv_scores.dtype)
        combined_mask = tf.reshape(combined_mask, [batch_size, 1, 1, total_q_len, seq_len]) # (B, 1, 1, Q, L)                                         
        priv_scores = priv_scores + (1.0 - combined_mask) * (-1e9)
        # 6-4. scores
        priv_attn = tf.nn.softmax(priv_scores, axis=-1) * combined_mask # (B, 3, H, Q, L)
        # 6-5. context
        priv_out = tf.matmul(priv_attn, v_private)  # (B, 3, H, Q, d_head)
        priv_out = merge_heads(priv_out, num_private) # (B, 3, Q, 16)

        # 7. Output
        context_all = tf.concat([shared_out, priv_out], axis=1) # (B, 6, Q, 16)
        out = col_dense(inputs=context_all, num_columns=num_tokens, output_dim=token_dim, use_bias=False, scope='O_all')
        out = out + q_x
        out = tf.transpose(out, [0, 2, 1, 3]) # (B, Q, 6, 16)

        # 8. Zero out invalid query positions
        query_mask = tf.cast(tf.reshape(out_mask, [batch_size, total_q_len, 1, 1]), out.dtype)
        out = out * query_mask
    total_feature_dict["tokens"] = out
    return total_feature_dict, out_mask, q_types

def generate_query_token(total_feature_dict, is_training=True):
    # 1. Generate shared tokens
    author_id = total_feature_dict['author_id'] # (B, 32)
    goods_id  = total_feature_dict['goods_id'] # (B, 32)
    cate1 = total_feature_dict['category_level_1_id'] # (B, 8)
    cate2 = total_feature_dict['category_level_2_id'] # (B, 8)
    cate3 = total_feature_dict['category_level_3_id'] # (B, 8)
    content_id = total_feature_dict['content_id'] # (B, 8)

    with tf.variable_scope('Tokenization', reuse=tf.AUTO_REUSE):
        # Token 1: author
        author_hidden = tf.layers.dense(author_id, 32, activation=tf.nn.relu, name='shared_author_fc1')
        token_1 = tf.layers.dense(author_hidden, 16, activation=None, name='shared_author_fc2')
        # Token 2: goods
        goods_hidden = tf.layers.dense(goods_id, 32, activation=tf.nn.relu, name='shared_goods_fc1')
        token_2 = tf.layers.dense(goods_hidden, 16, activation=None, name='shared_goods_fc2')
        # Token 3: cate
        cate_concat = tf.concat([cate1, cate2, cate3], axis=-1)
        cate_concat = tf.layers.dense(cate_concat, 48, activation=tf.nn.relu, name='cand_cate_proj')  # (B, 48)
        cate_hidden = tf.layers.dense(cate_concat, 48, activation=tf.nn.relu, name='shared_cate_fc1')
        token_3 = tf.layers.dense(cate_hidden, 16, activation=None, name='shared_cate_fc2')
    shared_tokens = tf.stack([token_1, token_2, token_3], axis=1)  # (B, 3, 16)

    # 2. Generate a separate set of query tokens for each history sequence.
    seq_features = total_feature_dict['seq_features']
    seq_type_table = total_feature_dict['seq_type_table']  # (B, 2, 16)
    cand_type_emb = total_feature_dict['cand_type_emb']    # (B, 16)
    user_features = total_feature_dict['user_features']   # (B, 16)
    query_list = []
    with tf.variable_scope('generate_query_token', reuse=tf.AUTO_REUSE):
        for k, seq_name in enumerate(['live', 'photo']):
            with tf.variable_scope(seq_name, reuse=tf.AUTO_REUSE):
                seq_emb = seq_type_table[:, k, :]
                query_context = tf.concat([seq_emb, cand_type_emb, user_features],
                                          axis=-1)
                # Preserve the shared semantic base and add sequence context.
                shared_delta = tf.layers.dense(query_context, 3 * 16,
                                               activation=None, name='shared_context')
                q_shared = shared_tokens + tf.reshape(shared_delta, [-1, 3, 16])

                cand_feat = tf.concat([author_id, goods_id, token_3, content_id,
                                       seq_features, query_context], axis=-1)
                h = tf.layers.dense(cand_feat, 128, activation=tf.nn.relu, name='fc1')
                h = tf.layers.dense(h, 3 * 16, activation=None, name='fc2')
                q_private = tf.reshape(h, [-1, 3, 16])
                query_list.append(tf.concat([q_shared, q_private], axis=1))

    total_feature_dict["query_tokens"] = tf.stack(query_list, axis=1)  # (B, 2, 6, 16)

    # Two non-sequential tokens: target scenario and user preference statistics.
    total_feature_dict["non_seq_tokens"] = tf.stack(
        [cand_type_emb, user_features], axis=1)  # (B, 2, 16)
    return total_feature_dict


def spire_rms_norm(x, scope, epsilon=1e-6):
    """RMSNorm used by the Target Attention and Token Enhancing modules."""
    dim = x.get_shape().as_list()[-1]
    with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
        scale = tf.get_variable('scale', shape=[dim], dtype=x.dtype.base_dtype,
                                initializer=tf.ones_initializer())
        x_fp32 = tf.cast(x, tf.float32)
        normalized = x_fp32 * tf.rsqrt(tf.reduce_mean(
            tf.square(x_fp32), axis=-1, keepdims=True) + epsilon)
        return tf.cast(normalized, x.dtype) * scale


def query_cross_attn(config, all_mask, all_types, total_feature_dict,
                     cand_carrier_type, is_training=True):
    # Eq. (12)-(15): sequence-specific Target Attention.
    # cand_carrier_type remains in the signature for compatibility.
    hist_tokens = total_feature_dict["tokens"]       # (B, L, 6, 16)
    query_tokens = total_feature_dict["query_tokens"] # (B, 2, 6, 16)
    batch_size = tf.shape(hist_tokens)[0]
    seq_len = tf.shape(hist_tokens)[1]
    num_sequences, num_tokens, num_shared, token_dim = 2, 6, 3, 16
    num_private, ffn_hidden, num_heads = 3, 64, 2
    d_head = token_dim // num_heads

    with tf.variable_scope('Query_Cross_Attn', reuse=tf.AUTO_REUSE):
        # Eq. (12): per-column ordinary FFN with a residual connection.
        # Shared columns use common parameters; private columns have
        # sequence-specific parameters, selected for each historical position.
        with tf.variable_scope('History_FFN', reuse=tf.AUTO_REUSE):
            h = tf.transpose(hist_tokens, [0, 2, 1, 3])  # (B, C, L, D)

            def history_ffn(x, num_columns, scope):
                with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
                    x_norm = spire_rms_norm(x, 'Input_RMSNorm')
                    hidden = col_dense(x_norm, num_columns, ffn_hidden, 'fc1')
                    hidden = tf.nn.leaky_relu(hidden)
                    out = col_dense(hidden, num_columns, token_dim, 'fc2')
                    return x + out

            shared = history_ffn(h[:, :num_shared], num_shared, 'Shared')
            private = h[:, num_shared:]
            private_live = history_ffn(private, num_private, 'Live_Private')
            private_photo = history_ffn(private, num_private, 'Photo_Private')
            live_f = tf.cast(tf.equal(all_types, 0), private.dtype)[:, None, :, None]
            photo_f = tf.cast(tf.equal(all_types, 1), private.dtype)[:, None, :, None]
            private = private_live * live_f + private_photo * photo_f
            refined = tf.concat([shared, private], axis=1)  # (B, 6, L, 16)
            refined *= tf.cast(all_mask, refined.dtype)[:, None, :, None]

        # Eq. (14): shared queries access all valid history; private queries
        # access only their own sequence (k), not the candidate's scenario.
        valid = tf.cast(all_mask, tf.bool)
        shared_mask = tf.tile(valid[:, None, None, :],
                              [1, num_shared, num_sequences, 1])
        seq_ids = tf.reshape(tf.range(num_sequences, dtype=all_types.dtype),
                             [1, num_sequences, 1])
        same_type = tf.equal(all_types[:, None, :], seq_ids)  # (B, 2, L)
        private_mask = tf.logical_and(same_type, valid[:, None, :])
        private_mask = tf.tile(private_mask[:, None, :, :], [1, num_private, 1, 1])
        kv_mask = tf.concat([shared_mask, private_mask], axis=1)  # (B, 6, 2, L)

        # Eq. (13): parallel cross-attention for the two sets of query tokens.
        q = tf.transpose(query_tokens, [0, 2, 1, 3])  # (B, 6, 2, 16)
        q_norm = spire_rms_norm(q, 'Query_Input_RMSNorm')
        hist_norm = spire_rms_norm(refined, 'History_Input_RMSNorm')
        Q = col_dense(q_norm, num_tokens, token_dim, scope='Q')
        K = col_dense(hist_norm, num_tokens, token_dim, scope='K')
        V = col_dense(hist_norm, num_tokens, token_dim, scope='V')

        def split_heads(x, length):
            x = tf.reshape(x, [batch_size, num_tokens, length, num_heads, d_head])
            return tf.transpose(x, [0, 1, 3, 2, 4])

        Q_h = split_heads(Q, num_sequences)  # (B, 6, H, 2, d)
        K_h = split_heads(K, seq_len)        # (B, 6, H, L, d)
        V_h = split_heads(V, seq_len)
        scores = tf.matmul(Q_h, K_h, transpose_b=True) * (d_head ** -0.5)
        # Compute the masked softmax in FP32; all-masked rows yield zero.
        mask_f = tf.cast(kv_mask[:, :, None, :, :], tf.float32)
        scores = tf.cast(scores, tf.float32) + (1.0 - mask_f) * (-1e9)
        attn = tf.nn.softmax(scores, axis=-1) * mask_f
        context = tf.matmul(tf.cast(attn, V_h.dtype), V_h)
        context = tf.transpose(context, [0, 1, 3, 2, 4])
        context = tf.reshape(context, [batch_size, num_tokens, num_sequences, token_dim])
        out = col_dense(context, num_tokens, token_dim, scope='O', use_bias=False)
        out = tf.transpose(out + q, [0, 2, 1, 3])  # (B, 2, 6, 16)

    total_feature_dict["query_tokens"] = out
    return total_feature_dict


def token_enhancing(config, total_feature_dict, is_training=True):
    # Eq. (16)-(19): joint Self-Attention and independent token-wise FFNs.
    query_tokens = total_feature_dict["query_tokens"]   # (B, 2, 6, 16)
    non_seq_tokens = total_feature_dict["non_seq_tokens"] # (B, 2, 16)
    batch_size = tf.shape(query_tokens)[0]
    num_sequences, num_tokens, num_non_seq = 2, 6, 2
    token_dim, ffn_hidden, num_heads = 16, 64, 2
    d_head = token_dim // num_heads
    num_query = num_sequences * num_tokens
    num_all = num_query + num_non_seq  # J = K*N + M = 14

    with tf.variable_scope('Token_Enhancing', reuse=tf.AUTO_REUSE):
        # Eq. (16): concatenate both target-aware query sets and non-seq tokens.
        z = tf.concat([tf.reshape(query_tokens,
                                 [batch_size, num_query, token_dim]),
                       non_seq_tokens], axis=1)  # (B, 14, 16)

        # Eq. (17): unrestricted multi-head self-attention across all tokens.
        with tf.variable_scope('Self_Attention', reuse=tf.AUTO_REUSE):
            z_norm = spire_rms_norm(z, 'Input_RMSNorm')
            qkv = tf.layers.dense(z_norm, 3 * token_dim, name='QKV')
            Q, K, V = tf.split(qkv, 3, axis=-1)

            def split_heads(x):
                x = tf.reshape(x, [batch_size, num_all, num_heads, d_head])
                return tf.transpose(x, [0, 2, 1, 3])

            Q_h, K_h, V_h = split_heads(Q), split_heads(K), split_heads(V)
            scores = tf.matmul(Q_h, K_h, transpose_b=True) * (d_head ** -0.5)
            attn = tf.nn.softmax(scores, axis=-1)
            context = tf.matmul(attn, V_h)
            context = tf.transpose(context, [0, 2, 1, 3])
            context = tf.reshape(context, [batch_size, num_all, token_dim])
            z = z + tf.layers.dense(context, token_dim, use_bias=False, name='O')

        # Eq. (18): independent ordinary FFN for each of the 14 tokens.
        with tf.variable_scope('Token_wise_FFN', reuse=tf.AUTO_REUSE):
            z_norm = spire_rms_norm(z, 'Input_RMSNorm')
            h = row_dense(z_norm, num_all, ffn_hidden, scope='fc1')
            h = tf.nn.leaky_relu(h)
            z = z + row_dense(h, num_all, token_dim, scope='fc2')

    # Eq. (19): separate the enhanced query and non-sequential tokens.
    total_feature_dict["query_tokens"] = tf.reshape(
        z[:, :num_query], [batch_size, num_sequences, num_tokens, token_dim])
    total_feature_dict["non_seq_tokens"] = z[:, num_query:]
    total_feature_dict["enhanced_tokens"] = z  # (B, 14, 16), used by Final_Rep
    return total_feature_dict
