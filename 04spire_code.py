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
    # 2-5. Token FFN
    total_feature_dict = token_wise_ffn(config, total_feature_dict, cand_carrier_type, is_training=is_training)

    # 3. Final Rep
    with tf.variable_scope('Final_Rep', reuse=tf.AUTO_REUSE):
        projected_tokens = row_dense(inputs=total_feature_dict["query_tokens"], num_columns=6, output_dim=64, use_bias=True, scope='final_token_proj')  # (B, 8, 64)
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
    
    # 2. Generate the personalized seq_type_table
    type_emb_dim = 16
    with tf.variable_scope('PDRM', reuse=tf.AUTO_REUSE):
        seq_type_table0 = tf.get_variable('seq_type_emb', shape=[2, type_emb_dim], initializer=tf.glorot_uniform_initializer())
        type_emb_2 = tf.tile(
            tf.expand_dims(seq_type_table0, 0),             # (1, 2, 16)
            [batch_size, 1, 1]
        )                                                  # (B, 2, 16)
        u_expand_2 = tf.tile(
            tf.expand_dims(u, 1),                          # (B, 1, 16)
            [1, 2, 1]
        )                                                  # (B, 2, 16)
        # 2-1. Generate personalized sequence representations
        combined = tf.concat([type_emb_2, u_expand_2], axis=-1)  # (B, 2, 32)
        combined_h = tf.layers.dense(combined, 32, activation=tf.nn.relu, name='pdrm_fc1')  # (B, 2, 32)
        private_seq_emb = tf.layers.dense(combined_h, type_emb_dim, name='pdrm_fc2') # (B, 2, 16)
        # 2-2. Residual connection
        seq_type_table = type_emb_2 + private_seq_emb  # (B, 2, 16)

    # 3. Candidate item type embedding: (B, L, 16), 0=live, 1=photo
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
    query_indices = global_order[:, :total_q_len]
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

    # 2. Generate private tokens
    seq_features = total_feature_dict['seq_features']
    cand_type_emb = total_feature_dict["cand_type_emb"]
    cand_feat = tf.concat([author_id, goods_id, token_3, content_id, seq_features, cand_type_emb], axis=-1)
    with tf.variable_scope('generate_query_token', reuse=tf.AUTO_REUSE):
        h = tf.layers.dense(cand_feat, 128, activation=tf.nn.relu, name='fc1')
        h = tf.layers.dense(h, 3 * 16, activation=None, name='fc2')   # (B, 48)
        private_tokens = tf.reshape(h, [-1, 3, 16])   # (B, 3, 16)
    
    # concat
    query_tokens = tf.concat([shared_tokens, private_tokens], axis=1)  # (B, 6, 16)
    total_feature_dict["query_tokens"] = query_tokens
    return total_feature_dict

def query_cross_attn(config, all_mask, all_types, total_feature_dict, cand_carrier_type, is_training=True):
    # 0. Inputs
    hist_tokens = total_feature_dict["tokens"] # (B, L, 6, 16)
    query_tokens = total_feature_dict["query_tokens"] # (B, 6, 16)
    tokens_shape = tf.shape(hist_tokens)
    batch_size, seq_len = tokens_shape[0], tokens_shape[1]

    # 1. Parameter settings
    num_tokens, num_shared, num_private, token_dim = 6, 3, 3, 16
    num_heads = 2 # Number of attention heads
    d_head = token_dim // num_heads # 8

    # 2. Generate masks
    # 2-1. Mask for shared tokens
    token_mask = all_mask # (B, L), bool
    shared_mask = tf.cast(token_mask, tf.float32)   # (B, L)
    shared_mask = tf.tile(tf.expand_dims(shared_mask, 1), [1, num_shared, 1]) # (B, 3, L)

    # 2-2. Mask for private tokens: additionally enforce type matching
    type_match = tf.equal(all_types, tf.expand_dims(cand_carrier_type, 1)) # (B, L)
    private_mask = tf.cast(token_mask, tf.float32) * tf.cast(type_match, tf.float32) # (B, L)
    private_mask = tf.tile(tf.expand_dims(private_mask, 1), [1, num_private, 1]) # (B, 3, L)

    # 2-3. Concatenate masks
    kv_mask = tf.concat([shared_mask, private_mask], axis=1)   # (B, 6, L)

    # 3. cross attn
    with tf.variable_scope('Query_Cross_Attn', reuse=tf.AUTO_REUSE):
        # 3-1. Multi-head QKV projection
        query_norm = KaiLayerNorm(query_tokens, begin_norm_axis=-1, begin_params_axis=-1, scope="Query_Input_LayerNorm")  # (B, 6, 16)
        hist_norm = KaiLayerNorm(hist_tokens, begin_norm_axis=-1, begin_params_axis=-1, scope="History_Input_LayerNorm")  # (B, L, 6, 16)
        Q = tf.expand_dims(query_norm, axis=2) # (B, 6, 1, 16)
        hist = tf.transpose(hist_norm, [0, 2, 1, 3]) # (B, 6, L, 16)

        Q_proj = col_dense(Q, num_tokens, token_dim, scope='Q')  # (B, 6, 1, 16)
        K_proj = col_dense(hist, num_tokens, token_dim, scope='K')  # (B, 6, L, 16)
        V_proj = col_dense(hist, num_tokens,token_dim, scope='V')  # (B, 6, L, 16)

        # 3-2. Split into attention heads
        def split_heads(x, q_len):
            x = tf.reshape(x, [batch_size, num_tokens, q_len, num_heads, d_head])
            return tf.transpose(x, [0, 1, 3, 2, 4])

        Q_h = split_heads(Q_proj, 1) # (B, 6, H, 1, d_head)
        K_h = split_heads(K_proj, seq_len) # (B, 6, H, L, d_head)
        V_h = split_heads(V_proj, seq_len) # (B, 6, H, L, d_head)

        # 3-3. Attention scores
        scale = d_head ** 0.5
        scores = tf.matmul(Q_h, K_h, transpose_b=True) / scale # (B, 6, H, 1, L)
        mask_f = tf.reshape(kv_mask, [batch_size, num_tokens, 1, 1, seq_len])
        scores = scores + (1.0 - mask_f) * (-1e9) # mask
        attn = tf.nn.softmax(scores, axis=-1) * mask_f # (B, 6, H, 1, L); multiply by mask_f again to handle histories with no behaviors matching the candidate type

        # 3-4. Aggregate values
        out  = tf.matmul(attn, V_h) # (B, 6, H, 1, d_head)

        # 3-5. Merge attention heads
        out = tf.transpose(out, [0, 1, 3, 2, 4]) # (B, 6, 1, H, d_head)
        out = tf.reshape(out, [batch_size, num_tokens, token_dim])  # (B, 6, 16)

        # 3-6. Output
        out = row_dense(out, num_tokens, token_dim, use_bias=False, scope='O') # Projection
        out = out + query_tokens # Residual connection (B, 6, 16)

    total_feature_dict["query_tokens"] = out # (B, 6, 16)
    return total_feature_dict

def token_wise_ffn(config, total_feature_dict, cand_carrier_type, is_training=True):
    # 0. Inputs
    query_tokens = total_feature_dict["query_tokens"]  # (B, 6, 16)
    cand_type_emb = total_feature_dict["cand_type_emb"]  # (B, 16)
    batch_size = tf.shape(query_tokens)[0]

    # 1. Parameter settings
    num_tokens, num_shared, token_dim = 6, 3, 16
    ffn_hidden = 64 # FFN hidden dimension

    # 2. Generate masks
    live_mask_f  = tf.cast(tf.reshape(tf.equal(cand_carrier_type, 0), [-1, 1]), query_tokens.dtype) # (B, 1)
    photo_mask_f = tf.cast(tf.reshape(tf.equal(cand_carrier_type, 1), [-1, 1]), query_tokens.dtype) # (B, 1)
   
    # 3. token-wise ffn
    with tf.variable_scope('Token_wise_FFN', reuse=tf.AUTO_REUSE):
        def shared_ffn(x, scope):
            d_s = token_dim # 16
            d_h = ffn_hidden # 64
            with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
                # Weights
                w_priv = tf.layers.dense(cand_type_emb, d_h, activation=tf.nn.leaky_relu, name='wgen_fc1')
                w_priv = tf.layers.dense(w_priv, d_s * d_s, activation=tf.nn.sigmoid, name='wgen_fc2')
                w_priv = tf.reshape(w_priv, [-1, d_s, d_s]) # Private weights (B, 16, 16)
                w_shared = tf.get_variable('w_shared', shape=[d_s, d_s], initializer=tf.random_normal_initializer(stddev=0.02)) # Global weights
                eta = tf.get_variable('eta', shape=[1], initializer=tf.ones_initializer())
                w_gen = 2 * eta * (w_shared * w_priv) # Final weights
                # Final bias
                b_gen = tf.layers.dense(cand_type_emb, d_h, activation=tf.nn.leaky_relu, name='bgen_fc1')
                b_gen = tf.layers.dense(b_gen, d_s, activation=None, name='bgen_fc2', kernel_initializer=tf.zeros_initializer(), bias_initializer=tf.zeros_initializer())  # (B, 16)
                # Transformation
                x_norm = KaiLayerNorm(x, begin_norm_axis=-1, begin_params_axis=-1, scope='Input_LayerNorm')
                out = tf.matmul(tf.expand_dims(x_norm, axis=1), w_gen)  # (B, 1, 16)
                out = tf.squeeze(out, axis=1) + b_gen  # (B, 16)
                return out + x # Residual connection

        def private_ffn(x, scope):
            with tf.variable_scope(scope, reuse=tf.AUTO_REUSE):
                x_norm = KaiLayerNorm(x, begin_norm_axis=-1, begin_params_axis=-1, scope='Input_LayerNorm')
                h = tf.layers.dense(x_norm, ffn_hidden, activation=tf.nn.leaky_relu, name='fc1')
                h = tf.layers.dense(h, token_dim, activation=None, name='fc2')
                return h + x

        # 3-1. reshape
        token_list = tf.unstack(query_tokens, axis=1) # 6 tensors of shape (B, 16)
        out_tokens = []

        # 3-2. Shared tokens (0-2)
        for i in range(num_shared):
            out_tokens.append(shared_ffn(token_list[i], scope='shared_col_{}'.format(i)))
        
        # 3-3. Private tokens (3-5)
        for i in range(num_tokens - num_shared):
            col = token_list[i + 3]  # (B*L, 16)
            out_live  = private_ffn(col, scope='live_private_col_{}'.format(i))
            out_photo = private_ffn(col, scope='photo_private_col_{}'.format(i))
            out_col = out_live * live_mask_f + out_photo * photo_mask_f
            out_tokens.append(out_col)

        # 3-4. Restore dimensions
        out = tf.stack(out_tokens, axis=1) # Stack back to (B, 6, 16)

    total_feature_dict["query_tokens"] = out
    return total_feature_dict
