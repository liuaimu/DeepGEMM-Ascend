#pragma once
#include <deep_gemm/common.hpp>

namespace deep_gemm::omok {

// Passed by value. Input and output addresses may change between rounds
// without uploading a descriptor or running an address patch kernel.
struct Io {
    __gm__ int32_t* input_ids;
    __gm__ int32_t* positions;
    __gm__ int32_t* first_token_positions;
    __gm__ int32_t* seqlens_q;
    __gm__ int32_t* slot_mapping_store_swa;
    __gm__ int32_t* stop_token_ids;
    __gm__ int32_t* mtp_info_write_slots;
    __gm__ uint8_t* valid_token_mask;
    __gm__ uint8_t* gate_force_random;
    __gm__ int32_t* ngram_token_ids;
    __gm__ int32_t* state_block_idx;
    __gm__ int32_t* block_tables;
    __gm__ int32_t* positions_c1;
    __gm__ int32_t* positions_c2;
    __gm__ int32_t* slot_mapping_store_ca1;
    __gm__ int32_t* slot_mapping_store_ca2;
    __gm__ int32_t* klen1;
    __gm__ int32_t* klen2;
    __gm__ int32_t* context_lens;
    __gm__ int32_t* query_indices;
    __gm__ int32_t* kv_swa_index_offset_len;
    __gm__ int32_t* kv_ca_index_offset_len1;
    __gm__ int32_t* kv_ca_index_offset_len2;
    __gm__ int32_t* mtp_info_read_rows;
    __gm__ int32_t* sampled_token_ids;
    __gm__ int32_t* accepted_token_ids;
    __gm__ int32_t* num_accepted_tokens;
    __gm__ int32_t* predict_token_ids;
    __gm__ float* token_logprobs;
    __gm__ float* accepted_token_logprobs;
    __gm__ float* confidence_rates;
    uint32_t table_cols;
    uint32_t ngram_cols;
};

static_assert(sizeof(Io) == 32 * sizeof(uint64_t));

} // namespace deep_gemm::omok
