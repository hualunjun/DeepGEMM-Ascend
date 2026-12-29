__version__ = '0.1.6'

import os
import torch

# Set default environment variables captured when the package was built.
try:
    from .envs import persistent_envs
    for key, value in persistent_envs.items():
        if key not in os.environ:
            os.environ[key] = value
except ImportError:
    pass

# Ascend toolkit path discovery
ASCEND_HOME = os.environ.get('ASCEND_HOME_PATH',
    os.environ.get('ASCEND_TOOLKIT_HOME', '/usr/local/Ascend/ascend-toolkit/latest'))


def get_library_root_path():
    """Get the root path of the deep_gemm package (where include/ lives)."""
    return os.path.dirname(os.path.realpath(__file__))


from . import _C
from ._C import (
    set_num_sms,
    get_num_sms,
    set_npu_arch,
    get_npu_arch,
    set_mk_alignment_for_contiguous_layout,
    get_mk_alignment_for_contiguous_layout,
    get_theoretical_mk_alignment_for_contiguous_layout,
    use_deterministic_algorithms,
    get_deterministic_algorithms,
)

# Upstream cuBLASLt API aliases backed by ACLNN
from ._C import (
    cublaslt_gemm_nt, cublaslt_gemm_nn,
    cublaslt_gemm_tn, cublaslt_gemm_tt,
)

# DeepGEMM Kernels
from ._C import (
    # FP8 FP4 GEMMs
    fp8_fp4_gemm_nt, fp8_fp4_gemm_nn,
    fp8_fp4_gemm_tn, fp8_fp4_gemm_tt,
    m_grouped_fp8_fp4_gemm_nt_contiguous,
    m_grouped_fp8_fp4_gemm_nn_contiguous,
    # FP8 GEMMs
    fp8_gemm_nt, fp8_gemm_nn,
    fp8_gemm_tn, fp8_gemm_tt,
    m_grouped_fp8_gemm_nt_contiguous,
    m_grouped_fp8_gemm_nn_contiguous,
    k_grouped_fp8_gemm_nt_contiguous,
    k_grouped_fp8_gemm_tn_contiguous,
    # ACLNN reference GEMMs
    aclnn_fp8_fp4_gemm_nt, aclnn_fp8_fp4_gemm_nn,
    aclnn_fp8_fp4_gemm_tn, aclnn_fp8_fp4_gemm_tt,
    aclnn_bf16_gemm_nt, aclnn_bf16_gemm_nn,
    aclnn_bf16_gemm_tn, aclnn_bf16_gemm_tt,
    # BF16 GEMMs
    batched_syrk, batched_symm,
    bf16_gemm_nt, bf16_gemm_nn,
    bf16_gemm_tn, bf16_gemm_tt,
    m_grouped_bf16_gemm_nt_contiguous,
    m_grouped_bf16_gemm_nn_contiguous,
    k_grouped_bf16_gemm_tn_contiguous,
    # Einsum kernels
    einsum,
    fp8_einsum,
    # Mega mHC
    mega_mhc, mega_mhc_gate,
    # Attention kernels
    indexer_prologue_qw,
    indexer_prologue_qw_nd,
    index_prolog_k,
    index_prolog,
    index_prolog_mqa_logits_topk,
    index_prolog_paged_mqa_logits_topk,
    index_qw_sparse_mqa_topk,
    fp8_fp4_mqa_logits,
    fp8_fp4_mqa_logits_topk,
    get_paged_mqa_logits_metadata,
    fp8_fp4_paged_mqa_logits,
    fp8_fp4_paged_mqa_logits_topk,
    get_sparse_mqa_logits_metadata,
    fp8_fp4_sparse_mqa_logits,
    sparse_mqa_logits_topk,
    fp8_fp4_sparse_mqa_logits_topk,
    # Mega kernels
    bf16_mega_gate,
    mega_compressor,
    # Layout kernels
    transform_sf_into_required_layout,
    transform_k_grouped_sf_into_required_layout,
)

Index_prolog = index_prolog

# Public sparse APIs live in deep_gemm: the non-paged functions are re-exported above.
# Paged wrappers below own configuration and FIRST/REUSE state; their underscored _C
# bindings are internal and bypass this state management.
# The tensor owns mapping, KV split plan, physical blocks and compact KV; prepare scratch is temporary.
def get_paged_sparse_mqa_logits_metadata(context_lens, block_table, indices, page_kv,
                                         sparse_kv_block_indices, qk_dtype, sparse_block_kv):
    """Prepare FIRST/REUSE state for MQA pages stored as [page DATA | page SF].

    Use the public deep_gemm entry points for both prepare and logits so that
    configuration and FIRST/REUSE state are managed together.

    For each query, let B = sparse_block_kv, C = context_lens[q] >= 0 and
    capacity = sparse_kv_block_indices.size(1). The first min(capacity, ceil(C / B))
    logical block IDs must be unique, strictly increasing and satisfy 0 <= i * B < C.
    The remaining entries are unused padding and may repeat.

    Queries with the same request ID in indices must be consecutive. Their block-table
    rows must agree on referenced logical pages. Every referenced logical page must
    fit within its block-table row, and its physical page ID must index the KV cache
    passed to the logits call.

    The caller must guarantee these data constraints; no device-value validation is
    performed. Violations can produce incorrect results or out-of-bounds accesses.
    """
    metadata = _C._get_paged_sparse_mqa_logits_metadata(
        context_lens, block_table, indices, page_kv, sparse_kv_block_indices, qk_dtype, sparse_block_kv)
    config = (sparse_kv_block_indices.shape[0], sparse_kv_block_indices.shape[1],
              sparse_block_kv, page_kv, get_num_sms(), qk_dtype)
    metadata._paged_sparse_mqa_state = (config, True)
    return metadata


def _run_paged_sparse_mqa(op, inputs, rows, dtype, kv_cache, metadata, num_max_sparse_blocks, sparse_block_kv, *args):
    state = getattr(metadata, '_paged_sparse_mqa_state', None)
    if state is None:
        raise TypeError('metadata must come from get_paged_sparse_mqa_logits_metadata')
    config, is_first = state
    expected = (rows, num_max_sparse_blocks, sparse_block_kv, kv_cache.shape[1], get_num_sms(), dtype)
    if config != expected:
        raise RuntimeError('metadata does not match the current paged sparse MQA configuration')
    dry_run = _C.get_dry_run()
    result = op(*inputs, metadata, is_first, num_max_sparse_blocks, sparse_block_kv, *args)
    if is_first and not dry_run:
        metadata._paged_sparse_mqa_state = (config, False)
    return result


def fp8_fp4_paged_sparse_mqa_logits(q, kv_cache, weights, metadata,
                                    num_max_sparse_blocks, sparse_block_kv):
    """Compute logits using the selected KV snapshot stored in metadata.

    The first call caches KV; later calls reuse that snapshot with the current Q and
    weights. Regenerate metadata after changing KV contents, even if indices are unchanged.
    """
    return _run_paged_sparse_mqa(_C._fp8_fp4_paged_sparse_mqa_logits, (q, kv_cache, weights),
                                 q[0].shape[0], q[0].dtype, kv_cache, metadata, num_max_sparse_blocks, sparse_block_kv)


def fp8_fp4_paged_sparse_mqa_logits_topk(q, kv_cache, weights, metadata,
                                         num_max_sparse_blocks, sparse_block_kv, topk, sorted_index=True):
    """Return the top-k compressed column indices for each paged sparse MQA query.

    The returned int32 tensor has shape [Q, topk]. Valid columns are sorted in
    ascending order. Equal BF16 scores at the cutoff favor the smaller column.
    Positions beyond a row's valid length contain 2147483647. Valid scores must
    be non-NaN, 1 <= topk <= 4096, and sorted_index must be True.

    Both paged sparse logits operations share the same KV snapshot: whichever is
    called first populates it. Prepare new metadata to use updated KV contents.
    """
    return _run_paged_sparse_mqa(_C._fp8_fp4_paged_sparse_mqa_logits_topk, (q, kv_cache, weights),
                                 q[0].shape[0], q[0].dtype, kv_cache, metadata,
                                 num_max_sparse_blocks, sparse_block_kv, topk, sorted_index)


def index_qw_paged_sparse_mqa_topk(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                    kv_cache, metadata, num_max_sparse_blocks, sparse_block_kv, topk,
                                    *, softmax_scale, sorted_index=True):
    """Project Q/W and select compact paged MXFP4 MQA positions on dav-3510.

    Projection inputs follow indexer_prologue_qw. Use get_paged_sparse_mqa_logits_metadata
    with torch.int8 and [page DATA | page SF] KV. FIRST caches KV and later calls
    share that snapshot with both paged sparse MQA operations. Prepare fresh metadata
    after KV changes. Returns ascending int32[T, topk] positions padded with INT_MAX.
    """
    inputs = (x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos, kv_cache)
    return _run_paged_sparse_mqa(_C._index_qw_paged_sparse_mqa_topk, inputs, qr.size(0), torch.int8,
                                 kv_cache, metadata, num_max_sparse_blocks, sparse_block_kv, topk,
                                 softmax_scale, sorted_index)


from .mega import (
    SymmBuffer,
    transform_weights_for_mega_moe,
    fp8_fp4_mega_moe,
    m2_mega_moe,
)

# Experimental kernels
from ._C import experimental

# Epilogue classes
from ._C import epilogue

# Locality domain helpers
from . import locality_domain
from .locality_domain import (
    get_num_locality_domains,
    is_localization_available,
    localize,
    is_localized,
    destroy_localizer,
)

# TileLang kernel implementations
from .tilelang_ops import tf32_hc_prenorm_gemm

_C.init(__version__, get_library_root_path())
