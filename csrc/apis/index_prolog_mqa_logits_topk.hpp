#pragma once

#include "prefill_index_inputs.hpp"

namespace deep_gemm::attention_api {

static uint32_t check_candidate_output(const std::optional<torch::Tensor>& blocks,
                                       const torch::Tensor& q, uint32_t heads, uint32_t dim,
                                       uint32_t max_length, uint32_t topk, uint32_t block_size) {
    if (!blocks.has_value()) {
        DJ_HOST_ASSERT(block_size == 0, "candidate_block_size requires candidate_blocks");
        return 0;
    }
    DJ_HOST_ASSERT(q.scalar_type() == kPackedFP4 && heads == 32 && dim == 128 && topk == 512,
                   "candidate MQA requires FP4, 32 heads, head_dim=128 and topk=512");
    DJ_HOST_ASSERT((block_size == 8 || block_size == 16) && max_length <= 32768u * block_size,
                   "candidate MQA supports block size 8/16 and up to 32768 blocks per row");
    const auto& out = *blocks;
    DJ_HOST_ASSERT(out.dim() == 2 && out.size(0) == q.size(0) && out.size(1) > 0 &&
                   out.size(1) <= 4096 && out.size(1) % 8 == 0 && out.is_contiguous() &&
                   out.scalar_type() == torch::kInt && out.device() == q.device(),
                   "candidate_blocks must be contiguous int32 [Q, Kblocks] on Q's device, Kblocks multiple of 8");
    return static_cast<uint32_t>(out.size(1));
}

} // namespace deep_gemm::attention_api

namespace deep_gemm::index_prolog {

static std::pair<bool, uint32_t> dense_mqa_tile(uint32_t heads, uint32_t rows, uint32_t max_length,
                                                uint32_t topk, uint32_t blocks) {
    const bool long_row = heads == 32 && max_length > 8192 && (max_length <= 32768 || topk == 512);
    const bool compact = topk && ((heads >= 32 && max_length <= 8192) || long_row) && rows >= 4u * blocks;
    return {compact, topk && (!compact || long_row) ? heads : 64u / heads * heads};
}

static std::pair<torch::Tensor, torch::Tensor> dense_topk(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& latent, const torch::Tensor& wk,
    const torch::Tensor& norm_weight, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& slots, const torch::Tensor& index_k_cache, float softmax_scale, double eps, bool is_neox,
    const torch::Tensor& cu_seq_len_k_start, const torch::Tensor& cu_seq_len_k_end,
    uint32_t max_seqlen_k, uint32_t topk, const std::optional<std::pair<torch::Tensor, torch::Tensor>>& kv,
    const std::optional<torch::Tensor>& candidate_blocks, uint32_t candidate_block_size) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1);
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510, "requires Ascend 950");
    const bool nz = validate_inputs(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                    latent, wk, norm_weight, positions, cos_sin_cache, slots,
                                    index_k_cache, softmax_scale, eps);
    DJ_HOST_ASSERT(max_seqlen_k > 0 && max_seqlen_k <= INT32_MAX && topk > 0 && topk <= 4096);
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(0) > 0 && qr.size(0) <= 262144);
    const uint32_t t = qr.size(0), s = latent.size(0), h = latent.size(1);
    const int blocks = runtime->get_num_sms();
    const auto schedule = plan(t, s, h, blocks, runtime->get_npu_arch());
    const auto check_nd = [&](const torch::Tensor& v) {
        DJ_HOST_ASSERT(v.device() == device && !v.is_alias_of(index_k_cache));
        if (!meta) {
            // Dense views of a four-dimensional DATA | SF page retain its base format.
            const auto fmt = at_npu::native::get_npu_format(v);
            DJ_HOST_ASSERT(fmt == ACL_FORMAT_ND || fmt == ACL_FORMAT_NCHW || fmt == ACL_FORMAT_NHWC);
        }
    };
    for (const auto* v : {&cu_seq_len_k_start, &cu_seq_len_k_end}) {
        check_nd(*v);
        DJ_HOST_ASSERT(v->scalar_type() == torch::kInt && v->sizes() == at::IntArrayRef({t}) && v->is_contiguous());
    }

    uint32_t n;
    bool row_major_sf = true;
    if (kv) {
        const auto& [data, sf] = *kv;
        check_nd(data);
        check_nd(sf);
        DJ_HOST_ASSERT(data.scalar_type() == kPackedFP4 && data.dim() == 2 && data.size(1) == 64 &&
                       data.size(0) > 0 && data.size(0) <= INT32_MAX && data.is_contiguous());
        n = data.size(0);
        DJ_HOST_ASSERT(sf.scalar_type() == torch::kShort && sf.sizes() == at::IntArrayRef({n, 2}));
        row_major_sf = sf.is_contiguous();
        DJ_HOST_ASSERT(row_major_sf || (sf.stride(0) == 1 && sf.stride(1) == n),
                       "expected row-major or column-major KV scales");
    } else {
        // Only one physical page gives contiguous DATA and contiguous SF across all N tokens.
        DJ_HOST_ASSERT(index_k_cache.size(0) == 1 && index_k_cache.is_contiguous() &&
                       index_k_cache.storage_offset() % 2 == 0, "pass one aligned DATA | SF page or a separate kv");
        n = index_k_cache.size(1);
    }
    const bool project_q = max_seqlen_k > topk || candidate_blocks.has_value();
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                 std::nullopt, std::nullopt, std::nullopt,
                                 /*sparse_format=*/true, /*materialize=*/project_q);
    const auto block_topk = attention_api::check_candidate_output(candidate_blocks, a.q_result, 32, 128,
                                                                  max_seqlen_k, topk, candidate_block_size);
    if (candidate_blocks) {
        check_nd(*candidate_blocks);
        for (const auto* v : {&x, &qr, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos,
                              &latent, &wk, &norm_weight, &positions, &cos_sin_cache, &slots,
                              &cu_seq_len_k_start, &cu_seq_len_k_end})
            DJ_HOST_ASSERT(!candidate_blocks->is_alias_of(*v));
        DJ_HOST_ASSERT(!kv || (!candidate_blocks->is_alias_of(kv->first) &&
                               !candidate_blocks->is_alias_of(kv->second)));
    }
    const uint32_t stride = align(topk, 8u);
    auto tokens = torch::empty_strided({t, topk}, {stride, 1}, qr.options().dtype(torch::kInt));
    const auto [compact, mad_m] = dense_mqa_tile(32, t, max_seqlen_k, topk, blocks);
    const auto code = std::format(R"(
#include <deep_gemm/prefill_index/index_prolog_mqa_logits_topk.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_prolog::dense_kernel<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", h, nz, positions.scalar_type() == torch::kLong, cos_sin_cache.size(1), is_neox, schedule.rows,
        project_q, row_major_sf, candidate_block_size, blocks, compact, mad_m);
    constexpr auto name = "index_prolog_mqa_logits_topk";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
    } else {
        const auto kernel = jit->compile(name, code);
        auto* page = index_k_cache.data_ptr<uint8_t>();
        void* data = kv ? kv->first.data_ptr() : page;
        void* sf = kv ? kv->second.data_ptr() : page + 64ull * n;
        torch::Tensor projected;
        if (s && !schedule.rows)
            projected = torch::empty({s, 128}, latent.options());
        const float hi = static_cast<float>(eps);
        jit->launch(kernel, {.num_blocks = blocks, .num_ubuf_bytes = 248 * 1024},
                    a.x.data_ptr(), a.qr.data_ptr(), wqb.data_ptr(), ww.data_ptr(), a.qr_sf.data_ptr(),
                    a.wqb_sf.data_ptr(), a.sin.data_ptr(), a.cos.data_ptr(),
                    project_q ? a.q_result.data_ptr() : nullptr, project_q ? a.sf_result.data_ptr() : nullptr,
                    project_q ? a.w_result.data_ptr() : nullptr, latent.data_ptr(), wk.data_ptr(),
                    norm_weight.data_ptr(), positions.data_ptr(), cos_sin_cache.data_ptr(), slots.data_ptr(),
                    index_k_cache.data_ptr(), projected.defined() ? projected.data_ptr() : nullptr,
                    t, s, schedule.k_begin, softmax_scale,
                    uint64_t(index_k_cache.size(0)), uint64_t(index_k_cache.stride(0)),
                    uint64_t(latent.stride(0)), uint64_t(wk.stride(0)), uint64_t(cos_sin_cache.stride(0)),
                    hi, static_cast<float>(eps - hi),
                    uint32_t(index_k_cache.size(1)), data, sf, n, cu_seq_len_k_start.data_ptr(),
                    cu_seq_len_k_end.data_ptr(), topk, stride, tokens.data_ptr(),
                    candidate_blocks ? candidate_blocks->data_ptr() : nullptr, block_topk);
    }
    return {tokens, index_k_cache};
}

static void register_dense_topk(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("index_prolog_mqa_logits_topk", &dense_topk, R"doc(
Project Q/W, update K in place and select dense MQA TopK in one mixed kernel.
Use a single DATA | SF page to score updated keys, or pass independent nonpaged
kv=(int8[N,64], int16[N,2]) to score pre-gathered history.
Each int32 [T] start/end pair must satisfy 0 <= start <= end <= N and
end - start <= max_seqlen_k. Returns (sorted positions relative to start,
index_k_cache). Token padding is INT_MAX. Optional candidate_blocks follows
sequence-local ascending block order with -1 padding and must use independent storage.
)doc", py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"), py::arg("descale_qr"),
          py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"), py::arg("latent"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::kw_only(), py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false,
          py::arg("cu_seq_len_k_start"), py::arg("cu_seq_len_k_end"), py::arg("max_seqlen_k"),
          py::arg("topk"), py::arg("kv") = py::none(),
          py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0);
}

} // namespace deep_gemm::index_prolog
