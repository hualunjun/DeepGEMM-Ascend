#pragma once

#include "index_prolog.hpp"
#include "mqa_logits_topk.hpp"
#include "../jit_kernels/paged_mqa_logits.hpp"

namespace deep_gemm::index_prolog {

static std::pair<torch::Tensor, torch::Tensor> paged_topk(
    const torch::Tensor& x, const torch::Tensor& qr, const torch::Tensor& wqb, const torch::Tensor& ww,
    const torch::Tensor& descale_qr, const torch::Tensor& descale_wqb, const torch::Tensor& rope_sin,
    const torch::Tensor& rope_cos, const torch::Tensor& latent, const torch::Tensor& wk,
    const torch::Tensor& norm_weight, const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
    const torch::Tensor& slots, const torch::Tensor& index_k_cache, float softmax_scale, double eps, bool is_neox,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, uint32_t max_context_len,
    const torch::Tensor& indices, uint32_t topk, const std::optional<torch::Tensor>& schedule_meta,
    bool use_ascend_kv_layout, bool sorted_index,
    const std::optional<torch::Tensor>& candidate_blocks, uint32_t candidate_block_size) {
    const auto device = qr.device();
    const bool meta = qr.is_meta() && runtime->get_dry_run();
    DJ_HOST_ASSERT(meta || device.type() == c10::DeviceType::PrivateUse1);
    const c10::OptionalDeviceGuard guard(meta ? std::nullopt : std::optional(device));
    DJ_HOST_ASSERT(runtime->get_npu_arch() == 3510, "requires Ascend 950");
    const bool nz = validate_inputs(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                    latent, wk, norm_weight, positions, cos_sin_cache, slots,
                                    index_k_cache, softmax_scale, eps);
    DJ_HOST_ASSERT(!use_ascend_kv_layout && sorted_index, "index_prolog writes logical DATA | SF pages");
    DJ_HOST_ASSERT(topk > 0 && topk <= 4096 && max_context_len <= INT32_MAX);
    DJ_HOST_ASSERT(qr.dim() == 2 && qr.size(0) > 0 && qr.size(0) <= 262144);
    const uint32_t t = qr.size(0), s = latent.size(0), h = latent.size(1);
    const int blocks = runtime->get_num_sms();
    const auto schedule = plan(t, s, h, blocks, runtime->get_npu_arch());
    DJ_HOST_ASSERT(index_k_cache.size(0) > 0 && (index_k_cache.size(1) == 64 || index_k_cache.size(1) == 128));
    const uint32_t page = index_k_cache.size(1);
    DJ_HOST_ASSERT(index_k_cache.storage_offset() % 4 == 0 && index_k_cache.stride(0) % 4 == 0);
    const auto check_table = [&](const torch::Tensor& v) {
        DJ_HOST_ASSERT(v.device() == device && v.scalar_type() == torch::kInt && !v.is_alias_of(index_k_cache));
        if (!meta)
            DJ_HOST_ASSERT(at_npu::native::get_npu_format(v) == ACL_FORMAT_ND);
    };
    check_table(context_lens);
    check_table(block_table);
    check_table(indices);
    DJ_HOST_ASSERT(context_lens.sizes() == at::IntArrayRef({t, 1}) && context_lens.is_contiguous());
    DJ_HOST_ASSERT(indices.sizes() == at::IntArrayRef({t}) && indices.is_contiguous());
    DJ_HOST_ASSERT(block_table.dim() == 2 && block_table.size(0) == t && block_table.stride(1) == 1 &&
                   block_table.stride(0) <= UINT32_MAX && block_table.size(1) >= (max_context_len + page - 1) / page);
    // Whole-row selection partitions T directly. Accept the existing API's metadata for interoperability.
    if (schedule_meta) {
        check_table(*schedule_meta);
        DJ_HOST_ASSERT(schedule_meta->sizes() == at::IntArrayRef({blocks + 1, 2}) && schedule_meta->is_contiguous());
    }
    const auto mode = paged_select_mode(32, topk, max_context_len);
    const bool project_q = mode != 4 || candidate_blocks.has_value();
    const auto a = ipqw::prepare(x, qr, wqb, ww, descale_qr, descale_wqb, rope_sin, rope_cos,
                                 std::nullopt, std::nullopt, std::nullopt,
                                 /*sparse_format=*/true, /*materialize=*/project_q);
    const auto block_topk = attention_api::check_candidate_output(candidate_blocks, a.q_result, 32, 128,
                                                                  max_context_len, topk, candidate_block_size);
    if (candidate_blocks) {
        check_table(*candidate_blocks);
        for (const auto* v : {&x, &qr, &wqb, &ww, &descale_qr, &descale_wqb, &rope_sin, &rope_cos,
                              &latent, &wk, &norm_weight, &positions, &cos_sin_cache, &slots,
                              &context_lens, &block_table, &indices})
            DJ_HOST_ASSERT(!candidate_blocks->is_alias_of(*v));
        DJ_HOST_ASSERT(!schedule_meta || !candidate_blocks->is_alias_of(*schedule_meta));
    }
    const uint32_t stride = align(topk, 8u);
    auto tokens = torch::empty_strided({t, topk}, {stride, 1}, qr.options().dtype(torch::kInt));
    const auto code = std::format(R"(
#include <deep_gemm/index_prolog_paged_mqa_logits_topk.hpp>
static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::index_prolog::paged_kernel<
        {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}
)", h, nz, positions.scalar_type() == torch::kLong, cos_sin_cache.size(1), is_neox, schedule.rows,
        page, block_topk ? 0u : mode, candidate_block_size, blocks);
    constexpr auto name = "index_prolog_paged_mqa_logits_topk";
    if (runtime->get_dry_run()) {
        jit->compile_without_load(name, code);
    } else {
        const auto kernel = jit->compile(name, code);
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
                    context_lens.data_ptr(), block_table.data_ptr(), uint32_t(block_table.stride(0)),
                    indices.data_ptr(), max_context_len, topk, stride, tokens.data_ptr(),
                    candidate_blocks ? candidate_blocks->data_ptr() : nullptr, block_topk);
    }
    return {tokens, index_k_cache};
}

static void register_paged_topk(pybind11::module_& m) {
    namespace py = pybind11;
    m.def("index_prolog_paged_mqa_logits_topk", &paged_topk, R"doc(
Project Q/W, update K in place and select logical positions from the updated paged cache.
Returns (sorted int32 token indices padded with INT_MAX, index_k_cache).
Use logical DATA | SF pages of size 64 or 128. Consecutive equal request IDs must
share the same page mapping through the longest context in their group.
Whole-row selection does not require schedule_meta. Optional candidate_blocks
follows fp8_fp4_paged_mqa_logits_topk and must have independent storage.
)doc", py::arg("x"), py::arg("qr"), py::arg("wqb"), py::arg("ww"), py::arg("descale_qr"),
          py::arg("descale_wqb"), py::arg("rope_sin"), py::arg("rope_cos"), py::arg("latent"),
          py::arg("wk"), py::arg("norm_weight"), py::arg("positions"), py::arg("cos_sin_cache"),
          py::arg("slots"), py::arg("index_k_cache"), py::kw_only(), py::arg("softmax_scale"),
          py::arg("eps"), py::arg("is_neox") = false,
          py::arg("context_lens"), py::arg("block_table"), py::arg("max_context_len"),
          py::arg("indices"), py::arg("topk"), py::arg("schedule_meta") = py::none(),
          py::arg("use_ascend_kv_layout") = false, py::arg("sorted_index") = true,
          py::arg("candidate_blocks") = py::none(), py::arg("candidate_block_size") = 0);
}

} // namespace deep_gemm::index_prolog
