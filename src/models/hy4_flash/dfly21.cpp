// Native CUDA DFly2.1 speculative block drafter for Tencent Hy4-Flash.
// Ported and adapted from chonk.cpp (donor-v242: new/src/chonk/dfly21.{h,cpp}, MIT).

#include "models/hy4_flash/dfly21.h"

#include "core/device_wait.h"
#include "models/hy4_flash/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::models::hy4_flash {
namespace {

namespace gguf = ops::gguf;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("hy4_flash dfly21: ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

struct GgufTensorDesc {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type   = 0;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

struct DevMatrix {
    DeviceBuffer buf;
    gguf::GgmlType ggml    = gguf::GgmlType::Q4_K;
    int rows               = 0;
    int k                  = 0;
    std::int64_t row_bytes = 0;
    bool valid             = false;
};

struct DevVecF32 {
    DeviceBuffer buf;
    std::size_t count = 0;
    [[nodiscard]] const float* ptr() const noexcept {
        return static_cast<const float*>(buf.p);
    }
};

struct DflyLayer {
    DevVecF32 attn_norm, q_a_norm, kv_a_norm, sinks, post_attn_norm, ffn_norm;
    DevMatrix q_a, q_b, kv_a_mqa, attn_gate, attn_output;
    DevMatrix ffn_gate, ffn_up, ffn_down;
    DeviceBuffer k_b_bf16; // [heads][kv_lora][qk_nope] BF16
    DeviceBuffer v_b_bf16; // [heads][v_dim][kv_lora] BF16
};

std::uint64_t gguf_tensor_bytes(const std::vector<std::uint64_t>& dims, std::uint32_t type) {
    if (dims.empty()) { return 0; }
    std::uint64_t ne0   = dims[0];
    std::uint64_t nrows = 1;
    for (std::size_t i = 1; i < dims.size(); ++i) { nrows *= dims[i]; }
    if (type == 0) { return ne0 * nrows * 4ULL; } // F32
    if (type == 1 || type == 30) { return ne0 * nrows * 2ULL; } // F16 / BF16
    const auto bs = gguf::block_shape(static_cast<gguf::GgmlType>(type));
    if (bs.elements <= 0 || ne0 % std::uint64_t(bs.elements) != 0) {
        throw std::runtime_error("dfly21 gguf: unsupported tensor type " + std::to_string(type) +
                                 " or misaligned ne0=" + std::to_string(ne0));
    }
    return (ne0 / std::uint64_t(bs.elements)) * std::uint64_t(bs.bytes) * nrows;
}

class GgufReader {
public:
    explicit GgufReader(const std::filesystem::path& path) : file_(path, std::ios::binary) {
        if (!file_) {
            throw std::runtime_error("dfly21: cannot open GGUF file " + path.string());
        }
        char magic[4]{};
        read_exact(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) {
            throw std::runtime_error("dfly21: invalid GGUF magic in " + path.string());
        }
        const auto version   = read_pod<std::uint32_t>();
        const auto n_tensors = read_pod<std::uint64_t>();
        const auto n_kv      = read_pod<std::uint64_t>();
        if (version != 2 && version != 3) {
            throw std::runtime_error("dfly21: unsupported GGUF version " + std::to_string(version));
        }

        for (std::uint64_t i = 0; i < n_kv; ++i) {
            const std::string key = read_str();
            const auto vtype      = read_pod<std::uint32_t>();
            parse_kv(key, vtype);
        }

        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            GgufTensorDesc desc;
            desc.name         = read_str();
            const auto n_dims = read_pod<std::uint32_t>();
            desc.dims.resize(n_dims);
            for (std::uint32_t d = 0; d < n_dims; ++d) { desc.dims[d] = read_pod<std::uint64_t>(); }
            desc.type   = read_pod<std::uint32_t>();
            desc.offset = read_pod<std::uint64_t>();
            desc.bytes  = gguf_tensor_bytes(desc.dims, desc.type);
            tensors_.emplace(desc.name, std::move(desc));
        }
        const std::uint64_t cur = static_cast<std::uint64_t>(file_.tellg());
        data_offset_            = ((cur + alignment_ - 1) / alignment_) * alignment_;
    }

    Dfly21Hparams hparams;

    [[nodiscard]] const GgufTensorDesc* find(const std::string& name) const {
        auto it = tensors_.find(name);
        return it == tensors_.end() ? nullptr : &it->second;
    }

    void read_tensor(const GgufTensorDesc& desc, std::vector<std::byte>& out) {
        out.resize(std::size_t(desc.bytes));
        file_.seekg(static_cast<std::streamoff>(data_offset_ + desc.offset), std::ios::beg);
        if (!file_) {
            throw std::runtime_error("dfly21: seek failed for tensor " + desc.name);
        }
        read_exact(out.data(), std::size_t(desc.bytes));
    }

private:
    std::ifstream file_;
    std::uint64_t alignment_   = 32;
    std::uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GgufTensorDesc> tensors_;

    void read_exact(void* dst, std::size_t bytes) {
        if (bytes == 0) { return; }
        file_.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!file_) { throw std::runtime_error("dfly21: unexpected EOF reading GGUF"); }
    }

    template <class T>
    T read_pod() {
        T v{};
        read_exact(&v, sizeof(T));
        return v;
    }

    std::string read_str() {
        const auto len = read_pod<std::uint64_t>();
        std::string s(std::size_t(len), char(0));
        read_exact(s.data(), std::size_t(len));
        return s;
    }

    void skip_scalar(std::uint32_t t) {
        switch (t) {
        case 0: case 1: case 7: (void)read_pod<std::uint8_t>(); break;
        case 2: case 3: (void)read_pod<std::uint16_t>(); break;
        case 4: case 5: case 6: (void)read_pod<std::uint32_t>(); break;
        case 8: (void)read_str(); break;
        case 10: case 11: case 12: (void)read_pod<std::uint64_t>(); break;
        case 9: {
            const auto et  = read_pod<std::uint32_t>();
            const auto cnt = read_pod<std::uint64_t>();
            for (std::uint64_t j = 0; j < cnt; ++j) { skip_scalar(et); }
            break;
        }
        default:
            throw std::runtime_error("dfly21: unknown GGUF KV type " + std::to_string(t));
        }
    }

    std::int64_t read_int_scalar(std::uint32_t t) {
        switch (t) {
        case 0: return read_pod<std::uint8_t>();
        case 1: return read_pod<std::int8_t>();
        case 2: return read_pod<std::uint16_t>();
        case 3: return read_pod<std::int16_t>();
        case 4: return read_pod<std::uint32_t>();
        case 5: return read_pod<std::int32_t>();
        case 10: return static_cast<std::int64_t>(read_pod<std::uint64_t>());
        case 11: return read_pod<std::int64_t>();
        default:
            throw std::runtime_error("dfly21: expected int KV type, got " + std::to_string(t));
        }
    }

    void parse_kv(const std::string& key, std::uint32_t t) {
        if (key == "general.alignment") {
            alignment_ = static_cast<std::uint64_t>(read_int_scalar(t));
            return;
        }
        if (key == "hy_v4_flash_dfly.embedding_length") { hparams.n_embd = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.block_count") { hparams.n_layer = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.feed_forward_length") { hparams.n_ff = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.head_count") { hparams.n_head = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.head_count_kv") { hparams.n_head_kv = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.q_lora_rank") { hparams.q_lora_rank = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.kv_lora_rank") { hparams.kv_lora_rank = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.key_length_mla") { hparams.qk_head_dim = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.value_length_mla") { hparams.v_head_dim = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.rope.dimension_count") { hparams.rope_dim = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.vocab_size") { hparams.vocab_size = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "hy_v4_flash_dfly.attention.layer_norm_rms_epsilon") {
            hparams.rms_norm_eps = (t == 6) ? read_pod<float>() : float(read_pod<double>());
            return;
        }
        if (key == "dfly2.block_size") { hparams.block_size = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.mask_token_id") { hparams.mask_token_id = std::int32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.target_index_topk") { hparams.target_index_topk = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.mtp_fusion" && t == 8) { hparams.mtp_fusion = read_str(); return; }
        if (key == "dfly2.sample_from_anchor" && t == 7) { hparams.sample_from_anchor = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.attn_post_proj_norm" && t == 7) { hparams.attn_post_proj_norm = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.attn_causal" && t == 7) { hparams.attn_causal = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.gated_mla" && t == 7) { hparams.gated_mla = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.learnable_sink" && t == 7) { hparams.learnable_sink = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.enable_logit_correction" && t == 7) { hparams.enable_logit_correction = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.logit_correction_rank") { hparams.lc_rank = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.logit_correction_intermediate_size") { hparams.lc_intermediate = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.logit_correction_num_slots") { hparams.lc_num_slots = std::uint32_t(read_int_scalar(t)); return; }
        if (key == "dfly2.enable_confidence_head" && t == 7) { hparams.enable_confidence_head = read_pod<std::uint8_t>() != 0; return; }
        if (key == "dfly2.confidence_head_with_lc" && t == 7) { hparams.confidence_head_with_lc = read_pod<std::uint8_t>() != 0; return; }
        if ((key == "dfly2.target_kv_layers" || key == "dfly2.target_index_layers") && t == 9) {
            const auto et  = read_pod<std::uint32_t>();
            const auto cnt = read_pod<std::uint64_t>();
            std::vector<std::int32_t> vals(static_cast<std::size_t>(cnt));
            for (std::uint64_t j = 0; j < cnt; ++j) {
                vals[std::size_t(j)] = std::int32_t(read_int_scalar(et));
            }
            if (key == "dfly2.target_kv_layers") { hparams.target_kv_layers = std::move(vals); }
            else { hparams.target_index_layers = std::move(vals); }
            return;
        }
        skip_scalar(t);
    }
};

void rmsnorm_ref(const float* x, const float* w, float* out, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) { ss += double(x[i]) * double(x[i]); }
    const double inv = 1.0 / std::sqrt(ss / double(n) + double(eps));
    for (int i = 0; i < n; ++i) { out[i] = float(double(x[i]) * inv * double(w[i])); }
}

} // namespace

struct Dfly21Drafter::Impl {
    Dfly21Hparams hp;
    std::uint32_t max_draft = 7;
    std::uint64_t vram_bytes = 0;

    DevVecF32 output_norm;
    DevVecF32 mtp_enorm, mtp_hnorm, mtp_gate, mtp_gate1, mtp_gate2;
    DevMatrix mtp_eh_proj;

    DevVecF32 lc_hidden_norm, lc_embed_norm, lc_slot_scale;
    DevMatrix lc_gate, lc_up, lc_down, lc_out;

    DevVecF32 conf_proj, conf_proj_b;
    std::vector<DflyLayer> layers;

    int max_q = 8;
    DeviceBuffer d_tokens, d_pos, d_slots;
    DeviceBuffer d_raw_emb, d_h, d_norm_bf16;
    DeviceBuffer d_cat_2d_f32, d_fused_f32;
    DeviceBuffer d_q_a, d_q_a_bf16, d_q_b, d_q_nope_bf16, d_q_pe, d_q_abs, d_q_packed;
    DeviceBuffer d_kv_pe, d_draft_k;
    DeviceBuffer d_attn_lat, d_attn_v, d_attn_gate, d_attn_gated, d_sub_out;
    DeviceBuffer d_ffn_gate, d_ffn_up, d_ffn_mid;
    DeviceBuffer d_out_h_f32, d_out_h_bf16, d_base_logits;
    DeviceBuffer d_e_prev, d_lc_gate, d_lc_up, d_lc_mid, d_lc_low;
    DeviceBuffer d_guard_bf16, d_guard_scale, d_vec_act;
    DeviceBuffer d_argmax_val, d_argmax_idx;
    DeviceBuffer d_out_toks, d_out_conf;
    std::unique_ptr<PinnedHostBuffer> h_in_meta;
    std::unique_ptr<PinnedHostBuffer> h_out_res;

    DeviceBuffer alloc(std::size_t bytes) {
        const std::size_t sz = ((std::max<std::size_t>(bytes, 256) + 255) / 256) * 256;
        vram_bytes += sz;
        return DeviceBuffer(sz);
    }

    DevVecF32 load_f32(GgufReader& r, const std::string& name, std::vector<std::byte>& tmp,
                       bool required = true) {
        const auto* d = r.find(name);
        if (!d) {
            if (required) { throw std::runtime_error("dfly21: missing tensor " + name); }
            return {};
        }
        if (d->type != 0) {
            throw std::runtime_error("dfly21: expected F32 for " + name);
        }
        r.read_tensor(*d, tmp);
        DevVecF32 v;
        v.count = std::size_t(d->bytes / 4);
        v.buf   = alloc(std::size_t(d->bytes));
        v.buf.copy_from_host(tmp.data(), std::size_t(d->bytes));
        return v;
    }

    DevMatrix load_mat(GgufReader& r, const std::string& name, std::vector<std::byte>& tmp,
                       bool required = true) {
        const auto* d = r.find(name);
        if (!d) {
            if (required) { throw std::runtime_error("dfly21: missing matrix " + name); }
            return {};
        }
        if (d->dims.size() != 2) {
            throw std::runtime_error("dfly21: expected 2D tensor for " + name);
        }
        r.read_tensor(*d, tmp);
        DevMatrix m;
        m.ggml = static_cast<gguf::GgmlType>(d->type);
        m.k    = int(d->dims[0]);
        m.rows = int(d->dims[1]);
        const auto bs = gguf::block_shape(m.ggml);
        m.row_bytes = std::int64_t(m.k / bs.elements) * bs.bytes;
        m.buf       = alloc(std::size_t(d->bytes));
        m.buf.copy_from_host(tmp.data(), std::size_t(d->bytes));
        m.valid     = true;
        return m;
    }

    void project_bf16_to_f32(const DevMatrix& m, const __nv_bfloat16* x, int cols, float* out,
                             cudaStream_t stream) {
        const bool guard         = gguf::vector_activation_f16_sums(m.ggml);
        const __nv_bfloat16* xin = x;
        if (guard) {
            check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(cols) * m.k * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "dfly guard copy");
            kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, cols,
                                   static_cast<float*>(d_guard_scale.p), stream);
            xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
        }
        const bool trans = gguf::vector_activation_transposed(m.ggml, cols);
        gguf::quantize_vector_activation(xin, m.k, cols, nullptr, d_vec_act.p, stream, trans);
        gguf::VectorOutput vo;
        vo.f32           = out;
        vo.column_stride = m.rows;
        gguf::vector_product(m.ggml, m.buf.p, m.row_bytes, m.rows, m.k, d_vec_act.p, cols, vo,
                             stream);
        if (guard) {
            kernels::unscale_columns(out, m.rows, m.rows, cols,
                                     static_cast<const float*>(d_guard_scale.p), stream);
        }
    }

    void project_f32_quantized(const DevMatrix& m, const void* quantized_act, int cols, float* out,
                               gguf::Epilogue epilogue, cudaStream_t stream) {
        gguf::VectorOutput vo;
        vo.f32           = out;
        vo.column_stride = m.rows;
        vo.epilogue      = epilogue;
        gguf::vector_product(m.ggml, m.buf.p, m.row_bytes, m.rows, m.k, quantized_act, cols, vo,
                             stream);
    }

    void project_target_f32(const Dfly21TargetMatrix& m, const __nv_bfloat16* x, int cols,
                            float* out, cudaStream_t stream) {
        if (m.is_bf16) {
            kernels::gemm_bf16_f32(m.rows, cols, m.k, static_cast<const __nv_bfloat16*>(m.data), x,
                                   out, stream);
            return;
        }
        const bool guard         = gguf::vector_activation_f16_sums(m.ggml);
        const __nv_bfloat16* xin = x;
        if (guard) {
            check_cuda(cudaMemcpyAsync(d_guard_bf16.p, x, std::size_t(cols) * m.k * 2,
                                       cudaMemcpyDeviceToDevice, stream),
                       "dfly target guard copy");
            kernels::guard_columns(static_cast<__nv_bfloat16*>(d_guard_bf16.p), m.k, cols,
                                   static_cast<float*>(d_guard_scale.p), stream);
            xin = static_cast<const __nv_bfloat16*>(d_guard_bf16.p);
        }
        const bool trans = gguf::vector_activation_transposed(m.ggml, cols);
        gguf::quantize_vector_activation(xin, m.k, cols, nullptr, d_vec_act.p, stream, trans);
        gguf::VectorOutput vo;
        vo.f32           = out;
        vo.column_stride = m.rows;
        gguf::vector_product(m.ggml, m.data, m.row_bytes, m.rows, m.k, d_vec_act.p, cols, vo,
                             stream);
        if (guard) {
            kernels::unscale_columns(out, m.rows, m.rows, cols,
                                     static_cast<const float*>(d_guard_scale.p), stream);
        }
    }
};

Dfly21Drafter::Dfly21Drafter(const std::filesystem::path& gguf_path, cudaStream_t stream)
    : impl_(std::make_unique<Impl>()) {
    GgufReader reader(gguf_path);
    auto& p = *impl_;
    p.hp    = reader.hparams;
    if (p.hp.target_index_layers.empty()) { p.hp.target_index_layers = p.hp.target_kv_layers; }
    if (p.hp.block_size < 2 || p.hp.target_kv_layers.size() != p.hp.n_layer) {
        throw std::runtime_error("dfly21: invalid hparams in " + gguf_path.string());
    }
    const std::uint32_t bs_max = p.hp.block_size - 1;
    p.max_draft = p.hp.enable_logit_correction ? std::min(bs_max, p.hp.lc_num_slots) : bs_max;
    p.max_q     = int(p.hp.sample_from_anchor ? p.max_draft : p.max_draft + 1);

    std::vector<std::byte> tmp;
    p.output_norm = p.load_f32(reader, "output_norm.weight", tmp);
    p.mtp_enorm   = p.load_f32(reader, "dfly2.mtp_enorm.weight", tmp);
    p.mtp_hnorm   = p.load_f32(reader, "dfly2.mtp_hnorm.weight", tmp);
    p.mtp_eh_proj = p.load_mat(reader, "dfly2.mtp_eh_proj.weight", tmp);
    p.mtp_gate    = p.load_f32(reader, "dfly2.mtp_gate.weight", tmp);
    const bool f012 = (p.hp.mtp_fusion == "fuse012");
    p.mtp_gate1   = p.load_f32(reader, "dfly2.mtp_gate1.weight", tmp, f012);
    p.mtp_gate2   = p.load_f32(reader, "dfly2.mtp_gate2.weight", tmp, f012);

    if (p.hp.enable_logit_correction) {
        p.lc_hidden_norm = p.load_f32(reader, "dfly2.lc_hidden_norm.weight", tmp);
        p.lc_embed_norm  = p.load_f32(reader, "dfly2.lc_embed_norm.weight", tmp);
        p.lc_gate        = p.load_mat(reader, "dfly2.lc_gate.weight", tmp);
        p.lc_up          = p.load_mat(reader, "dfly2.lc_up.weight", tmp);
        p.lc_down        = p.load_mat(reader, "dfly2.lc_down.weight", tmp);
        p.lc_out         = p.load_mat(reader, "dfly2.lc_out.weight", tmp);
        p.lc_slot_scale  = p.load_f32(reader, "dfly2.lc_slot_scale.weight", tmp);
    }
    if (p.hp.enable_confidence_head) {
        p.conf_proj   = p.load_f32(reader, "dfly2.conf_proj.weight", tmp);
        p.conf_proj_b = p.load_f32(reader, "dfly2.conf_proj.bias", tmp, false);
    }

    const int heads    = int(p.hp.n_head);
    const int kv_lora  = int(p.hp.kv_lora_rank);
    const int qk_nope  = int(p.hp.qk_head_dim - p.hp.rope_dim);
    const int v_dim    = int(p.hp.v_head_dim);
    const int kvb_rows = heads * (qk_nope + v_dim);

    p.layers.resize(p.hp.n_layer);
    {
        DeviceBuffer tmp_kv_b_bf16(std::size_t(kvb_rows) * kv_lora * sizeof(__nv_bfloat16));
        for (std::uint32_t il = 0; il < p.hp.n_layer; ++il) {
            const std::string pre = "blk." + std::to_string(il) + ".";
            auto& L               = p.layers[il];
            L.attn_norm           = p.load_f32(reader, pre + "attn_norm.weight", tmp);
            L.q_a                 = p.load_mat(reader, pre + "attn_q_a.weight", tmp);
            L.q_a_norm            = p.load_f32(reader, pre + "attn_q_a_norm.weight", tmp);
            L.q_b                 = p.load_mat(reader, pre + "attn_q_b.weight", tmp);
            L.kv_a_mqa            = p.load_mat(reader, pre + "attn_kv_a_mqa.weight", tmp);
            L.kv_a_norm           = p.load_f32(reader, pre + "attn_kv_a_norm.weight", tmp);
            if (p.hp.learnable_sink) {
                L.sinks = p.load_f32(reader, pre + "attn_sinks.weight", tmp);
            }
            if (p.hp.gated_mla) {
                L.attn_gate = p.load_mat(reader, pre + "attn_gate.weight", tmp);
            }
            L.attn_output = p.load_mat(reader, pre + "attn_output.weight", tmp);
            if (p.hp.attn_post_proj_norm) {
                L.post_attn_norm = p.load_f32(reader, pre + "post_attention_norm.weight", tmp);
            }
            L.ffn_norm = p.load_f32(reader, pre + "ffn_norm.weight", tmp);
            L.ffn_gate = p.load_mat(reader, pre + "ffn_gate.weight", tmp);
            L.ffn_up   = p.load_mat(reader, pre + "ffn_up.weight", tmp);
            L.ffn_down = p.load_mat(reader, pre + "ffn_down.weight", tmp);

            const auto* kvb_desc = reader.find(pre + "attn_kv_b.weight");
            if (!kvb_desc) {
                throw std::runtime_error("dfly21: missing " + pre + "attn_kv_b.weight");
            }
            reader.read_tensor(*kvb_desc, tmp);
            DeviceBuffer tmp_raw(std::size_t(kvb_desc->bytes));
            tmp_raw.copy_from_host(tmp.data(), std::size_t(kvb_desc->bytes));
            const auto kvb_type   = static_cast<gguf::GgmlType>(kvb_desc->type);
            const auto bs         = gguf::block_shape(kvb_type);
            const std::int64_t rb = std::int64_t(kv_lora / bs.elements) * bs.bytes;
            gguf::dequantize_rows(kvb_type, tmp_raw.p, rb, kv_lora, nullptr, kvb_rows,
                                  static_cast<__nv_bfloat16*>(tmp_kv_b_bf16.p), kv_lora, stream);
            L.k_b_bf16 = p.alloc(std::size_t(heads) * kv_lora * qk_nope * sizeof(__nv_bfloat16));
            L.v_b_bf16 = p.alloc(std::size_t(heads) * v_dim * kv_lora * sizeof(__nv_bfloat16));
            kernels::dfly21_split_kv_b_bf16(
                static_cast<const __nv_bfloat16*>(tmp_kv_b_bf16.p), heads, qk_nope, v_dim, kv_lora,
                static_cast<__nv_bfloat16*>(L.k_b_bf16.p),
                static_cast<__nv_bfloat16*>(L.v_b_bf16.p), stream);
            check_cuda(cudaStreamSynchronize(stream), "dfly21 split kv_b sync");
        }
    }

    const int Q       = p.max_q;
    const int H       = int(p.hp.n_embd);
    const int q_lora  = int(p.hp.q_lora_rank);
    const int qk_rope = int(p.hp.rope_dim);
    const int lat_dim = kv_lora + qk_rope;
    const int n_ff    = int(p.hp.n_ff);
    const int max_k   = std::max({2 * H, heads * v_dim, n_ff, int(p.hp.lc_intermediate)});

    p.d_tokens = p.alloc(std::size_t(Q) * 4);
    p.d_pos    = p.alloc(std::size_t(Q) * 4);
    p.d_slots  = p.alloc(std::size_t(Q) * 4);
    {
        std::vector<std::int32_t> slots(static_cast<std::size_t>(Q));
        for (int i = 0; i < Q; ++i) { slots[std::size_t(i)] = i; }
        p.d_slots.copy_from_host(slots.data(), std::size_t(Q) * 4);
    }
    p.d_raw_emb     = p.alloc(std::size_t(Q) * H * 4);
    p.d_h           = p.alloc(std::size_t(Q) * H * 4);
    p.d_norm_bf16   = p.alloc(std::size_t(Q) * H * 2);
    p.d_cat_2d_f32  = p.alloc(std::size_t(2 * H) * 4);
    p.d_fused_f32   = p.alloc(std::size_t(H) * 4);
    p.d_q_a         = p.alloc(std::size_t(Q) * q_lora * 4);
    p.d_q_a_bf16    = p.alloc(std::size_t(Q) * q_lora * 2);
    p.d_q_b         = p.alloc(std::size_t(Q) * heads * (qk_nope + qk_rope) * 4);
    p.d_q_nope_bf16 = p.alloc(std::size_t(Q) * heads * qk_nope * 2);
    p.d_q_pe        = p.alloc(std::size_t(Q) * heads * qk_rope * 4);
    p.d_q_abs       = p.alloc(std::size_t(Q) * heads * kv_lora * 4);
    p.d_q_packed    = p.alloc(std::size_t(Q) * heads * lat_dim * 2);
    p.d_kv_pe       = p.alloc(std::size_t(Q) * lat_dim * 4);
    p.d_draft_k     = p.alloc(std::size_t(Q) * lat_dim * 2);
    p.d_attn_lat    = p.alloc(std::size_t(Q) * heads * kv_lora * 2);
    p.d_attn_v      = p.alloc(std::size_t(Q) * heads * v_dim * 4);
    p.d_attn_gate   = p.alloc(std::size_t(Q) * heads * v_dim * 4);
    p.d_attn_gated  = p.alloc(std::size_t(Q) * heads * v_dim * 2);
    p.d_sub_out     = p.alloc(std::size_t(Q) * H * 4);
    p.d_ffn_gate    = p.alloc(std::size_t(Q) * n_ff * 4);
    p.d_ffn_up      = p.alloc(std::size_t(Q) * n_ff * 4);
    p.d_ffn_mid     = p.alloc(std::size_t(Q) * n_ff * 2);
    p.d_out_h_f32   = p.alloc(std::size_t(Q) * H * 4);
    p.d_out_h_bf16  = p.alloc(std::size_t(Q) * H * 2);
    p.d_base_logits = p.alloc(std::size_t(Q) * p.hp.vocab_size * 4);
    p.d_e_prev      = p.alloc(std::size_t(H) * 4);
    p.d_lc_gate     = p.alloc(std::size_t(p.hp.lc_intermediate) * 4);
    p.d_lc_up       = p.alloc(std::size_t(p.hp.lc_intermediate) * 4);
    p.d_lc_mid      = p.alloc(std::size_t(p.hp.lc_intermediate) * 2);
    p.d_lc_low      = p.alloc(std::size_t(p.hp.lc_rank) * 4);
    p.d_guard_bf16  = p.alloc(std::size_t(Q) * max_k * 2);
    p.d_guard_scale = p.alloc(std::size_t(Q) * 4);
    p.d_vec_act     = p.alloc(gguf::vector_activation_bytes(max_k, Q));
    p.d_argmax_val  = p.alloc(64 * 4);
    p.d_argmax_idx  = p.alloc(64 * 4);
    p.d_out_toks    = p.alloc(std::size_t(Q) * 4);
    p.d_out_conf    = p.alloc(std::size_t(Q) * 4);
    p.h_in_meta     = std::make_unique<PinnedHostBuffer>(std::size_t(2 * Q) * 4);
    p.h_out_res     = std::make_unique<PinnedHostBuffer>(std::size_t(2 * Q) * 4);

    std::fprintf(stderr,
                 "hy4_flash dfly21: loaded %s (%u layers, block=%u, max_draft=%u, lc=%d, conf=%d, "
                 "VRAM=%.1f MiB)\n",
                 gguf_path.c_str(), p.hp.n_layer, p.hp.block_size, p.max_draft,
                 int(p.hp.enable_logit_correction), int(p.hp.enable_confidence_head),
                 double(p.vram_bytes) / 1048576.0);
}

Dfly21Drafter::~Dfly21Drafter() = default;

const Dfly21Hparams& Dfly21Drafter::hparams() const noexcept { return impl_->hp; }
std::uint32_t Dfly21Drafter::max_draft_tokens() const noexcept { return impl_->max_draft; }
std::uint64_t Dfly21Drafter::vram_bytes() const noexcept { return impl_->vram_bytes; }

void Dfly21Drafter::run_selftest(cudaStream_t stream) const {
    const auto& p   = *impl_;
    const int d     = int(p.hp.n_embd);
    const int rk    = int(p.hp.lc_rank);
    const float eps = p.hp.rms_norm_eps;

    std::vector<float> a(d), wa(d), b(d), wb(d), cat_ref(2 * d), cat_gpu(2 * d);
    for (int i = 0; i < d; ++i) {
        a[i]  = std::sin(0.013F * float(i + 1));
        wa[i] = 0.8F + 0.2F * std::cos(0.007F * float(i));
        b[i]  = std::cos(0.017F * float(i + 3));
        wb[i] = 1.1F - 0.15F * std::sin(0.011F * float(i));
    }
    rmsnorm_ref(a.data(), wa.data(), cat_ref.data(), d, eps);
    rmsnorm_ref(b.data(), wb.data(), cat_ref.data() + d, d, eps);

    DeviceBuffer da(d * 4), dwa(d * 4), db(d * 4), dwb(d * 4), dcat(2 * d * 4);
    da.copy_from_host(a.data(), d * 4);
    dwa.copy_from_host(wa.data(), d * 4);
    db.copy_from_host(b.data(), d * 4);
    dwb.copy_from_host(wb.data(), d * 4);
    kernels::dfly21_rmsnorm_concat_f32(static_cast<const float*>(da.p),
                                       static_cast<const float*>(dwa.p),
                                       static_cast<const float*>(db.p),
                                       static_cast<const float*>(dwb.p), d, eps,
                                       static_cast<float*>(dcat.p), stream);
    check_cuda(cudaMemcpyAsync(cat_gpu.data(), dcat.p, 2 * d * 4, cudaMemcpyDeviceToHost, stream),
               "selftest cat D2H");
    check_cuda(cudaStreamSynchronize(stream), "selftest sync 1");
    float max_err = 0.0F;
    for (int i = 0; i < 2 * d; ++i) {
        max_err = std::max(max_err, std::fabs(cat_ref[i] - cat_gpu[i]));
    }
    if (!std::isfinite(max_err) || max_err > 1e-4F) {
        throw std::runtime_error("dfly21 selftest rmsnorm_concat failed, err=" +
                                 std::to_string(max_err));
    }

    if (p.hp.enable_confidence_head) {
        std::vector<float> lc(rk);
        for (int i = 0; i < rk; ++i) { lc[i] = 0.25F * std::sin(0.03F * float(i + 1)); }
        std::vector<float> cw(p.conf_proj.count);
        check_cuda(cudaMemcpy(cw.data(), p.conf_proj.ptr(), cw.size() * 4, cudaMemcpyDeviceToHost),
                   "selftest cw");
        float cb = 0.0F;
        if (p.conf_proj_b.count > 0) {
            check_cuda(cudaMemcpy(&cb, p.conf_proj_b.ptr(), 4, cudaMemcpyDeviceToHost),
                       "selftest cb");
        }
        double acc = cb;
        for (int i = 0; i < d; ++i) { acc += double(a[i]) * double(cw[i]); }
        if (p.hp.confidence_head_with_lc) {
            for (int i = 0; i < rk; ++i) { acc += double(lc[i]) * double(cw[d + i]); }
        }
        const float prob_ref = float(1.0 / (1.0 + std::exp(-acc)));

        DeviceBuffer dlc(rk * 4), dp(4);
        dlc.copy_from_host(lc.data(), rk * 4);
        kernels::dfly21_confidence_head(
            static_cast<const float*>(da.p), static_cast<const float*>(dlc.p), p.conf_proj.ptr(),
            p.conf_proj_b.count > 0 ? p.conf_proj_b.ptr() : nullptr, d, rk,
            p.hp.confidence_head_with_lc, static_cast<float*>(dp.p), stream);
        float prob_gpu = 0.0F;
        check_cuda(cudaMemcpyAsync(&prob_gpu, dp.p, 4, cudaMemcpyDeviceToHost, stream),
                   "selftest prob D2H");
        check_cuda(cudaStreamSynchronize(stream), "selftest sync 2");
        if (!std::isfinite(prob_gpu) || std::fabs(prob_ref - prob_gpu) > 1e-5F) {
            throw std::runtime_error("dfly21 selftest conf_head failed");
        }
    }

    std::vector<__nv_bfloat16> probe_k(64), probe_v(64);
    check_cuda(cudaMemcpy(probe_k.data(), p.layers[0].k_b_bf16.p, 64 * 2, cudaMemcpyDeviceToHost),
               "selftest kb");
    check_cuda(cudaMemcpy(probe_v.data(), p.layers[0].v_b_bf16.p, 64 * 2, cudaMemcpyDeviceToHost),
               "selftest vb");
    float sum_abs = 0.0F;
    for (int i = 0; i < 64; ++i) {
        const float fk = __bfloat162float(probe_k[i]);
        const float fv = __bfloat162float(probe_v[i]);
        if (!std::isfinite(fk) || !std::isfinite(fv)) {
            throw std::runtime_error("dfly21 selftest: non-finite k_b/v_b");
        }
        sum_abs += std::fabs(fk) + std::fabs(fv);
    }
    if (sum_abs <= 0.0F) {
        throw std::runtime_error("dfly21 selftest: all-zero k_b/v_b");
    }
    std::fprintf(stderr, "hy4_flash dfly21: selftest PASSED (max_err=%.2e, kvb_sum=%.3f)\n",
                 max_err, sum_abs);
}

std::int32_t Dfly21Drafter::draft(const Dfly21DraftRequest& req) {
    auto& p = *impl_;
    if (!req.out_tokens || req.max_draft <= 0 || req.anchor_pos < 1 || !req.d_h_prev) {
        return 0;
    }
    if (req.hist_caches.size() != p.hp.n_layer || req.vis_pos.size() != p.hp.n_layer ||
        req.vis_count.size() != p.hp.n_layer) {
        return 0;
    }

    const int n_draft      = std::min<int>(req.max_draft, int(p.max_draft));
    const int Q            = p.hp.sample_from_anchor ? n_draft : (n_draft + 1);
    const int slot_off     = p.hp.sample_from_anchor ? 0 : 1;
    const int H            = int(p.hp.n_embd);
    const int heads        = int(p.hp.n_head);
    const int q_lora       = int(p.hp.q_lora_rank);
    const int kv_lora      = int(p.hp.kv_lora_rank);
    const int qk_rope      = int(p.hp.rope_dim);
    const int qk_nope      = int(p.hp.qk_head_dim - p.hp.rope_dim);
    const int v_dim        = int(p.hp.v_head_dim);
    const int n_ff         = int(p.hp.n_ff);
    const int vocab        = int(p.hp.vocab_size);
    const float eps        = p.hp.rms_norm_eps;
    const float attn_scale = 1.0F / std::sqrt(float(p.hp.qk_head_dim));
    cudaStream_t st        = req.stream;

    auto* h_tok = static_cast<std::int32_t*>(p.h_in_meta->data());
    auto* h_pos = h_tok + p.max_q;
    h_tok[0]    = req.anchor_token;
    for (int i = 1; i < Q; ++i) { h_tok[i] = p.hp.mask_token_id; }
    for (int i = 0; i < Q; ++i) { h_pos[i] = req.anchor_pos + i; }

    check_cuda(cudaMemcpyAsync(p.d_tokens.p, h_tok, std::size_t(Q) * 4, cudaMemcpyHostToDevice, st),
               "dfly tokens H2D");
    check_cuda(cudaMemcpyAsync(p.d_pos.p, h_pos, std::size_t(Q) * 4, cudaMemcpyHostToDevice, st),
               "dfly pos H2D");

    auto* d_raw_emb = static_cast<float*>(p.d_raw_emb.p);
    if (req.token_embedding.is_bf16) {
        kernels::gather_bf16_to_f32(static_cast<const __nv_bfloat16*>(req.token_embedding.data),
                                    static_cast<const std::int32_t*>(p.d_tokens.p), Q, H, H,
                                    d_raw_emb, st);
    } else {
        gguf::dequantize_rows(req.token_embedding.ggml, req.token_embedding.data,
                              req.token_embedding.row_bytes, H,
                              static_cast<const std::int32_t*>(p.d_tokens.p), Q, d_raw_emb, H, st);
    }
    auto* d_h = static_cast<float*>(p.d_h.p);
    check_cuda(cudaMemcpyAsync(d_h, d_raw_emb, std::size_t(Q) * H * 4, cudaMemcpyDeviceToDevice, st),
               "dfly raw_emb->h");

    kernels::dfly21_rmsnorm_concat_f32(d_raw_emb, p.mtp_enorm.ptr(), req.d_h_prev,
                                       p.mtp_hnorm.ptr(), H, eps,
                                       static_cast<float*>(p.d_cat_2d_f32.p), st);
    gguf::quantize_vector_activation_f32(static_cast<const float*>(p.d_cat_2d_f32.p), 2 * H, 1,
                                         nullptr, nullptr, p.d_vec_act.p, st);
    p.project_f32_quantized(p.mtp_eh_proj, p.d_vec_act.p, 1, static_cast<float*>(p.d_fused_f32.p),
                            gguf::Epilogue::Store, st);
    const bool f012 = (p.hp.mtp_fusion == "fuse012");
    kernels::dfly21_mtp_add_gates(d_h, static_cast<const float*>(p.d_fused_f32.p),
                                  p.mtp_gate.ptr(),
                                  f012 && p.mtp_gate1.count > 0 ? p.mtp_gate1.ptr() : nullptr,
                                  f012 && p.mtp_gate2.count > 0 ? p.mtp_gate2.ptr() : nullptr, Q, H,
                                  st);

    const auto* d_pos_ptr   = static_cast<const std::int32_t*>(p.d_pos.p);
    const auto* d_slots_ptr = static_cast<const std::int32_t*>(p.d_slots.p);

    for (std::uint32_t il = 0; il < p.hp.n_layer; ++il) {
        const auto& L = p.layers[il];

        kernels::rms_rows(d_h, H, H, Q, L.attn_norm.ptr(), eps,
                          static_cast<__nv_bfloat16*>(p.d_norm_bf16.p), nullptr, st);
        const auto* u_bf16 = static_cast<const __nv_bfloat16*>(p.d_norm_bf16.p);

        p.project_bf16_to_f32(L.q_a, u_bf16, Q, static_cast<float*>(p.d_q_a.p), st);
        kernels::rms_rows(static_cast<const float*>(p.d_q_a.p), q_lora, q_lora, Q, L.q_a_norm.ptr(),
                          eps, static_cast<__nv_bfloat16*>(p.d_q_a_bf16.p), nullptr, st);
        p.project_bf16_to_f32(L.q_b, static_cast<const __nv_bfloat16*>(p.d_q_a_bf16.p), Q,
                              static_cast<float*>(p.d_q_b.p), st);
        kernels::split_rotate_q(static_cast<const float*>(p.d_q_b.p), Q, heads, qk_nope, qk_rope,
                                d_pos_ptr, req.freq_sparse,
                                static_cast<__nv_bfloat16*>(p.d_q_nope_bf16.p),
                                static_cast<float*>(p.d_q_pe.p), st);
        kernels::batched_head_gemm_bf16_f32(
            Q, heads, kv_lora, qk_nope, static_cast<const __nv_bfloat16*>(p.d_q_nope_bf16.p),
            qk_nope, heads * qk_nope, static_cast<const __nv_bfloat16*>(L.k_b_bf16.p),
            static_cast<float*>(p.d_q_abs.p), kv_lora, heads * kv_lora, st);
        kernels::pack_absorbed_q(static_cast<const float*>(p.d_q_abs.p),
                                 static_cast<const float*>(p.d_q_pe.p), Q, heads, kv_lora, qk_rope,
                                 static_cast<__half*>(p.d_q_packed.p), st);

        p.project_bf16_to_f32(L.kv_a_mqa, u_bf16, Q, static_cast<float*>(p.d_kv_pe.p), st);
        kernels::mla_kv_post({static_cast<const float*>(p.d_kv_pe.p), Q, kv_lora, qk_rope,
                              L.kv_a_norm.ptr(), eps, d_pos_ptr, d_slots_ptr, req.freq_sparse,
                              static_cast<__half*>(p.d_draft_k.p), 0, nullptr, 0, 0},
                             st);

        kernels::dfly21_mla_attention(
            {static_cast<const __half*>(p.d_q_packed.p), Q, heads, kv_lora, qk_rope,
             req.hist_caches[il], req.anchor_pos, req.vis_pos[il], req.vis_count[il],
             static_cast<const __half*>(p.d_draft_k.p), p.hp.attn_causal,
             L.sinks.count > 0 ? L.sinks.ptr() : nullptr, attn_scale,
             static_cast<__nv_bfloat16*>(p.d_attn_lat.p)},
            st);

        kernels::batched_head_gemm_bf16_f32(
            Q, heads, v_dim, kv_lora, static_cast<const __nv_bfloat16*>(p.d_attn_lat.p), kv_lora,
            heads * kv_lora, static_cast<const __nv_bfloat16*>(L.v_b_bf16.p),
            static_cast<float*>(p.d_attn_v.p), v_dim, heads * v_dim, st);

        if (L.attn_gate.valid) {
            p.project_bf16_to_f32(L.attn_gate, u_bf16, Q, static_cast<float*>(p.d_attn_gate.p), st);
            kernels::mla_gate_mul(static_cast<const float*>(p.d_attn_v.p),
                                  static_cast<const float*>(p.d_attn_gate.p), Q, heads * v_dim,
                                  static_cast<__nv_bfloat16*>(p.d_attn_gated.p), st);
        } else {
            kernels::f32_to_bf16(static_cast<const float*>(p.d_attn_v.p),
                                 static_cast<__nv_bfloat16*>(p.d_attn_gated.p),
                                 std::int64_t(Q) * heads * v_dim, st);
        }
        p.project_bf16_to_f32(L.attn_output, static_cast<const __nv_bfloat16*>(p.d_attn_gated.p), Q,
                              static_cast<float*>(p.d_sub_out.p), st);
        kernels::dfly21_residual_norm_add(
            d_h, static_cast<const float*>(p.d_sub_out.p),
            L.post_attn_norm.count > 0 ? L.post_attn_norm.ptr() : nullptr, Q, H, eps, st);

        kernels::rms_rows(d_h, H, H, Q, L.ffn_norm.ptr(), eps,
                          static_cast<__nv_bfloat16*>(p.d_norm_bf16.p), nullptr, st);
        p.project_bf16_to_f32(L.ffn_gate, u_bf16, Q, static_cast<float*>(p.d_ffn_gate.p), st);
        p.project_bf16_to_f32(L.ffn_up, u_bf16, Q, static_cast<float*>(p.d_ffn_up.p), st);
        kernels::swiglu(static_cast<const float*>(p.d_ffn_gate.p),
                        static_cast<const float*>(p.d_ffn_up.p), Q, n_ff,
                        static_cast<__nv_bfloat16*>(p.d_ffn_mid.p), st);
        p.project_bf16_to_f32(L.ffn_down, static_cast<const __nv_bfloat16*>(p.d_ffn_mid.p), Q,
                              static_cast<float*>(p.d_sub_out.p), st);
        kernels::dfly21_residual_norm_add(d_h, static_cast<const float*>(p.d_sub_out.p), nullptr, Q,
                                          H, eps, st);
    }

    auto* d_out_h_f32  = static_cast<float*>(p.d_out_h_f32.p);
    auto* d_out_h_bf16 = static_cast<__nv_bfloat16*>(p.d_out_h_bf16.p);
    kernels::rms_rows(d_h, H, H, Q, p.output_norm.ptr(), eps, d_out_h_bf16, d_out_h_f32, st);

    auto* d_base_logits = static_cast<float*>(p.d_base_logits.p);
    p.project_target_f32(req.output_head, d_out_h_bf16, Q, d_base_logits, st);

    auto* d_out_toks     = static_cast<std::int32_t*>(p.d_out_toks.p);
    auto* d_out_conf     = static_cast<float*>(p.d_out_conf.p);
    const bool want_conf = (req.out_conf != nullptr && p.hp.enable_confidence_head);

    for (int s = 0; s < n_draft; ++s) {
        const int col      = s + slot_off;
        const float* h_s   = d_out_h_f32 + std::int64_t(col) * H;
        float* logits_s    = d_base_logits + std::int64_t(col) * vocab;
        const float* lc_lo = nullptr;

        if (p.hp.enable_logit_correction) {
            const float* e_prev = d_raw_emb;
            if (s > 0) {
                auto* ep = static_cast<float*>(p.d_e_prev.p);
                if (req.token_embedding.is_bf16) {
                    kernels::gather_bf16_to_f32(
                        static_cast<const __nv_bfloat16*>(req.token_embedding.data),
                        d_out_toks + (s - 1), 1, H, H, ep, st);
                } else {
                    gguf::dequantize_rows(req.token_embedding.ggml, req.token_embedding.data,
                                          req.token_embedding.row_bytes, H, d_out_toks + (s - 1), 1,
                                          ep, H, st);
                }
                e_prev = ep;
            }
            kernels::dfly21_rmsnorm_concat_f32(h_s, p.lc_hidden_norm.ptr(), e_prev,
                                               p.lc_embed_norm.ptr(), H, eps,
                                               static_cast<float*>(p.d_cat_2d_f32.p), st);
            gguf::quantize_vector_activation_f32(static_cast<const float*>(p.d_cat_2d_f32.p), 2 * H,
                                                 1, nullptr, nullptr, p.d_vec_act.p, st);
            p.project_f32_quantized(p.lc_gate, p.d_vec_act.p, 1, static_cast<float*>(p.d_lc_gate.p),
                                    gguf::Epilogue::Store, st);
            p.project_f32_quantized(p.lc_up, p.d_vec_act.p, 1, static_cast<float*>(p.d_lc_up.p),
                                    gguf::Epilogue::Store, st);
            kernels::swiglu(static_cast<const float*>(p.d_lc_gate.p),
                            static_cast<const float*>(p.d_lc_up.p), 1, int(p.hp.lc_intermediate),
                            static_cast<__nv_bfloat16*>(p.d_lc_mid.p), st);
            p.project_bf16_to_f32(p.lc_down, static_cast<const __nv_bfloat16*>(p.d_lc_mid.p), 1,
                                  static_cast<float*>(p.d_lc_low.p), st);
            kernels::dfly21_scale_f32(static_cast<float*>(p.d_lc_low.p), int(p.hp.lc_rank),
                                      p.lc_slot_scale.ptr() + s, st);
            gguf::quantize_vector_activation_f32(static_cast<const float*>(p.d_lc_low.p),
                                                 int(p.hp.lc_rank), 1, nullptr, nullptr,
                                                 p.d_vec_act.p, st);
            p.project_f32_quantized(p.lc_out, p.d_vec_act.p, 1, logits_s,
                                    gguf::Epilogue::Accumulate, st);
            lc_lo = static_cast<const float*>(p.d_lc_low.p);
        }

        kernels::dfly21_argmax_f32(logits_s, vocab, static_cast<float*>(p.d_argmax_val.p),
                                   static_cast<std::int32_t*>(p.d_argmax_idx.p), d_out_toks + s,
                                   st);

        if (want_conf) {
            kernels::dfly21_confidence_head(
                h_s, lc_lo, p.conf_proj.ptr(),
                p.conf_proj_b.count > 0 ? p.conf_proj_b.ptr() : nullptr, H, int(p.hp.lc_rank),
                p.hp.confidence_head_with_lc, d_out_conf + s, st);
        }
    }

    auto* h_toks_out = static_cast<std::int32_t*>(p.h_out_res->data());
    auto* h_conf_out = reinterpret_cast<float*>(h_toks_out + p.max_q);
    check_cuda(cudaMemcpyAsync(h_toks_out, d_out_toks, std::size_t(n_draft) * 4,
                               cudaMemcpyDeviceToHost, st),
               "dfly toks D2H");
    if (want_conf) {
        check_cuda(cudaMemcpyAsync(h_conf_out, d_out_conf, std::size_t(n_draft) * 4,
                                   cudaMemcpyDeviceToHost, st),
                   "dfly conf D2H");
    }
    check_cuda(ninfer::wait_for_stream(st), "dfly wait");

    std::memcpy(req.out_tokens, h_toks_out, std::size_t(n_draft) * 4);
    if (req.out_conf != nullptr) {
        if (want_conf) {
            std::memcpy(req.out_conf, h_conf_out, std::size_t(n_draft) * 4);
        } else {
            std::fill_n(req.out_conf, n_draft, 1.0F);
        }
    }
    return n_draft;
}

} // namespace ninfer::models::hy4_flash
