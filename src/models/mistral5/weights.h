#pragma once

#include <cstdint>

namespace ninfer::models::mistral5 {

// The values both releases share. `selected` is the trained count of routed experts a token,
// most_selected the most --experts-per-token takes.
inline constexpr int vocab = 262144, key = 128, value = 64, experts = 512, selected = 10;
inline constexpr int most_selected = 16;
inline constexpr int index_top = 2048, context = 1048576;

// The two released geometries. The kernels and the executor are compiled for each (G), and a
// model's hidden size says which one it has (Model::flash). In `pattern` M and * consume one
// sublayer, followed by E for a shortcut block; the release numbers the weights of both branches by
// the mixer's sublayer.
struct Nano {
    // GDP heads (`heads`), MQA query heads, indexer heads, dense MLP width, routed experts' latent
    // and hidden widths (the shared expert's too).
    static constexpr int hidden = 3072, heads = 24, query_heads = 16, index_heads = 4;
    static constexpr int mlp = 12288, latent = 768, width = 4096;
    // The kernels that take a token's hidden row four values a thread: `threads` a block.
    static constexpr int threads = 256;
    // The router ranks experts by sigmoid(logit) + bias (Nano) or logit + bias (Flash).
    static constexpr bool logit_bias = false;
    // The floor of a head's log decay; 0: none.
    static constexpr float decay_floor = 0.f;
    // The MTP block's routed experts take the shortcut norm of its input (Nano) or the input of its
    // shared expert (Flash).
    static constexpr bool mtp_shortcut = true;
    static constexpr char name[] = "Mistral 5 Nano";
    static constexpr char pattern[] =
        "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
};

struct Flash {
    static constexpr int hidden = 5632, heads = 40, query_heads = 32, index_heads = 8;
    static constexpr int mlp = 22528, latent = 1536, width = 7168;
    static constexpr int threads = 352;
    static constexpr bool logit_bias = true;
    static constexpr float decay_floor = -20.f;
    static constexpr bool mtp_shortcut = false;
    static constexpr char name[] = "Mistral 5 Flash";
    static constexpr char pattern[] =
        "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
};

using Weight = const void*;

// A matrix in BF16 words, in the same words in 12 bits each (QType::BF16_C12_G256), in MXFP8
// (QType::MXFP8, RowSplit), or requantized at load (--dense-bits). MXFP8 stores an E4M3 code a
// value at `data` and one E8M0 exponent per 32 values at `scales`; dense-bits stores int8 (bits 8)
// or six-bit offset-by-31 (bits 6) codes with the FP16 scale of every 32-value block after them.
struct Matrix {
    Weight data{};
    bool coded          = false;
    std::int64_t values = 0; // rows times columns
    // MXFP8 (bits == 0 && scales != nullptr): [rows][cols / 32] UE8M0 block exponents.
    // --dense-bits (bits == 6 || bits == 8): [rows][cols / 32] FP16 block scales.
    Weight scales{};
    int bits = 0;

    explicit operator bool() const { return data; }
    bool is_mxfp8() const { return bits == 0 && scales != nullptr; }
    // Not BF16 words: a wide call's products read the matrix decoded to them.
    bool encoded() const { return coded || bits != 0 || scales != nullptr; }
};

struct Connection {
    Weight read{}, write{}, retention{}, norm{};
};

struct Layer {
    char kind{};
    int state = -1, bank = -1;
    Connection mixer, ffn;
    Matrix q{}, k{}, v{}, out{};
    Matrix decay{}, beta{}, gate{};
    Weight q_conv{}, k_conv{}, v_conv{}, a_log{}, dt{}, o_norm{};
    Matrix idx_q{}, idx_k{}, idx_w{};
    Weight idx_norm{}, idx_bias{}, idx_k_norm{}, idx_k_bias{};
    Matrix up{}, down{};
    Matrix router{}, compress{}, expand{};
    Weight shortcut{}, pre_norm{}, bias{}, latent_norm{};
    Weight w1{}, w2{};
};

} // namespace ninfer::models::mistral5
