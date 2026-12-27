#include "config.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace gufo::models::dots {
namespace {
const json::Value& Object(const json::Value& parent, std::string_view key) {
  const auto* child = parent.find(std::string(key));
  if (!child || !child->is_object())
    throw std::invalid_argument("dots config misses object " + std::string(key));
  return *child;
}
const json::Value& Field(const json::Value& parent, std::string_view key) {
  const auto* child = parent.find(std::string(key));
  if (!child)
    throw std::invalid_argument("dots config misses " + std::string(key));
  return *child;
}
void Text(const json::Value& parent, std::string_view key,
          std::string_view want) {
  const auto& v = Field(parent, key);
  if (!v.is_string() || v.str() != want)
    throw std::invalid_argument("unsupported dots config " + std::string(key));
}
std::size_t Number(const json::Value& parent, std::string_view key,
                   std::size_t want) {
  const auto& v = Field(parent, key);
  if (!v.is_number() || v.as_double() != static_cast<double>(want))
    throw std::invalid_argument("unsupported dots config " + std::string(key) +
                                " (expected " + std::to_string(want) + ")");
  return want;
}
void Flag(const json::Value& parent, std::string_view key, bool want) {
  const auto& v = Field(parent, key);
  if (!v.is_bool() || v.as_bool() != want)
    throw std::invalid_argument("unsupported dots config " + std::string(key));
}
// A key some checkpoints omit; when present it must say false.
void OptionalFlag(const json::Value& parent, std::string_view key) {
  if (const auto* v = parent.find(std::string(key)); v && (!v->is_bool() || v->as_bool()))
    throw std::invalid_argument("unsupported dots config " + std::string(key));
}
// A key the dots checkpoints never carry; its presence marks another model.
void Absent(const json::Value& parent, std::string_view key) {
  if (parent.find(std::string(key)))
    throw std::invalid_argument("not a dots.scribe checkpoint: has " +
                                std::string(key));
}
void Real(const json::Value& parent, std::string_view key, double want) {
  const auto& v = Field(parent, key);
  if (!v.is_number() || v.as_double() != want)
    throw std::invalid_argument("unsupported dots config " + std::string(key));
}
void Architecture(const json::Value& root, std::string_view want) {
  const auto& a = Field(root, "architectures");
  if (!a.is_array() || a.size() != 1 || !a.items()[0].is_string() ||
      a.items()[0].str() != want)
    throw std::invalid_argument("unsupported dots architecture");
}
void Audio(const json::Value& c, const AudioConfig& g, std::string_view type) {
  Text(c, "model_type", type);
  Text(c, "activation_function", "gelu");
  Number(c, "num_mel_bins", g.mel_bins);
  Number(c, "d_model", g.hidden);
  Number(c, "encoder_layers", g.layers);
  Number(c, "num_hidden_layers", g.layers);
  Number(c, "encoder_attention_heads", g.heads);
  Number(c, "encoder_ffn_dim", g.intermediate);
  Number(c, "downsample_hidden_size", g.conv_hidden);
  Number(c, "output_dim", g.output);
  Number(c, "n_window", g.window);
  Number(c, "n_window_infer", g.window_inference);
  Number(c, "conv_chunksize", 500);
  Number(c, "max_source_positions", 1500);
}
}  // namespace

ModelConfig ParseConfig(const gufo::json::Value& root) {
  if (!root.is_object())
    throw std::invalid_argument("dots config is not an object");
  const auto& model_type = Field(root, "model_type");
  if (!model_type.is_string())
    throw std::invalid_argument("dots config has no model_type");
  ModelConfig config;
  const auto& thinker = Object(root, "thinker_config");
  const auto& audio = Object(thinker, "audio_config");
  const auto& text = Object(thinker, "text_config");
  const bool mini = model_type.str() == "qwen3_asr";
  if (!mini && model_type.str() != "qwen3_omni_moe")
    throw std::invalid_argument("not a dots.scribe checkpoint");
  config.family = mini ? Family::kMini : Family::kOmni;
  config.audio = mini ? AudioConfig{24, 1024, 16, 4096, 128, 480, 2048, 50, 800}
                      : AudioConfig{32, 1280, 20, 5120, 128, 480, 2048, 50, 800};
  config.text = mini ? TextConfig{28, 2048, 6144, 16, 8, 128, 151936, 81920,
                                  0, 0, 0, 1000000.0F, 1e-6F}
                     : TextConfig{48, 2048, 768, 32, 4, 128, 152064, 65536,
                                  128, 8, 768, 1000000.0F, 1e-6F};
  config.audio_token = mini ? 151676U : 151675U;
  config.audio_start = 151669U;
  config.audio_end = 151670U;

  Text(root, "dtype", "bfloat16");
  Text(thinker, "dtype", "bfloat16");
  OptionalFlag(root, "tie_word_embeddings");
  OptionalFlag(thinker, "tie_word_embeddings");
  Flag(text, "tie_word_embeddings", false);
  Text(text, "hidden_act", "silu");
  Number(text, "num_hidden_layers", config.text.layers);
  Number(text, "hidden_size", config.text.hidden);
  Number(text, "num_attention_heads", config.text.query_heads);
  Number(text, "num_key_value_heads", config.text.key_heads);
  Number(text, "head_dim", config.text.head_dim);
  Number(text, "vocab_size", config.text.vocabulary);
  Number(text, "max_position_embeddings", config.text.maximum_positions);
  Real(text, "rms_norm_eps", 1e-6);
  Real(text, "rope_theta", 1000000.0);
  Number(thinker, "audio_start_token_id", config.audio_start);
  Number(thinker, "audio_end_token_id", config.audio_end);
  Number(thinker, "audio_token_id", config.audio_token);
  if (mini) {
    Architecture(root, "Qwen3ASRForConditionalGeneration");
    Architecture(thinker, "Qwen3ASRForConditionalGeneration");
    Text(thinker, "model_type", "qwen3_asr_thinker");
    Text(text, "model_type", "qwen3_asr_text");
    Number(text, "intermediate_size", config.text.intermediate);
    Audio(audio, config.audio, "qwen3_asr_audio_encoder");
  } else {
    Architecture(root, "Qwen3OmniMoeForConditionalGeneration");
    // The ordinary Qwen3-Omni checkpoints (Instruct, Captioner) share this
    // thinker geometry but carry speech-output keys that dots.scribe lacks.
    for (const char* key : {"talker_config", "code2wav_config",
                            "tts_bos_token_id", "tts_eos_token_id",
                            "tts_pad_token_id"})
      Absent(root, key);
    OptionalFlag(root, "enable_audio_output");
    Text(thinker, "model_type", "qwen3_omni_moe_thinker");
    Text(text, "model_type", "qwen3_omni_moe_text");
    Number(text, "num_experts", config.text.experts);
    Number(text, "num_experts_per_tok", config.text.experts_per_token);
    Number(text, "moe_intermediate_size", config.text.expert_intermediate);
    Number(text, "decoder_sparse_step", 1);
    Number(text, "shared_expert_intermediate_size", 0);
    Flag(text, "norm_topk_prob", true);
    Flag(text, "use_qk_norm", true);
    Flag(text, "use_sliding_window", false);
    // The interleaved M-RoPE of the config is plain 1-D RoPE for text and
    // audio, whose three position streams are equal; any scaling is not.
    if (const auto* scaling = text.find("rope_scaling");
        scaling && !scaling->is_null()) {
      if (!scaling->is_object())
        throw std::invalid_argument("unsupported dots config rope_scaling");
      Text(*scaling, "rope_type", "default");
    }
    const auto& layers = Field(text, "mlp_only_layers");
    if (!layers.is_array() || layers.size() != 0)
      throw std::invalid_argument("unsupported dots config mlp_only_layers");
    Audio(audio, config.audio, "qwen3_omni_moe_audio_encoder");
  }
  return config;
}

std::string_view ModelName(Family family) {
  return family == Family::kMini ? "dots-scribe-mini" : "dots-scribe";
}

namespace {
// config.json only, at most 1 MiB; never throws.
bool Probe(std::string_view directory, Family family) {
  try {
    const auto path = std::filesystem::path(directory) / "config.json";
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) ||
        std::filesystem::file_size(path, ec) > (1U << 20U))
      return false;
    std::ifstream in(path, std::ios::binary);
    std::string text((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
    if (!in && !in.eof())
      return false;
    return ParseConfig(json::parse(text)).family == family;
  } catch (const std::exception&) {
    return false;
  }
}
}  // namespace
bool ProbeMini(std::string_view directory) {
  return Probe(directory, Family::kMini);
}
bool ProbeOmni(std::string_view directory) {
  return Probe(directory, Family::kOmni);
}
}  // namespace gufo::models::dots
