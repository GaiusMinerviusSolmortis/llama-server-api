#include "llama_server_api.h"

#include "llama.h"
#include "log.h"

#include "chat.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// ─── 常量 ─────────────────────────────────────────────────────

#define LLM_DEFAULT_TOP_K             40
#define LLM_DEFAULT_TOP_P             0.95f
#define LLM_DEFAULT_TEMPERATURE       0.8f
#define LLM_DEFAULT_REPEAT_PENALTY    1.1f
#define LLM_DEFAULT_PENALTY_LAST_N   -1    // 整个上下文

// ─── 全局状态 ─────────────────────────────────────────────────

static struct {
    struct llama_model   * model   = nullptr;
    struct llama_context * ctx     = nullptr;
    const struct llama_vocab * vocab = nullptr;

    std::thread  infer_thread;
    std::mutex   thread_mutex;
    std::atomic<bool> busy{false};
    std::atomic<bool> abort{false};
    std::atomic<bool> loaded{false};

    std::mutex                log_mutex;
    llama_server_log_callback log_callback = nullptr;
    void                    * log_user_data = nullptr;

    std::mutex                    chat_cache_mutex;
    llama_server_error_callback   error_callback = nullptr;
    void                        * error_user_data = nullptr;

    std::string model_info;

    // 聊天模式的 KV cache 快照
    std::vector<llama_token> chat_cache;

    // Jinja 聊天模板引擎
    common_chat_templates_ptr chat_templates;
} g_state;

// ─── 日志 ─────────────────────────────────────────────────────

static void log_callback_forward(enum ggml_log_level level, const char * text, void *) {
    if (level > GGML_LOG_LEVEL_INFO) return;
    std::lock_guard<std::mutex> lock(g_state.log_mutex);
    if (g_state.log_callback) {
        g_state.log_callback(text, g_state.log_user_data);
    }
}

// ─── 采样参数默认值 ──────────────────────────────────────────

llama_server_sampling_params llama_server_sampling_defaults(void) {
    llama_server_sampling_params p{};
    p.top_k              = LLM_DEFAULT_TOP_K;
    p.top_p              = LLM_DEFAULT_TOP_P;
    p.min_p              = 0.0f;
    p.temperature        = LLM_DEFAULT_TEMPERATURE;
    p.repeat_penalty     = LLM_DEFAULT_REPEAT_PENALTY;
    p.frequency_penalty  = 0.0f;
    p.presence_penalty   = 0.0f;
    p.penalty_last_n     = LLM_DEFAULT_PENALTY_LAST_N;
    p.mirostat           = 0;
    p.mirostat_tau       = 5.0f;
    p.mirostat_eta       = 0.1f;
    p.seed               = 0xFFFFFFFF;
    return p;
}

// ─── 构建采样链 ──────────────────────────────────────────────

static struct llama_sampler * build_sampler(const llama_server_sampling_params & sp,
                                            const struct llama_vocab * vocab) {
    auto sparams = llama_sampler_chain_default_params();
    auto * chain = llama_sampler_chain_init(sparams);

    // 顺序：截断 → 概率重塑 → 温度 → 惩罚 → 最终选择

    // top-k
    if (sp.top_k > 0) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(sp.top_k));
    } else if (sp.top_k != 0) {
        LOG_WRN("llama_server: top_k=%d is invalid, disabling top-k\n", (int)sp.top_k);
    }

    // top-p
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(sp.top_p, 1));
    } else if (sp.top_p >= 1.0f) {
        LOG_WRN("llama_server: top_p=%g >= 1.0, no nucleus filtering (all tokens kept)\n", sp.top_p);
    } else if (sp.top_p != 0.0f) {
        LOG_WRN("llama_server: top_p=%g <= 0, disabling top-p (invalid)\n", sp.top_p);
    }

    // min-p
    if (sp.min_p > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_min_p(sp.min_p, 1));
    }

    // temperature
    if (sp.temperature > 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_temp(sp.temperature));
    }

    // penalties
    bool has_penalty = (sp.repeat_penalty != 1.0f && sp.repeat_penalty > 0.0f)
                     || sp.frequency_penalty > 0.0f
                     || sp.presence_penalty  > 0.0f;
    if (has_penalty) {
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(
            sp.penalty_last_n,
            sp.repeat_penalty,
            sp.frequency_penalty,
            sp.presence_penalty));
    }

    // mirostat 或最终选择器
    if (sp.mirostat == 1) {
        int32_t n_vocab = llama_vocab_n_tokens(vocab);
        llama_sampler_chain_add(chain, llama_sampler_init_mirostat(
            n_vocab, sp.seed, sp.mirostat_tau, sp.mirostat_eta, 100));
    } else if (sp.mirostat == 2) {
        llama_sampler_chain_add(chain, llama_sampler_init_mirostat_v2(
            sp.seed, sp.mirostat_tau, sp.mirostat_eta));
    } else if (sp.temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(chain, llama_sampler_init_dist(sp.seed));
    }

    return chain;
}

// ─── 核心推理循环 ────────────────────────────────────────────

static void generate_from_cache(
    const std::vector<llama_token> & prompt_tokens,
    size_t                           n_skip,
    int                              max_tokens,
    struct llama_sampler           * smpl,
    bool                             stream,
    llama_server_complete_callback   callback,
    void                           * user_data)
{
    uint32_t n_ctx   = llama_n_ctx(g_state.ctx);
    size_t   n_prompt = prompt_tokens.size();

    // 截断到上下文容量
    if (n_prompt > n_ctx - LLAMA_SERVER_CONTEXT_MARGIN) {
        LOG_WRN("llama_server: truncating from %zu to %d tokens\n",
                n_prompt, (int32_t)n_ctx - (int32_t)LLAMA_SERVER_CONTEXT_MARGIN);
        n_prompt = n_ctx - LLAMA_SERVER_CONTEXT_MARGIN;
        n_skip   = 0;
    }

    // ── 处理新增的 prompt token ──
    size_t n_process = n_prompt - n_skip;
    if (n_process > 0) {
        auto batch = llama_batch_init((int32_t)n_process, 0, 1);
        for (size_t i = 0; i < n_process; i++) {
            batch.token[i]     = prompt_tokens[n_skip + i];
            batch.pos[i]       = (llama_pos)(n_skip + i);
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = 0;
        }
        batch.logits[n_process - 1] = 1;
        batch.n_tokens = (int32_t)n_process;

        int ret = llama_decode(g_state.ctx, batch);
        llama_batch_free(batch);

        if (ret != 0) {
            LOG_ERR("llama_server: prompt decode failed (ret=%d)\n", ret);
            return;
        }
    }

    // ── 生成循环 ──
    int32_t n_decoded = 0;
    std::string buf;  // 非流式缓冲

    auto gen_batch = llama_batch_init(1, 0, 1);
    gen_batch.n_tokens     = 1;
    gen_batch.n_seq_id[0]  = 1;
    gen_batch.seq_id[0][0] = 0;

    // 每次生成的 token 都要计算 logits，供下一轮 llama_sampler_sample 使用
    gen_batch.logits[0] = 1;

    try {
        while (n_decoded < max_tokens) {
            if (g_state.abort.load()) break;

            llama_token token = llama_sampler_sample(smpl, g_state.ctx, -1);
            if (llama_vocab_is_eog(g_state.vocab, token)) break;

            char piece[LLAMA_SERVER_PIECE_BUFFER_SIZE];
            int n = llama_token_to_piece(g_state.vocab, token, piece, sizeof(piece) - 1, 0, false);
            if (n > 0) {
                piece[n] = '\0';
                if (stream) {
                    if (callback) callback(piece, 0, user_data);
                } else {
                    buf.append(piece, (size_t)n);
                }
            }

            gen_batch.token[0] = token;
            gen_batch.pos[0]   = (llama_pos)(n_prompt + n_decoded);

            int ret = llama_decode(g_state.ctx, gen_batch);
            if (ret != 0) {
                LOG_WRN("llama_server: decode warning (ret=%d, decoded=%d)\n", ret, n_decoded);
                break;
            }

            n_decoded++;

            if ((uint32_t)(n_prompt + n_decoded + LLAMA_SERVER_CONTEXT_MARGIN) > n_ctx) {
                LOG_WRN("llama_server: context full\n");
                break;
            }
        }
    } catch (...) {
        llama_batch_free(gen_batch);
        throw;
    }
    llama_batch_free(gen_batch);

    // 非流式：一次性回调完整结果
    if (!stream && !buf.empty() && callback) {
        callback(buf.c_str(), 0, user_data);
    }
}

// ─── 生命周期 ─────────────────────────────────────────────────

int llama_server_init(llama_server_init_params params) {
    if (g_state.loaded) {
        LOG_ERR("llama_server: already initialized\n");
        return -1;
    }
    if (!params.model_path || !params.model_path[0]) {
        LOG_ERR("llama_server: model_path is required\n");
        return -1;
    }

    if (g_state.log_callback) {
        llama_log_set(log_callback_forward, nullptr);
    }

    llama_backend_init();
    llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);

    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = params.n_gpu_layers;

    LOG_INF("llama_server: loading model from %s\n", params.model_path);
    g_state.model = llama_model_load_from_file(params.model_path, mparams);
    if (!g_state.model) {
        LOG_ERR("llama_server: failed to load model\n");
        llama_backend_free();
        return -1;
    }
    g_state.vocab = llama_model_get_vocab(g_state.model);

    auto cparams = llama_context_default_params();
    cparams.n_ctx           = params.n_ctx > 0 ? (uint32_t)params.n_ctx : 0;
    cparams.n_threads       = params.n_threads > 0
                                  ? params.n_threads
                                  : std::max(1u, std::thread::hardware_concurrency());
    cparams.n_threads_batch = cparams.n_threads;

    // Flash Attention
    if (params.flash_attn != 0) {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    } else {
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    g_state.ctx = llama_init_from_model(g_state.model, cparams);
    if (!g_state.ctx) {
        LOG_ERR("llama_server: failed to create context\n");
        llama_model_free(g_state.model);
        g_state.model = nullptr;
        llama_backend_free();
        return -1;
    }

    // 缓存模型信息
    {
        char desc[LLAMA_SERVER_MODEL_DESC_SIZE] = {0};
        llama_model_desc(g_state.model, desc, sizeof(desc));
        uint64_t n_params = llama_model_n_params(g_state.model);
        uint32_t n_ctx    = llama_n_ctx(g_state.ctx);

        g_state.model_info =
            "{\"model\":\""   + std::string(desc) +
            "\",\"n_params\":" + std::to_string(n_params) +
            ",\"n_ctx\":"     + std::to_string(n_ctx) +
            "}";
    }

    g_state.loaded = true;

    // 初始化 Jinja 聊天模板（从模型 GGUF 元数据读取）
    if (params.use_jinja) {
        try {
            g_state.chat_templates = common_chat_templates_init(g_state.model, "", "", "");
            LOG_INF("llama_server: jinja chat templates initialized\n");
        } catch (const std::exception & e) {
            LOG_WRN("llama_server: jinja init failed (%s), using legacy templates\n", e.what());
        }
    }

    LOG_INF("llama_server: initialized successfully\n");
    return 0;
}

void llama_server_shutdown(void) {
    g_state.abort.store(true);

    {
        std::lock_guard<std::mutex> lock(g_state.thread_mutex);
        if (g_state.infer_thread.joinable()) {
            g_state.infer_thread.join();
        }
    }

    g_state.loaded.store(false);
    g_state.busy.store(false);
    g_state.abort.store(false);
    g_state.chat_cache.clear();
    g_state.chat_templates.reset(); // 先释放模板（依赖 vocab），再释放模型

    if (g_state.ctx) {
        llama_free(g_state.ctx);
        g_state.ctx = nullptr;
    }
    if (g_state.model) {
        llama_model_free(g_state.model);
        g_state.model = nullptr;
    }
    g_state.vocab = nullptr;

    llama_backend_free();

    {
        std::lock_guard<std::mutex> lock(g_state.log_mutex);
        g_state.log_callback  = nullptr;
        g_state.log_user_data = nullptr;
    }
}

int llama_server_is_loaded(void) { return g_state.loaded.load() ? 1 : 0; }
int llama_server_is_busy(void)  { return g_state.busy.load()   ? 1 : 0; }

// ─── 通用 submit ─────────────────────────────────────────────

// 泛型结构：含 prompt 或 messages，以及采样参数
struct generic_request {
    // 二选一
    std::string                     prompt;      // completion 模式
    std::vector<llama_server_chat_msg>     messages;    // chat 模式

    bool     is_chat = false;
    int      max_tokens;
    bool     stream = true;   // 0=缓冲一次性返回, 1=流式逐token回调
    llama_server_sampling_params sampling;
    llama_server_complete_callback callback   = nullptr;
    void                       * user_data   = nullptr;
};

// 启动推理线程的统一入口
static void submit_generic(generic_request req) {
    g_state.busy.store(true);
    g_state.abort.store(false);

    std::lock_guard<std::mutex> lock(g_state.thread_mutex);
    if (g_state.infer_thread.joinable()) {
        g_state.infer_thread.join();
    }
    g_state.infer_thread = std::thread([req]() mutable {
        struct llama_sampler * smpl = build_sampler(req.sampling, g_state.vocab);

        try {
            // ── 获得完整 prompt tokens ──
            std::vector<llama_token> tokens;
            size_t n_skip = 0;

            if (req.is_chat) {
                // ── Chat 模式：用 chat template 格式化 ──
                std::string fmt;

                if (g_state.chat_templates) {
                    // Jinja 路径：支持模型原生的 GGUF 模板（含 think 标签等）
                    try {
                        std::vector<common_chat_msg> common_msgs;
                        common_msgs.reserve(req.messages.size());
                        for (const auto & msg : req.messages) {
                            common_chat_msg cm;
                            cm.role    = msg.role    ? msg.role    : "";
                            cm.content = msg.content ? msg.content : "";
                            common_msgs.push_back(std::move(cm));
                        }

                        common_chat_templates_inputs inputs;
                        inputs.messages              = std::move(common_msgs);
                        inputs.use_jinja             = true;
                        inputs.add_generation_prompt = true;

                        auto chat_params = common_chat_templates_apply(
                            g_state.chat_templates.get(), inputs);
                        fmt = std::move(chat_params.prompt);
                    } catch (const std::exception & e) {
                        throw std::runtime_error(
                            std::string("jinja template failed: ") + e.what());
                    }
                } else {
                    // 传统路径：硬编码模板匹配
                    int n_tmpl = llama_chat_apply_template(
                        nullptr,
                        (const struct llama_chat_message *)req.messages.data(),
                        req.messages.size(),
                        true, nullptr, 0);

                    if (n_tmpl <= 0) {
                        throw std::runtime_error("chat template failed");
                    }

                    fmt.assign((size_t)n_tmpl, '\0');
                    n_tmpl = llama_chat_apply_template(
                        nullptr,
                        (const struct llama_chat_message *)req.messages.data(),
                        req.messages.size(),
                        true, &fmt[0], (int32_t)fmt.size());
                    if (n_tmpl < 0) throw std::runtime_error("chat template apply failed");
                    if (n_tmpl > 0) fmt.resize((size_t)n_tmpl - 1);
                    else            fmt.clear();
                }

                // Tokenize（两种路径共享）— parse_special=true 以识别 <|turn|> 等特殊 token
                int n_tok = llama_tokenize(g_state.vocab, fmt.c_str(), (int32_t)fmt.size(),
                                           nullptr, 0, false, true);
                if (n_tok < 0) n_tok = -n_tok;
                tokens.resize((size_t)n_tok);
                n_tok = llama_tokenize(g_state.vocab, fmt.c_str(), (int32_t)fmt.size(),
                                       tokens.data(), (int32_t)tokens.size(), false, true);
                if (n_tok < 0) throw std::runtime_error("chat tokenize failed");
                if (n_tok > 0) tokens.resize((size_t)n_tok);
                else           tokens.clear();

                // 与上次缓存比较公共前缀
                {
                    std::lock_guard<std::mutex> lock(g_state.chat_cache_mutex);
                    size_t n_min = std::min(g_state.chat_cache.size(), tokens.size());
                    while (n_skip < n_min && g_state.chat_cache[n_skip] == tokens[n_skip]) {
                        n_skip++;
                    }
                    if (n_skip < g_state.chat_cache.size() && !g_state.chat_cache.empty()) {
                        // 前缀不匹配 → 清空 KV cache 从头来
                        llama_memory_seq_rm(llama_get_memory(g_state.ctx), -1, -1, -1);
                        n_skip = 0;
                    } else if (n_skip > 0) {
                        // 前缀匹配 → 截断 KV cache 到 n_skip，移除上一轮的生成输出
                        llama_memory_seq_rm(llama_get_memory(g_state.ctx), 0, (llama_pos)n_skip, -1);
                    }
                }

            } else {
                // Completion 模式
                int n_tok = llama_tokenize(g_state.vocab, req.prompt.c_str(),
                                           (int32_t)req.prompt.size(),
                                           nullptr, 0, true, false);
                if (n_tok < 0) n_tok = -n_tok;
                tokens.resize((size_t)n_tok);
                n_tok = llama_tokenize(g_state.vocab, req.prompt.c_str(),
                                       (int32_t)req.prompt.size(),
                                       tokens.data(), (int32_t)tokens.size(), true, false);
                if (n_tok < 0) throw std::runtime_error("completion tokenize failed");
                if (n_tok > 0) tokens.resize((size_t)n_tok);
                else           tokens.clear();

                n_skip = 0;  // completion 每次都从头处理
            }

            // ── 推理 ──
            generate_from_cache(tokens, n_skip, req.max_tokens, smpl, req.stream,
                                req.callback, req.user_data);

            // ── 更新缓存 ──
            {
                std::lock_guard<std::mutex> lock(g_state.chat_cache_mutex);
                if (req.is_chat) {
                    g_state.chat_cache = std::move(tokens);
                } else {
                    g_state.chat_cache.clear();
                }
            }
        } catch (const std::exception & e) {
            LOG_ERR("llama_server: inference error (%s)\n", e.what());
            if (g_state.error_callback) {
                g_state.error_callback(e.what(), req.user_data);
            }
        }

        // ── 清理（异常时也执行） ──
        if (req.callback) req.callback("", 1, req.user_data);
        if (smpl) llama_sampler_free(smpl);

        g_state.abort.store(false);
        g_state.busy.store(false);
    });
}

// ─── 补全 API ────────────────────────────────────────────────

int llama_server_complete(
    const char                   * prompt,
    int                            max_tokens,
    double                         temperature,
    double                         top_p,
    llama_server_complete_callback callback,
    void                         * user_data)
{
    auto sp = llama_server_sampling_defaults();
    sp.temperature = temperature >= 0.0 ? (float)temperature : LLM_DEFAULT_TEMPERATURE;
    sp.top_p       = top_p > 0.0 ? (float)top_p : LLM_DEFAULT_TOP_P;
    return llama_server_complete_ex(prompt, max_tokens, 1, sp, callback, user_data);
}

int llama_server_complete_ex(
    const char                   * prompt,
    int                            max_tokens,
    int                            stream,
    llama_server_sampling_params   sampling,
    llama_server_complete_callback callback,
    void                         * user_data)
{
    if (!g_state.loaded.load() || !prompt || !prompt[0]) return -1;
    if (g_state.busy.load()) return -1;

    generic_request req;
    req.is_chat    = false;
    req.prompt     = prompt;
    req.max_tokens = max_tokens > 0 ? max_tokens : (int)LLAMA_SERVER_DEFAULT_MAX_TOKENS;
    req.stream     = stream != 0;
    req.sampling   = sampling;
    req.callback   = callback;
    req.user_data  = user_data;

    submit_generic(std::move(req));
    return 1;
}

// ─── 聊天 API ────────────────────────────────────────────────

int llama_server_chat(
    const llama_server_chat_msg  * messages,
    int                            n_messages,
    int                            max_tokens,
    int                            stream,
    double                         temperature,
    double                         top_p,
    llama_server_complete_callback callback,
    void                         * user_data)
{
    auto sp = llama_server_sampling_defaults();
    sp.temperature = temperature >= 0.0 ? (float)temperature : LLM_DEFAULT_TEMPERATURE;
    sp.top_p       = top_p > 0.0 ? (float)top_p : LLM_DEFAULT_TOP_P;
    return llama_server_chat_ex(messages, n_messages, max_tokens, stream, sp, callback, user_data);
}

int llama_server_chat_ex(
    const llama_server_chat_msg  * messages,
    int                            n_messages,
    int                            max_tokens,
    int                            stream,
    llama_server_sampling_params   sampling,
    llama_server_complete_callback callback,
    void                         * user_data)
{
    if (!g_state.loaded.load())       return -1;
    if (g_state.busy.load())          return -1;
    if (!messages || n_messages <= 0) return -1;

    generic_request req;
    req.is_chat    = true;
    req.max_tokens = max_tokens > 0 ? max_tokens : (int)LLAMA_SERVER_DEFAULT_MAX_TOKENS;
    req.stream     = stream != 0;
    req.sampling   = sampling;
    req.callback   = callback;
    req.user_data  = user_data;

    req.messages.reserve((size_t)n_messages);
    for (int i = 0; i < n_messages; i++) {
        req.messages.push_back(messages[i]);
    }

    submit_generic(std::move(req));
    return 1;
}

void llama_server_chat_reset(void) {
    {
        std::lock_guard<std::mutex> lock(g_state.chat_cache_mutex);
        g_state.chat_cache.clear();
    }
    if (g_state.ctx) {
        llama_memory_seq_rm(llama_get_memory(g_state.ctx), -1, -1, -1);
    }
}

void llama_server_cancel(void) {
    g_state.abort.store(true);
}

// ─── 错误处理 ────────────────────────────────────────────────

void llama_server_set_error_handler(llama_server_error_callback callback, void * user_data) {
    g_state.error_callback  = callback;
    g_state.error_user_data = user_data;
}

// ─── 日志 ─────────────────────────────────────────────────────

void llama_server_set_logger(llama_server_log_callback callback, void * user_data) {
    std::lock_guard<std::mutex> lock(g_state.log_mutex);
    g_state.log_callback  = callback;
    g_state.log_user_data = user_data;
    if (callback) llama_log_set(log_callback_forward, nullptr);
    else          llama_log_set(nullptr, nullptr);
}

// ─── 工具 ─────────────────────────────────────────────────────

const char * llama_server_build_info(void) { return "llama-server-api"; }

const char * llama_server_model_info(void) {
    if (!g_state.loaded.load()) return "{}";
    return g_state.model_info.c_str();
}
