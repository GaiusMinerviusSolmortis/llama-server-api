#ifndef LLAMA_SERVER_API_H
#define LLAMA_SERVER_API_H

#include <stdint.h>

// ─── 内置默认值（可参考使用，不强制） ───
#define LLAMA_SERVER_DEFAULT_TOP_K             40
#define LLAMA_SERVER_DEFAULT_TOP_P             0.95f
#define LLAMA_SERVER_DEFAULT_MIN_P             0.0f
#define LLAMA_SERVER_DEFAULT_TEMPERATURE       0.8f
#define LLAMA_SERVER_DEFAULT_REPEAT_PENALTY    1.1f
#define LLAMA_SERVER_DEFAULT_FREQUENCY_PENALTY 0.0f
#define LLAMA_SERVER_DEFAULT_PRESENCE_PENALTY  0.0f
#define LLAMA_SERVER_DEFAULT_PENALTY_LAST_N   -1
#define LLAMA_SERVER_DEFAULT_MIROSTAT          0
#define LLAMA_SERVER_DEFAULT_MIROSTAT_TAU      5.0f
#define LLAMA_SERVER_DEFAULT_MIROSTAT_ETA      0.1f
#define LLAMA_SERVER_DEFAULT_SEED              0xFFFFFFFF
#define LLAMA_SERVER_DEFAULT_MAX_TOKENS        (1 << 30)   /* 无硬限制，仅受上下文窗口约束 */
#define LLAMA_SERVER_CONTEXT_MARGIN            64
#define LLAMA_SERVER_PIECE_BUFFER_SIZE         256
#define LLAMA_SERVER_MODEL_DESC_SIZE           128

#ifndef LLAMA_API
    #ifdef _WIN32
        #ifdef LLAMA_SERVER_API_EXPORTS
            #define LLAMA_API __declspec(dllexport)
        #else
            #define LLAMA_API __declspec(dllimport)
        #endif
    #else
        #define LLAMA_API __attribute__((visibility("default")))
    #endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ═══════════════════════════════════════════════════════════════
// 初始化参数
// ═══════════════════════════════════════════════════════════════

typedef struct {
    const char * model_path;   // GGUF 模型文件路径（必需）
    const char * mmproj_path;  // 多模态投影文件路径（没有则 NULL）
    int          n_ctx;        // 上下文大小，0 = 自动
    int          n_gpu_layers; // GPU 卸载层数，0 = 纯 CPU，-1 = 全部
    int          n_threads;    // 推理线程数，<=0 = 自动
    int          flash_attn;   // Flash Attention: 0=关 1=开 -1=自动
    int          use_jinja;    // Chat模板解析: 0=传统(硬编码模板匹配), 1=Jinja(模型GGUF模板+think标签支持)
} llama_server_init_params;

// ═══════════════════════════════════════════════════════════════
// 采样参数
// ═══════════════════════════════════════════════════════════════

// 所有字段 0 表示"使用该参数的默认值"
typedef struct {
    int32_t  top_k;              // top-k (默认 40, ≤0 禁用)
    float    top_p;              // nucleus (默认 0.95, ≤0 禁用)
    float    min_p;              // min-p (默认 0.0=禁用)
    float    temperature;        // 温度 (默认 0.8, ≤0 = greedy)
    float    repeat_penalty;     // 重复惩罚 (默认 1.0=禁用)
    float    frequency_penalty;  // 频率惩罚 (默认 0.0=禁用)
    float    presence_penalty;   // 存在惩罚 (默认 0.0=禁用)
    int32_t  penalty_last_n;     // 惩罚窗口 (-1=整个上下文, 0=禁用)
    int32_t  mirostat;           // mirostat 模式 (0=禁用, 1=v1, 2=v2)
    float    mirostat_tau;       // mirostat 目标熵 (默认 5.0)
    float    mirostat_eta;       // mirostat 学习率 (默认 0.1)
    uint32_t seed;               // 随机种子 (0xFFFFFFFF = 随机)
} llama_server_sampling_params;

// 获取采样参数的出厂默认值。
// 调用 _ex 系列函数时，传这个返回值等价于"什么调试、用标准参数"。
LLAMA_API llama_server_sampling_params llama_server_sampling_defaults(void);

// ═══════════════════════════════════════════════════════════════
// 生命周期
// ═══════════════════════════════════════════════════════════════

// 初始化推理引擎，加载模型。返回 0 成功，-1 失败。
LLAMA_API int  llama_server_init(llama_server_init_params params);

// 卸载模型并释放所有资源。
LLAMA_API void llama_server_shutdown(void);

// 检查引擎状态。返回 1 = 已加载，0 = 未加载。
LLAMA_API int  llama_server_is_loaded(void);

// 检查是否正在生成。返回 1 = 繁忙，0 = 空闲。
LLAMA_API int  llama_server_is_busy(void);

// ═══════════════════════════════════════════════════════════════
// 回调
// ═══════════════════════════════════════════════════════════════

// 生成回调。
// text:      新生成的文本片段（可能为空）
// done:      0 = 仍在生成，1 = 生成完成
// user_data: 用户自定义数据指针
typedef void (*llama_server_complete_callback)(const char * text, int done, void * user_data);

// 日志回调。
typedef void (*llama_server_log_callback)(const char * message, void * user_data);

// 错误回调（可选）。推理过程中发生错误时触发。
// error: 错误描述文本
// user_data: 与 complete/chat 调用时一致的 user_data
typedef void (*llama_server_error_callback)(const char * error, void * user_data);

// ═══════════════════════════════════════════════════════════════
// 单轮补全（Completion）
// ═══════════════════════════════════════════════════════════════

// ── 简版（只设温度和 top_p，其余默认） ──
LLAMA_API int llama_server_complete(
    const char                   * prompt,
    int                            max_tokens,
    double                         temperature,
    double                         top_p,
    llama_server_complete_callback callback,
    void                         * user_data
);

// ── 完整版（全部采样参数可控） ──
LLAMA_API int llama_server_complete_ex(
    const char                   * prompt,
    int                            max_tokens,
    int                            stream,
    llama_server_sampling_params   sampling,
    llama_server_complete_callback callback,
    void                         * user_data
);

// ═══════════════════════════════════════════════════════════════
// 多轮对话（Chat）
// ═══════════════════════════════════════════════════════════════

typedef struct {
    const char * role;    // "system" / "user" / "assistant"
    const char * content;
} llama_server_chat_msg;

// ── 简版 ──
LLAMA_API int llama_server_chat(
    const llama_server_chat_msg  * messages,
    int                            n_messages,
    int                            max_tokens,
    int                            stream,
    double                         temperature,
    double                         top_p,
    llama_server_complete_callback callback,
    void                         * user_data
);

// ── 完整版 ──
LLAMA_API int llama_server_chat_ex(
    const llama_server_chat_msg  * messages,
    int                            n_messages,
    int                            max_tokens,
    int                            stream,
    llama_server_sampling_params   sampling,
    llama_server_complete_callback callback,
    void                         * user_data
);

// ── 辅助 ──
LLAMA_API void llama_server_chat_reset(void);
LLAMA_API void llama_server_cancel(void);

// ═══════════════════════════════════════════════════════════════
// 日志
// ═══════════════════════════════════════════════════════════════

LLAMA_API void llama_server_set_logger(llama_server_log_callback callback, void * user_data);

// ═══════════════════════════════════════════════════════════════
// 错误处理
// ═══════════════════════════════════════════════════════════════

// 设置全局错误处理器。推理线程中发生异常时会回调此函数。
LLAMA_API void llama_server_set_error_handler(llama_server_error_callback callback, void * user_data);

// ═══════════════════════════════════════════════════════════════
// 工具
// ═══════════════════════════════════════════════════════════════

LLAMA_API const char * llama_server_build_info(void);
LLAMA_API const char * llama_server_model_info(void);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_SERVER_API_H
