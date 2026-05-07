> 本项目基于 [llama-cpp](https://github.com/ggerganov/llama.cpp) 开源项目构建。

# llama-server-api

一个极简的 llama.cpp C API 封装，提供单 DLL 嵌入式的 LLM 推理能力。

---

## 简介

`llama-server-api` 将 [llama.cpp](https://github.com/ggerganov/llama.cpp) 的核心推理能力封装成一个 **单一的 C 动态库（DLL）**，通过简单的 C API 即可在应用中集成本地 LLM 推理，无需起 HTTP 服务、无需额外依赖。

Python、C#、Rust、Go 等任何支持 C FFI 的语言均可直接调用。

## API 概览

```c
// 初始化——加载模型
int llama_server_init(llama_server_init_params params);

// 单轮补全（Completion）
int llama_server_complete(const char *prompt, int max_tokens,
                          double temperature, double top_p,
                          llama_server_complete_callback callback, void *user_data);

// 多轮对话（Chat）
int llama_server_chat(const llama_server_chat_msg *messages, int n_messages,
                      int max_tokens, int stream,
                      double temperature, double top_p,
                      llama_server_complete_callback callback, void *user_data);

// 完整版 API（全面控制采样参数、流式开关）
int llama_server_complete_ex(/* ... */);
int llama_server_chat_ex(/* ... */);

// 取消生成、重置对话、查询状态
void llama_server_cancel(void);
void llama_server_chat_reset(void);
int  llama_server_is_loaded(void);
int  llama_server_is_busy(void);

// 释放资源
void llama_server_shutdown(void);
```

## 功能特性

- **Completion & Chat**：单轮补全和多轮对话均支持，Chat 模式自动应用模型 GGUF 自带的 Jinja 模板
- **KV Cache 前缀复用**：多轮对话中仅处理增量 token，显著加速
- **流式/非流式**：逐 token 回调输出或缓冲一次性返回
- **完整采样控制**：top-k、top-p、min-p、temperature、repeat/frequency/presence penalty、mirostat v1/v2
- **Flash Attention**：可选开启，长上下文下加速推理
- **GPU 卸载**：支持指定 GPU 层数

## 编译

### 环境要求

- CMake >= 3.14
- C++17 编译器（MSVC、GCC、Clang）
- 克隆 [llama.cpp](https://github.com/ggerganov/llama.cpp) 到项目**同级目录**，目录名为 `llama.cpp-master`

### 目录结构

```
your-project/
├── llama.cpp-master/          ← git clone 下来的 llama.cpp
└── llama-server-api/          ← 本仓库
    ├── llama_server_api.h
    ├── llama_server_api.cpp
    ├── test.py
    └── CMakeLists.txt
```

> **建议**：若需修改源码并重新编译，将 llama.cpp 源码树（`llama.cpp-master`）中所需文件夹与 `llama-server-api` 置于同级目录即可，CMakeLists.txt 已预设好相对路径 `../llama.cpp-master`。

### 编译命令

```bash
cd llama-server-api
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

编译产物在 `build/bin/Release/llama_server_api.dll`（及 .lib）。

## 使用示例

### Python（ctypes）

```python
import ctypes
import json

dll = ctypes.CDLL("llama_server_api.dll")

# 初始化参数结构体
class InitParams(ctypes.Structure):
    _fields_ = [
        ("model_path",   ctypes.c_char_p),
        ("mmproj_path",  ctypes.c_char_p),
        ("n_ctx",        ctypes.c_int),
        ("n_gpu_layers", ctypes.c_int),
        ("n_threads",    ctypes.c_int),
        ("flash_attn",   ctypes.c_int),
        ("use_jinja",    ctypes.c_int),
    ]

params = InitParams(
    model_path=b"path/to/model.gguf",
    n_ctx=8192, n_threads=4, use_jinja=1)
assert dll.llama_server_init(params) == 0

# 回调
CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
@CALLBACK
def on_token(text, done, _):
    if text:
        print(text.decode("utf-8", errors="replace"), end="")

dll.llama_server_chat(
    [{"role": "user", "content": "你好"}], 1, 1024, 1, 0.7, 0.9, on_token, None)
```

更多用法见 [`test.py`](./test.py)（PyQt6 桌面客户端完整实现）。

## 许可证

**MIT** — 本项目代码基于 MIT 许可证开源。

本 DLL 编译时链接了 [llama.cpp](https://github.com/ggerganov/llama.cpp)（MIT），构建时需自行获取其源码。

---

---

# llama-server-api

A minimal C API wrapper around llama.cpp, packaged as a single DLL for embedded LLM inference.

---

## Overview

`llama-server-api` wraps the core inference capability of [llama.cpp](https://github.com/ggerganov/llama.cpp) into a **single C shared library (DLL)**. Integrate local LLM inference into your application with a simple C API—no HTTP server, no heavy framework, no extra dependencies.

Works with any language that supports C FFI: Python, C#, Rust, Go, and more.

## API Reference

```c
// Initialize — load a GGUF model
int llama_server_init(llama_server_init_params params);

// Completion (single-turn)
int llama_server_complete(const char *prompt, int max_tokens,
                          double temperature, double top_p,
                          llama_server_complete_callback callback, void *user_data);

// Chat (multi-turn)
int llama_server_chat(const llama_server_chat_msg *messages, int n_messages,
                      int max_tokens, int stream,
                      double temperature, double top_p,
                      llama_server_complete_callback callback, void *user_data);

// Full-featured API with full sampling control & stream toggle
int llama_server_complete_ex(/* ... */);
int llama_server_chat_ex(/* ... */);

// Cancel generation, reset chat, query status
void llama_server_cancel(void);
void llama_server_chat_reset(void);
int  llama_server_is_loaded(void);
int  llama_server_is_busy(void);

// Shutdown & free resources
void llama_server_shutdown(void);
```

## Features

- **Completion & Chat** — single-turn and multi-turn. Chat mode auto-applies the model's GGUF Jinja template
- **KV Cache Prefix Reuse** — only processes incremental tokens across turns, significantly accelerating multi-turn chat
- **Streaming & Non-streaming** — per-token callback or buffered single response
- **Full Sampling Controls** — top-k, top-p, min-p, temperature, repeat/frequency/presence penalty, mirostat v1/v2
- **Flash Attention** — optional, accelerates long-context inference
- **GPU Offload** — configurable GPU layer count

## Building

### Prerequisites

- CMake >= 3.14
- C++17 compiler (MSVC, GCC, Clang)
- Clone [llama.cpp](https://github.com/ggerganov/llama.cpp) as a **sibling directory** named `llama.cpp-master`

### Directory Layout

```
your-project/
├── llama.cpp-master/          ← git cloned llama.cpp
└── llama-server-api/          ← this repo
    ├── llama_server_api.h
    ├── llama_server_api.cpp
    ├── test.py
    └── CMakeLists.txt
```

### Build Commands

```bash
cd llama-server-api
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Output: `build/bin/Release/llama_server_api.dll` (and `.lib`).

## Example Usage

### Python (ctypes)

```python
import ctypes

dll = ctypes.CDLL("llama_server_api.dll")

class InitParams(ctypes.Structure):
    _fields_ = [
        ("model_path",   ctypes.c_char_p),
        ("mmproj_path",  ctypes.c_char_p),
        ("n_ctx",        ctypes.c_int),
        ("n_gpu_layers", ctypes.c_int),
        ("n_threads",    ctypes.c_int),
        ("flash_attn",   ctypes.c_int),
        ("use_jinja",    ctypes.c_int),
    ]

params = InitParams(
    model_path=b"path/to/model.gguf",
    n_ctx=8192, n_threads=4, use_jinja=1)
assert dll.llama_server_init(params) == 0

CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p)
@CALLBACK
def on_token(text, done, _):
    if text:
        print(text.decode("utf-8", errors="replace"), end="")

dll.llama_server_chat(
    [{"role": "user", "content": "Hello!"}], 1, 1024, 1, 0.7, 0.9, on_token, None)
```

For a complete desktop client implementation, see [`test.py`](./test.py) (built with PyQt6).

## License

**MIT** — This project is open-source under the MIT License.

The DLL links against [llama.cpp](https://github.com/ggerganov/llama.cpp) (MIT). You must obtain its source separately during the build process.
