#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gemma 4 本地模型对话窗口 - PyQt6版本
使用PyQt6实现，支持完整的HTML/Markdown渲染
"""
import sys
import os
import json
import time
import threading
import ctypes
import codecs
from ctypes import (c_char_p, c_int, c_double, c_void_p,
                    CFUNCTYPE, POINTER, Structure)
import requests
import markdown
from pygments import highlight
from pygments.lexers import get_lexer_by_name, guess_lexer
from pygments.formatters import HtmlFormatter
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QPushButton, QLabel, QSplitter, QFrame, QFileDialog
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QUrl, QTimer
from PyQt6.QtGui import QFont, QPalette, QColor
from PyQt6.QtWebEngineWidgets import QWebEngineView

# ==================== 配置 ====================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ========== 模型切换宏 ==========
# True: 使用本地模型 | False: 使用DeepSeek API
USE_LOCAL_MODEL = True
# ================================

# DeepSeek API配置
DEEPSEEK_API_KEY = "sk-1ba872cda7e847239808571ddda7377c"  # 请替换为你的DeepSeek API密钥

DEEPSEEK_API_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-v4-pro"

# 本地模型配置
MODEL_PATH = os.path.join(SCRIPT_DIR, "gemma4", "gemma4-q4_k_m.gguf")
DLL_PATH = os.path.join(SCRIPT_DIR, "build", "bin", "llama_server_api.dll")

# GGUF模型参数
N_CTX = 8192
N_THREADS = 4
N_GPU_LAYERS = 0

# 生成参数
MAX_NEW_TOKENS = 65536   # 不限制回答长度（由上下文窗口兜底）
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.1

SHOW_THINKING = True       # True: 在对话中显示模型的思考内容（可折叠）
THINKING_OPEN  = '<|channel>'   # 思考块开始标记
THINKING_CLOSE = '<channel|>'   # 思考块结束标记

SYSTEM_PROMPT = "你是一个友好的中文助手。请用中文回答问题，提供清晰、详细的回答。如果涉及代码，请使用markdown代码块格式。"
# ==============================================

# ==================== DLL 封装层 ====================

class _LlamaServerInitParams(Structure):
    _fields_ = [
        ("model_path",   c_char_p),
        ("mmproj_path",  c_char_p),
        ("n_ctx",        c_int),
        ("n_gpu_layers", c_int),
        ("n_threads",    c_int),
        ("flash_attn",   c_int),
        ("use_jinja",    c_int),
    ]

class _LlamaServerChatMsg(Structure):
    _fields_ = [
        ("role",    c_char_p),
        ("content", c_char_p),
    ]

_LLAMA_COMPLETE_CB = CFUNCTYPE(None, c_char_p, c_int, c_void_p)

class LlamaServerDLL:
    """通过 ctypes 直接调用 llama_server_api.dll"""

    def __init__(self, dll_path):
        self._dll = ctypes.CDLL(dll_path)
        self._setup_funcs()
        self._callback_ref = None   # prevent GC of callback
        self._result_parts = []
        self._result_event = threading.Event()
        self._chat_lock = threading.Lock()

    def _setup_funcs(self):
        d = self._dll
        d.llama_server_init.argtypes = [_LlamaServerInitParams]
        d.llama_server_init.restype  = c_int
        d.llama_server_shutdown.argtypes = []
        d.llama_server_shutdown.restype  = None
        d.llama_server_is_loaded.argtypes = []
        d.llama_server_is_loaded.restype  = c_int
        d.llama_server_is_busy.argtypes   = []
        d.llama_server_is_busy.restype    = c_int
        d.llama_server_chat.argtypes = [
            POINTER(_LlamaServerChatMsg),
            c_int,       # n_messages
            c_int,       # max_tokens
            c_int,       # stream
            c_double,    # temperature
            c_double,    # top_p
            _LLAMA_COMPLETE_CB,
            c_void_p,
        ]
        d.llama_server_chat.restype = c_int

    def init(self, **kwargs):
        params = _LlamaServerInitParams(
            model_path   = kwargs.get("model_path", "").encode("utf-8"),
            mmproj_path  = None,
            n_ctx        = kwargs.get("n_ctx", 4096),
            n_gpu_layers = kwargs.get("n_gpu_layers", 0),
            n_threads    = kwargs.get("n_threads", 4),
            flash_attn   = kwargs.get("flash_attn", 0),
            use_jinja    = kwargs.get("use_jinja", 0),
        )
        return self._dll.llama_server_init(params) == 0

    def shutdown(self):
        self._dll.llama_server_shutdown()

    @property
    def is_loaded(self):
        return bool(self._dll.llama_server_is_loaded())

    @property
    def is_busy(self):
        return bool(self._dll.llama_server_is_busy())

    def chat(self, messages, max_tokens=-1, temperature=0.7, top_p=0.9,
             stream=True, on_token=None):
        with self._chat_lock:
            self._result_parts.clear()
            self._result_event.clear()

            n = len(messages)
            arr = (_LlamaServerChatMsg * n)()
            for i, m in enumerate(messages):
                arr[i].role    = m["role"].encode("utf-8")
                arr[i].content = m["content"].encode("utf-8")

            # 增量 UTF-8 解码器：处理跨 token 的多字节字符
            _utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")

            @_LLAMA_COMPLETE_CB
            def _cb(text, done, _):
                if text:
                    part = _utf8_decoder.decode(text, final=False)
                    self._result_parts.append(part)
                    if on_token:
                        on_token(part)
                if done:
                    # 冲刷解码器内可能残留的字节
                    _utf8_decoder.decode(b"", final=True)
                    self._result_event.set()

            self._callback_ref = _cb  # keep alive

            ret = self._dll.llama_server_chat(
                arr, n, max_tokens, 1 if stream else 0,
                temperature, top_p, _cb, None)
            if ret != 1:
                raise RuntimeError(
                    "llama_server_chat failed (ret=%d): maybe busy or not loaded" % ret)

            if not self._result_event.wait(timeout=300):
                self._dll.llama_server_cancel()
                raise RuntimeError("推理超时 (300s)")
            self._callback_ref = None
            return "".join(self._result_parts)

# DLL 封装层结束 ==================================

_dll_instance = None  # 全局 DLL 实例

# ==================== 自定义代码高亮扩展 ====================
import re
from xml.etree import ElementTree as etree

class CustomCodeHiliteExtension(markdown.extensions.Extension):
    """自定义代码高亮扩展，使用Dracula配色方案"""

    def extendMarkdown(self, md):
        md.registerExtension(self)
        # 优先级设为80，高于标题处理器(70)，确保代码块优先处理
        md.parser.blockprocessors.register(
            CustomCodeHiliteProcessor(md.parser),
            'custom_codehilite',
            80
        )

class CustomCodeHiliteProcessor(markdown.blockprocessors.BlockProcessor):
    """自定义代码块处理器"""

    def test(self, parent, block):
        """测试是否为代码块"""
        return block.strip().startswith('```')

    def run(self, parent, blocks):
        """处理代码块"""
        # 收集所有相关的blocks
        all_blocks = [blocks.pop(0)]

        # 如果第一个block没有结束标记，继续收集后续blocks
        while blocks and '```' not in all_blocks[-1].split('\n')[-1:]:
            next_block = blocks.pop(0)
            all_blocks.append(next_block)

        # 合并所有blocks
        full_block = '\n\n'.join(all_blocks)
        lines = full_block.split('\n')

        # 检查是否以 ``` 开始
        if not lines[0].strip().startswith('```'):
            return False

        # 提取语言
        first_line = lines[0].strip()
        lang = first_line[3:].strip() if len(first_line) > 3 else ''

        # 查找结束的 ```
        code_lines = []
        end_found = False

        for i, line in enumerate(lines[1:], 1):
            if line.strip() == '```':
                end_found = True
                break
            code_lines.append(line)

        if not end_found:
            # 如果没有找到结束标记，将剩余的行也加入
            code_lines = lines[1:]

        code = '\n'.join(code_lines)

        # 获取lexer
        try:
            lexer = get_lexer_by_name(lang, stripall=True) if lang else guess_lexer(code)
        except:
            try:
                lexer = guess_lexer(code)
            except:
                lexer = get_lexer_by_name('text', stripall=True)

        # 使用Dracula配色方案
        formatter = HtmlFormatter(
            style='dracula',
            noclasses=True,
            cssclass='highlight',
            linenos=False
        )

        # 高亮代码
        highlighted = highlight(code, lexer, formatter)

        # 创建HTML元素
        div = etree.SubElement(parent, 'div')
        div.set('class', 'highlight-wrapper')
        div.text = highlighted

        return True
# ==============================================

class DllServerThread(QThread):
    """DLL 初始化线程（模型加载较慢，放后台）"""
    status_update = pyqtSignal(str, str)
    server_ready  = pyqtSignal()
    server_error  = pyqtSignal(str)

    def __init__(self, dll_path, model_path, n_ctx, n_threads, n_gpu_layers=0):
        super().__init__()
        self.dll_path      = dll_path
        self.model_path    = model_path
        self.n_ctx         = n_ctx
        self.n_threads     = n_threads
        self.n_gpu_layers  = n_gpu_layers

    def run(self):
        global _dll_instance
        try:
            if not os.path.exists(self.model_path):
                self.server_error.emit(f"模型不存在: {self.model_path}")
                return
            if not os.path.exists(self.dll_path):
                self.server_error.emit(f"DLL 不存在: {self.dll_path}")
                self.status_update.emit(
                    "请先编译 llama_server_api.dll", "#f44336")
                return

            self.status_update.emit("🔄 正在加载模型（首次加载较慢）...", "#ffa500")

            dll = LlamaServerDLL(self.dll_path)
            ok = dll.init(
                model_path   = self.model_path,
                n_ctx        = self.n_ctx,
                n_threads    = self.n_threads,
                n_gpu_layers = self.n_gpu_layers,
                use_jinja    = 1,   # 使用 Jinja 引擎解析模型 GGUF 模板
            )
            if not ok:
                self.server_error.emit("模型加载失败，请检查模型文件路径")
                return

            _dll_instance = dll
            self.server_ready.emit()

        except Exception as e:
            self.server_error.emit(str(e))

    def stop(self):
        global _dll_instance
        if _dll_instance is not None:
            _dll_instance.shutdown()
            _dll_instance = None


class InferenceThread(QThread):
    """推理线程（流式输出）"""
    finished = pyqtSignal(str)
    partial  = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, messages, use_local=True):
        super().__init__()
        self.messages = messages
        self.use_local = use_local

    def run(self):
        try:
            if self.use_local:
                content = self._inference_local()
            else:
                content = self._inference_deepseek()
            self.finished.emit(content)
        except Exception as e:
            self.error.emit(str(e))

    def _inference_local(self):
        """通过 DLL 直接推理（流式输出）"""
        global _dll_instance
        if _dll_instance is None:
            raise RuntimeError("DLL 未初始化")
        return _dll_instance.chat(
            self.messages,
            max_tokens  = MAX_NEW_TOKENS,
            temperature = TEMPERATURE,
            top_p       = TOP_P,
            on_token    = self.partial.emit,
        )

    def _inference_deepseek(self):
        """DeepSeek API推理"""
        headers = {
            'Authorization': f'Bearer {DEEPSEEK_API_KEY}',
            'Content-Type': 'application/json'
        }
        
        payload = {
            'model': DEEPSEEK_MODEL,
            'messages': self.messages,
            'temperature': TEMPERATURE,
            'top_p': TOP_P,
            'stream': False
        }
        
        if MAX_NEW_TOKENS > 0:
            payload['max_tokens'] = MAX_NEW_TOKENS
        
        resp = requests.post(DEEPSEEK_API_URL, json=payload, headers=headers, timeout=60)
        
        if resp.status_code != 200:
            error_msg = resp.json().get('error', {}).get('message', '未知错误')
            raise RuntimeError(f"DeepSeek API错误: {error_msg}")
        
        data = resp.json()
        return data['choices'][0]['message']['content']


class ChatWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()

        self.setWindowTitle("枢恒-Ⅱ")
        self.setGeometry(100, 100, 1000, 700)

        # 对话历史
        self.chat_history = []
        self.inference_thread = None
        self.server_thread = None
        self.model_loaded = False
        self._current_model_path = None
        self._system_message = "⏳ 等待加载模型..."

        # 流式输出缓冲
        self._stream_buf = ""
        self._raw_buf = ""       # 累积原始输出（含思考标记）
        self._in_thinking = False   # 当前是否处于思考块中
        self._thinking_buf = ""    # 累积思考内容
        self._stream_timer = QTimer()
        self._stream_timer.setInterval(200)
        self._stream_timer.timeout.connect(self._flush_stream)

        # 设置样式
        self.setStyleSheet("""
            QMainWindow {
                background-color: #2b2b2b;
            }
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #3c3f41;
                border-radius: 5px;
                padding: 10px;
                font-size: 14px;
            }
            QPushButton {
                background-color: #4caf50;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:pressed {
                background-color: #3d8b40;
            }
            QPushButton:disabled {
                background-color: #666666;
            }
            QLabel {
                color: #ffffff;
                font-size: 14px;
            }
        """)

        self.setup_ui()

        # 根据模型类型启动服务
        if USE_LOCAL_MODEL:
            self.status_label.setText("请选择模型文件")
        else:
            # DeepSeek API：直接就绪
            self.model_loaded = True
            self._system_message = "✅ DeepSeek API 已就绪"
            self.status_label.setText("✅ DeepSeek API 已就绪")
            self.status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
            self.input_text.setDisabled(False)
            self.send_btn.setDisabled(False)
            self.input_text.setFocus()
            self._update_chat_display()
    
    def setup_ui(self):
        """设置UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)
        
        # 状态栏
        self.status_label = QLabel("🔄 正在启动服务器...")
        self.status_label.setStyleSheet("color: #ffa500; font-weight: bold;")
        layout.addWidget(self.status_label)
        
        # 分割器：对话显示区 + 输入区
        splitter = QSplitter(Qt.Orientation.Vertical)
        
        # 对话显示区（使用WebEngine渲染HTML）
        self.chat_display = QWebEngineView()
        self.chat_display.setHtml(self._get_empty_html())
        splitter.addWidget(self.chat_display)
        
        # 输入区
        input_widget = QWidget()
        input_layout = QVBoxLayout(input_widget)
        input_layout.setContentsMargins(0, 0, 0, 0)
        
        input_label = QLabel("输入你的问题:")
        input_layout.addWidget(input_label)
        
        self.input_text = QTextEdit()
        self.input_text.setPlaceholderText("在这里输入你的问题...")
        self.input_text.setMaximumHeight(150)
        self.input_text.setDisabled(True)  # 初始禁用
        
        # 绑定快捷键
        self.input_text.installEventFilter(self)
        
        input_layout.addWidget(self.input_text)
        
        # 按钮区
        button_layout = QHBoxLayout()

        self.select_model_btn = QPushButton("📂 选择模型")
        self.select_model_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196f3;
            }
            QPushButton:hover {
                background-color: #1976d2;
            }
            QPushButton:pressed {
                background-color: #1565c0;
            }
        """)
        self.select_model_btn.clicked.connect(self.select_model)
        button_layout.addWidget(self.select_model_btn)

        button_layout.addStretch()

        self.send_btn = QPushButton("✈️ 发送")
        self.send_btn.clicked.connect(self.send_message)
        self.send_btn.setDisabled(True)  # 初始禁用
        button_layout.addWidget(self.send_btn)

        self.clear_btn = QPushButton("🗑️ 清空对话")
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
            }
            QPushButton:hover {
                background-color: #da190b;
            }
        """)
        self.clear_btn.clicked.connect(self.clear_chat)
        button_layout.addWidget(self.clear_btn)

        input_layout.addLayout(button_layout)
        
        splitter.addWidget(input_widget)
        
        # 设置分割比例
        splitter.setSizes([500, 200])
        
        layout.addWidget(splitter)
    
    def eventFilter(self, obj, event):
        """事件过滤器：处理快捷键"""
        if obj == self.input_text and event.type() == event.Type.KeyPress:
            key_event = event
            
            # Enter发送消息
            if key_event.key() == Qt.Key.Key_Return and not key_event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self.send_message()
                return True
            
            # Ctrl+Enter换行
            if key_event.key() == Qt.Key.Key_Return and key_event.modifiers() & Qt.KeyboardModifier.ControlModifier:
                cursor = self.input_text.textCursor()
                cursor.insertText('\n')
                return True
        
        return super().eventFilter(obj, event)
    

    def _detect_model_family(self, model_path):
        """从文件名识别模型家族"""
        name = os.path.basename(model_path).lower()
        if "qwen" in name:
            return "Qwen"
        if "llama" in name:
            return "Llama"
        if "gemma" in name:
            return "Gemma 4"
        if "deepseek" in name:
            return "DeepSeek"
        return None

    def select_model(self):
        """打开文件对话框选择 GGUF 模型并加载"""
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 GGUF 模型文件", SCRIPT_DIR,
            "GGUF 模型 (*.gguf);;所有文件 (*.*)")
        if not path:
            return
        self._current_model_path = path
        model_name = os.path.basename(path)
        self.select_model_btn.setDisabled(True)
        self.status_label.setText(f"🔄 正在加载 {model_name} ...")
        self.status_label.setStyleSheet("color: #ffa500; font-weight: bold;")
        self.start_server(model_path=path)

    def start_server(self, model_path=None):
        """初始化 DLL 并加载模型
        model_path: 模型路径，默认使用全局 MODEL_PATH
        """
        self.server_thread = DllServerThread(
            DLL_PATH,
            model_path or MODEL_PATH,
            N_CTX,
            N_THREADS,
            N_GPU_LAYERS,
        )
        self.server_thread.status_update.connect(self.on_server_status_update)
        self.server_thread.server_ready.connect(self.on_server_ready)
        self.server_thread.server_error.connect(self.on_server_error)
        self.server_thread.start()

    def on_server_status_update(self, text, color):
        self.status_label.setText(text)
        self.status_label.setStyleSheet(f"color: {color}; font-weight: bold;")

    def on_server_ready(self):
        self.model_loaded = True
        family = self._detect_model_family(self._current_model_path or MODEL_PATH)
        if family:
            msg = f"✅ {family}模型已就绪"
        else:
            msg = "✅ 模型已就绪"
        self._system_message = msg
        self.status_label.setText(msg)
        self.status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
        self.input_text.setDisabled(False)
        self.send_btn.setDisabled(False)
        self.input_text.setFocus()
        self._update_chat_display()

    def on_server_error(self, error):
        self.status_label.setText(f"❌ 加载失败: {error}")
        self.status_label.setStyleSheet("color: #f44336; font-weight: bold;")

    def closeEvent(self, event):
        if USE_LOCAL_MODEL and self.server_thread:
            self.server_thread.stop()
            self.server_thread.wait()
        event.accept()
    
    def _get_empty_html(self):
        """获取空HTML模板"""
        return f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                body {{
                    font-family: 'Microsoft YaHei', Arial, sans-serif;
                    background-color: #1e1e1e;
                    color: #d4d4d4;
                    padding: 20px;
                    margin: 0;
                }}
                .message {{
                    margin: 10px 0;
                    padding: 10px;
                    border-radius: 5px;
                }}
                .user {{
                    background-color: #2d5a27;
                }}
                .assistant {{
                    background-color: #1a3a52;
                }}
                .system {{
                    background-color: #3c3f41;
                    color: #ffa500;
                }}
                pre {{
                    background-color: #2b2b2b;
                    padding: 15px;
                    border-radius: 5px;
                    overflow-x: auto;
                    font-family: 'Consolas', 'Courier New', monospace;
                }}
                code {{
                    font-family: 'Consolas', 'Courier New', monospace;
                    background-color: #2b2b2b;
                    padding: 2px 5px;
                    border-radius: 3px;
                }}
                /* Pygments代码高亮样式 - Dracula主题 */
                .highlight-wrapper {{
                    margin: 10px 0;
                }}
                .highlight {{
                    background-color: #282a36 !important;
                    padding: 15px !important;
                    border-radius: 5px;
                    overflow-x: auto;
                }}
                .highlight pre {{
                    margin: 0;
                    padding: 0;
                    background-color: transparent !important;
                }}
                .timestamp {{
                    color: #808080;
                    font-size: 12px;
                }}
                .thinking-details {{
                    background-color: #2b2b2b;
                    border-left: 3px solid #ffa500;
                    padding: 5px 10px;
                    margin-bottom: 10px;
                    border-radius: 3px;
                }}
                .thinking-details summary {{
                    color: #ffa500;
                    cursor: pointer;
                    font-size: 13px;
                    user-select: none;
                    padding: 2px 0;
                }}
                .thinking-details summary:hover {{
                    color: #ffc107;
                }}
            </style>
        </head>
        <body>
        <div class="message system">
            <span class="timestamp">系统</span><br>
            {self._system_message}
        </div>
        </body>
        </html>
        """
    
    def _build_html(self):
        """构建完整HTML"""
        messages_html = []
        
        # 系统状态消息
        messages_html.append(f"""
            <div class="message system">
                <span class="timestamp">系统</span><br>
                {self._system_message}
            </div>
        """)
        
        # 对话历史
        for msg in self.chat_history:
            role = msg['role']
            content = msg['content']
            timestamp = time.strftime("%H:%M:%S")
            
            if role == 'user':
                messages_html.append(f"""
                    <div class="message user">
                        <span class="timestamp">[{timestamp}] 你</span><br>
                        {self._escape_html(content)}
                    </div>
                """)
            elif role == 'assistant':
                # 使用markdown渲染
                rendered = self._render_markdown(content)
                html_parts = [f"""
                    <div class="message assistant">
                        <span class="timestamp">[{timestamp}] 助手</span><br>"""]
                thinking = msg.get('thinking', '')
                # 如果是当前正在生成的消息(内容为空)，预留可折叠思考容器供流式注入
                if not content and msg is self.chat_history[-1] and SHOW_THINKING:
                    html_parts.append("""
                        <div class="thinking-container" style="display:none;">
                            <details class="thinking-details" open>
                                <summary>🤔 思考过程</summary>
                                <div class="thinking-content"></div>
                            </details>
                        </div>""")
                if thinking and SHOW_THINKING:
                    thinking_rendered = self._render_markdown(thinking)
                    html_parts.append(f"""
                        <details class="thinking-details">
                            <summary>🤔 思考过程</summary>
                            {thinking_rendered}
                        </details>""")
                html_parts.append(f"""
                        {rendered}
                    </div>""")
                messages_html.append('\n'.join(html_parts))
        
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                body {{
                    font-family: 'Microsoft YaHei', Arial, sans-serif;
                    background-color: #1e1e1e;
                    color: #d4d4d4;
                    padding: 20px;
                    margin: 0;
                }}
                .message {{
                    margin: 10px 0;
                    padding: 10px;
                    border-radius: 5px;
                }}
                .user {{
                    background-color: #2d5a27;
                }}
                .assistant {{
                    background-color: #1a3a52;
                }}
                .system {{
                    background-color: #3c3f41;
                    color: #ffa500;
                }}
                pre {{
                    background-color: #2b2b2b;
                    padding: 15px;
                    border-radius: 5px;
                    overflow-x: auto;
                    font-family: 'Consolas', 'Courier New', monospace;
                }}
                code {{
                    font-family: 'Consolas', 'Courier New', monospace;
                    background-color: #2b2b2b;
                    padding: 2px 5px;
                    border-radius: 3px;
                }}
                /* Pygments代码高亮样式 - Dracula主题 */
                .highlight-wrapper {{
                    margin: 10px 0;
                }}
                .highlight {{
                    background-color: #282a36 !important;
                    padding: 15px !important;
                    border-radius: 5px;
                    overflow-x: auto;
                }}
                .highlight pre {{
                    margin: 0;
                    padding: 0;
                    background-color: transparent !important;
                }}
                .timestamp {{
                    color: #808080;
                    font-size: 12px;
                }}
                .thinking-details {{
                    background-color: #2b2b2b;
                    border-left: 3px solid #ffa500;
                    padding: 5px 10px;
                    margin-bottom: 10px;
                    border-radius: 3px;
                }}
                .thinking-details summary {{
                    color: #ffa500;
                    cursor: pointer;
                    font-size: 13px;
                    user-select: none;
                    padding: 2px 0;
                }}
                .thinking-details summary:hover {{
                    color: #ffc107;
                }}
            </style>
        </head>
        <body>
            {''.join(messages_html)}
        </body>
        </html>
        """
        return html
    
    def _escape_html(self, text):
        """转义HTML特殊字符"""
        return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    
    def _render_markdown(self, text):
        """使用markdown库和pygments渲染markdown"""
        try:
            # 创建markdown实例，使用自定义代码高亮扩展
            md = markdown.Markdown(
                extensions=[
                    CustomCodeHiliteExtension(),  # 自定义代码高亮
                    'tables',       # 表格支持
                    'nl2br',        # 换行转<br>
                ]
            )

            # 转换markdown为HTML
            html = md.convert(text)

            return html
        except Exception as e:
            # 如果出错，返回转义后的原始文本
            return self._escape_html(text).replace('\n', '<br>')
    
    def send_message(self):
        """发送消息"""
        if not self.model_loaded:
            return

        user_input = self.input_text.toPlainText().strip()
        if not user_input:
            return

        # 重置思考状态
        self._in_thinking = False
        self._thinking_buf = ""
        self._raw_buf = ""

        # 添加用户消息 + 预留 assistant 占位（顺序不能乱：先加占位再渲染，DOM 中才有 div）
        self.chat_history.append({'role': 'user', 'content': user_input})
        self.chat_history.append({"role": "assistant", "content": "", "thinking": "", "raw": ""})
        self._update_chat_display()
        self.input_text.clear()

        # 禁用输入
        self.input_text.setDisabled(True)
        self.send_btn.setDisabled(True)
        self.status_label.setText("🔄 推理中...")
        self.status_label.setStyleSheet("color: #ffa500; font-weight: bold;")

        # 启用流式刷新定时器（JS 增量更新，不再 setHtml 全页重绘）
        self._stream_buf = ""
        self._stream_timer.start()

        # 构建消息（不含刚插入的空 assistant，assistant 用 raw 保留思考标记供模型上下文）
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in self.chat_history[:-1]:
            if msg["role"] == "assistant":
                messages.append({"role": "assistant", "content": msg.get("raw", msg["content"])})
            else:
                messages.append({"role": msg["role"], "content": msg["content"]})

        # 启动推理线程
        self.inference_thread = InferenceThread(messages, use_local=USE_LOCAL_MODEL)
        self.inference_thread.finished.connect(self.on_inference_finished)
        self.inference_thread.partial.connect(self.on_partial)
        self.inference_thread.error.connect(self.on_inference_error)
        self.inference_thread.start()
    
    def on_partial(self, text):
        """收到一个 token 片段，写入缓冲区"""
        self._stream_buf += text

    def _flush_stream(self):
        """定时器：通过 JS 增量追加到 DOM（支持实时思考展示）"""
        if not self._stream_buf:
            return
        if self.chat_history and self.chat_history[-1]["role"] == "assistant":
            raw = self._stream_buf
            last = self.chat_history[-1]
            last["raw"] += raw
            self._raw_buf += raw
            self._process_stream_chunk(raw)
        self._stream_buf = ""

    def _process_stream_chunk(self, text):
        """流式处理文本块，实时更新 DOM 中的思考和显示内容"""
        if not text:
            return
        i = 0
        while i < len(text):
            if not self._in_thinking:
                idx = text.find(THINKING_OPEN, i)
                if idx == -1:
                    self._append_display(text[i:])
                    break
                if idx > i:
                    self._append_display(text[i:idx])
                self._in_thinking = True
                self._thinking_buf = ""
                self._js_show_thinking()
                i = idx + len(THINKING_OPEN)
            else:
                idx = text.find(THINKING_CLOSE, i)
                if idx == -1:
                    chunk = text[i:]
                    self._thinking_buf += chunk
                    self._js_append_thinking(chunk)
                    break
                chunk = text[i:idx]
                self._thinking_buf += chunk
                self._js_append_thinking(chunk)
                self._js_close_thinking()
                self._in_thinking = False
                i = idx + len(THINKING_CLOSE)

    # ── JS DOM 操作 ──────────────────────────────────────

    def _append_display(self, text):
        """JS: 追加显示文本到最后一条 assistant 消息"""
        if not text:
            return
        last = self.chat_history[-1]
        last["content"] += text
        escaped = self._escape_html(text)
        js = ("var msgs=document.querySelectorAll('.message.assistant');"
              "var last=msgs[msgs.length-1];"
              "if(last){last.innerHTML+=" + json.dumps(escaped) + ";"
              "window.scrollTo(0,document.body.scrollHeight);}")
        self.chat_display.page().runJavaScript(js)

    def _js_show_thinking(self):
        """JS: 显示预留的思考容器"""
        js = ("(function(){"
              "var c=document.querySelector('.thinking-container');"
              "if(c)c.style.display='';"
              "window.scrollTo(0,document.body.scrollHeight);"
              "})();")
        self.chat_display.page().runJavaScript(js)

    def _js_append_thinking(self, text):
        """JS: 追加思考内容到思考容器"""
        if not text:
            return
        escaped = self._escape_html(text)
        js = ("(function(){"
              "var c=document.querySelector('.thinking-content');"
              "if(c){c.innerHTML+=" + json.dumps(escaped) + ";"
              "window.scrollTo(0,document.body.scrollHeight);}"
              "})();")
        self.chat_display.page().runJavaScript(js)

    def _js_close_thinking(self):
        """JS: 折叠思考详情(用户仍可手动展开)"""
        js = ("(function(){"
              "var d=document.querySelector('.thinking-details');"
              "if(d)d.open=false;"
              "})();")
        self.chat_display.page().runJavaScript(js)

    def _extract_thinking(self, raw):
        """一次性处理完整响应，分离思考内容和显示内容。
        返回 (display_text, thinking_text)。"""
        display_parts = []
        thinking_parts = []
        i = 0
        while i < len(raw):
            open_idx = raw.find(THINKING_OPEN, i)
            if open_idx == -1:
                display_parts.append(raw[i:])
                break
            display_parts.append(raw[i:open_idx])
            close_idx = raw.find(THINKING_CLOSE, open_idx + len(THINKING_OPEN))
            if close_idx == -1:
                thinking_parts.append(raw[open_idx + len(THINKING_OPEN):])
                break
            thinking_parts.append(raw[open_idx + len(THINKING_OPEN):close_idx])
            i = close_idx + len(THINKING_CLOSE)
        return ''.join(display_parts), ''.join(thinking_parts)

    def _update_chat_display(self):
        """更新聊天显示并滚动到底部"""
        html = self._build_html() if self.chat_history else self._get_empty_html()
        self.chat_display.setHtml(html)
        QTimer.singleShot(100, lambda: self.chat_display.page().runJavaScript(
            "window.scrollTo(0, document.body.scrollHeight);"
        ))

    def on_inference_finished(self, response):
        """推理完成"""
        self._stream_timer.stop()
        self._stream_buf = ""
        if self.chat_history and self.chat_history[-1]["role"] == "assistant":
            last = self.chat_history[-1]
            last["raw"] = response  # 用完整响应覆盖（最准确）
            display, thinking = self._extract_thinking(response)
            last["content"] = display
            last["thinking"] = thinking
            self._in_thinking = False
            self._thinking_buf = ""
            self._raw_buf = ""
        self._update_chat_display()

        self.input_text.setDisabled(False)
        self.send_btn.setDisabled(False)
        self.status_label.setText("✅ 就绪")
        self.status_label.setStyleSheet("color: #4caf50; font-weight: bold;")
        self.input_text.setFocus()

    def on_inference_error(self, error):
        """推理错误"""
        self._stream_timer.stop()
        self._stream_buf = ""
        self._in_thinking = False
        self._thinking_buf = ""
        self._raw_buf = ""
        if self.chat_history and self.chat_history[-1]["role"] == "assistant":
            self.chat_history[-1]["content"] = f"❌ 错误: {error}"
        self._update_chat_display()

        self.input_text.setDisabled(False)
        self.send_btn.setDisabled(False)
        self.status_label.setText("❌ 错误")
        self.status_label.setStyleSheet("color: #f44336; font-weight: bold;")
    
    def clear_chat(self):
        """清空对话"""
        self._stream_timer.stop()
        self._stream_buf = ""
        self._in_thinking = False
        self._thinking_buf = ""
        self._raw_buf = ""
        self.chat_history = []
        self.chat_display.setHtml(self._get_empty_html())


def main():
    app = QApplication(sys.argv)
    window = ChatWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
