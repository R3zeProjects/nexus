#!/usr/bin/env python3
"""
Local Telegram Analog - Web-based chat with Nexus + Qwen4
Features: Real-time messaging, memory persistence, context management
"""

import asyncio
import json
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict
import uuid

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

import nexus_simple
from nexus_simple import NexusEngine, LocalLLMClient, LocalLLMConfig
from nexus_simple.engine_rewriting import RewritingEngine, RewritingEngineConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

# Configuration
QWEN_MODEL_PATH = r"C:\Users\r3ze\.cache\huggingface\hub\models--Abiray--Qwen4-35B-A3B-Uncensored-abliterated-i1-GGUF\snapshots\f9ebb3e9b658c49927a4b7b45891cf0bc307ef2c\Qwen4-35B-A3B-Uncensored-i1-Q5_K_M.gguf"
LLAMA_PRISM_BIN = Path(r"C:\Users\r3ze\Downloads\llama-prism-bin")
DATA_DIR = Path("./chat_data")
DATA_DIR.mkdir(exist_ok=True)

# Performance tracking
@dataclass
class PerformanceMetrics:
    """Track performance metrics"""
    session_id: str
    total_messages: int = 0
    total_inference_time_ms: float = 0.0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    peak_memory_mb: float = 0.0
    first_message_time_ms: float = 0.0
    avg_response_time_ms: float = 0.0

metrics_store: Dict[str, PerformanceMetrics] = {}

# Chat storage
@dataclass
class ChatMessage:
    id: str
    user_id: str
    text: str
    timestamp: str
    response: Optional[str] = None
    response_time_ms: Optional[float] = None
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None

chats: Dict[str, List[ChatMessage]] = {}

# Nexus engine initialization
nexus_engine = None
local_llm_client = None

@app.route('/')
def index():
    """Main chat interface"""
    return render_template_string(CHAT_HTML)

@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle chat message with Nexus + Qwen4"""
    data = request.json
    message = data.get('message', '')
    user_id = data.get('user_id', 'default')
    session_id = data.get('session_id', f'session_{int(time.time())}')

    logger.info(f"Received message from {user_id}: {message[:50]}...")

    # Initialize metrics if new session
    if session_id not in metrics_store:
        metrics_store[session_id] = PerformanceMetrics(session_id=session_id)

    metrics = metrics_store[session_id]

    # Generate message ID
    msg_id = str(uuid.uuid4())

    # Store user message
    if user_id not in chats:
        chats[user_id] = []

    chat_msg = ChatMessage(
        id=msg_id,
        user_id=user_id,
        text=message,
        timestamp=datetime.now().isoformat(),
    )
    chats[user_id].append(chat_msg)

    # Get response from Nexus + Qwen4
    start_time = time.time()
    try:
        response = generate_response(message, user_id)
        elapsed_ms = (time.time() - start_time) * 1000

        # Estimate tokens
        tokens_in = len(message.split())
        tokens_out = len(response.split()) if response else 0

        # Update metrics
        metrics.total_messages += 1
        metrics.total_inference_time_ms += elapsed_ms
        metrics.total_tokens_in += tokens_in
        metrics.total_tokens_out += tokens_out
        metrics.avg_response_time_ms = metrics.total_inference_time_ms / metrics.total_messages

        # Update chat message
        chat_msg.response = response
        chat_msg.response_time_ms = elapsed_ms
        chat_msg.tokens_in = tokens_in
        chat_msg.tokens_out = tokens_out

        logger.info(f"Response generated in {elapsed_ms:.1f}ms: {response[:50]}...")

        return jsonify({
            'success': True,
            'message_id': msg_id,
            'response': response,
            'response_time_ms': elapsed_ms,
            'tokens_in': tokens_in,
            'tokens_out': tokens_out,
            'avg_response_time_ms': metrics.avg_response_time_ms,
        })

    except Exception as e:
        logger.error(f"Error generating response: {e}", exc_info=True)
        return jsonify({
            'success': False,
            'error': str(e),
        }), 500

def generate_response(message: str, user_id: str) -> str:
    """Generate response using Nexus + Qwen4"""

    # Use Nexus engine for context retrieval
    if nexus_engine is None:
        init_nexus()

    # Get context from Nexus memory
    try:
        context = nexus_engine.get_context(
            query=message,
            user_id=user_id,
            max_context_tokens=2048,
            min_relevance_score=0.3,
        )
        logger.info(f"Retrieved context: {len(context)} tokens")
    except Exception as e:
        logger.warning(f"Context retrieval failed: {e}")
        context = ""

    # Build prompt with context
    system_prompt = "You are a helpful local AI assistant with perfect memory. Answer concisely and accurately."

    if context:
        prompt = f"{system_prompt}\n\nRelevant context from history:\n{context}\n\nUser: {message}\nAssistant:"
    else:
        prompt = f"{system_prompt}\n\nUser: {message}\nAssistant:"

    # Call Qwen4 via llama-prism-bin
    response = call_qwen4(prompt)

    return response

def call_qwen4(prompt: str) -> str:
    """Call Qwen4 via llama-prism CLI"""

    import subprocess

    cmd = [
        str(LLAMA_PRISM_BIN / "llama-cli.exe"),
        "-m", QWEN_MODEL_PATH,
        "-p", prompt,
        "-n", "200",  # Max tokens
        "-c", "2048",  # Context size
        "-ngl", "28",  # GPU layers (4GB system)
        "-t", "12",  # Threads
        "--temp", "0.7",
        "--top-p", "0.9",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,  # 30 second timeout
            cwd=str(LLAMA_PRISM_BIN)
        )

        if result.returncode == 0:
            # Extract response (remove prompt from output)
            output = result.stdout.strip()
            # Find the actual response after the prompt
            response_start = output.find("Assistant:")
            if response_start != -1:
                response = output[response_start + 10:].strip()
            else:
                response = output
            return response
        else:
            logger.error(f"llama-cli error: {result.stderr}")
            return "Error: Could not generate response"

    except subprocess.TimeoutExpired:
        logger.error("Inference timeout")
        return "Error: Inference timeout (30s)"
    except Exception as e:
        logger.error(f"Error calling Qwen4: {e}")
        return f"Error: {str(e)}"

def init_nexus():
    """Initialize Nexus engine"""
    global nexus_engine, local_llm_client

    try:
        logger.info("Initializing Nexus engine...")

        # Initialize LocalLLMClient
        llm_config = LocalLLMConfig(
            endpoint_url="http://127.0.0.1:8080/v1/chat/completions",
            model="qwen4-35b-a3b",
        )
        local_llm_client = LocalLLMClient(llm_config)

        # Initialize NexusEngine
        nexus_engine = NexusEngine(
            llm_client=local_llm_client,
            enable_memory=True,
            enable_retrieval=True,
        )

        logger.info("Nexus engine initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize Nexus: {e}", exc_info=True)
        nexus_engine = None

@app.route('/api/metrics/<session_id>')
def get_metrics(session_id: str):
    """Get performance metrics for a session"""
    if session_id not in metrics_store:
        return jsonify({'error': 'Session not found'}), 404

    metrics = metrics_store[session_id]
    return jsonify({
        'session_id': metrics.session_id,
        'total_messages': metrics.total_messages,
        'total_inference_time_ms': metrics.total_inference_time_ms,
        'total_tokens_in': metrics.total_tokens_in,
        'total_tokens_out': metrics.total_tokens_out,
        'peak_memory_mb': metrics.peak_memory_mb,
        'avg_response_time_ms': metrics.avg_response_time_ms,
        'tokens_per_second': (
            (metrics.total_tokens_in + metrics.total_tokens_out) /
            (metrics.total_inference_time_ms / 1000)
            if metrics.total_inference_time_ms > 0 else 0
        ),
    })

@app.route('/api/history/<user_id>')
def get_history(user_id: str):
    """Get chat history for a user"""
    if user_id not in chats:
        return jsonify({'messages': []})

    messages = [asdict(msg) for msg in chats[user_id]]
    return jsonify({'messages': messages})

# HTML template
CHAT_HTML = """
<!DOCTYPE html>
<html>
<head>
    <title>Local Telegram Analog - Nexus + Qwen4</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #0d1117;
            color: #c9d1d9;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }
        header {
            background: #161b22;
            padding: 15px 20px;
            border-bottom: 1px solid #30363d;
        }
        h1 { font-size: 20px; color: #58a6ff; }
        #chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
        }
        .message {
            margin-bottom: 15px;
            padding: 10px 15px;
            border-radius: 8px;
            max-width: 70%;
        }
        .user-message {
            background: #1f6feb;
            margin-left: auto;
        }
        .bot-message {
            background: #21262d;
            margin-right: auto;
        }
        .message-meta {
            font-size: 12px;
            color: #8b949e;
            margin-top: 5px;
        }
        #input-container {
            padding: 15px 20px;
            background: #161b22;
            border-top: 1px solid #30363d;
            display: flex;
            gap: 10px;
        }
        #message-input {
            flex: 1;
            padding: 10px;
            background: #0d1117;
            border: 1px solid #30363d;
            border-radius: 6px;
            color: #c9d1d9;
            font-size: 14px;
        }
        #send-btn {
            padding: 10px 20px;
            background: #1f6feb;
            border: none;
            border-radius: 6px;
            color: white;
            cursor: pointer;
            font-size: 14px;
        }
        #send-btn:hover { background: #388bfd; }
        #send-btn:disabled { background: #30363d; cursor: not-allowed; }
        .loading { opacity: 0.5; }
        #metrics {
            padding: 10px 20px;
            background: #161b22;
            font-size: 12px;
            color: #8b949e;
            border-top: 1px solid #30363d;
        }
    </style>
</head>
<body>
    <header>
        <h1>💬 Local Telegram Analog (Nexus + Qwen4)</h1>
    </header>

    <div id="chat-container"></div>

    <div id="input-container">
        <input type="text" id="message-input" placeholder="Type a message..." onkeypress="handleKeyPress(event)">
        <button id="send-btn" onclick="sendMessage()">Send</button>
    </div>

    <div id="metrics">
        <span id="metrics-text">Session: <span id="session-id">-</span> | Messages: <span id="msg-count">0</span> | Avg Time: <span id="avg-time">0</span>ms</span>
    </div>

    <script>
        const sessionId = 'session_' + Date.now();
        const userId = 'user_' + Math.random().toString(36).substr(2, 9);
        document.getElementById('session-id').textContent = sessionId.substr(0, 8) + '...';

        let messageCount = 0;

        function handleKeyPress(event) {
            if (event.key === 'Enter') {
                sendMessage();
            }
        }

        async function sendMessage() {
            const input = document.getElementById('message-input');
            const message = input.value.trim();
            if (!message) return;

            input.value = '';
            addMessage(message, 'user');
            setLoading(true);

            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: message,
                        user_id: userId,
                        session_id: sessionId
                    })
                });

                const data = await response.json();

                if (data.success) {
                    addMessage(data.response, 'bot', data.response_time_ms);
                    messageCount++;
                    updateMetrics();
                } else {
                    addMessage('Error: ' + data.error, 'bot');
                }
            } catch (error) {
                addMessage('Error: ' + error.message, 'bot');
            }

            setLoading(false);
        }

        function addMessage(text, type, responseTime) {
            const container = document.getElementById('chat-container');
            const msgDiv = document.createElement('div');
            msgDiv.className = 'message ' + (type === 'user' ? 'user-message' : 'bot-message');
            msgDiv.textContent = text;

            if (responseTime) {
                const meta = document.createElement('div');
                meta.className = 'message-meta';
                meta.textContent = `${responseTime.toFixed(1)}ms`;
                msgDiv.appendChild(meta);
            }

            container.appendChild(msgDiv);
            container.scrollTop = container.scrollHeight;
        }

        function setLoading(loading) {
            const input = document.getElementById('message-input');
            const btn = document.getElementById('send-btn');
            input.disabled = loading;
            btn.disabled = loading;
            if (loading) {
                btn.textContent = 'Thinking...';
            } else {
                btn.textContent = 'Send';
            }
        }

        async function updateMetrics() {
            try {
                const response = await fetch(`/api/metrics/${sessionId}`);
                const data = await response.json();
                document.getElementById('msg-count').textContent = data.total_messages;
                document.getElementById('avg-time').textContent = data.avg_response_time_ms.toFixed(1);
            } catch (e) {
                console.error('Failed to update metrics:', e);
            }
        }

        // Initial message
        addMessage('Hello! I am your local AI assistant powered by Nexus + Qwen4. How can I help you today?', 'bot');
    </script>
</body>
</html>
"""

if __name__ == '__main__':
    logger.info("Starting Local Telegram Analog...")
    logger.info(f"Model: {QWEN_MODEL_PATH}")
    logger.info(f"llama-prism: {LLAMA_PRISM_BIN}")

    # Run server
    app.run(
        host='127.0.0.1',
        port=5000,
        debug=True,
        threaded=True
    )
