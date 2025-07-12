<template>
  <div class="chat-dialog">
    <div class="chat-header">
      <h2>RAG 模型</h2>
      <div>
        <button @click="clearChat" class="clear-btn">清空对话</button>
        <button v-if="isLoading" @click="stopStream" class="clear-btn stop-btn" style="margin-left: 12px;" aria-label="停止输出">停止输出</button>
      </div>
    </div>

    <div class="chat-container" ref="chatContainer">
      <!-- 空状态提示 -->
      <div v-if="messages.length === 0" class="empty-state">
        <div class="empty-icon">💬</div>
        <p>这里是文字聊天~</p>
      </div>

      <!-- 消息列表 -->
      <div v-for="message in messages" :key="message.id" class="message" :class="message.role">
        <div class="message-avatar">
          <span v-if="message.role === 'user'">👤</span>
          <span v-else>🤖</span>
        </div>
        <div class="message-content">
          <div class="message-text">{{ message.content }}</div>
          <div class="message-time">{{ formatTime(message.timestamp) }}</div>
          <!-- assistant 消息显示 langgraph 折叠框（无论是否已加载） -->
          <template v-if="message.role === 'assistant'">
            <button class="langgraph-toggle" @click="langgraphCollapse[message.id] = !langgraphCollapse[message.id]">
              {{ langgraphCollapse[message.id] ? '收起 LangGraph 信息' : '展开 LangGraph 信息' }}
            </button>
            <transition name="fade">
              <div v-show="langgraphCollapse[message.id]" class="langgraph-box">
                <template v-if="message.langgraph && message.langgraph.loading">
                  <span>LangGraph 加载中...</span>
                </template>
                <template v-else>
                  <pre>{{ JSON.stringify(message.langgraph, null, 2) }}</pre>
                </template>
              </div>
            </transition>
          </template>
        </div>
      </div>

      <!-- 加载状态 -->
      <div v-if="isLoading" class="message assistant">
        <div class="message-avatar">🤖</div>
        <div class="message-content">
          <div class="message-text loading">
            <div class="typing-indicator">
              <span></span>
              <span></span>
              <span></span>
            </div>
            AI正在思考中...
          </div>
        </div>
      </div>
    </div>

    <!-- 输入区域 -->
    <div class="input-area">
      <div class="input-container">
        <textarea 
          v-model="inputMessage" 
          @keydown.enter.prevent="handleEnter"
          @input="adjustTextareaHeight"
          ref="textarea"
          placeholder="输入你的问题..."
          rows="1"
          :disabled="isLoading"
        ></textarea>
        <button 
          @click="sendMessage" 
          :disabled="!inputMessage.trim() || isLoading"
          class="send-btn"
        >
          <span v-if="!isLoading">发送</span>
          <span v-else>...</span>
        </button>
        <button v-if="isLoading" @click="stopStream" class="clear-btn" style="margin-left: 12px; background: #f44336; color: white; font-weight: bold;">停止输出</button>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, nextTick, onMounted, onActivated } from 'vue'

// 定义组件名称（用于调试）
defineOptions({
  name: 'ChatDialog'
})

// 消息接口定义
interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: number
  langgraph?: any // 新增：langgraph 信息
}

// 响应式数据
const messages = ref<Message[]>([])
const inputMessage = ref('')
const isLoading = ref(false)
const chatContainer = ref<HTMLElement>()
const textarea = ref<HTMLTextAreaElement>()

// langgraph 折叠状态，key 为 message id
const langgraphCollapse = ref<Record<string, boolean>>({})

// // 发送消息到后端API
// const sendMessageToAPI = async (message: string): Promise<string> => {
//   try {
//     const response = await fetch('http://0.0.0.0:8000/api/chat', {
//       method: 'POST',
//       headers: {
//         'Content-Type': 'application/json',
//       },
//       body: JSON.stringify({
//         message: message,
//         history: messages.value.map(msg => ({
//           role: msg.role,
//           content: msg.content
//         }))
//       })
//     })

//     if (!response.ok) {
//       throw new Error(`HTTP error! status: ${response.status}`)
//     }

//     const data = await response.json()
//     return data.reply || '抱歉，我暂时无法回答这个问题。'
//   } catch (error) {
//     console.error('发送消息到API失败:', error)
//     return '抱歉，网络连接出现问题，请稍后再试。'
//   }
// }

// 停止流式输出相关变量
let stopStreamController: ReadableStreamDefaultReader<Uint8Array> | null = null
const isStopped = ref(false)

const stopStream = () => {
  isStopped.value = true
  if (stopStreamController) {
    try { stopStreamController.cancel() } catch {}
    stopStreamController = null
  }
}

// 发送消息到后端API（流式，支持chunk和停止）
const sendMessageToAPIStream = async (
  message: string,
  onChunk: (chunk: string) => void,
  onLanggraph?: (info: any) => void
): Promise<void> => {
  try {
    isStopped.value = false
    const savedConfig = localStorage.getItem('agentConfig')
    let config = null
    if (savedConfig) {
      config = JSON.parse(savedConfig)
    }
    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        history: messages.value.map(msg => ({
          role: msg.role,
          content: msg.content,
          timestamp: msg.timestamp
        })),
        config: config
      })
    })
    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`)
    const reader = response.body?.getReader()
    if (!reader) return
    stopStreamController = reader
    const decoder = new TextDecoder('utf-8')
    let done = false
    let rest = ''
    while (!done && !isStopped.value) {
      const { value, done: doneReading } = await reader.read()
      done = doneReading
      if (value) {
        rest += decoder.decode(value, { stream: true })
        let lines = rest.split('\n<<<END>>>\n')
        rest = lines.pop() || ''
        for (const line of lines) {
          if (!line.trim()) continue
          try {
            const arr = JSON.parse(line)
            if (Array.isArray(arr) && arr.length >= 2) {
              console.log('chunk:', arr)
              if (arr[0] === 'text') {
                onChunk(arr[1])
              } else if (arr[0] === 'langgraph' && onLanggraph) {
                onLanggraph(arr[1])
              }
            }
          } catch (e) {
            // 不是有效JSON，忽略
          }
        }
      }
    }
    stopStreamController = null
  } catch (error) {
    onChunk('（网络错误）')
    stopStreamController = null
  }
}

// 发送消息
const sendMessage = async () => {
  if (!inputMessage.value.trim() || isLoading.value) return

  messages.value.push({
    id: Date.now().toString(),
    role: 'user',
    content: inputMessage.value.trim(),
    timestamp: Date.now()
  })
  const currentInput = inputMessage.value
  inputMessage.value = ''

  isLoading.value = true

  // 新建AI消息并流式追加内容，langgraph 初始为 { loading: true }
  const assistantMsg: Message = {
    id: (Date.now() + 1).toString(),
    role: 'assistant',
    content: '',
    timestamp: Date.now(),
    langgraph: { loading: true }
  }
  messages.value.push(assistantMsg)

  try {
    await sendMessageToAPIStream(
      currentInput,
      async (token) => {
        messages.value[messages.value.length - 1].content += token
      },
      (info) => {
        assistantMsg.langgraph = info
      }
    )
  } catch (error) {
    messages.value[messages.value.length - 1].content += '\n（流式输出失败）'
  } finally {
    isLoading.value = false
    await nextTick()
    scrollToBottom()
  }
}

// 处理回车键
const handleEnter = (event: KeyboardEvent) => {
  if (event.shiftKey) {
    // Shift + Enter 换行
    return
  }
  // Enter 发送消息
  sendMessage()
}

// 自动调整textarea高度
const adjustTextareaHeight = () => {
  if (textarea.value) {
    textarea.value.style.height = 'auto'
    textarea.value.style.height = Math.min(textarea.value.scrollHeight, 120) + 'px'
  }
}

// 滚动到底部
const scrollToBottom = () => {
  if (chatContainer.value) {
    chatContainer.value.scrollTop = chatContainer.value.scrollHeight
  }
}

// 清空对话
const clearChat = () => {
  if (confirm('确定要清空所有对话记录吗？')) {
    messages.value = []
  }
}

// 格式化时间
const formatTime = (timestamp: number): string => {
  const date = new Date(timestamp)
  return date.toLocaleTimeString('zh-CN', { 
    hour: '2-digit', 
    minute: '2-digit' 
  })
}

// 组件挂载后聚焦输入框
onMounted(() => {
  if (textarea.value) {
    textarea.value.focus()
    // 确保输入框高度被正确初始化
    textarea.value.style.height = '44px'
    adjustTextareaHeight()
  }
  const savedConfig = localStorage.getItem('agentConfig')
  if(!savedConfig){
    const config = {
      contextCount: 10,
      contextTime: 5
    }
    localStorage.setItem('agentConfig', JSON.stringify(config))
  }
})

// 组件被激活时（从其他页面切换回来时）重新初始化输入框
onActivated(() => {
  if (textarea.value) {
    textarea.value.style.height = '44px'
    adjustTextareaHeight()
    nextTick(() => {
      textarea.value?.focus()
    })
  }
})
</script>

<style scoped>
.chat-dialog {
  display: flex;
  flex-direction: column;
  height: 100vh;
  max-width: 1200px;
  margin: 0 auto;
  background: #ffffff;
  border-radius: 12px;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.1);
  overflow: hidden;
}

/* 头部样式 */
.chat-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 20px 24px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
}

.chat-header h2 {
  margin: 0;
  font-size: 20px;
  font-weight: 600;
}

.clear-btn {
  padding: 8px 16px;
  background: rgba(255, 255, 255, 0.2);
  color: white;
  border: 1px solid rgba(255, 255, 255, 0.3);
  border-radius: 6px;
  cursor: pointer;
  font-size: 14px;
  transition: all 0.2s;
}

.clear-btn:hover {
  background: rgba(255, 255, 255, 0.3);
}

/* 聊天容器 */
.chat-container {
  flex: 1;
  padding: 20px;
  overflow-y: auto;
  background: #f8f9fa;
}

/* 空状态 */
.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  height: 100%;
  color: #6c757d;
}

.empty-icon {
  font-size: 48px;
  margin-bottom: 16px;
}

/* 消息样式 */
.message {
  display: flex;
  margin-bottom: 20px;
  animation: fadeIn 0.3s ease-in;
}

.message.user {
  justify-content: flex-end;
}

.message.assistant {
  justify-content: flex-start;
}

.message-avatar {
  flex-shrink: 0;
  width: 40px;
  height: 40px;
  border-radius: 50%;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 20px;
  background: #e9ecef;
}

.message.user .message-avatar {
  order: 2;
  margin-left: 12px;
  background: #007bff;
  color: white;
}

.message.assistant .message-avatar {
  margin-right: 12px;
  background: #28a745;
  color: white;
}

.message-content {
  max-width: 70%;
  display: flex;
  flex-direction: column;
}

.message.user .message-content {
  align-items: flex-end;
}

.message.assistant .message-content {
  align-items: flex-start;
}

.message-text {
  padding: 12px 16px;
  border-radius: 18px;
  line-height: 1.4;
  word-wrap: break-word;
  background: white;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
  white-space: pre-line;
}

.message.user .message-text {
  background: #007bff;
  color: white;
  border-bottom-right-radius: 4px;
}

.message.assistant .message-text {
  background: white;
  color: #333;
  border-bottom-left-radius: 4px;
  border: 1px solid #e9ecef;
}

.message-time {
  font-size: 12px;
  color: #6c757d;
  margin-top: 4px;
  padding: 0 4px;
}

/* 加载状态 */
.message-text.loading {
  background: #f8f9fa;
  border: 1px solid #e9ecef;
  color: #6c757d;
}

.typing-indicator {
  display: inline-flex;
  align-items: center;
  margin-right: 8px;
}

.typing-indicator span {
  height: 8px;
  width: 8px;
  border-radius: 50%;
  background: #6c757d;
  display: inline-block;
  margin-right: 4px;
  animation: typing 1.4s infinite ease-in-out;
}

.typing-indicator span:nth-child(1) {
  animation-delay: -0.32s;
}

.typing-indicator span:nth-child(2) {
  animation-delay: -0.16s;
}

/* 输入区域 */
.input-area {
  padding: 20px;
  background: white;
  border-top: 1px solid #e9ecef;
}

.input-container {
  display: flex;
  gap: 12px;
  align-items: flex-end;
  min-height: 44px; /* 确保容器有最小高度 */
}

textarea {
  flex: 1;
  min-height: 44px;
  max-height: 120px;
  padding: 12px 16px;
  border: 2px solid #e9ecef;
  border-radius: 22px;
  font-family: inherit;
  font-size: 14px;
  line-height: 1.4;
  resize: none;
  outline: none;
  transition: border-color 0.2s;
  display: block; /* 确保显示为块级元素 */
  opacity: 1; /* 确保不会被设置为透明 */
  visibility: visible; /* 确保可见性 */
}

textarea:focus {
  border-color: #007bff;
}

textarea:disabled {
  background-color: #f8f9fa;
  color: #6c757d;
}

.send-btn {
  width: 48px;
  height: 48px;
  border-radius: 50%;
  border: none;
  background: linear-gradient(135deg, #4f8cff 0%, #6a5af9 100%);
  color: #fff;
  cursor: pointer;
  font-weight: 600;
  font-size: 18px;
  display: flex;
  align-items: center;
  justify-content: center;
  box-shadow: 0 2px 8px rgba(79,140,255,0.10);
  transition: background 0.2s, box-shadow 0.2s, transform 0.1s;
  outline: none;
  position: relative;
}

.send-btn span {
  display: flex;
  align-items: center;
  gap: 4px;
}

.send-btn:not(:disabled):hover {
  background: linear-gradient(135deg, #6a5af9 0%, #4f8cff 100%);
  box-shadow: 0 4px 16px rgba(79,140,255,0.18);
  transform: translateY(-2px) scale(1.05);
}

.send-btn:disabled {
  background: #bfc6d1;
  color: #fff;
  cursor: not-allowed;
  box-shadow: none;
}

.stop-btn {
  padding: 8px 16px;
  background: #f44336 !important;
  color: white !important;
  border: 2px solid #b71c1c !important;
  border-radius: 6px;
  font-weight: bold;
  font-size: 15px;
  cursor: pointer;
  margin-left: 8px;
  box-shadow: 0 2px 8px rgba(244,67,54,0.08);
  transition: background 0.2s, border 0.2s;
}

.stop-btn:hover {
  background: #b71c1c !important;
  border-color: #f44336 !important;
}

/* 动画 */
@keyframes fadeIn {
  from {
    opacity: 0;
    transform: translateY(10px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes typing {
  0%, 80%, 100% {
    transform: scale(0.8);
    opacity: 0.5;
  }
  40% {
    transform: scale(1);
    opacity: 1;
  }
}

/* 响应式设计 */
@media (max-width: 768px) {
  .chat-dialog {
    height: 100vh;
    border-radius: 0;
  }
  
  .chat-header {
    padding: 16px 20px;
  }
  
  .chat-container {
    padding: 16px;
  }
  
  .input-area {
    padding: 16px;
  }
  
  .message-content {
    max-width: 85%;
  }
}

.langgraph-toggle {
  margin-top: 8px;
  background: #f1f3f4;
  color: #333;
  border: 1px solid #e0e0e0;
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 13px;
  cursor: pointer;
  transition: background 0.2s;
}
.langgraph-toggle:hover {
  background: #e0e7ef;
}
.langgraph-box {
  margin-top: 8px;
  background: #272822;
  color: #f8f8f2;
  border-radius: 6px;
  padding: 14px 12px 14px 10px;
  font-size: 12px;
  overflow-x: auto;
  overflow-y: auto;
  width: 1000px;
  height: 500px;
  max-width: 1000px;
  max-height: 500px;
  min-width: 200px;
  min-height: 60px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.08);
  word-break: break-all;
  white-space: pre-wrap;
  resize: both;
}
.langgraph-box pre {
  margin: 0;
  font-family: inherit;
  font-size: inherit;
  word-break: break-all;
  white-space: pre-wrap;
}
.fade-enter-active, .fade-leave-active {
  transition: opacity 0.2s;
}
.fade-enter-from, .fade-leave-to {
  opacity: 0;
}
</style>
