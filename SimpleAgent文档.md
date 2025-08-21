# 语音助手智能体 (SimpleAgent) 文档

## 功能概述
一个基于LiveKit框架的语音对话智能体，集成语音识别(STT)、大语言模型(LLM)和语音合成(TTS)功能，实现实时语音交互。

## 主要组件

### 1. 核心模块
- **STT (语音转文本)**: 使用OpenAI的FunASR模型
- **LLM (语言模型)**: 使用自定义RAG模型
- **TTS (文本转语音)**: 使用CosyVoice-300M-Sft模型
- **VAD (语音活动检测)**: 使用Silero模型

### 2. 辅助功能
- 话轮检测 (Turn Detection)
- 使用量统计 (Metrics Collection)
- 分布式追踪 (OpenTelemetry)

## 主要流程

### 1. 初始化阶段
```
1. 设置OpenTelemetry追踪
2. 配置各模块API端点
3. 定义系统指令和快速回复
4. 创建SimpleAgent类
```

### 2. 预热阶段 (prewarm)
```
1. 预加载VAD模型
    - 防止首次使用时加载延迟
```

### 3. 会话入口 (entrypoint)
```
1. 创建AgentSession
   - 绑定STT/LLM/TTS/VAD模块
   - 配置话轮检测
2. 设置指标收集器
3. 启动会话
   - 连接LiveKit房间
   - 启用实时转录
```

### 4. 关键方法
#### `on_enter()`
- 首次进入房间时发送欢迎语
- 初始化对话历史

#### `on_user_turn_completed()`
- 处理用户话轮结束
- 维护对话历史
- 处理静默超时(5分钟)
- 发送快速回复("好的，请稍等")

#### `llm_node()`
- 调用RAG模块生成回复
- 处理流式响应
- 维护对话历史

#### `tts_node()`
- 预处理回复文本(rewrite_text)
- 调用默认TTS合成语音

## 配置参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| API_KEY | OpenAI API密钥 | sk-7NAitPWQhdhwT2AR66Cc... |
| Voice_color | 语音音色 | 中文女 |
| INSTRUCTIONS | 系统指令 | "你是一个语音助手..." |

## 监控与追踪
- **OpenTelemetry**: 追踪LangChain调用
  - 端点: http://192.168.103.21:6006/v1/traces
- **用量统计**: 记录STT/LLM/TTS使用情况

## 注意事项
1. 需要确保各API端点可访问
2. 静默超时设置为5分钟
3. 对话历史会在超时后清空
4. 语音合成前会进行文本重写(rewrite_text)