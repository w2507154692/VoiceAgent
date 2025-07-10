# 后端API接口说明

## 聊天接口

**接口地址**: `POST /api/chat`

**请求头**:
```
Content-Type: application/json
```

**请求体**:
```json
{
  "message": "用户输入的问题",
  "history": [
    {
      "role": "user",
      "content": "之前的用户消息"
    },
    {
      "role": "assistant", 
      "content": "之前的AI回复"
    }
  ]
}
```

**响应体**:
```json
{
  "reply": "AI大模型的回复内容",
  "success": true
}
```

**错误响应**:
```json
{
  "error": "错误信息",
  "success": false
}
```

## Python Flask 示例实现

```python
from flask import Flask, request, jsonify
from flask_cors import CORS
import openai  # 或其他大模型API

app = Flask(__name__)
CORS(app)  # 允许跨域请求

@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_message = data.get('message', '')
        history = data.get('history', [])
        
        if not user_message:
            return jsonify({'error': '消息不能为空', 'success': False}), 400
        
        # 构建对话历史
        messages = []
        for msg in history[-10:]:  # 只保留最近10条消息
            messages.append({
                'role': msg['role'],
                'content': msg['content']
            })
        
        # 添加当前用户消息
        messages.append({
            'role': 'user',
            'content': user_message
        })
        
        # 调用大模型API（这里以OpenAI为例）
        # 你需要根据实际使用的大模型API进行修改
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",  # 或其他模型
            messages=messages,
            max_tokens=1000,
            temperature=0.7
        )
        
        reply = response.choices[0].message.content
        
        return jsonify({
            'reply': reply,
            'success': True
        })
        
    except Exception as e:
        print(f"Chat API error: {e}")
        return jsonify({
            'error': '服务器内部错误',
            'success': False
        }), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
```

## Node.js Express 示例实现

```javascript
const express = require('express');
const cors = require('cors');
const app = express();

app.use(cors());
app.use(express.json());

app.post('/api/chat', async (req, res) => {
    try {
        const { message, history } = req.body;
        
        if (!message) {
            return res.status(400).json({
                error: '消息不能为空',
                success: false
            });
        }
        
        // 这里调用你的大模型API
        // 例如调用OpenAI、通义千问、文心一言等
        const reply = await callLLMAPI(message, history);
        
        res.json({
            reply: reply,
            success: true
        });
        
    } catch (error) {
        console.error('Chat API error:', error);
        res.status(500).json({
            error: '服务器内部错误',
            success: false
        });
    }
});

async function callLLMAPI(message, history) {
    // 在这里实现你的大模型调用逻辑
    // 返回大模型的回复
    return "这是一个示例回复，请替换为实际的大模型调用";
}

app.listen(3000, () => {
    console.log('Server running on port 3000');
});
```

## 部署说明

1. **开发环境**: 前端默认会向同域的 `/api/chat` 发送请求
2. **生产环境**: 确保后端API在正确的域名和端口上运行
3. **CORS设置**: 确保后端允许前端域名的跨域请求
4. **API密钥**: 妥善保管大模型API的密钥，不要在前端代码中暴露
