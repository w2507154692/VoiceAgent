<template>
  <div class="agent-config">
    <h2>智能体配置</h2>
    
    <div class="config-item">
      <label for="contextCount">上下文保存数量: {{ contextCount }}</label>
      <input
        type="range"
        id="contextCount"
        v-model="contextCount"
        min="1"
        max="20"
        class="slider"
        @change="saveConfig"
      >
      <span class="range-info">(1-20条)</span>
    </div>

    <div class="config-item">
      <label for="contextTime">上下文保存时间: {{ contextTime }}分钟</label>
      <input
        type="range"
        id="contextTime"
        v-model="contextTime"
        min="1"
        max="10"
        class="slider"
        @change="saveConfig"
      >
      <span class="range-info">(1-10分钟)</span>
    </div>

    <div v-if="saveStatus" :class="['status-message', saveStatus.type]">
      {{ saveStatus.message }}
    </div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted } from 'vue'

interface StatusMessage {
  type: 'success' | 'error';
  message: string;
}

// 从localStorage读取配置，如果没有则使用默认值
const loadConfig = () => {
  const savedConfig = localStorage.getItem('agentConfig')
  if (savedConfig) {
    const config = JSON.parse(savedConfig)
    contextCount.value = config.contextCount
    contextTime.value = config.contextTime
  }
}

const contextCount = ref(10) // 默认值10条
const contextTime = ref(5)   // 默认值5分钟
const saveStatus = ref<StatusMessage | null>(null)

// 保存配置到localStorage
const saveConfig = () => {
  const config = {
    contextCount: contextCount.value,
    contextTime: contextTime.value
  }
  localStorage.setItem('agentConfig', JSON.stringify(config))
  
  saveStatus.value = {
    type: 'success',
    message: '配置已保存'
  }

  // 3秒后清除状态消息
  setTimeout(() => {
    saveStatus.value = null
  }, 3000)
}

// 组件挂载时加载配置
onMounted(() => {
  loadConfig()
})
</script>

<style scoped>
.agent-config {
  max-width: 600px;
  margin: 20px auto;
  padding: 20px;
  background: #ffffff;
  border-radius: 8px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.config-item {
  margin: 20px 0;
}

label {
  display: block;
  margin-bottom: 10px;
  color: #333;
  font-weight: 500;
}

.slider {
  width: 100%;
  height: 5px;
  background: #ddd;
  outline: none;
  opacity: 0.7;
  transition: opacity .2s;
  border-radius: 5px;
}

.slider:hover {
  opacity: 1;
}

.range-info {
  display: block;
  color: #666;
  font-size: 0.9em;
  margin-top: 5px;
}

.status-message {
  margin-top: 15px;
  padding: 10px;
  border-radius: 4px;
  text-align: center;
}

.success {
  background-color: #dff0d8;
  color: #3c763d;
}

.error {
  background-color: #f2dede;
  color: #a94442;
}
</style> 