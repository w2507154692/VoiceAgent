<script setup lang="ts">
import { ref, defineAsyncComponent } from 'vue' // 导入Vue相关API

// 动态导入组件
const AudioCall = defineAsyncComponent(() => import('./components/AudioCall.vue'))
const ChatDialog = defineAsyncComponent(() => import('./components/ChatDialog.vue'))
const AgentConfig = defineAsyncComponent(() => import('./components/AgentConfig.vue'))

const currentView = ref<'audio' | 'chat' | 'config'>('audio') // 当前显示的视图

// 切换视图
const switchView = (view: 'audio' | 'chat' | 'config') => {
  currentView.value = view
}
</script>

<template>
  <div>
    <!-- 导航栏 -->
    <nav class="nav-bar">
      <h1>实时音频通话演示</h1>
      <div class="nav-buttons">
        <button 
          @click="switchView('audio')" 
          :class="{ active: currentView === 'audio' }"
          class="nav-btn"
        >
          🎵 语音对话
        </button>
        <button 
          @click="switchView('chat')" 
          :class="{ active: currentView === 'chat' }"
          class="nav-btn"
        >
          💬 文字聊天
        </button>
        <button 
          @click="switchView('config')" 
          :class="{ active: currentView === 'config' }"
          class="nav-btn"
        >
          ⚙️ 智能体配置
        </button>
      </div>
    </nav>

    <!-- 内容区域 -->
    <div class="content">
      <keep-alive>
        <component :is="
          currentView === 'audio' 
            ? AudioCall 
            : currentView === 'chat'
              ? ChatDialog
              : AgentConfig
        " />
      </keep-alive>
    </div>
  </div>
</template>

<style scoped>
/* 导航栏样式 */
.nav-bar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px 24px;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.nav-bar h1 {
  margin: 0;
  font-size: 24px;
  font-weight: 600;
}

.nav-buttons {
  display: flex;
  gap: 12px;
}

.nav-btn {
  padding: 10px 20px;
  border: 2px solid rgba(255, 255, 255, 0.3);
  background: rgba(255, 255, 255, 0.1);
  color: white;
  border-radius: 25px;
  cursor: pointer;
  font-size: 14px;
  font-weight: 500;
  transition: all 0.3s ease;
  backdrop-filter: blur(10px);
}

.nav-btn:hover {
  background: rgba(255, 255, 255, 0.2);
  border-color: rgba(255, 255, 255, 0.5);
  transform: translateY(-2px);
}

.nav-btn.active {
  background: rgba(255, 255, 255, 0.9);
  color: #667eea;
  border-color: rgba(255, 255, 255, 0.9);
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
}

/* 内容区域 */
.content {
  height: calc(100vh - 80px); /* 减去导航栏高度 */
  overflow: hidden;
}

/* 响应式设计 */
@media (max-width: 768px) {
  .nav-bar {
    flex-direction: column;
    gap: 16px;
    padding: 16px;
  }
  
  .nav-bar h1 {
    font-size: 20px;
  }
  
  .nav-buttons {
    width: 100%;
    justify-content: center;
  }
  
  .nav-btn {
    flex: 1;
    text-align: center;
  }
  
  .content {
    height: calc(100vh - 120px);
  }
}
</style>
