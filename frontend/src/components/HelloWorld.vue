<script setup lang="ts">
import { ref } from 'vue' // 导入ref用于响应式数据

defineProps<{ msg: string }>() // 定义props，接收msg参数

const count = ref(0) // 定义响应式变量count，初始值为0
</script>

<template>
  <h1>{{ msg }}</h1> <!-- 显示传入的msg -->

  <div class="card">
    <button type="button" @click="count++">count is {{ count }}</button> <!-- 点击按钮count自增 -->
    <p>
      Edit
      <code>components/HelloWorld.vue</code> to test HMR <!-- 热更新提示 -->
    </p>
  </div>

  <p>
    Check out
    <a href="https://vuejs.org/guide/quick-start.html#local" target="_blank"
      >create-vue</a
    >, the official Vue + Vite starter <!-- 官方文档链接 -->
  </p>
  <p>
    Learn more about IDE Support for Vue in the
    <a
      href="https://vuejs.org/guide/scaling-up/tooling.html#ide-support"
      target="_blank"
      >Vue Docs Scaling up Guide</a
    >.
  </p>
  <p class="read-the-docs">Click on the Vite and Vue logos to learn more</p> <!-- 引导用户点击logo了解更多 -->
</template>

<style scoped>
.read-the-docs {
  color: #888; // 文档提示文字颜色
}
</style>
