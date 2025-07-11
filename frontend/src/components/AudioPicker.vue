<template>
  <div class="visualizer">
    <canvas ref="canvasRef" :width="width" :height="height" class="canvas"></canvas>
  </div>
</template>

<script setup>
import { ref, onMounted, onUnmounted } from "vue"; // 导入Vue相关API

// 定义组件名称（用于调试）
defineOptions({
  name: 'AudioPicker'
})

const props = defineProps({
  volume: {
    type: Number,
    required: true,
    default: 0,
    validator: (value) => value >= 0 && value <= 1 // 校验音量范围
  },
  width: {
    type: Number,
    default: 400, // 画布宽度
  },
  height: {
    type: Number,
    default: 400, // 画布高度
  }
});

const canvasRef = ref(null); // 画布引用
let ctx = ref(null); // 画布上下文
let animationFrame = ref(null); // 动画帧ID
let currentVolume = ref(0); // 当前音量（用于平滑动画）
const EASING_FACTOR = 0.1; // 音量变化的缓动系数

// 绘制音量可视化效果
const draw = () => {
  if (!ctx.value) return;

  // 计算音量差值，实现平滑动画
  const volumeDiff = props.volume - currentVolume.value;
  currentVolume.value += volumeDiff * EASING_FACTOR;

  // 清空画布
  ctx.value.clearRect(0, 0, props.width, props.height);

  // 计算圆心和半径
  const centerX = props.width / 2;
  const centerY = props.height / 2;
  const baseRadius = Math.min(props.width, props.height) / 2.5;
  const radius = baseRadius * (0.5 + currentVolume.value * 0.5);

  // 创建渐变色
  const gradient = ctx.value.createLinearGradient(0, 0, props.width, props.height);
  gradient.addColorStop(0, '#ff00ff');
  gradient.addColorStop(0.5, '#00ffff');
  gradient.addColorStop(1, '#0080ff');

  // 设置抗锯齿和高质量
  ctx.value.imageSmoothingEnabled = true;
  ctx.value.imageSmoothingQuality = 'high';
  ctx.value.shadowBlur = 20;  // 设置阴影模糊程度
  ctx.value.shadowColor = '#00ffff';  // 设置阴影颜色
  ctx.value.strokeStyle = gradient;  // 使用渐变色作为描边样式
  ctx.value.lineWidth = 4;  // 设置线条宽度
  ctx.value.lineCap = 'round';  // 设置线条端点为圆形
  ctx.value.lineJoin = 'round';  // 设置线条连接处为圆角

  // 绘制圆形
  ctx.value.beginPath();
  ctx.value.arc(centerX, centerY, radius, 0, Math.PI * 2);
  ctx.value.closePath();
  ctx.value.stroke();
};

// 动画循环
const animate = () => {
  draw();
  animationFrame.value = requestAnimationFrame(animate);
};

onMounted(() => {
  if (canvasRef.value) {
    canvasRef.value.width = props.width;
    canvasRef.value.height = props.height;
    ctx.value = canvasRef.value.getContext('2d', {
      alpha: true // 确保 canvas 支持透明
    });
    // 启动动画循环
    animate();
  }
});

onUnmounted(() => {
  if (animationFrame.value) {
    cancelAnimationFrame(animationFrame.value);
  }
});
</script>

<style scoped>
.visualizer {
  border-radius: 8px;
  overflow: hidden;
  aspect-ratio: 1;
  width: 100%;
  max-width: 400px;
  margin: 0 auto;
  display: flex;
  justify-content: center;
  align-items: center;
}

.canvas {
  width: 100%;
  height: 100%;
  display: block;
}
</style>