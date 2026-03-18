import './styles.css';
import { createApp } from './app';

// 浏览器入口：找到挂载点并启动应用。
const root = document.getElementById('app');

if (!root) {
  throw new Error('Missing #app root node');
}

createApp(root);
