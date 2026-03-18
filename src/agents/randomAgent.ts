import type { Agent, PongAction, PongObservation } from '../core/types';

const ACTIONS: PongAction[] = [-1, 0, 1];

// 随机策略，主要用于测试或做最弱基线。
export class RandomAgent implements Agent {
  readonly name = 'Random';

  act(_observation: PongObservation): PongAction {
    // 每一步都在三个离散动作里均匀随机选一个。
    const index = Math.floor(Math.random() * ACTIONS.length);
    return ACTIONS[index];
  }
}
