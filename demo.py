from knowledge_agent import ReActAgent
from sim_textworld_env import SimTextWorldEnv
from memory_module import MemoryModule
import time

def run_demo():
    # 初始化环境、记忆、智能体
    env = SimTextWorldEnv()
    memory = MemoryModule()
    agent = ReActAgent(memory)
    obs, _ = env.reset()

    # 指标统计
    total_steps = 0
    successful_steps = 0
    task_success = False
    retrieval_times = []
    memory_usage_total = 0
    memory_usage_success = 0
    total_reward = 0
    step_rewards = []

    print("===== 记忆增强型Agent Demo 开始 =====")
    print(f"初始状态：{obs}")

    done = False
    step = 0
    while not done and step < 40:
        step += 1
        total_steps = step
        time.sleep(1)

        # 记录检索耗时
        t0 = time.time()
        think, action = agent.act(obs)
        t1 = time.time()
        retrieval_times.append(t1 - t0)

        print(f"\n===== 第 {step} 步 =====")
        print(f"思考：{think}")
        print(f"执行动作：{action}")

        prev_obs = obs
        obs, reward, done, _ = env.step(action)

        # 奖励统计
        total_reward += reward
        step_rewards.append(reward)

        print(f"执行结果：{obs}")
        print(f"即时奖励：{reward}")

        # 存入记忆
        memory.add_short(f"step{step}: {action}")
        memory.add_long(prev_obs, action, obs)

        # 判断步骤是否成功
        step_success = "✅" in obs or "任务完成" in obs
        if step_success:
            successful_steps += 1

        # 判断是否使用了记忆
        if any(kw in think for kw in ["记忆", "检索", "已获取", "前置条件", "子任务"]):
            memory_usage_total += 1
            if step_success:
                memory_usage_success += 1

        # 任务成功标记
        if done and "任务完成" in obs:
            task_success = True

    # 计算最终指标
    task_success_rate = 1.0 if task_success else 0.0
    step_success_rate = successful_steps / total_steps if total_steps > 0 else 0.0
    avg_retrieval = sum(retrieval_times) / len(retrieval_times) if retrieval_times else 0.0
    memory_success_rate = memory_usage_success / memory_usage_total if memory_usage_total > 0 else 0.0
    avg_step_reward = total_reward / total_steps if total_steps > 0 else 0.0

    print("\n" + "="*50)
    print("===== Demo 执行完毕 - 统计结果 =====")
    print(f"总执行步数：{total_steps}")
    print(f"任务成功率：{task_success_rate:.2%}")
    print(f"步骤成功率：{step_success_rate:.2%}")
    print(f"平均记忆检索耗时：{avg_retrieval:.4f} 秒")
    print(f"记忆使用次数：{memory_usage_total}")
    print(f"记忆使用成功率：{memory_success_rate:.2%}")
    print(f"总奖励：{total_reward}")
    print(f"平均每步奖励：{avg_step_reward:.2f}")
    print(f"各步奖励：{step_rewards}")
    print("="*50)

if __name__ == "__main__":
    run_demo()