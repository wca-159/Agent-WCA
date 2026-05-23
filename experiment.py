# experiment.py
from knowledge_agent import ReActAgent
from sim_textworld_env import SimTextWorldEnv
from memory_module import MemoryModule
import numpy as np
import scipy.stats as stats
import pandas as pd

def run_agent(use_memory, num_episodes=10):
    success_count = 0
    steps_list = []
    success_list = []

    for episode in range(num_episodes):
        env = SimTextWorldEnv()
        memory = MemoryModule() if use_memory else None
        agent = ReActAgent(memory)

        obs, _ = env.reset()
        done = False
        step = 0

        while not done and step < 40:
            step += 1
            think, action = agent.act(obs)
            prev_obs = obs
            obs, reward, done, _ = env.step(action)

            if use_memory:
                agent.memory.add_short(f"step{step}: {action}")
                agent.memory.add_long(prev_obs, action, obs)

        steps_list.append(step)
        success_list.append(1 if done else 0)
        if done:
            success_count += 1

    success_rate = success_count / num_episodes
    avg_steps = np.mean(steps_list)

    result = {
        "success_rate": success_rate,
        "avg_steps": avg_steps,
        "num_episodes": num_episodes,
        "steps_list": steps_list,
        "success_list": success_list
    }

    if use_memory:
        metrics = memory.get_retrieval_metrics()
        result["retrieval_time_ms"] = metrics["retrieval_time_ms"]
        result["retrieval_accuracy"] = metrics["retrieval_accuracy"]

    return result

if __name__ == "__main__":
    # 运行对比实验
    with_memory = run_agent(use_memory=True, num_episodes=50)
    without_memory = run_agent(use_memory=False, num_episodes=50)

    # 显著性检验
    t_stat, p_value = stats.ttest_ind(with_memory["steps_list"], without_memory["steps_list"])

    # 保存结果
    df = pd.DataFrame({
        "模式": ["有记忆", "无记忆"],
        "成功率": [with_memory["success_rate"], without_memory["success_rate"]],
        "平均步数": [with_memory["avg_steps"], without_memory["avg_steps"]],
        "步数标准差": [np.std(with_memory["steps_list"]), np.std(without_memory["steps_list"])]
    })
    df.to_csv("experiment_results.csv", index=False)

    # 输出
    print("===== 对比实验结果 =====")
    print(f"有记忆 - 成功率：{with_memory['success_rate']:.2f}，平均步数：{with_memory['avg_steps']:.1f}")
    print(f"无记忆 - 成功率：{without_memory['success_rate']:.2f}，平均步数：{without_memory['avg_steps']:.1f}")
    print(f"t检验：t={t_stat:.2f}, p={p_value:.3f}")

    # 输出通用规则
    mem = MemoryModule()
    print("\n===== 跨任务通用经验 =====")
    print(mem.extract_general_rules())