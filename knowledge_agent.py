from config import DASHSCOPE_API_KEY
from memory_module import MemoryModule
from sim_textworld_env import SimTextWorldEnv
from react_prompts import get_react_agent_prompt
import dashscope
import time

dashscope.api_key = DASHSCOPE_API_KEY
MAX_STEPS = 40

class ReActAgent:
    def __init__(self, memory):
        self.memory = memory
        # 所有合法动作
        self.valid_actions = {
            "go kitchen", "go storage", "go living", "go dining",
            "take key", "unlock drawer", "take knife", "take pot",
            "cook potato", "inventory"
        }
        # 任务阶段：0拿钥匙→1开抽屉→2拿刀→3拿锅→4煮土豆
        self.stage = 0

    def act(self, obs):
        retrieval_start = time.time()

        # 有记忆：根据已获得道具自动切换阶段
        if self.memory:
            required = ["key", "potato", "knife", "pot"]
            obtained = self.memory.obtained_items
            uncompleted = [item for item in required if item not in obtained]

            if not uncompleted:
                self.stage = 4
            else:
                self.stage = required.index(uncompleted[0])

            # 状态校验提示（错误恢复）
            error_correction = f"""
【关键状态校验】：
1. 当前房间：{self.memory.current_room}
2. 已获取道具：{self.memory.obtained_items}
3. 未获取道具：{set(['key','potato','knife','pot']) - self.memory.obtained_items}
4. 动作规则：
   - take key 必须在 storage
   - unlock drawer 必须在 kitchen + 有 key
   - take knife 必须在 kitchen
   - take pot 必须在 living
   - cook potato 必须集齐三样道具
"""
            memory_text = self.memory.get_memory_text()
            prompt = get_react_agent_prompt(
                stage=self.stage,
                valid_actions=self.valid_actions,
                obs=obs,
                memory=memory_text + error_correction
            )
        else:
            prompt = get_react_agent_prompt(
                stage=self.stage,
                valid_actions=self.valid_actions,
                obs=obs,
                memory=""
            )

        # 错误复盘：上一步失败则给出补救建议
        if self.memory and self.memory.short_memory:
            last_step = self.memory.short_memory[-1]
            last_action = last_step.split(":")[-1].strip() if ":" in last_step else ""
            # 查找上一步结果
            last_result = ""
            for mem in self.memory.long_memory:
                if mem["action"] == last_action:
                    last_result = mem["result"]
            if "无法" in last_result:
                remedy = f"""
【错误复盘】上一步 {last_action} 失败：{last_result}
请优先选择补救动作：
- take key 失败 → go storage
- unlock drawer 失败 → 去 kitchen 并确保有 key
- take pot 失败 → go living
"""
                prompt += remedy

        # 调用大模型
        resp = dashscope.Generation.call(
            model="qwen-turbo",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )

        try:
            text = resp.output["text"]
            think = text.split("思考：")[-1].split("行动：")[0].strip()
            action = text.split("行动：")[-1].strip().split("\n")[0].strip()
            if action not in self.valid_actions:
                action = "inventory"
        except:
            think = "执行查看背包"
            action = "inventory"

        return think, action

def main():
    env = SimTextWorldEnv()
    memory = MemoryModule()
    agent = ReActAgent(memory)
    obs, _ = env.reset()
    done = False
    step = 0

    while not done and step < MAX_STEPS:
        step += 1
        print(f"\n===== 第 {step} 步 =====")
        print(f"观察: {obs}")
        print(f"记忆: 道具={memory.obtained_items} 房间={memory.current_room}")

        think, action = agent.act(obs)
        print(f"思考: {think}")
        print(f"动作: {action}")

        prev_obs = obs
        obs, reward, done, _ = env.step(action)
        print(f"结果: {obs}")

        memory.add_short(f"step{step}: {action}")
        memory.add_long(prev_obs, action, obs)

    print("\n【最终结果】:", "✅ 任务成功" if done else "❌ 任务失败")

if __name__ == "__main__":
    main()