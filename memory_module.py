import time
from collections import defaultdict
from difflib import get_close_matches
import faiss
from sentence_transformers import SentenceTransformer
import numpy as np

class MemoryModule:
    def __init__(self):
        # 短期记忆：记录单轮对话/任务的步骤信息
        self.short_memory = []
        # 长期记忆：跨轮次的经验（状态→动作→结果）
        self.long_memory = []
        # 已访问过的房间集合
        self.visited_rooms = set()
        # 已获得的道具集合
        self.obtained_items = set()
        # 已完成的步骤记录
        self.completed_steps = set()

        # RAG 检索相关：关键词索引
        self.rag_index = defaultdict(list)
        # 当前所在房间
        self.current_room = ""
        # 向量模型：all-MiniLM-L6-v2 输出维度为 384
        self.embed_model = SentenceTransformer('../all-MiniLM-L6-v2')
        # FAISS 向量检索库
        self.rag_index_vec = faiss.IndexFlatL2(384)
        # 向量编号 → 记忆内容映射
        self.vec_to_mem = {}

        # 检索性能统计
        self.retrieval_stats = {
            "total_calls": 0,
            "success_calls": 0,
            "total_time": 0.0
        }

    # 添加短期记忆（单步动作）
    def add_short(self, content):
        self.short_memory.append(content)
        # 自动解析当前房间：从 go xxx 中提取
        if "go " in content:
            self.current_room = content.split("go ")[-1].strip()

    # 添加长期记忆：状态、动作、结果三元组
    def add_long(self, state, action, result):
        self.long_memory.append({
            "state": state,
            "action": action,
            "result": result
        })

        # 更新已访问房间
        if "来到" in result:
            room = action.split()[-1] if len(action.split()) > 1 else ""
            self.visited_rooms.add(room)
            self.current_room = room

        # 更新已获得道具
        if "✅ 拿到" in result:
            item = result.split("拿到")[-1].replace("✅", "").strip()
            item_map = {
                "钥匙": "key",
                "土豆": "potato",
                "菜刀": "knife",
                "煮锅": "pot"
            }
            item_en = item_map.get(item, item)
            self.obtained_items.add(item_en)

        # 特殊情况：打开抽屉直接获得土豆
        elif "✅ 打开抽屉，拿到土豆" in result:
            self.obtained_items.add("potato")

        # 标记完成的动作
        if "✅" in result and "完成" in result:
            self.completed_steps.add(action)

        # 构建关键词索引
        keywords = [self.current_room, action.split()[0]]
        for kw in keywords:
            if kw:
                self.rag_index[kw].append({
                    "state": state,
                    "action": action,
                    "result": result
                })

        # 向量化并存入 FAISS
        mem_text = f"{state}→{action}→{result}"
        vec = self.embed_model.encode([mem_text])[0].astype(np.float32)
        vec_id = self.rag_index_vec.ntotal
        self.rag_index_vec.add(vec.reshape(1, -1))
        self.vec_to_mem[vec_id] = {
            "state": state,
            "action": action,
            "result": result
        }

    # RAG 相似记忆检索
    def retrieve_memory(self, current_obs, top_k=3):
        current_vec = self.embed_model.encode([current_obs])[0].astype(np.float32)
        distances, indices = self.rag_index_vec.search(current_vec.reshape(1, -1), top_k)
        retrieved = []
        for idx in indices[0]:
            if idx != -1 and idx in self.vec_to_mem:
                retrieved.append(self.vec_to_mem[idx])
        return retrieved

    # 获取不推荐动作：失败动作 + 重复成功动作
    def get_bad_actions(self):
        bad_actions = []
        completed_unique = set()

        for mem in self.long_memory:
            if "✅" in mem["result"]:
                if mem["action"] in completed_unique:
                    bad_actions.append(mem["action"])
                else:
                    completed_unique.add(mem["action"])
            else:
                if mem["result"] not in ["无效动作", "背包: [] | 当前位置: kitchen"]:
                    bad_actions.append(mem["action"])

        return list(set(bad_actions))

    # 格式化输出当前所有记忆信息
    def get_memory_text(self):
        bad_actions = self.get_bad_actions()
        retrieved_list = self.retrieve_memory("\n".join(self.short_memory))

        retrieved_text = ""
        for item in retrieved_list:
            retrieved_text += f"经验：{item['state']} → 动作：{item['action']} → 结果：{item['result']}\n"

        # 已完成动作清单
        completed_actions = []
        if "key" in self.obtained_items:
            completed_actions.append("take key")
        if "potato" in self.obtained_items:
            completed_actions.append("unlock drawer")
        if "knife" in self.obtained_items:
            completed_actions.append("take knife")
        if "pot" in self.obtained_items:
            completed_actions.append("take pot")

        return f"""
【禁止重复失败动作】：{','.join(bad_actions) if bad_actions else '无'}
【已完成动作】：{','.join(completed_actions) if completed_actions else '无'}
【已探索房间】：{self.visited_rooms if self.visited_rooms else '无'}
【已获取道具】：{self.obtained_items if self.obtained_items else '无'}
【已完成任务】：{self.completed_steps if self.completed_steps else '无'}
【历史相似经验】：{retrieved_text if retrieved_text else '无'}
"""

    # 从长期记忆中提炼通用规则
    def extract_general_rules(self):
        success_sequences = []
        for mem in self.long_memory:
            if "✅ 成功煮好土豆泥" in mem["result"]:
                success_sequences.append(self.short_memory)

        if not success_sequences:
            return "暂无足够成功经验提炼通用规则"

        # 统计最常见成功路径
        seq_str_list = []
        for seq in success_sequences:
            step_list = [s.split(":")[1].strip() for s in seq if ":" in s]
            seq_str_list.append("→".join(step_list))

        from collections import Counter
        most_common_seq = Counter(seq_str_list).most_common(1)[0][0]
        general_rules = f"通用成功路径：{most_common_seq}\n"

        # 失败规则
        bad_rules = []
        bad_actions = self.get_bad_actions()
        for action in bad_actions:
            if "take key" in action and self.current_room != "storage":
                bad_rules.append(f"❌ {action}：不在storage房间执行会失败")
            if "unlock drawer" in action and "key" not in self.obtained_items:
                bad_rules.append(f"❌ {action}：无key执行会失败")

        general_rules += "通用失败规则：\n" + "\n".join(bad_rules)
        return general_rules

    # 检索效果指标：速度、准确率
    def get_retrieval_metrics(self):
        start = time.time()
        retrieved = self.retrieve_memory("\n".join(self.short_memory))
        cost = time.time() - start

        current_kw = [self.current_room] + list(set(['key','potato','knife','pot']) - self.obtained_items)
        relevant_cnt = 0
        for mem in retrieved:
            if any(kw in mem['state'] or kw in mem['action'] for kw in current_kw):
                relevant_cnt += 1

        acc = relevant_cnt / len(retrieved) if retrieved else 1.0
        return {
            "retrieval_time_ms": cost * 1000,
            "retrieval_accuracy": acc,
            "retrieved_count": len(retrieved)
        }

    # 对外统一检索接口
    def retrieve(self, query):
        start_time = time.time()
        self.retrieval_stats["total_calls"] += 1
        try:
            result = self.retrieve_memory(query)
            success = result is not None and len(result) > 0
            if success:
                self.retrieval_stats["success_calls"] += 1
            elapsed = time.time() - start_time
            self.retrieval_stats["total_time"] += elapsed
            print(f"【记忆检索】耗时: {elapsed:.4f}s | 成功: {success}")
            return result
        except Exception as e:
            elapsed = time.time() - start_time
            self.retrieval_stats["total_time"] += elapsed
            print(f"【记忆检索】异常: {str(e)}")
            raise e