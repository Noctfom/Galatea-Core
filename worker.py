# ==================================================================================
#  Worker Process for Galatea RL Training
#  每个 Worker 都是一个独立的 YGOPro 环境 + 独立的 AI (CPU模式)
#  负责与环境交互，收集经验，并通过队列与 Trainer 进行通信
# ==================================================================================


import torch
import numpy as np
import time
import random
import os
import json
import math
import struct
import zmq
import sys
import psutil

from galatea_env import GalateaEnv
from gamestate import MessageParser, DuelState
from core_message_protocol import is_empty_chain_prompt, decision_player_from_message
from ai_bot import AiBot
from action_candidates import (
    DecisionVisits,
    MACRO_ACTION_MSGS,
    MODEL_ACTION_MSGS,
    build_action_state_key,
    build_macro_action_pool,
    can_skip_place_prepass,
    can_skip_historical_prepass,
)
from auxiliary_targets import (
    allocate_auxiliary_target_columns,
    build_auxiliary_targets,
)
from inference_protocol import InferenceProtocolError, request_shared_inference_result
from model_artifacts import describe_onnx_artifact, build_historical_onnx_reuse_graphs
from protocol_schema import SemanticLookupMismatchError
from data_types import ActionOperation, DECK_FILM_DROPOUT
import deck_utils
import rule_bot
from rollout_cursor import (
    RolloutCursor, CollectionTelemetry, CollectionTaskClient, accepted_source_steps, rollout_chunk_path,
    ROLLOUT_DRAIN_SECONDS, ROLLOUT_BOUNDARY_SECONDS, rollout_deadline,
)
from ppo_control import DEFAULT_GAE_LAMBDA
from deck_trajectory import (
    DeckProfileRegistry,
    OpponentDeckRegistry,
    is_deck_static_observation,
)
from protocol_v3_audit import (
    configure_protocol_v3_audit,
    flush_protocol_v3_audit,
)
import warnings # [新增]
# [新增] 屏蔽 PyTorch 的 Nested Tensor 警告
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.modules.transformer")

if sys.platform == 'win32':
    # Windows 不完全支持 IPC，使用 TCP
    ZMQ_ADDR = "tcp://127.0.0.1:" 
else:
    # Linux 完美支持 IPC，走 /tmp 内存盘极速通信
    ZMQ_ADDR = "ipc:///tmp/galatea_zmq_"

# 状态与消息定义
STATE_CHANGE_MSGS = {40, 41, 50, 53, 54, 55, 56, 60, 61, 62, 70, 90, 91, 92, 94}
# 130/131/133 是结果通知，不能当成等待玩家回复的交互消息
INTERACTION_MSGS = frozenset(MODEL_ACTION_MSGS) | {132}
AI_MANAGED_MSGS = MODEL_ACTION_MSGS
DECISION_MSGS = frozenset(MODEL_ACTION_MSGS) | {132}

# GAE 参数 (和 Trainer 保持一致)
GAMMA = 0.998
GAE_LAMBDA = DEFAULT_GAE_LAMBDA
MAX_EPISODE_STEPS = 1500
ROLLOUT_WRITE_FAILED = 74  # 轨迹块保存失败，区别于普通超时和对局异常
LONG_GAME_TURN_THRESHOLD = 40
SINGLE_TURN_DECISION_THRESHOLD = 300
BACKTRACK_REPEAT_PENALTY_THRESHOLD = 5
GENERAL_REPEAT_PENALTY_THRESHOLD = 10
REPEATED_ACTION_STEP_PENALTY = -0.005
BACKTRACK_OPERATIONS = frozenset({
    int(ActionOperation.UNSELECT),
    int(ActionOperation.CANCEL),
})

ORT_NUMPY_DTYPES = {
    "tensor(bool)": np.bool_,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(int16)": np.int16,
    "tensor(uint16)": np.uint16,
    "tensor(int32)": np.int32,
    "tensor(uint32)": np.uint32,
    "tensor(int64)": np.int64,
    "tensor(uint64)": np.uint64,
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
}


def get_repeated_action_penalty(action, repeat_count):
    """仅惩罚同一完整局势中的重复动作，并更早识别取消/撤选往返"""
    operation_id = int(getattr(action, "operation_id", ActionOperation.DEFAULT))
    threshold = (
        BACKTRACK_REPEAT_PENALTY_THRESHOLD
        if operation_id in BACKTRACK_OPERATIONS
        else GENERAL_REPEAT_PENALTY_THRESHOLD
    )
    if int(repeat_count) >= threshold:
        return REPEATED_ACTION_STEP_PENALTY
    return 0.0


def build_training_loop_key(state_key, action_index):
    """为既有诊断工具返回进程内的紧凑指纹"""
    return hash(state_key), int(action_index)


def requested_rollout_stop(steps, elapsed, uptime):
    """保留真实步数，分别识别决策上限和 Worker 采集预算"""
    if steps >= MAX_EPISODE_STEPS:
        return 'step_limit'
    if elapsed > uptime:
        return 'worker_budget'
    return None


def complete_rollout_advantages(trajectory, final_reward, gamma, gae_lambda, bootstrap_value=0.0):
    """从可信后继价值回推 GAE，真实终局由调用方传入零值"""
    if not math.isfinite(bootstrap_value):
        raise ValueError('non-finite rollout bootstrap value')
    next_value, advantage = float(bootstrap_value), 0.0
    for index in reversed(range(len(trajectory))):
        row = trajectory[index]
        reward = row.get('step_reward', 0.0) + (final_reward if index == len(trajectory) - 1 else 0.0)
        delta = reward + gamma * next_value - row['value']
        advantage = delta + gamma * gae_lambda * advantage
        row['advantage'] = advantage
        row['return'] = advantage + row['value']
        next_value = row['value']


def get_worker_process_memory_status():
    """读取当前 Worker 的常驻集与 Windows 私有提交量，供对手后端审计"""
    memory_info = psutil.Process(os.getpid()).memory_info()
    private_bytes = getattr(
        memory_info,
        "private",
        getattr(memory_info, "pagefile", memory_info.rss),
    )
    return int(memory_info.rss), int(private_bytes)


class WorkerObservationBuffer:
    """一块轨迹对应一组视图，共享槽始终由当前 Worker 独占写入"""

    def __init__(self, shared, columns):
        # 编码器自带单行批次维，提前匹配目标形状，省去每步逐字段 squeeze
        self._fields = tuple((name, slot.unsqueeze(0)) for name, slot in shared.items())
        self._actions = tuple(pair for pair in self._fields if pair[0].startswith('act_'))
        # 两端均为 CPU 张量，视图只建立一次，写入时仍将数据复制到独立轨迹
        self._rows = tuple((column.numpy(), shared[name].numpy()) for name, column in columns.items())

    def publish(self, observation, *, actions_only=False):
        for name, slot in self._actions if actions_only else self._fields:
            slot.copy_(observation[name])

    def record(self, index):
        # 中央推理只读输入，收到本次响应后、下次写槽前保存最终观测
        for column, slot in self._rows:
            column[index] = slot


def build_ort_inputs(session, tensor_dict):
    """按 ONNX 输入签名精确转换 Tensor，避免半精度被误升为单精度"""
    inputs = {}
    missing = []
    for node in session.get_inputs():
        if node.name not in tensor_dict:
            missing.append(node.name)
            continue

        expected_type = str(node.type).strip().lower()
        numpy_dtype = ORT_NUMPY_DTYPES.get(expected_type)
        if numpy_dtype is None:
            raise TypeError(f"不支持的 ONNX 输入类型: {node.name}={node.type}")

        tensor = tensor_dict[node.name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"ONNX 输入 {node.name} 必须是 Tensor")
        value = tensor.detach().cpu().numpy().astype(numpy_dtype, copy=False)
        inputs[node.name] = value

    if missing:
        raise KeyError(f"缺少 ONNX 输入: {missing}")
    return inputs


def select_episode_opponent_config(base_config, forced_rule_games_remaining):
    """按剩余配额选择单局对手，强制局结束后仍可恢复 Worker 原配置"""
    if int(forced_rule_games_remaining) > 0:
        return {"mode": "rule", "type": "rule", "path": None}, True
    return base_config, False


_INFERENCE_SEND_MS = 15000
_INFERENCE_RECEIVE_MS = 60000
_INFERENCE_TIMEOUT_SECONDS = (_INFERENCE_SEND_MS + _INFERENCE_RECEIVE_MS) / 1000


def _create_inference_socket(context, worker_id, zmq_port, generation):
    """创建带唯一身份和超时限制的中心推理请求 Socket。"""
    socket = context.socket(zmq.REQ)
    identity = f"worker_{worker_id}_{os.getpid()}_{generation}".encode("ascii")
    socket.setsockopt(zmq.IDENTITY, identity)
    socket.setsockopt(zmq.RCVTIMEO, _INFERENCE_RECEIVE_MS)
    socket.setsockopt(zmq.SNDTIMEO, _INFERENCE_SEND_MS)
    socket.connect(f"{ZMQ_ADDR}{zmq_port}")
    return socket

def setup_optimal_cpu_threads(cpu_threads):
    """按 Trainer 分配的预算限制单个 Worker 的 CPU 线程数"""
    threads_per_worker = max(1, int(cpu_threads))
    torch.set_num_threads(threads_per_worker)
    torch.set_num_interop_threads(1)
    return threads_per_worker


def get_episode_abort_key(reason):
    """提取异常局的稳定类别，避免动态错误细节绕过连续异常熔断"""
    normalized = str(reason or "unknown episode error").strip()
    return normalized.partition(":")[0]


def create_worker_opponent_agent(
    current_agent,
    net_config,
    opp_config,
    *,
    local_history_required=True,
):
    """创建轻量对手控制器，仅在历史 ONNX 不可用时加载本地网络"""
    if opp_config.get("mode") != "ai":
        return None

    opponent_type = opp_config.get("type")
    if opponent_type not in {"self", "hist"}:
        raise ValueError(f"不支持的 AI 对手类型: {opponent_type!r}")
    opponent_path = opp_config.get("path")
    if opponent_type == "hist" and (
        not opponent_path or not os.path.isfile(opponent_path)
    ):
        raise FileNotFoundError(f"历史对手检查点不存在: {opponent_path}")

    # P0/self 的所有网络前向都由中央服务执行，Worker 只需要编码与动作封包能力
    opponent_agent = AiBot(
        device="cpu",
        net_config=net_config,
        initialize_network=False,
    )
    if opponent_type == "self":
        return opponent_agent

    if opponent_type == "hist" and local_history_required:
        if not opponent_agent.load_model(
            opponent_path,
            expected_model_id=opp_config.get("model_id"),
        ):
            raise RuntimeError(f"无法加载历史对手检查点: {opponent_path}")
    return opponent_agent


class HistoricalOnnxSession:
    """只保留当前两次前向之间的局面结果，动作候选始终重新评分"""

    def __init__(self, full_session, action_session, original_outputs, max_cache_bytes=64 * 1024**2):
        self.full_session = full_session
        self.action_session = action_session
        self.output_names = list(original_outputs)
        self.full_output_names = [node.name for node in full_session.get_outputs()]
        self.action_output_names = [node.name for node in action_session.get_outputs()]
        self.action_input_names = [node.name for node in action_session.get_inputs()]
        self.state_input_names = [node.name for node in full_session.get_inputs() if not node.name.startswith('act_')]
        self.max_cache_bytes = max_cache_bytes
        self.cache = None
        self.peak_cache_bytes = 0
        self.counts = dict(full=0, reused=0, changed=0, disabled=0)

    def get_inputs(self):
        return self.full_session.get_inputs()

    def get_outputs(self):
        nodes = {node.name: node for node in self.full_session.get_outputs()}
        return [nodes[name] for name in self.output_names]

    def run(self, output_names, input_feed, run_options=None):
        self.cache = None
        self.counts['full'] += 1
        return self.full_session.run(output_names or self.output_names, input_feed, run_options)

    def disable_reuse(self, reason):
        self.cache = None
        self.action_session = None
        self.counts['disabled'] += 1
        print(f'ℹ️ [历史ONNX] 局面复用已停用，继续完整ONNX前向: {reason}')

    def run_phase(self, phase, inputs):
        cached, self.cache = self.cache, None
        if self.action_session is not None and phase == 'pass2' and cached is not None:
            state, outputs = cached
            unchanged = all(
                inputs[name].dtype == value.dtype and inputs[name].shape == value.shape
                and np.array_equal(inputs[name], value)
                for name, value in state.items())
            if unchanged:
                try:
                    head_inputs = {name: outputs[name] if name in outputs else inputs[name]
                                   for name in self.action_input_names}
                    action_values = self.action_session.run(None, head_inputs)
                    outputs.update(zip(self.action_output_names, action_values))
                    self.counts['reused'] += 1
                    return [outputs[name] for name in self.output_names]
                except Exception as error:
                    self.disable_reuse(error)
            else:
                self.counts['changed'] += 1
        if phase != 'pass1' or self.action_session is None:
            return self.run(None, inputs)
        self.counts['full'] += 1
        try:
            result = self.full_session.run(None, inputs)
        except Exception as error:
            self.disable_reuse(error)
            return self.run(None, inputs)
        outputs = dict(zip(self.full_output_names, result))
        cache_bytes = sum(inputs[name].nbytes for name in self.state_input_names) + sum(value.nbytes for value in result)
        try:
            if cache_bytes > self.max_cache_bytes:
                raise MemoryError(f'单次缓存超过 {self.max_cache_bytes / 1024**2:.0f} MiB')
            # 编码器可能复用底层数组，保留独立副本才能检查后续状态是否一致
            state = {name: inputs[name].copy() for name in self.state_input_names}
            self.cache = state, outputs
            self.peak_cache_bytes = max(self.peak_cache_bytes, cache_bytes)
            # 不向调用方暴露缓存输出的可写别名
            return [outputs[name].copy() for name in self.output_names]
        except Exception as error:
            self.disable_reuse(error)
            return [outputs[name] for name in self.output_names]


def create_historical_onnx_session(opp_config, cpu_threads):
    """校验历史 ONNX 产物身份并创建受控 CPU 推理会话"""
    opponent_path = opp_config.get("path")
    if opp_config.get("type") != "hist" or not opponent_path:
        raise ValueError("只有历史对手可以创建 ONNX 会话")

    hist_onnx_path = os.path.splitext(opponent_path)[0] + ".onnx"
    if not os.path.isfile(hist_onnx_path):
        raise FileNotFoundError(f"历史 ONNX 主图不存在: {hist_onnx_path}")

    describe_onnx_artifact(
        hist_onnx_path,
        require_complete=True,
        expected_model_id=opp_config.get("model_id"),
    )
    import onnxruntime as ort

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = max(1, int(cpu_threads))
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # 两个历史推理会话轮流工作，空闲线程让出 CPU
    sess_options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    full = action = full_graph = action_graph = None
    try:
        full_graph, action_graph, outputs = build_historical_onnx_reuse_graphs(hist_onnx_path)
        full = ort.InferenceSession(full_graph, sess_options, providers=['CPUExecutionProvider'])
        action = ort.InferenceSession(action_graph, sess_options, providers=['CPUExecutionProvider'])
        return HistoricalOnnxSession(full, action, outputs), hist_onnx_path
    except Exception as error:
        full = action = full_graph = action_graph = None
        print(f'ℹ️ [历史ONNX] 当前图使用完整前向，未启用局面复用: {error}')
    session = ort.InferenceSession(
        hist_onnx_path,
        sess_options,
        providers=["CPUExecutionProvider"],
    )
    return session, hist_onnx_path


def ensure_historical_pytorch_fallback(opponent_agent, opp_config):
    """按需加载历史 PTH 网络，供 ONNX 缺失或失效时继续推理"""
    if opponent_agent is None or opp_config.get("type") != "hist":
        raise RuntimeError("当前对手不支持历史 PyTorch 回退")
    if opponent_agent.net is not None:
        return opponent_agent
    if not opponent_agent.load_model(
        opp_config.get("path"),
        expected_model_id=opp_config.get("model_id"),
    ):
        raise RuntimeError(f"无法加载历史对手检查点: {opp_config.get('path')}")
    return opponent_agent


@torch.no_grad()
def sample_historical_action(tensor_dict, agent, session, run_onnx, ledger):
    """只采样历史席的最终动作，保留与原分布相同形状的 CPU 抽样"""
    mask = tensor_dict['act_mask'].reshape(-1)
    if torch.count_nonzero(mask).item() == 1:
        # 重试屏蔽后也可能只剩一个槽，未消费的局面缓存不能带入下一次询问
        if isinstance(session, HistoricalOnnxSession):
            session.cache = None
        ledger['hist_single_actions'] = ledger.get('hist_single_actions', 0) + 1
        return torch.multinomial(mask.float().view(1, -1), 1, replacement=True).reshape(())

    ledger['hist_policy_forwards'] = ledger.get('hist_policy_forwards', 0) + 1
    outputs = run_onnx(tensor_dict, 'pass2')
    if outputs is not None:
        logits = torch.tensor(outputs[0]).squeeze(0)
        logits[~mask] = -65000.0
    else:
        # ONNX 运行失败时回调已载入原模型，历史席无需计算训练用的对数概率和熵
        inputs = {k: v.detach().to(agent.device) for k, v in tensor_dict.items()}
        logits = agent.net(inputs)[0]
    return torch.distributions.Categorical(logits=logits).sample().reshape(()).cpu()


def log_fatal_crash(worker_id, source, msg_type, resp, exc, valid_actions=None):
    """独立的跨进程安全黑匣子：只写入专用文件，绝不干涉主进程日志"""
    import datetime
    import os
    
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # 防空数据解析
    if isinstance(resp, (bytes, bytearray)):
        safe_hex = bytes(resp).hex(' ') if len(resp) > 0 else "EMPTY_BYTES_b''"
        resp_repr = f"{safe_hex} (Hex, Len: {len(resp)})"
    elif isinstance(resp, int):
        resp_repr = f"{resp} (Int)"
    else:
        resp_repr = f"{resp} ({type(resp).__name__})"

    err_msg = f"\n[{timestamp}] 💀 [Worker {worker_id} 黑匣子] {source} 踩雷导致 C++ 引擎越界崩溃！\n"
    err_msg += f"   📍 崩溃前指令 Type: {msg_type}\n"
    err_msg += f"   📦 致命数据包: {resp_repr}\n"
    if valid_actions:
        err_msg += f"   🃏 案发现场选项池:\n"
        for idx, act in enumerate(valid_actions):
            err_msg += f"      [{idx}] {act.desc_str} (Code: {act.code if hasattr(act, 'code') else 'Unknown'})\n"
    err_msg += f"   🛑 异常堆栈: {exc}\n"

    print(err_msg) 
    
    # 放入标准的日志文件夹，纯粹的独立追加写入
    try:
        os.makedirs("./system_logs", exist_ok=True)
        crash_log_path = "./system_logs/engine_crashes.log"
        with open(crash_log_path, "a", encoding="utf-8") as f:
            f.write(err_msg)
    except Exception: 
        # 哪怕发生极端情况的并发踩踏，也静默吞下异常，保证 Worker 能够顺利走完后续的销毁流程
        pass

class EpisodeOpeningCondition:
    """单局固定学习席的构筑条件，自对局另一席始终只用其可见信息"""

    def __init__(self, roll, slot):
        self.arm = 'normal'
        if roll < DECK_FILM_DROPOUT:
            self.arm = 'no_film'
        elif slot is not None and roll < 0.15:
            self.arm = 'oracle'
        self.slot = slot
        self.empty = None if slot is None else torch.zeros_like(slot).unsqueeze(0)
        self.override = None

    def fetch(self, request, profile):
        """只在真值组开局请求一次，失败时整局回滚，避免混用两种策略条件"""
        if profile is None:
            raise InferenceProtocolError('missing opponent opening profile')
        self.slot.zero_()
        result = request(self.slot, 'OpeningStyle', opening_profile=profile)
        if (result.dtype != torch.float32 or result.shape != self.slot.shape
                or result[0].item() != 1 or not torch.isfinite(result).all()):
            raise InferenceProtocolError('invalid opponent opening style result')
        # 请求函数已按响应号复制独立快照，后续开局回复不影响这一局
        self.override = result.unsqueeze(0)

    def apply(self, observation, learner):
        """在中央推理的两次前向和截断估值中填入相同的条件，逐行动作沿用该输入"""
        if learner:
            observation['deck_film_mask'].fill_(self.arm != 'no_film')
        if self.slot is not None:
            if learner and self.arm == 'oracle' and self.override is None:
                raise InferenceProtocolError('missing opponent opening style result')
            observation['opponent_opening_override'] = self.override if learner and self.arm == 'oracle' else self.empty


def record_opening_result(opening_stats, stats, *, arm, source, seat, winner, core_terminal):
    """只在有提交行时调用，三组对照只计内核终局，常规榜沿用原有分母并排除真值组"""
    won = winner == seat
    if opening_stats is not None and core_terminal:
        group = opening_stats.setdefault(arm, {}).setdefault(source, {'games': 0, 'wins': 0, 'draws': 0})
        group['games'] += 1
        group['wins'] += int(won)
        group['draws'] += int(winner not in (0, 1))
    if arm == 'oracle':
        stats['oracle_games'] += 1
        return
    order = 'first' if seat == 0 else 'second'
    keys = [f'all_{order}']
    if source == 'self':
        keys.append(f'self_{order}')
    elif source in ('hist', 'rule'):
        keys.append(source)
    for key in keys:
        stats[f'games_{key}'] += 1
        stats[f'wins_{key}'] += int(won)


def save_worker_rollout(path, columns, steps, *, worker_id, profiles, sources,
                        stats, rewards, lengths, deck_records, windbot_records, opponent_decks=None,
                        opponent_opening_stats=None):
    """按已提交行原子保存轨迹块，释放大数组后再领取后续任务"""
    batch = {'action': torch.empty(0, dtype=torch.long), 'windbot_records': windbot_records}
    if steps:
        batch.update(obs={}, aux={})
        for key in ('action', 'log_prob', 'return', 'advantage', 'deck_profile_index'):
            batch[key] = columns.pop(key)[:steps].clone()
        if 'old_logits' in columns:
            batch['old_logits'] = columns.pop('old_logits')[:steps].clone()
        for group in ('obs', 'aux'):
            for key in list(columns[group]):
                batch[group][key] = columns[group].pop(key)[:steps].clone()
        if opponent_decks is not None:
            batch['opponent_decks'] = opponent_decks
        if opponent_opening_stats is not None:
            batch['opponent_opening_stats'] = opponent_opening_stats
        batch.update(deck_profiles=profiles, collection_sources=sources, worker_id=worker_id,
                     deck_records=deck_records,
                     avg_rew=torch.tensor([float(np.mean(rewards)) if rewards else 0.0]),
                     avg_len=torch.tensor([float(np.mean(lengths)) if lengths else 0.0]),
                     reward_sum=float(sum(rewards)), reward_count=len(rewards),
                     length_sum=float(sum(lengths)), length_count=len(lengths))
        batch.update({f'stats_{key}': torch.tensor([value], dtype=torch.int32) for key, value in stats.items()})
    elif not windbot_records:
        return
    columns.clear()
    temporary = path + '.tmp'
    try:
        torch.save(batch, temporary)
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1)
    except Exception:
        # 保留原始错误和已发布的文件，只清理本次未完成的写入
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def worker_process(
    worker_id,
    iteration,
    net_config,
    deck_dir,
    target_steps,
    zmq_port=55555,
    opp_config=None,
    worker_timeout=300,
    gamma=GAMMA,
    gae_lambda=GAE_LAMBDA,
    cpu_threads=1,
    shared_buffers=None,
    shared_outputs=None,
    worker_events=None,
    use_onnx=False,
    shared_logits=None,
    shared_response_ids=None,
    protocol_audit=False,
    inference_profile=False,
    collection_telemetry=None,
    collection_started_at=None,
    collection_tasks=None,
    collection_token=None,
    collection_deadline=None,
    kl_first_pass=False,
    windbot_snapshot=None,
):
    """在固定 CPU Worker 中运行对局采集并请求中央模型推理"""

    telemetry = CollectionTelemetry(collection_telemetry, (opp_config or {}).get('type', 'self'),
                                    collection_started_at, profile=inference_profile)
    profile = telemetry.profile

    try:
        from system_logger import setup_global_logger
        # 让每个 Worker 生成自己专属的日志文件，比如 worker_0_2023xxxx.log
        setup_global_logger(prefix=f"worker_{worker_id}")
    except ImportError:
        pass

    if protocol_audit:
        configure_protocol_v3_audit(
            source=f"worker_{worker_id}",
            run_label=f"iter_{iteration}",
        )

    # =========================================================================
    #  [防卡死] 禁用 Windows 崩溃弹窗
    # 告诉操作系统：如果 OCGCore 发生致命写越界(Segfault)，直接静默杀死进程，不要弹窗也不要生成错误报告，以免训练被打断导致堆砌死锁
    if os.name == 'nt':
        import ctypes
        # SEM_FAILCRITICALERRORS (0x0001) | SEM_NOGPFAULTERRORBOX (0x0002) | SEM_NOOPENFILEERRORBOX (0x8000)
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    # =========================================================================
    
    setup_optimal_cpu_threads(cpu_threads)

    seed = (int(time.time() * 1000) % (2**31)) + (os.getpid() * 100) + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # 独立随机源避免正则掩码改变卡组、座位和动作抽样的原有随机序列
    regularization_rng = random.Random(seed ^ 0x5A17C0DE)

    # 连接延迟到大型内存池分配完成后创建，避免初始化失败绕过统一清理
    context = None
    socket = None
    socket_generation = 0
    # 高 32 位使用训练轮次，避免新一轮 Worker 的请求号与上一轮重复。
    next_inference_request_id = int(iteration) << 32

    def request_central_result(result_slot, phase, input_fill_ns=0, *, value_only=False, opening_profile=None):
        """请求中心推理；连接异常时重建 Socket，并阻止读取旧共享结果"""
        nonlocal socket, socket_generation, next_inference_request_id
        next_inference_request_id += 1
        request_id = next_inference_request_id
        response_id_slot = (
            shared_response_ids[worker_id] if shared_response_ids is not None else None
        )

        if telemetry.first_request_pending:
            telemetry.first_request()
        now = time.monotonic()
        stop_at = rollout_deadline(collection_deadline)
        if truncation_started is not None:
            stop_at = min(stop_at, truncation_started)
        # 启动过程中尚未发布公共时限，最早也要等本次请求之后才开始整轮计时
        if math.isinf(stop_at):
            stop_at = now + worker_timeout - ROLLOUT_DRAIN_SECONDS
        deadline = stop_at + ROLLOUT_BOUNDARY_SECONDS
        try:
            return request_shared_inference_result(
                socket,
                worker_id,
                request_id,
                response_id_slot,
                result_slot,
                **({'value_only': True} if value_only else {}),
                # 远离截止时间时保留原来的快速路径，发送和接收最多分别等待 15、60 秒
                **({'deadline': deadline} if deadline - now <= _INFERENCE_TIMEOUT_SECONDS else {}),
                **({'opening_profile': opening_profile} if opening_profile is not None else {}),
                **({'phase': phase, 'input_fill_ns': input_fill_ns}
                   if inference_profile and opening_profile is None else {}),
            )
        except (zmq.ZMQError, InferenceProtocolError) as exc:
            print(
                f"🛰️ [ZeroMQ 断联] Worker {worker_id} {phase} 请求失败，"
                "已重建连接并放弃本次旧结果"
            )
            socket.close(linger=0)
            socket_generation += 1
            socket = _create_inference_socket(
                context,
                worker_id,
                zmq_port,
                socket_generation,
            )
            raise RuntimeError(
                f"{phase} 中心推理请求 {request_id} 未取得匹配结果"
            ) from exc

    use_onnx_p1 = False
    ort_session_p1 = None
    opp_agent = None
    windbot_opponent = None
    windbot_runtime = None
    task_client = None
    exit_code = 0
    opponent_cache = {}
    active_opponent_key = None

    def run_historical_onnx(tensor_dict, phase):
        """运行历史 ONNX；首次异常时延迟加载 PyTorch 回退网络"""
        nonlocal use_onnx_p1, ort_session_p1
        if not use_onnx_p1 or ort_session_p1 is None:
            return None
        try:
            ort_inputs = build_ort_inputs(ort_session_p1, tensor_dict)
            if isinstance(ort_session_p1, HistoricalOnnxSession):
                session = ort_session_p1
                before = session.counts.copy()
                try:
                    return session.run_phase(phase, ort_inputs)
                finally:
                    for name, count in session.counts.items():
                        key = f'onnx_{name}'
                        perf_ledger[key] = perf_ledger.get(key, 0) + count - before[name]
            return ort_session_p1.run(None, ort_inputs)
        except Exception as onnx_error:
            use_onnx_p1 = False
            telemetry.backend = 'PyTorch'
            ort_session_p1 = None
            if profile is not None:
                profile['hist_onnx_runtime_fallbacks'] += 1
            telemetry.timed_call('hist_torch_seconds', ensure_historical_pytorch_fallback, opp_agent, opp_config)
            opponent_cache[(opp_config['type'], opp_config.get('path'))] = (opp_agent, False, None)
            print(
                f"⚠️ [Worker {worker_id}] 历史对手 ONNX 运行失败，"
                f"本 Worker 后续改用 PyTorch: {onnx_error}"
            )
            return None

    def activate_opponent(config):
        """整局边界切换对手，本轮最多缓存一个历史模型和一个轻量自对局控制器"""
        nonlocal opp_config, opp_agent, use_onnx_p1, ort_session_p1, active_opponent_key
        key = (config['type'], config.get('path'))
        if key == active_opponent_key:
            opp_config = config
            return
        if opp_agent is not None:
            opponent_cache[(opp_config['type'], opp_config.get('path'))] = (
                opp_agent, use_onnx_p1, ort_session_p1)
        opp_config = config
        active_opponent_key = key
        if key in opponent_cache:
            opp_agent, use_onnx_p1, ort_session_p1 = opponent_cache[key]
            telemetry.backend = ('ONNX' if use_onnx_p1 else 'PyTorch') if config['type'] == 'hist' else 'central'
            return
        opp_agent, use_onnx_p1, ort_session_p1 = None, False, None
        history_load = profile is not None and config['type'] == 'hist'
        if history_load:
            started = time.monotonic()
            load_timer = time.perf_counter()
        if use_onnx and opp_config.get("type") == "hist":
            if history_load:
                profile['hist_onnx_attempts'] += 1
            try:
                ort_session_p1, hist_onnx_path = telemetry.timed_call(
                    'hist_onnx_seconds', create_historical_onnx_session, opp_config, cpu_threads,
                )
                use_onnx_p1 = True
                print(
                    f"🕰️ [Worker {worker_id}] 历史对手 ONNX 引擎 "
                    f"({os.path.basename(hist_onnx_path)}) 挂载成功！"
                )
            except Exception as onnx_error:
                if history_load:
                    profile['hist_onnx_load_failures'] += 1
                if isinstance(onnx_error, SemanticLookupMismatchError):
                    print(f'ℹ️ [Worker {worker_id}] 历史ONNX固化语义已过期，改用支持新语义的PTH；'
                          '保留历史权重，更新ONNX需从对应PTH重新导出')
                else:
                    print(
                        f"⚠️ [Worker {worker_id}] 历史对手 ONNX 加载失败，"
                        f"已回退到 PyTorch: {onnx_error}"
                    )

        # ONNX 正常时只创建轻量历史控制器；缺失或关闭时仍加载原 PTH 网络
        opp_agent = telemetry.timed_call(
            'hist_torch_seconds' if history_load and not use_onnx_p1 else None,
            create_worker_opponent_agent, agent, net_config, opp_config,
            local_history_required=not use_onnx_p1,
        )
        if history_load:
            if not profile['hist_loads']:
                profile['hist_first_start'] = started
                profile['hist_first_load_seconds'] = time.perf_counter() - load_timer
            profile['hist_loads'] += 1
        try:
            worker_rss, worker_private = get_worker_process_memory_status()
            opponent_type = str(opp_config.get("type", "self"))
            if opponent_type == "hist":
                opponent_backend = "hist/ONNX" if use_onnx_p1 else "hist/PyTorch"
            else:
                opponent_backend = opponent_type
            print(
                f"🧮 [Worker {worker_id} 内存] 对手后端 {opponent_backend} | "
                f"提交 {worker_private / 1024**3:.2f} GiB | "
                f"RSS {worker_rss / 1024**3:.2f} GiB"
            )
        except (OSError, psutil.Error) as memory_error:
            print(f"⚠️ [Worker {worker_id}] 无法读取进程内存统计: {memory_error}")

        telemetry.backend = ('ONNX' if use_onnx_p1 else 'PyTorch') if opp_config.get('type') == 'hist' else (
            'central' if opp_config.get('type', 'self') == 'self' else opp_config['type'])
        telemetry.publish(force=True)

    try:
        # 首次领到任务才载入编码器和 Lua，不让空闲进程预加载整套环境
        agent = env = None
        rollout_cursor = RolloutCursor()
        
        consecutive_ai_fails = 0 # 死亡熔断计数器
        consecutive_aborted_episodes = 0
        last_episode_abort_key = None

        worker_start_time = time.monotonic()
        if collection_deadline is None:
            collection_deadline = worker_start_time + float(worker_timeout) - ROLLOUT_DRAIN_SECONDS

        # 统计数据
        episode_rewards = []
        episode_lens = []

        stats = {
            'wins_all_first': 0, 'games_all_first': 0,
            'wins_all_second': 0, 'games_all_second': 0,
            'wins_self_first': 0, 'games_self_first': 0,
            'wins_self_second': 0, 'games_self_second': 0,
            'wins_hist': 0, 'games_hist': 0,
            'wins_rule': 0, 'games_rule': 0,
            'deadlocks': 0, 'timeouts': 0, 'draws': 0,
            'oracle_games': 0,
            'truncated_step_limit': 0, 'truncated_worker_budget': 0,
        }

        deck_records = []
        windbot_records = []
        windbot_config = None
        # 开局回复和决策结果分区，观测输入始终由本 Worker 写入
        decision_slot = shared_outputs[worker_id][:4] if shared_outputs is not None else None
        opening_slot = None
        if 'opponent_opening_override' in shared_buffers[worker_id]:
            opening_slot = shared_outputs[worker_id][4:]
            if opening_slot.shape != shared_buffers[worker_id]['opponent_opening_override'].shape:
                raise RuntimeError('开局回复区大小不匹配，请同时更新 Trainer 和 Worker 后重启训练进程')
        opening_stats = {} if opening_slot is not None else None
        reset_failures = 0
        deck_profile_registry = DeckProfileRegistry()
        opponent_decks = OpponentDeckRegistry()
        forced_rule_games_remaining = max(
            0,
            int(opp_config.get("forced_rule_games", 0)),
        )

        max_len = target_steps + MAX_EPISODE_STEPS + 100

        def allocate_columns():
            """每块复用同一容量，不随Worker累计采集量增长"""
            columns = {
                'obs': {},
                'aux': allocate_auxiliary_target_columns(max_len),
                'deck_profile_index': torch.zeros(max_len, dtype=torch.int32),
                'action': torch.zeros(max_len, dtype=torch.long),
                'log_prob': torch.zeros(max_len, dtype=torch.float32),
                'return': torch.zeros(max_len, dtype=torch.float32),
                'advantage': torch.zeros(max_len, dtype=torch.float32)
            }
            if kl_first_pass:
                columns['old_logits'] = shared_logits[worker_id].new_empty((max_len, shared_logits[worker_id].numel()))
            for k, v in shared_buffers[worker_id].items():
                if is_deck_static_observation(k):
                    continue
                shape = (max_len,) + v.shape
                columns['obs'][k] = torch.empty(shape, dtype=v.dtype)

            return columns

        columns = observation_buffer = None
        chunk_index = 0
        if collection_tasks is not None:
            task_client = CollectionTaskClient(collection_tasks, None if opp_config.get('_quota_idle') else opp_config, telemetry,
                                               collection_deadline)

        def flush_chunk():
            """只保存完整提交区，已写出的块不受后续任务失败影响"""
            nonlocal columns, observation_buffer, rollout_cursor, deck_profile_registry, opponent_decks, chunk_index, exit_code
            nonlocal stats, episode_rewards, episode_lens, deck_records, windbot_records, opening_stats
            steps = rollout_cursor.committed_pos
            if telemetry.ledger is not None:
                telemetry.end_episode(aborted=True)
            minimum = 1 if task_client is not None else 10
            if steps < minimum:
                steps = 0
                for record in windbot_records:
                    record['accepted_steps'] = 0
            sources = telemetry.export()
            if task_client is not None:
                sources['segments'] = sources['segments'][task_client.segment_start:]
            path = (rollout_chunk_path(iteration, worker_id, collection_token, chunk_index,
                    accepted_source_steps(sources, steps)) if collection_token is not None else
                    f'tmp_rollout_iter_{iteration}_worker_{worker_id}.pt')
            try:
                telemetry.timed_call('write_seconds', save_worker_rollout, path, columns, steps, worker_id=worker_id,
                    profiles=deck_profile_registry.export() if steps else {}, sources=sources, stats=stats,
                    rewards=episode_rewards, lengths=episode_lens,
                    deck_records=deck_records, windbot_records=windbot_records,
                    opponent_opening_stats=opening_stats,
                    opponent_decks=opponent_decks.export() if steps else None)
            except Exception:
                # torch.save 也可能将底层写入失败包装成 RuntimeError
                exit_code = ROLLOUT_WRITE_FAILED
                raise
            if profile is not None:
                profile['writes'] += 1
            columns = observation_buffer = None
            if task_client is not None:
                task_client.mark_saved()
            chunk_index += 1
            rollout_cursor = RolloutCursor()
            deck_profile_registry = DeckProfileRegistry()
            opponent_decks = OpponentDeckRegistry()
            stats = dict.fromkeys(stats, 0)
            opening_stats = {} if opening_slot is not None else None
            episode_rewards, episode_lens, deck_records, windbot_records = [], [], [], []

        context = zmq.Context()
        socket = _create_inference_socket(
            context,
            worker_id,
            zmq_port,
            socket_generation,
        )

        # print(f"👷 Worker {worker_id} 启动 | 目标: {target_steps} 步")

        while task_client is not None or rollout_cursor.collected_steps < target_steps:
            if time.monotonic() >= rollout_deadline(collection_deadline):
                break

            if task_client is not None:
                if rollout_cursor.collected_steps >= target_steps:
                    flush_chunk()
                next_config = task_client.next_task()
                if next_config is None:
                    break
                episode_opp_config, force_rule_episode = next_config, False
            else:
                episode_opp_config, force_rule_episode = select_episode_opponent_config(
                    opp_config, forced_rule_games_remaining)

            if env is None:
                agent = AiBot(device='cpu', net_config=net_config, initialize_network=False)
                activate_opponent(episode_opp_config if task_client is not None else opp_config)
                env = GalateaEnv()
                env.auto_seed_rng = random.SystemRandom()
                telemetry.environment_ready(opp_config['type'])
                if task_client is not None:
                    task_client.task_started = time.monotonic()
                if time.monotonic() >= rollout_deadline(collection_deadline):
                    break

            # 确认有下一局才分配轨迹池，空闲或刚写完最后一块的 Worker 无需再申请
            if columns is None:
                columns = allocate_columns()
                observation_buffer = WorkerObservationBuffer(shared_buffers[worker_id], columns['obs'])

            perf_ledger = {
                'steps': 0,
                't_cpp_env': 0.0,    # C++ OCGCore 执行与 ctypes 格子解包 (含 get_snapshot 内部的 sync_active_field)
                't_encoder': 0.0,    # FeatureEncoder.encode 矩阵转换耗时
                't_central': 0.0,
                't_local_opponent': 0.0,
                't_windbot': 0.0,
                't_pass1_cpu': 0.0, 
                't_rule_bot': 0.0    # RuleBot 穷举多选套餐与本地打分耗时
            }

            # --- 每局开始前随机摇号决定座位 ---
            train_p_id = random.choice([0, 1])
            opp_p_id = 1 - train_p_id
            ai_is_broken = {0: False, 1: False}
            # 同一次抽签保留原有 10% 无调制局，仅支持私有输入的训练再分出 5% 真值局
            opening = EpisodeOpeningCondition(regularization_rng.random(), opening_slot)

            current_turn = 0
            turn_steps = 0
            
            # 记录本局实际使用的对手类型，强制 Rule 局不会改写 Worker 原配置
            opp_type = episode_opp_config.get("type", "self")
            # 同一 Worker 首次遇到 WindBot 才解码本轮构筑，单局选法仍在下方独立抽取
            if opp_type == 'windbot' and windbot_snapshot is not None:
                if windbot_config is None:
                    windbot_config = json.loads(bytes(windbot_snapshot))
                episode_opp_config = dict(episode_opp_config, windbot={
                    **windbot_config, **episode_opp_config['windbot']})
            telemetry.begin_episode(opp_type, perf_ledger)
            if task_client is not None:
                activate_opponent(episode_opp_config)
            if time.monotonic() >= rollout_deadline(collection_deadline):
                telemetry.end_episode(aborted=True)
                break
            if isinstance(ort_session_p1, HistoricalOnnxSession):
                ort_session_p1.cache = None

            # --- Reset 环境 ---
            try:
                windbot_entry = None
                windbot_deck_mode = None
                if opp_type == 'windbot':
                    from integrations.windbot.training import choose_episode_deck_mode, choose_episode_decks, TrainingOpponent
                    # 本局只抽一次卡组模式，失败记录与正常统计都使用实际抽中值
                    windbot_episode_config = dict(episode_opp_config['windbot'])
                    windbot_deck_mode = choose_episode_deck_mode(windbot_episode_config, random)
                    windbot_episode_config['deck_mode'] = windbot_deck_mode
                    windbot_episode_config['mirror_probability'] = float(windbot_deck_mode == 'mirror')
                    windbot_entry, res = choose_episode_decks(
                        windbot_episode_config, random, train_p_id, deck_dir)
                else:
                    res = deck_utils.get_random_deck_pair(ydk_dir=deck_dir)
                if res is None:
                    raise RuntimeError('常规训练池没有可用卡组')
                env_name, d1_name, d1, d2_name, d2 = res
                raw_data = env.reset(d1, d2)
                if not raw_data:
                    raise RuntimeError('内核未返回开局消息')
                msg_queue = MessageParser.parse(raw_data)
                if windbot_entry is not None:
                    started = time.perf_counter()
                    if windbot_runtime is None:
                        from integrations.windbot.runtime import PreparedBotRuntime
                        registry = windbot_episode_config.get('process_registry')
                        windbot_runtime = PreparedBotRuntime(windbot_episode_config.get('runtime'),
                            windbot_episode_config.get('mono'),
                            cache_parent=os.path.splitext(registry)[0] + '.runtime' if registry else None)
                    windbot_opponent = TrainingOpponent(windbot_episode_config, windbot_entry,
                        opp_p_id, env, {str(p): {'main': d.main, 'extra': d.extra, 'side': d.side}
                                       for p, d in enumerate((d1, d2))}, prepared=windbot_runtime)
                    perf_ledger['t_windbot_start'] = time.perf_counter() - started
                reset_failures = 0
            except Exception as e: 
                print(f"⚠️ [Worker {worker_id}] 环境Reset异常 (已记录并跳过): {e}")
                reset_failures += 1
                telemetry.end_episode(aborted=True)
                if opp_type == 'windbot':
                    windbot_records.append({'executor': (windbot_entry or {}).get('executor', 'startup'),
                        'opening_arm': opening.arm,
                        'deck_mode': windbot_deck_mode or '',
                        'level': (windbot_entry or {}).get('level', ''), 'worker_id': worker_id,
                        'completed': False, 'aborted': True, 'win': False, 'model_steps': 0,
                        'responses': 0, 'response_seconds': 0.0})
                if reset_failures >= 3:
                    print(f'❌ [Worker {worker_id}] 连续3次开局失败，停止本 Worker 并保留已提交样本')
                    break
                continue

            # [上帝视角] 直接读取 Deck 对象的属性
            p0_m, p0_e = d1.main, d1.extra
            p1_m, p1_e = d2.main, d2.extra
            
            brain = DuelState(
                p0_m,
                p0_e,
                p1_m,
                p1_e,
                retain_completed_transitions=True,
            )
            opening_profiles = (brain.p0_deck_profile, brain.p1_deck_profile)
            episode_deck_profile_index = deck_profile_registry.register_profile(
                opening_profiles[train_p_id],
                agent.encoder.card_vocabulary,
            )

            # 本局写入先保持为未提交状态；只有完成结算后才会进入训练批次。
            rollout_cursor.begin_episode()
            episode_aborted = False
            episode_abort_reason = ""
            stop_worker_after_episode = False

            # 局内状态
            game_buffer = {0: [], 1: []}
            winner = -1
            ep_steps = 0
            win_reason = 0
            core_terminal_received = False
            truncation_reason = None
            truncation_started = None
            bootstrap_value = None
            
            # 短期记忆与 Retry 逻辑
            consecutive_retries = 0
            current_step_ignore_list = []
            current_step_ignore_idx_list = []
            current_macro_pool = None
            last_decision_value = None
            last_decision_idx = None
            last_interaction_msg = None
            last_act_time = time.monotonic()

            loop_visits = DecisionVisits()

            if opening.arm == 'oracle':
                started = time.monotonic()
                try:
                    opening.fetch(request_central_result, opening_profiles[opp_p_id])
                except Exception as error:
                    episode_aborted = True
                    episode_abort_reason = f'opening style request failed: {error}'
                perf_ledger['t_central'] += time.monotonic() - started

            while not episode_aborted:
                resp = None  # ✅ 每次循环强制清空上一回合的残骸，防止变量逃逸
                now = time.monotonic()
                telemetry.publish(now=now)
                if truncation_reason is None:
                    cutoff = rollout_deadline(collection_deadline)
                    truncation_reason = requested_rollout_stop(ep_steps, now - worker_start_time, cutoff - worker_start_time)
                    if truncation_reason is not None:
                        truncation_started = min(now, cutoff)
                # 只推进到训练方下一决策或真实终局，最多使用预留保存时间中的 15 秒
                if truncation_started is not None and now - truncation_started >= ROLLOUT_BOUNDARY_SECONDS:
                    episode_aborted = True
                    episode_abort_reason = 'truncation boundary timeout'
                    break
                # 超时保护
                if time.monotonic() - last_act_time > 15.0:
                    print(f"⚠️ [Worker {worker_id}] 消息泵 15 秒无进展，本局回滚")
                    episode_aborted = True
                    episode_abort_reason = 'engine progress timeout'
                    break

                # 消息泵
                if not msg_queue:
                    try:
                        t_start = time.monotonic() # 计时器1
                        raw_data = env.step()
                        perf_ledger['t_cpp_env'] += (time.monotonic() - t_start) # 计时器1
                        if raw_data and len(raw_data) > 500 * 1024:
                            print(f"🚨 [防爆截断] Worker {worker_id} 引擎吐出畸形海量数据({len(raw_data)/1024:.1f}KB)，强行摧毁对局防止 RAM 溢出！")
                            episode_aborted = True
                            episode_abort_reason = "engine returned an oversized message"
                            break
                    except OSError as e:
                        print(f"⚠️ [Worker {worker_id}] OCGCore 引擎底层崩溃: {e}")
                        episode_aborted = True
                        episode_abort_reason = f"engine step failed: {e}"
                        break
                    except Exception as e:
                        print(f"⚠️ [Worker {worker_id}] 环境 Step 发生未知错误: {e}")
                        import traceback; traceback.print_exc()
                        episode_aborted = True
                        episode_abort_reason = f"environment step failed: {e}"
                        break
                    
                    if not raw_data:
                        episode_aborted = True
                        episode_abort_reason = "engine stopped without a terminal message"
                        break
                    
                    try:
                        msg_queue = MessageParser.parse(raw_data)
                        # [清除跨回合污染] 只要引擎发来的新状态里没有 RETRY，立刻清空错题本和缓存
                        has_retry = any(m[0] == 1 for m in msg_queue)
                        if msg_queue and not has_retry:
                            consecutive_retries = 0
                            current_step_ignore_list = []
                            current_step_ignore_idx_list = []
                            current_macro_pool = None
                    except Exception as e:
                        print(f"⚠️ [Worker {worker_id}] 消息解析失败 (静默退出): {e}")
                        episode_aborted = True
                        episode_abort_reason = f"message parsing failed: {e}"
                        break
                    
                    last_act_time = time.monotonic()
                    continue
                
                msg = msg_queue.pop(0)
                msg_type = msg[0]
                is_retry_message = msg_type == 1
                try:
                    brain.update(msg_type, msg[1:])
                except Exception as e:
                    print(f"⚠️ [Worker {worker_id}] 状态更新失败，本局数据回滚: {e}")
                    episode_aborted = True
                    episode_abort_reason = f"game state update failed: {e}"
                    break

                if truncation_reason is not None:
                    if msg_type == 1:
                        episode_aborted = True
                        episode_abort_reason = 'response rejected before truncation boundary'
                        break
                    if (msg_type in AI_MANAGED_MSGS and not is_empty_chain_prompt(msg_type, msg[1:])
                            and decision_player_from_message(msg_type, msg[1:]) == train_p_id):
                        try:
                            if game_buffer[train_p_id]:
                                t_start = time.monotonic()
                                snapshot = brain.get_snapshot(env)
                                perf_ledger['t_cpp_env'] += time.monotonic() - t_start
                                t_start = time.monotonic()
                                observation = agent.encoder.encode(snapshot, player_id=train_p_id)
                                opening.apply(observation, learner=True)
                                perf_ledger['t_encoder'] += time.monotonic() - t_start
                                t_start = time.monotonic()
                                profile_fill_start = time.perf_counter_ns() if inference_profile else 0
                                observation_buffer.publish(observation)
                                bootstrap_value = float(request_central_result(
                                    decision_slot, 'Bootstrap',
                                    time.perf_counter_ns() - profile_fill_start if inference_profile else 0,
                                    value_only=True,
                                )[2].item())
                                if not math.isfinite(bootstrap_value):
                                    raise ValueError('non-finite bootstrap value')
                                perf_ledger['t_central'] += time.monotonic() - t_start
                            else:
                                bootstrap_value = 0.0
                            print(f"⏳ [Worker {worker_id}] 本局截断: {truncation_reason} | "
                                  f"实际决策 {ep_steps} 步 | 后继价值 {bootstrap_value:.4f}")
                        except Exception as error:
                            episode_aborted = True
                            episode_abort_reason = f'truncation evaluation failed: {error}'
                        break

                # 机器人只消费自己的可见消息，响应不写入PPO动作行
                if windbot_opponent is not None:
                    try:
                        windbot_opponent.observe(msg)
                        if (msg_type in DECISION_MSGS and not is_empty_chain_prompt(msg_type, msg[1:])
                                and decision_player_from_message(msg_type, msg[1:]) == opp_p_id):
                            t_windbot = time.monotonic()
                            previous_timeout = windbot_opponent.peer.timeout
                            try:
                                cutoff = rollout_deadline(collection_deadline)
                                if truncation_started is not None:
                                    cutoff = min(cutoff, truncation_started)
                                windbot_opponent.peer.timeout = min(previous_timeout,
                                    max(.001, cutoff + ROLLOUT_BOUNDARY_SECONDS - time.monotonic()))
                                resp = windbot_opponent.respond(msg, env)
                            finally:
                                windbot_opponent.peer.timeout = previous_timeout
                            perf_ledger['t_windbot'] += time.monotonic() - t_windbot
                            env.send_action(resp)
                            brain.begin_transition_event(opp_p_id, msg_type, resp)
                            msg_queue = []
                            last_act_time = time.monotonic()
                            continue
                    except Exception as e:
                        episode_aborted = True
                        episode_abort_reason = f'WindBot session failed: {e}'
                        break

                # 空连锁询问没有模型选择，不计入 PPO、决策预算或转移事件
                if is_empty_chain_prompt(msg_type, msg[1:]):
                    env.send_action(-1)
                    last_act_time = time.monotonic()
                    continue
                
                # 增加读取 reason
                if msg_type == 5: # Win
                    core_terminal_received = True
                    if len(msg[1:]) > 0: winner = msg[1:][0]
                    # 读取获胜原因: 0=投降, 1=LP归零, 2=卡组抽干(Deck Out), 3=超时
                    win_reason = msg[1:][1] if len(msg[1:]) > 1 else 0
                    break
                
                # ===========================
                # [关键逻辑] Retry 处理
                # ===========================
                if msg_type == 1: 
                    consecutive_retries += 1
                    
                    # 不删除记忆，而是把刚才那步的 Value 强制拉低
                    snap = brain.get_snapshot(env)
                    player = snap.global_data.to_play
                    if game_buffer[player]:
                        # 给最后一步施加惩罚
                        game_buffer[player][-1]['step_reward'] -= 0.001 # 惩罚力度可以调整
                    
                    if last_decision_value is not None:
                        current_step_ignore_list.append(last_decision_value)
                    if last_decision_idx is not None:
                        current_step_ignore_idx_list.append(last_decision_idx) # 记录失败的数字索引
                    
                    current_limit = 100 if (last_interaction_msg and last_interaction_msg[0] == 142) else 40
                    if consecutive_retries > current_limit: 
                        # AI疯狂瞎按：直接判输，结束对局并惩罚
                        winner = 1 - player
                        win_reason = 0
                        print(f"⚠️ [Worker {worker_id}] AI 连续 {consecutive_retries} 次触发 Retry，超过阈值 {current_limit}，强制判负, 消息类型： {last_interaction_msg[0] if last_interaction_msg else 'Unknown'}，最后操作值：{last_decision_value}")
                        break
                    
                    if last_interaction_msg is not None:
                        msg = last_interaction_msg
                        msg_type = msg[0]
                    else: 
                        continue

                # ===========================
                # [决策逻辑] AI vs RuleBot
                # ===========================
                if msg_type in DECISION_MSGS:
                    if not is_retry_message:
                        current_macro_pool = None
                    last_interaction_msg = msg
                    ai_handled = False
                    
                    # 获取当前行动玩家
                    t_start = time.monotonic()  #计时器1

                    current_snap = brain.get_snapshot(env)
                    player = current_snap.global_data.to_play

                    perf_ledger['t_cpp_env'] += (time.monotonic() - t_start) # 计时器1
                    
                    # --- 通过身份判断使用哪个脑子 ---
                    is_training_agent = (player == train_p_id)
                    current_agent = None
                    if is_training_agent:
                        current_agent = agent
                    elif episode_opp_config["mode"] == "ai":
                        current_agent = opp_agent
                    
                    # --- AI 尝试接管 ---
                    is_macro_supported = msg_type in MACRO_ACTION_MSGS
                    if current_agent and msg_type in AI_MANAGED_MSGS and (brain.current_valid_actions or is_macro_supported):
                        
                        # ==================================================================================
                        # [Two-Pass 架构] 拦截多选/排序等复杂指令，进行意图打分与降维 (NumPy 极限向量化版)
                        # ==================================================================================
                        # 只在本次询问内复用第一遍编码，重试和下一条消息须重新采集
                        same_prompt_inputs = None
                        if msg_type in MACRO_ACTION_MSGS:
                            if current_macro_pool is None:
                                # [前置意图感知] 先问问网络喜欢哪张卡
                                base_actions = list(brain.current_valid_actions)
                                probs = np.ones(len(base_actions), dtype=np.float64)
                                local_history = not is_training_agent and opp_type == 'hist'
                                single_place = can_skip_place_prepass(msg)
                                if single_place or (local_history and can_skip_historical_prepass(msg)):
                                    # 历史席直接编码最终候选时不能复用前一次询问的局面
                                    if local_history and isinstance(ort_session_p1, HistoricalOnnxSession):
                                        ort_session_p1.cache = None
                                    if single_place:
                                        counter = 'place_skips_local' if local_history else 'place_skips_central'
                                    else:
                                        counter = 'hist_prepass_skips'
                                    perf_ledger[counter] = perf_ledger.get(counter, 0) + 1
                                else:
                                    try:
                                        # 先编码基础候选，最终评分时只更新本次询问的动作字段
                                        t_enc_p1 = time.monotonic()
                                        dict_pass1 = current_agent.encoder.encode(current_snap, player_id=player)
                                        if is_training_agent or opp_type == 'self':
                                            opening.apply(dict_pass1, learner=is_training_agent)
                                        perf_ledger['t_encoder'] += (time.monotonic() - t_enc_p1)

                                        t_infer_p1 = time.monotonic()
                                        # 学习席和自对局另一席都用中央推理
                                        if is_training_agent or (
                                            episode_opp_config["mode"] == "ai"
                                            and episode_opp_config["type"] == "self"
                                        ):
                                            profile_fill_start = time.perf_counter_ns() if inference_profile else 0
                                            observation_buffer.publish(dict_pass1)

                                            # 只取响应号和共享完成号一致的本次预打分
                                            raw_logits = request_central_result(
                                                shared_logits[worker_id],
                                                "Pass1",
                                                time.perf_counter_ns() - profile_fill_start if inference_profile else 0,
                                            )
                                            probs = torch.softmax(raw_logits, dim=-1).numpy()
                                            perf_ledger['t_central'] += (time.monotonic() - t_infer_p1)

                                        # 历史对手在本地推理，优先采用已挂载的 ONNX
                                        else:
                                            ort_outs = run_historical_onnx(dict_pass1, 'pass1')
                                            if ort_outs is not None:
                                                probs = torch.softmax(torch.tensor(ort_outs[0]), dim=-1).squeeze(0).numpy()
                                            else:
                                                with torch.no_grad():
                                                    v_input = {k: v.to(current_agent.device) for k, v in dict_pass1.items() if isinstance(v, torch.Tensor)}
                                                    action_logits, _, _ = current_agent.net(v_input)
                                                    probs = torch.softmax(action_logits, dim=-1).squeeze(0).cpu().numpy()
                                            perf_ledger['t_pass1_cpu'] += (time.monotonic() - t_infer_p1)

                                        same_prompt_inputs = dict_pass1
                                    except Exception as e:
                                        print(f"⚠️ [Worker {worker_id}] 意图感知阶段发生错误，跳过打分: {e}")

                                t_rule_anchor = time.monotonic()# 计时器4
                                current_macro_pool = build_macro_action_pool(
                                    msg_type,
                                    msg[1:],
                                    brain,
                                    base_actions,
                                    probs,
                                    option_limit=5000,
                                )
                                if not current_macro_pool:
                                    raise RuntimeError(
                                        f"消息 {msg_type} 未生成任何合法宏动作，拒绝提交不完整响应"
                                    )

                                perf_ledger['t_rule_bot'] += (time.monotonic() - t_rule_anchor) # 计时器4

                                # 尚未推进内核，按本次快照重新投影宏动作，重试仍从完整校准开始
                                brain.current_valid_actions = current_macro_pool
                                t_macro_snapshot = time.monotonic()
                                brain.refresh_snapshot_actions(current_snap)
                                perf_ledger['t_cpp_env'] += (time.monotonic() - t_macro_snapshot)
                            else:
                                brain.current_valid_actions = current_macro_pool


                        # [防死锁强力干预] 获取网络专属的数字错题本
                        clean_ignore_idx_list = [idx for idx in current_step_ignore_idx_list if 0 <= idx < len(brain.current_valid_actions)]
                        
                        try:
                            t_enc_anchor = time.monotonic()# 计时器2
                            # 修复旧版错写成 agent.encoder 的 Bug，确保能兼容不同权重的对手
                            if same_prompt_inputs is None:
                                tensor_dict = current_agent.encoder.encode(current_snap, player_id=player)
                            else:
                                # 新的组合需要完整的动作指针、掩码和签名，双方场面及历史未推进
                                tensor_dict = same_prompt_inputs.copy()
                                tensor_dict.update(current_agent.encoder.encode_actions(
                                    current_snap.valid_actions, current_snap, player
                                ))
                            if is_training_agent or opp_type == 'self':
                                opening.apply(tensor_dict, learner=is_training_agent)
                            perf_ledger['t_encoder'] += (time.monotonic() - t_enc_anchor) # 计时器2
                            
                            # 核心防死锁：把在错题本里的选项强制 Mask 掉，迫使 AI 在下次重试时选择“备胎”
                            for bad_idx in clean_ignore_idx_list:
                                if tensor_dict['act_mask'].dim() == 2:
                                    if bad_idx < tensor_dict['act_mask'].shape[1]:
                                        tensor_dict['act_mask'][0, bad_idx] = False
                                else:
                                    if bad_idx < tensor_dict['act_mask'].shape[0]:
                                        tensor_dict['act_mask'][bad_idx] = False
                            
                            num_valid = len(brain.current_valid_actions)
                            is_exhausted = False
                            if tensor_dict['act_mask'].dim() == 2:
                                if not tensor_dict['act_mask'][0, :num_valid].any(): is_exhausted = True
                            else:
                                if not tensor_dict['act_mask'][:num_valid].any(): is_exhausted = True
                                
                            if is_exhausted:
                                # 获取具体被拒绝的样本名字
                                rejected_samples = [brain.current_valid_actions[i].desc_str for i in clean_ignore_idx_list[:8]]
                                
                                # 尝试挖掘上游触发指令的卡片
                                trigger_card = "未知机制/阶段动作"
                                from card_reader import card_db
                                if brain.chain_stack:
                                    # 如果有连锁正在处理，堆栈顶部就是发动效果的卡
                                    top_code = brain.chain_stack[-1]['code']
                                    trigger_card = f"连锁处理中 -> 【{card_db.get_card_name(top_code)}】"
                                elif brain.history_stack:
                                    # 如果没有连锁，看看上一张发动的卡是什么
                                    top_code = brain.history_stack[0]['code']
                                    trigger_card = f"最近发动 -> 【{card_db.get_card_name(top_code)}】"
                                elif last_interaction_msg:
                                    trigger_card = f"消息流头部 {last_interaction_msg[:4]}"
                                    
                                error_msg = (
                                    f"\n❌ [决策闭环崩溃] Worker {worker_id} 陷入死胡同！\n"
                                    f"   -> 崩溃阶段: Type {msg_type}\n"
                                    f"   -> 上下文线索: {trigger_card}\n"
                                    f"   -> 原始合法选项数: {num_valid}\n"
                                    f"   -> 已被错题本拉黑的选项: {rejected_samples}...\n"
                                    f"   -> 诊断: 选项已被全数屏蔽 (Mask 全黑)。请检查 gamestate 是否生成了乱序列表导致 Mask 错位，或 C++ 引擎是否根本不接受这些选项。"
                                )
                                print(error_msg)
                                winner = 1 - player
                                break

                            # 防止嵌入层越界崩溃
                            max_idx = tensor_dict['act_card_idx'].shape[-1] if len(tensor_dict['act_card_idx'].shape) > 2 else 119
                            bad_mask = tensor_dict['act_card_idx'] == -1
                            tensor_dict['act_card_idx'][bad_mask] = 120
                            tensor_dict['act_card_idx'] = torch.clamp(tensor_dict['act_card_idx'], 0, 120)
                            tensor_dict['act_type'] = torch.clamp(tensor_dict['act_type'], 0, 255)
                            tensor_dict['act_desc'] = torch.clamp(tensor_dict['act_desc'], 0, 1023)
                            
                            # 混合推理架构
                            t_ipc_anchor = time.monotonic()
                            
                            # 【大一统分流点 B】主特工回合或自对局对手，统一请求中央推理服务
                            if is_training_agent or (
                                episode_opp_config["mode"] == "ai"
                                and episode_opp_config["type"] == "self"
                            ):
                                t_zmq_anchor = time.monotonic()
                                profile_fill_start = time.perf_counter_ns() if inference_profile else 0
                                # 只有本次询问的中央预打分已成功返回时，才复用同一席位的场面
                                observation_buffer.publish(tensor_dict, actions_only=same_prompt_inputs is not None)
                                # 只在响应号和共享完成号一致时取得当前动作结果快照。
                                res_array = request_central_result(
                                    decision_slot,
                                    "Pass2",
                                    time.perf_counter_ns() - profile_fill_start if inference_profile else 0,
                                ).numpy()
                                action_idx = torch.tensor(int(res_array[0]), dtype=torch.long)
                                log_prob = torch.tensor(res_array[1], dtype=torch.float32)
                                value = torch.tensor(res_array[2], dtype=torch.float32)
                                
                                # 精细化分账统计
                                # 自对局两侧均走中央服务，不能计入本地CPU前向
                                perf_ledger['t_central'] += (time.monotonic() - t_zmq_anchor)

                            # 历史老模型独立推演流
                            else:
                                t_p1_anchor = time.monotonic()
                                action_idx = sample_historical_action(
                                    tensor_dict, current_agent, ort_session_p1, run_historical_onnx, perf_ledger
                                )
                                
                                perf_ledger['t_local_opponent'] += (time.monotonic() - t_p1_anchor) # 历史对手可位于任意物理席位

                            if not current_snap.valid_actions:
                                raise RuntimeError("AI面临空选项池，主动放弃决策请求RuleBot兜底")
                            
                            step_reward = 0.0

                            sel_idx = action_idx.item()
                            last_decision_index = sel_idx
                            if 0 <= sel_idx < len(current_snap.valid_actions):
                                chosen = current_snap.valid_actions[sel_idx]
                            else:
                                trigger_card = "未知时点/阶段"
                                from card_reader import card_db
                                if brain.chain_stack:
                                    trigger_card = f"连锁中 -> 【{card_db.get_card_name(brain.chain_stack[-1]['code'])}】"
                                elif brain.history_stack:
                                    trigger_card = f"上一动 -> 【{card_db.get_card_name(brain.history_stack[0]['code'])}】"
                                
                                print(f"⚠️ [网络幻觉] 源头: {trigger_card} | 引擎需要 {len(current_snap.valid_actions)} 个选项，网络却强行越界点选了槽位 [{sel_idx}]。本局将整局回滚。")
                                ai_is_broken[player] = True
                                episode_aborted = True
                                episode_abort_reason = (
                                    f"AI action index out of range: index={sel_idx}, "
                                    f"valid_actions={len(current_snap.valid_actions)}"
                                )
                                break

                            if current_snap.global_data.turn_count != current_turn:
                                current_turn = current_snap.global_data.turn_count
                                turn_steps = 0 # 切换回合，步数清零！
                            turn_steps += 1

                            # 软性时间惩罚：40 回合以内不干预正常长盘。
                            if current_turn > LONG_GAME_TURN_THRESHOLD:
                                step_reward -= 0.0001

                            if turn_steps > SINGLE_TURN_DECISION_THRESHOLD:
                                # 现有实测单方极值远低于该阈值，只约束异常长连锁或单回合死锁。
                                step_reward -= 0.0005

                            # 只为写入本局 PPO 的座位计算重复惩罚，同场面内保留跨菜单访问次数
                            if is_training_agent:
                                current_state_key = build_action_state_key(current_snap, msg_type)
                                loop_visits.enter(current_state_key)
                                repeats = loop_visits.record(current_state_key, sel_idx)
                                step_reward += get_repeated_action_penalty(chosen, repeats)

                            # --- 动作翻译 ---
                            resp = b''#如果数据包返回b''，说明 ai没有操作
                            
                            # 拦截代打：如果是包含预计算字节的套餐，直接越过打包器发送
                            if hasattr(chosen, 'decision_bytes') and chosen.decision_bytes:
                                resp = chosen.decision_bytes
                            else:
                                # 正常的单卡操作，交给 AI Bot 打包
                                resp = current_agent._pack_response(chosen, msg_type=msg_type, msg_args=msg[1:])
                            
                            env.send_action(resp)
                            transition_sequence_id = brain.begin_transition_event(
                                player,
                                msg_type,
                                resp,
                                action=chosen,
                            )
                            last_decision_value = resp
                            last_decision_idx = sel_idx 

                            msg_queue = [] 
                            
                            # 仅当训练代理操作时才录入数据，绝对防止指针错位与重复
                            if is_training_agent and not ai_is_broken[player]:
                                write_index = rollout_cursor.next_write_pos
                                # 只保存学习席本次最终候选的分数，与动作共用回滚游标
                                if kl_first_pass:
                                    columns['old_logits'][write_index].copy_(shared_logits[worker_id])

                                # 卡组静态字段每个 token 仅登记一次，逐步轨迹只保留动态 token 与画像索引
                                # 学习席编码已在 CPU 上，直接写入独立的轨迹槽
                                deck_profile_registry.register_observation(tensor_dict)
                                columns['deck_profile_index'][write_index] = (
                                    episode_deck_profile_index
                                )
                                observation_buffer.record(write_index)

                                # game_buffer 极速瘦身：只存最轻量的 Python 原生数字！
                                game_buffer[player].append({
                                    'action': int(action_idx.item() if isinstance(action_idx, torch.Tensor) else action_idx),
                                    'log_prob': float(log_prob.item() if isinstance(log_prob, torch.Tensor) else log_prob),
                                    'value': float(value.item() if isinstance(value, torch.Tensor) else value),
                                    'step_reward': float(step_reward),
                                    'transition_sequence_id': int(transition_sequence_id),
                                })

                                recorded_index = rollout_cursor.record_step()
                                if recorded_index != write_index:
                                    raise RuntimeError(
                                        f"rollout cursor moved unexpectedly: expected={write_index}, "
                                        f"actual={recorded_index}"
                                    )
                            
                            ep_steps += 1
                            ai_handled = True
                            last_act_time = time.monotonic()

                            perf_ledger['steps'] += 1 #计时器总步数加一

                        except OSError as e:
                            last_msg_type = msg_type
                            last_resp = resp
                            last_valid_actions = brain.current_valid_actions
                            if "access violation" in str(e).lower() or "exception" in str(e).lower():
                                    # 绝对不能让 RuleBot 接管，否则会引发无限死循环 DDOS 攻击主进程
                                    log_fatal_crash(worker_id, "【AI 神经网络】", last_msg_type, last_resp, e, last_valid_actions)
                                    episode_aborted = True
                                    episode_abort_reason = f"fatal AI engine error: {e}"
                                    stop_worker_after_episode = True
                                    break
                            else:
                                episode_aborted = True
                                episode_abort_reason = f"AI operating system error: {e}"
                                break
                            
                        except Exception as e:
                            # AI 逻辑报错后的轨迹已不再可信，整局回滚并让 Worker 进入下一局
                            print(f"\n❌ [Worker {worker_id}] AI 逻辑计算崩溃: {e}")
                            ai_is_broken[player] = True
                            import traceback
                            traceback.print_exc()
                            episode_aborted = True
                            episode_abort_reason = f"AI logic failed: {e}"
                            break

                    # --- RuleBot 兜底 ---
                    if not ai_handled:
                        p = decision_player_from_message(msg_type, msg[1:])
                        
                        clean_ignore_list = []
                        for val in current_step_ignore_list:
                            clean_ignore_list.append(val)
                            try:
                                if isinstance(val, bytes):
                                    if len(val) >= 4:
                                        clean_ignore_list.append(struct.unpack('<I', val[:4])[0])
                                    elif len(val) >= 1:
                                        clean_ignore_list.append(val[0])
                            except Exception as e: 
                                print(f"⚠️ [Worker {worker_id}] ignore_list解析异常: {e}")

                        try:
                            rule_bot.sync_valid_actions(brain.current_valid_actions)
                            resp = rule_bot.get_rule_decision(
                                p,
                                msg_type,
                                msg,
                                brain,
                                ignore_actions=clean_ignore_list,
                            )
                            last_decision_value = resp
                        except Exception as e:
                            print(f"⚠️ [Worker {worker_id}] RuleBot 决策异常，本局数据回滚: {e}")
                            import traceback
                            traceback.print_exc()
                            episode_aborted = True
                            episode_abort_reason = f"RuleBot decision failed: {e}"
                            break

                        # 修复：不再强制计算 RuleBot 的 log_prob，也不把它放进 game_buffer
                        # 从 AI 的视角来看，这相当于对手或者系统强制替它走了一步，是环境状态的跃迁。
                        # [黑匣子] 记录 RuleBot 动作
                        last_msg_type = msg_type
                        last_resp = resp
                        last_valid_actions = brain.current_valid_actions
                        
                        try:
                            env.send_action(resp)
                            brain.begin_transition_event(
                                p,
                                msg_type,
                                resp,
                            )
                            msg_queue = []
                        except OSError as e:
                            if "access violation" in str(e).lower() or "exception" in str(e).lower():
                                # 如果 RuleBot 发送后引擎崩溃，同样强行打断循环
                                log_fatal_crash(worker_id, "【RuleBot 兜底逻辑】", last_msg_type, last_resp, e, last_valid_actions)
                                episode_aborted = True
                                episode_abort_reason = f"fatal RuleBot engine error: {e}"
                                stop_worker_after_episode = True
                                break
                            else:
                                episode_aborted = True
                                episode_abort_reason = f"RuleBot operating system error: {e}"
                                break
                        except Exception as e:
                            print(f"⚠️ [Worker {worker_id}] RuleBot 发送动作异常，本局数据回滚: {e}")
                            import traceback
                            traceback.print_exc()
                            episode_aborted = True
                            episode_abort_reason = f"RuleBot action failed: {e}"
                            break

            episode_truncated = winner == -1 and truncation_reason is not None and bootstrap_value is not None
            # 先回收外部进程，再复用原有整局提交与异常回滚
            if windbot_opponent is not None:
                windbot_record = {'executor': windbot_entry['executor'],
                    'opening_arm': opening.arm,
                    'deck_mode': windbot_deck_mode,
                    'level': windbot_entry.get('level', ''), 'worker_id': worker_id,
                    'model_seat': train_p_id, 'is_first': train_p_id == 0,
                    'model_deck': d1_name if train_p_id == 0 else d2_name,
                    'model_pool': env_name if windbot_deck_mode == 'training-pool' else '',
                    'opponent_deck': windbot_entry['executor'],
                    'opponent_deck_sha256': windbot_entry.get('deck_sha256', ''),
                    'draw': core_terminal_received and winner not in (0, 1),
                    'completed': core_terminal_received, 'aborted': episode_aborted,
                    'end_reason': 'terminal' if core_terminal_received else truncation_reason or episode_abort_reason,
                    'win': core_terminal_received and winner == train_p_id,
                    'model_steps': len(game_buffer[train_p_id]),
                    'responses': windbot_opponent.responses,
                    'response_seconds': windbot_opponent.response_seconds}
                try:
                    windbot_opponent.close()
                except Exception as e:
                    episode_aborted = True
                    episode_abort_reason = f'WindBot cleanup failed: {e}'
                    windbot_record.update(completed=False, aborted=True, win=False)
                windbot_records.append(windbot_record)
                windbot_opponent = None

            # 未产生可信终局的退出一律视为异常局，禁止其观察行进入训练批次。
            if not episode_aborted and winner == -1 and not episode_truncated:
                episode_aborted = True
                episode_abort_reason = "episode loop exited without a terminal or truncation state"

            if episode_aborted:
                telemetry.end_episode(aborted=True)
                if windbot_entry is not None and windbot_records:
                    windbot_records[-1].update(completed=False, aborted=True, win=False)
                discarded_rows = rollout_cursor.write_pos - rollout_cursor.episode_start_pos
                rollout_cursor.rollback_episode()
                game_buffer[0].clear()
                game_buffer[1].clear()
                abort_key = get_episode_abort_key(episode_abort_reason)
                if abort_key == last_episode_abort_key:
                    consecutive_aborted_episodes += 1
                else:
                    last_episode_abort_key = abort_key
                    consecutive_aborted_episodes = 1
                print(
                    f"⚠️ [Worker {worker_id}] 异常对局已回滚 {discarded_rows} 条未提交样本: "
                    f"{episode_abort_reason}"
                )
                try:
                    env._close_duel()
                except Exception:
                    pass
                if stop_worker_after_episode:
                    break
                if consecutive_aborted_episodes >= 3:
                    print(
                        f"💀 [Worker {worker_id}] 连续 3 局发生同类异常 "
                        f"({abort_key})，停止当前 Worker 防止日志和 CPU 空转。"
                    )
                    break
                time.sleep(min(1.0, 0.2 * (2 ** (consecutive_aborted_episodes - 1))))
                continue

            consecutive_aborted_episodes = 0
            last_episode_abort_key = None

            # --- 结算与 GAE ---
            if winner != -1 or episode_truncated:
                if ep_steps == 0:
                    consecutive_ai_fails += 1
                    if consecutive_ai_fails >= 3:
                        print(f"💀 [Worker {worker_id}] AI 连续 3 局无法行动，触发物理自毁防止死锁！可能卡组有问题: 训练方={d1_name}, 对手={d2_name}")
                        stop_worker_after_episode = True
                else:
                    consecutive_ai_fails = 0

                # 只处理主训练模型 (train_p_id) 的数据
                traj = game_buffer[train_p_id]
                trajectory_length = len(traj)
                rollout_cursor.validate_episode(trajectory_length)
                if traj:
                    try:
                        # 后验标签只在单局结束后构建，未来信息绝不会进入采样时观测
                        episode_aux_targets = build_auxiliary_targets(
                            [
                                item['transition_sequence_id']
                                for item in traj
                            ],
                            brain.transition_recorder.completed_snapshot(),
                            player_id=train_p_id,
                            turn_end_deltas=brain.transition_recorder.turn_end_deltas,
                            chain_end_deltas=brain.transition_recorder.chain_end_deltas,
                            winner=winner,
                            win_reason=win_reason,
                        )
                    except Exception as aux_error:
                        telemetry.end_episode(aborted=True)
                        if windbot_entry is not None and windbot_records:
                            windbot_records[-1].update(completed=False, aborted=True, win=False)
                        discarded_rows = (
                            rollout_cursor.write_pos
                            - rollout_cursor.episode_start_pos
                        )
                        rollout_cursor.rollback_episode()
                        game_buffer[0].clear()
                        game_buffer[1].clear()
                        print(
                            f"⚠️ [Worker {worker_id}] 辅助标签对齐失败，"
                            f"本局已回滚 {discarded_rows} 条样本: {aux_error}"
                        )
                        continue

                    episode_start = rollout_cursor.episode_start_pos
                    episode_end = episode_start + trajectory_length
                    for key, values in episode_aux_targets.items():
                        columns['aux'][key][episode_start:episode_end].copy_(
                            values
                        )

                    final_reward = 0.0
                    if episode_truncated:
                        stats['timeouts'] += 1
                        stats[f'truncated_{truncation_reason}'] += 1

                    if winner in (0, 1):
                        if winner == train_p_id:
                            if ai_is_broken[train_p_id]:
                                final_reward = -1.0
                            elif brain.turn <= 50:
                                final_reward = 1.0
                            else:
                                final_reward = 0.05
                        else:
                            final_reward = -1.0
                        if opening.arm != 'oracle':
                            deck_records.append({
                                'env': env_name,
                                'my_deck': d1_name if train_p_id == 0 else d2_name,
                                'opp_deck': d2_name if train_p_id == 0 else d1_name,
                                'is_first': train_p_id == 0,
                                'is_win': winner == train_p_id,
                                'opponent_type': opp_type,
                            })
                    elif winner != -1:
                        # 可信截断没有终局胜负，不伪造平局或额外奖励
                        stats['draws'] += 1
                    
                    total_t = perf_ledger['t_cpp_env'] + perf_ledger['t_encoder'] + perf_ledger['t_central'] + perf_ledger['t_local_opponent'] + perf_ledger['t_pass1_cpu'] + perf_ledger['t_rule_bot'] + perf_ledger['t_windbot']
                    safe_t = max(0.0001, total_t)
                    print(f"\n📊 [Worker {worker_id} 审计报告] 单局步数: {perf_ledger['steps']} | 交互总耗时: {total_t:.2f}s")
                    label = {'no_film': '关闭构筑 FiLM', 'normal': '常规预测', 'oracle': '真实对手开局构筑'}
                    arm_info = f' | 学习席: {label[opening.arm]}' if opening_slot is not None else ''
                    print(f"对手类型: {opp_type} | 胜负结果: {'截断' if episode_truncated else '胜' if winner == train_p_id else '负' if winner == opp_p_id else '平'} | 最终奖励: {final_reward:.2f}{arm_info}")
                    print(f"   ├── 🧱 [环境/底盘] C++执行与解包: {perf_ledger['t_cpp_env']:.2f}s ({perf_ledger['t_cpp_env']/safe_t*100:.1f}%)")
                    print(f"   ├── 📐 [表征/特征] Encoder 矩阵生成: {perf_ledger['t_encoder']:.2f}s ({perf_ledger['t_encoder']/safe_t*100:.1f}%)")
                    print(f"   ├── 📡 [多进程管道] 中央推理往返(含自对局双侧): {perf_ledger['t_central']:.2f}s ({perf_ledger['t_central']/safe_t*100:.1f}%)")
                    print(f"   ├── 💻 [本地推理] 历史对手CPU前向 : {perf_ledger['t_local_opponent']:.2f}s ({perf_ledger['t_local_opponent']/safe_t*100:.1f}%)")
                    print(f"   ├── 🤖 [外部对手] WindBot刷新与响应: {perf_ledger['t_windbot']:.2f}s ({perf_ledger['t_windbot']/safe_t*100:.1f}%)")
                    print(f"   ├── 👁️ [意图感知] Pass1 预查表耗时 : {perf_ledger['t_pass1_cpu']:.2f}s ({perf_ledger['t_pass1_cpu']/safe_t*100:.1f}%)")
                    print(f"   └── 🧠 [参谋部/规则] RuleBot 穷举打分: {perf_ledger['t_rule_bot']:.2f}s ({perf_ledger['t_rule_bot']/safe_t*100:.1f}%)")
                    if perf_ledger.get('onnx_full', 0):
                        print(f"   ♻️ [历史ONNX] 完整前向 {perf_ledger['onnx_full']} 次 | "
                              f"局面复用 {perf_ledger.get('onnx_reused', 0)} 次 | "
                              f"状态变化重算 {perf_ledger.get('onnx_changed', 0)} 次 | "
                              f"复用停用 {perf_ledger.get('onnx_disabled', 0)} 次")
                    if opp_type == 'windbot':
                        print(f"   ⏱️ [WindBot启动] 资源准备/进程/握手 {perf_ledger.get('t_windbot_start', 0):.3f}s | "
                              f"响应 {windbot_record.get('responses', 0)} 次（启动耗时独立于交互统计）")

                    ep_total_reward = sum(item.get('step_reward', 0.0) for item in traj) + final_reward
                    episode_rewards.append(ep_total_reward)
                    episode_lens.append(ep_steps)
                    
                    complete_rollout_advantages(traj, final_reward, gamma, gae_lambda,
                                                bootstrap_value if episode_truncated else 0.0)

                    for i, t_data in enumerate(traj):
                        idx = rollout_cursor.episode_start_pos + i
                        columns['action'][idx] = t_data['action']
                        columns['log_prob'][idx] = t_data['log_prob']
                        columns['return'][idx] = t_data['return']
                        columns['advantage'][idx] = t_data['advantage']

                game_buffer[0].clear()
                game_buffer[1].clear()
                if trajectory_length:
                    # 行号与提交游标共用，回滚和空局不登记对手牌表
                    opponent_decks.commit_episode(
                        episode_start, episode_end, train_p_id, opening_profiles[opp_p_id]
                    )
                rollout_cursor.commit_episode(trajectory_length)
                if trajectory_length:
                    record_opening_result(opening_stats, stats, arm=opening.arm, source=opp_type,
                                          seat=train_p_id, winner=winner, core_terminal=core_terminal_received)
                telemetry.end_episode(trajectory_length, truncated=episode_truncated)
                if windbot_entry is not None and windbot_records:
                    windbot_records[-1]['accepted_steps'] = trajectory_length

                if force_rule_episode and trajectory_length > 0:
                    forced_rule_games_remaining -= 1
                    print(
                        f"✅ [Worker {worker_id}] 强制 Rule 对局已提交，"
                        f"下一局恢复 {opp_config.get('type', 'self')} 对手。"
                    )

                if stop_worker_after_episode:
                    break

        if columns is not None:
            flush_chunk()
        return

    except Exception as e:
        exit_code = exit_code or 1
        # 打印具体的异常名称，MemoryError 不再隐形
        print(f"Worker {worker_id} Died: [{type(e).__name__}] {e}")
        import traceback
        traceback.print_exc()
        return
    
    finally:
        if windbot_opponent is not None:
            try:
                windbot_opponent.close()
            except Exception as cleanup_error:
                print(f'⚠️ [Worker {worker_id}] WindBot回收失败: {cleanup_error}')
        if windbot_runtime is not None:
            try:
                windbot_runtime.close()
            except Exception as cleanup_error:
                print(f'⚠️ [Worker {worker_id}] WindBot启动资源回收失败: {cleanup_error}')
        flushed_audit_path = flush_protocol_v3_audit(force=True)
        if flushed_audit_path is not None:
            print(f"🧪 [Worker {worker_id}] V3 观测审计已保存: {flushed_audit_path}")
        # =========================================================================
        # [内存安全清理] 显式释放所有大型张量，防止 Windows 内存泄漏
        # =========================================================================
        try:
            # 释放轨迹列及其视图
            columns = observation_buffer = None

            # 释放局内缓存
            if 'game_buffer' in dir() and game_buffer is not None:
                for k in list(game_buffer.keys()):
                    if game_buffer[k]:
                        game_buffer[k].clear()
                game_buffer.clear()
            
            # 释放历史推理会话与控制器
            ort_session_p1 = None
            if 'agent' in dir() and agent is not None:
                agent = None
            if 'opp_agent' in dir() and opp_agent is not None:
                opp_agent = None
            
        except Exception as cleanup_err:
            print(f"⚠️ [Worker {worker_id}] 内存清理时发生异常 (已忽略): {cleanup_err}")
        
        # 关闭 ZMQ 连接
        try:
            if socket is not None:
                socket.setsockopt(zmq.LINGER, 0)
                socket.close(linger=0)
            if context is not None:
                context.term()
        except Exception:
            pass
        
        if task_client is not None:
            task_client.close()
        # 此进程即将退出，显式关闭资源后交由系统回收地址空间
        opponent_cache.clear()
        telemetry.finish()
        if not exit_code:
            print(f"👋 Worker {worker_id} 采集结束，释放内存")
        os._exit(exit_code)
