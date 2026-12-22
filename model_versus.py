# ==================================================================================
#  Galatea Model Versus (Arena Mode) - Enhanced Logging
# ==================================================================================

import os
import random
import numpy as np
import torch
import struct
import traceback
from collections import deque
from dataclasses import dataclass, field
import torch.nn.functional as F

import rule_bot
from action_candidates import (
    DecisionVisits,
    MACRO_ACTION_MSGS,
    MODEL_CANDIDATE_PROPOSAL,
    MODEL_ACTION_MSGS,
    build_action_state_key,
    build_macro_action_pool,
)
from galatea_env import GalateaEnv
from gamestate import MessageParser, DuelState
from selection_protocol import project_selection_payload
from core_message_protocol import CORE_MESSAGE_PROTOCOL, is_empty_chain_prompt, decision_player_from_message, parse_hint
from ai_bot import AiBot
from feature_encoder import MAX_CARDS, MAX_ACTIONS
from data_types import ActionOperation
from checkpoint_utils import MODEL_PROTOCOL_VERSION
import deck_utils
from thought_logger import AIThoughtLogger, REPLAY_EVENT_MSGS
from core_trajectory import (
    CoreTrajectoryInterpreter, CoreTrajectoryWriter,
    DEFAULT_TRAJECTORY_ROOT, runtime_asset_identity, file_sha256, framework_version,
)
from protocol_v3_audit import (
    configure_protocol_v3_audit,
    flush_protocol_v3_audit,
)
from arena_benchmark import (
    build_benchmark_plan,
    ordered_core_decks,
    load_benchmark_plan,
    save_benchmark_plan,
    save_benchmark_result,
)


ARENA_LOOP_SOFT_BAN_THRESHOLD = 5
ARENA_LOOP_POLICY = 'leaf_first_v4'
ARENA_TYPE26_MIN_STEPS = 16
ARENA_POLICY_GREEDY = "greedy"
ARENA_POLICY_TRAINING = "training"
ARENA_POLICY_DEPLOYMENT = "deployment"
ARENA_POLICY_MODES = {
    ARENA_POLICY_GREEDY,
    ARENA_POLICY_TRAINING,
    ARENA_POLICY_DEPLOYMENT,
}
MIN_ARENA_TEMPERATURE = 0.05
MAX_ARENA_TEMPERATURE = 5.0


@dataclass
class _ArenaRetrySeat:
    """同一座位在当前可见场面已尝试的分支"""
    path: list = field(default_factory=list)
    cycles: dict = field(default_factory=dict)
    leaf_returns: dict = field(default_factory=dict)
    soft_bans: dict = field(default_factory=dict)
    current: tuple = ()


@dataclass
class _SelectionRun:
    """只在同席连续选卡期间累计同一可见菜单的实际回复"""
    player: int
    prompt: tuple
    accepted: int = 0
    menus: dict = field(default_factory=dict)
    pending: tuple = ()

    @staticmethod
    def reply(action):
        # Type26 用协议索引标识实体，完成或取消在候选首位时槽号与协议索引不同
        return action.operation_id, action.index

    def advance(self, engine_retry):
        # 下一次询问到达后才确认上一步，引擎拒绝不增加尝试次数
        if self.pending and not engine_retry:
            menu, reply = self.pending
            if reply[0] in (ActionOperation.FINISH, ActionOperation.CANCEL):
                self.accepted = 0
                self.menus.clear()
            else:
                counts = self.menus.setdefault(menu, {})
                counts[reply] = counts.get(reply, 0) + 1
                self.accepted += 1
        self.pending = ()

    def alternatives(self, menu, actions, selected, logits, threshold, hard, soft):
        if self.accepted + 1 < ARENA_TYPE26_MIN_STEPS:
            return []
        counts = self.menus.get(menu)
        reply = self.reply(actions[selected])
        # 同一回复此前已走过五次，本次必然也是该菜单至少第五次复访
        if (not counts or reply[0] not in (ActionOperation.SELECT, ActionOperation.UNSELECT)
                or counts.get(reply, 0) < threshold):
            return []
        # 仅实际触发时检查剩余选择，不给完成或取消额外优先级
        valid = (torch.isfinite(logits) & (logits > -64000.0)).nonzero().flatten().tolist()
        return [i for i in valid if i not in hard and i not in soft
                and self.reply(actions[i]) not in counts]


class ArenaBranchRetry:
    """相同场面闭合回退达到阈值后，先避开末端动作，再逐层尝试其他入口"""

    MAX_PATH = 256
    MAX_CYCLES = 1024

    def __init__(self, bans=None, retry_bans=None, threshold=ARENA_LOOP_SOFT_BAN_THRESHOLD, *, audit=False):
        self.bans = bans if bans is not None else {}
        self.retry_bans = retry_bans if retry_bans is not None else {}
        self.threshold = threshold
        self.visits = DecisionVisits()
        self._seats = {}
        self._selection = None
        # 常规路径在每次返回后折叠，额外保留近期实际回复用于核对两段完整选撤
        self._recent = deque(maxlen=64)
        self.audit = {str(side): dict(model_decisions=0, greedy_decisions=0, closed_returns=0,
            interventions=0, single_leaf_interventions=0, greedy_choices_changed=0, type26_changes=0,
            type26_cycle_interventions=0)
            for side in (0, 1)} if audit else {}

    @staticmethod
    def metadata():
        """标明部署防循环策略，旧基准结果仍保留原策略身份"""
        return {'loop_policy': ARENA_LOOP_POLICY, 'loop_repeat_threshold': ARENA_LOOP_SOFT_BAN_THRESHOLD}

    def _publish_bans(self, state_key, blocked):
        if not blocked:
            self.bans.pop(state_key, None)
            return
        indices = {index for index, token in enumerate(state_key.actions[:MAX_ACTIONS]) if token in blocked}
        if indices:
            self.bans[state_key] = indices
        else:
            self.bans.pop(state_key, None)

    def end_selection(self):
        """非模型回复也会中断连续选卡，保留原有的分席末端重试路径"""
        self._selection = None
        self._recent.clear()

    def observe_message(self, message):
        """允许本席进入选材的提示和同一选材提示的重发，其他中间事件中断连续路径"""
        if not self._recent or message[0] in (10, 11, 26):
            return
        previous = self._recent[-1][0]
        # 提示内容随行动席可见的询问上下文一起比较，不读取另一席的私有提示值
        if message[0] == 2 and len(message) == 7 and message[1] == 3 and message[2] == previous.player:
            if previous.msg_type in (10, 11):
                return
            # 同调等选材可能在每次点选后重发相同用途，换用途后即使再换回来也要重新累计
            hint = (2, *parse_hint(message[1:]))
            if any(item[:4] == hint for item in previous.prompt[0]):
                return
        self._recent.clear()

    def _repeated_selection_length(self, key, base):
        """仅识别选撤回到原选集、选材取消回到原主菜单这两类连续两遍的闭环"""
        if len(self._recent) < 4:
            return 0
        last = self._recent[-1]
        ending = ActionOperation.UNSELECT if key.msg_type == 26 else ActionOperation.CANCEL
        if last[0].msg_type != 26 or last[2] != ending:
            return 0
        steps = list(self._recent)
        for size in range(2, len(steps) // 2 + 1):
            # 逐项核对可见菜单、完整询问、操作和最终提交槽位
            if steps[-size][0] != key or steps[-size][1] != base:
                continue
            block = steps[-size:]
            if block != steps[-2 * size:-size]:
                continue
            materials = block if key.msg_type == 26 else block[1:-1]
            if all(k.msg_type == 26 and op in (ActionOperation.SELECT, ActionOperation.UNSELECT)
                   for k, _, op, _ in materials):
                return size
        return 0

    def enter(self, state_key, snapshot=None, *, payload=None, engine_retry=False):
        """只把被引擎接受后回到相同候选状态的路径记为闭合回退"""
        player = state_key.player
        changed = self.visits.enter(state_key)
        if changed:
            self._seats[player] = _ArenaRetrySeat()
            for old_key in tuple(self.bans):
                if old_key.player == player:
                    del self.bans[old_key]
        seat = self._seats[player]
        path = seat.path
        # 生产入口提供行动方所见的完整询问，宏池重排时仍能识别同一分支
        base = state_key.menu if payload is None else (state_key.msg_type, state_key.prompt, bytes(payload))
        if (changed or engine_retry or state_key.msg_type not in (10, 11, 26)
                or (self._recent and self._recent[-1][0].player != player)):
            self._recent.clear()
        if state_key.msg_type != 26:
            self._selection = None
        elif (changed or self._selection is None or self._selection.player != player
              or self._selection.prompt != state_key.prompt):
            self._selection = _SelectionRun(player, state_key.prompt)
        else:
            self._selection.advance(engine_retry)
        changes = []
        if engine_retry:
            # 引擎拒绝仍由原硬禁用处理，不能消耗部署软重试额度
            if path and path[-1]['base'] == base:
                path.pop()
        else:
            position = next((index for index, node in enumerate(path) if node['base'] == base), None)
            if position is not None:
                # 连续效果可以合法重复同一选择提示，只有取消/撤选证据或返回主菜单才计回退
                returned = base[0] in (10, 11) or any(node['backtrack'] for node in path[position:])
                signature = (path[position]['scope'], path[position]['token'])
                if signature not in seat.cycles and len(seat.cycles) >= self.MAX_CYCLES:
                    seat.cycles.clear()
                    seat.leaf_returns.clear()
                count = seat.cycles.get(signature, 0) + 1 if returned else 0
                if returned:
                    seat.cycles[signature] = count
                    if self.audit:
                        stats = self.audit[str(player)]
                        stats['closed_returns'] += 1
                        leaf = (path[-1]['scope'], path[-1]['token'])
                        leaf_counts = seat.leaf_returns.setdefault(signature, {})
                        leaf_counts[leaf] = leaf_counts.get(leaf, 0) + 1
                # 只对这一次闭合的路径提前处理，不降低其他入口和长选卡保护的门槛
                cycle_length = 0
                if 2 <= count < self.threshold and self.threshold == ARENA_LOOP_SOFT_BAN_THRESHOLD:
                    cycle_length = self._repeated_selection_length(state_key, base)
                if cycle_length or count >= self.threshold:
                    self._recent.clear()
                    if self.audit:
                        stats['interventions'] += 1
                        stats['type26_cycle_interventions'] += int(bool(cycle_length))
                        stats['single_leaf_interventions'] += int(leaf_counts[leaf] == 1)
                        del seat.leaf_returns[signature]
                    seat.cycles[signature] = 0
                    # 最深节点的当前候选耗尽后才向父入口传播，不修改首次正常取消
                    for depth in range(len(path) - 1, position - 1, -1):
                        node = path[depth]
                        banned = seat.soft_bans.setdefault(node['scope'], set())
                        banned.add(node['token'])
                        self.bans[node['key']] = {index for index, token in enumerate(node['tokens']) if token in banned}
                        changes.append({'msg_type': node['key'][0], 'action_index': node['action'],
                            'description': node['description'], 'depth': depth - position + 1, 'repeat_count': count})
                        if cycle_length:
                            changes[-1]['type26_cycle_length'] = cycle_length
                        hard = {node['tokens'][index] for index in self.retry_bans.get(node['key'], ())
                                if 0 <= index < len(node['tokens'])}
                        if node['available'] - banned - hard:
                            break
                del path[position:]
        if len(path) >= self.MAX_PATH:
            path.clear()
        scope = (base, tuple((node['base'], node['token']) for node in path))
        seat.current = (base, scope)
        self._publish_bans(state_key, seat.soft_bans.get(scope))
        return changes

    def select_and_record(self, state_key, snapshot, logits, *, policy_mode=ARENA_POLICY_GREEDY,
                          temperature=0.8, generator=None):
        """在同一次模型输出上完成普通选择和连续选卡保护，只记录最终提交项"""
        hard = self.retry_bans.get(state_key, ())
        soft = self.bans.get(state_key, ())
        selected, exhausted = select_arena_action_index(
            logits, hard, soft, loop_counts=self.visits.counts_for(state_key),
            policy_mode=policy_mode, temperature=temperature, generator=generator)
        if exhausted:
            self.release_current(state_key)
            soft = ()
        changed = False
        if self._selection is not None:
            menu = self._seats[state_key.player].current[0]
            fresh = self._selection.alternatives(
                menu, snapshot.valid_actions, selected, logits, self.threshold, hard, soft)
            if fresh:
                alternate, _ = select_arena_action_index(
                    logits[fresh], (), (), policy_mode=policy_mode, temperature=temperature, generator=generator)
                selected = fresh[alternate]
                changed = True
        self.record(state_key, snapshot, selected, logits, hard, policy_mode=policy_mode,
                    soft_exhausted=exhausted, selection_changed=changed)
        return selected, exhausted

    def record(self, state_key, snapshot, selected, logits, retry_bans=(), *, policy_mode=None,
               soft_exhausted=False, selection_changed=False):
        """记住实际可编码的候选与已提交动作，不建立模拟分支或恢复引擎"""
        count = min(len(snapshot.valid_actions), logits.numel())
        allowed = (torch.isfinite(logits[:count]) & (logits[:count] > -64000.0)).nonzero().flatten().tolist()
        seat = self._seats[state_key.player]
        base, scope = seat.current
        if state_key.msg_type in (10, 11, 26):
            self._recent.append((state_key, base, snapshot.valid_actions[selected].operation_id, selected))
        if self._selection is not None:
            self._selection.pending = (base, self._selection.reply(snapshot.valid_actions[selected]))
        if self.audit:
            stats = self.audit[str(state_key.player)]
            stats['model_decisions'] += 1
            stats['type26_changes'] += int(selection_changed)
            if policy_mode == ARENA_POLICY_GREEDY:
                stats['greedy_decisions'] += 1
                if self.bans.get(state_key) or soft_exhausted or selection_changed:
                    # 比较相同 logits 在只应用硬拒绝时的首选，不消耗随机数或再次运行网络
                    candidates = [i for i in allowed if i not in retry_bans]
                    first = candidates[int(logits[candidates].argmax().item())]
                    stats['greedy_choices_changed'] += int(selected != first)
        tokens = state_key.actions[:count]
        self.visits.record(state_key, selected)
        seat.path.append({'key': state_key, 'base': base, 'scope': scope, 'action': selected,
            'token': tokens[selected], 'tokens': tokens,
            'available': {tokens[index] for index in allowed if index not in retry_bans},
            'backtrack': snapshot.valid_actions[selected].operation_id in
                (ActionOperation.CANCEL, ActionOperation.UNSELECT, ActionOperation.NO),
            'description': snapshot.valid_actions[selected].desc_str})

    def release_current(self, state_key, snapshot=None):
        """所有可编码候选都已尝试时恢复软选择，硬拒绝仍由引擎Retry名单约束"""
        seat = self._seats[state_key.player]
        _, scope = seat.current
        seat.soft_bans.pop(scope, None)
        self.bans.pop(state_key, None)


def report_arena_branch_retry(changes):
    """只在实际调整分支时记录原因和目标，不为每次取消刷屏"""
    if changes:
        details = '; '.join(f"层{item['depth']} Msg={item['msg_type']} [{item['action_index']}] "
                            f"{item['description']}" for item in changes)
        length = changes[0].get('type26_cycle_length')
        reason = (f"连续两次重复相同的 Type26 回退路径（每次 {length} 步）" if length
                  else f"同场面闭合回退累计{changes[0]['repeat_count']}次")
        print(f"🔁 [Arena] {reason}，末端优先避开: {details}")


def resolve_arena_policy(policy_mode, temperature=0.8):
    """校验竞技场策略，并解析实际参与采样的温度"""
    normalized_mode = str(policy_mode or ARENA_POLICY_GREEDY).strip().lower()
    if normalized_mode not in ARENA_POLICY_MODES:
        raise ValueError(
            "policy_mode must be 'greedy', 'training' or 'deployment'"
        )
    if normalized_mode == ARENA_POLICY_GREEDY:
        return normalized_mode, None
    if normalized_mode == ARENA_POLICY_TRAINING:
        return normalized_mode, 1.0

    if isinstance(temperature, bool):
        raise ValueError("arena temperature must be a finite number")
    try:
        normalized_temperature = float(temperature)
    except (TypeError, ValueError) as error:
        raise ValueError("arena temperature must be a finite number") from error
    if (
        not np.isfinite(normalized_temperature)
        or not MIN_ARENA_TEMPERATURE
        <= normalized_temperature
        <= MAX_ARENA_TEMPERATURE
    ):
        raise ValueError(
            f"arena temperature must be within "
            f"{MIN_ARENA_TEMPERATURE}～{MAX_ARENA_TEMPERATURE}"
        )
    return normalized_mode, normalized_temperature


def select_arena_action_index(
    valid_logits,
    retry_bans,
    loop_bans,
    loop_counts=None,
    policy_mode=ARENA_POLICY_GREEDY,
    temperature=0.8,
    generator=None,
):
    """过滤硬/软禁用后，按指定竞技场策略选择一个合法动作"""
    if valid_logits.dim() != 1 or valid_logits.numel() == 0:
        raise RuntimeError("model produced no encodable actions")

    finite_mask = torch.isfinite(valid_logits)
    if not finite_mask.any():
        raise RuntimeError("model produced no finite action logits")

    # 网络内部使用极小值屏蔽 act_mask=False 的槽位；有效前缀不应全部落入该范围
    available_mask = finite_mask & (valid_logits > -64000.0)
    if not available_mask.any():
        raise RuntimeError("model or encoder masked every valid action")

    for action_index in retry_bans:
        if 0 <= action_index < available_mask.numel():
            available_mask[action_index] = False
    if not available_mask.any():
        raise RuntimeError("all model actions were rejected by engine retry")

    loop_filtered_mask = available_mask.clone()
    for action_index in loop_bans:
        if 0 <= action_index < loop_filtered_mask.numel():
            loop_filtered_mask[action_index] = False

    ignored_exhaustive_loop_bans = not loop_filtered_mask.any()
    if ignored_exhaustive_loop_bans:
        loop_filtered_mask = available_mask
        if loop_counts is not None:
            available_indices = torch.nonzero(
                available_mask,
                as_tuple=False,
            ).flatten().tolist()
            minimum_count = min(
                int(loop_counts.get(index, 0))
                for index in available_indices
            )
            for action_index in available_indices:
                if int(loop_counts.get(action_index, 0)) != minimum_count:
                    loop_filtered_mask[action_index] = False

    masked_logits = valid_logits.clone()
    masked_logits[~loop_filtered_mask] = -torch.inf
    resolved_mode, resolved_temperature = resolve_arena_policy(
        policy_mode,
        temperature,
    )
    if resolved_mode == ARENA_POLICY_GREEDY:
        selected_index = int(torch.argmax(masked_logits).item())
    else:
        probabilities = torch.softmax(
            masked_logits.float() / resolved_temperature,
            dim=0,
        )
        if not torch.isfinite(probabilities).all() or probabilities.sum() <= 0:
            raise RuntimeError("model produced an invalid sampling distribution")
        selected_index = int(
            torch.multinomial(
                probabilities,
                num_samples=1,
                generator=generator,
            ).item()
        )
    return selected_index, ignored_exhaustive_loop_bans


def describe_arena_loop_state(snapshot, msg_type, counts):
    """生成防循环软禁用耗尽时的候选与重复次数摘要"""
    details = []
    for index, action in enumerate(snapshot.valid_actions):
        description = action.desc_str or f"Type={action.action_type}"
        count = counts.get(index, 0)
        details.append(f"[{index}] {description}×{count}")
    return f"MsgType={msg_type} | " + "; ".join(details[:12])


def find_matching_action_index(snapshot, response, msg_type, msg_args, packer):
    """按真实 Core 响应反查 RuleBot 选择的普通候选索引"""
    expected = bytes(response) if isinstance(response, (bytes, bytearray)) else response
    for index, action in enumerate(snapshot.valid_actions):
        try:
            packed = packer._pack_response(action, msg_type=msg_type, msg_args=msg_args)
            actual = bytes(packed) if isinstance(packed, (bytes, bytearray)) else packed
            if actual == expected:
                return index
        except Exception:
            continue
    return None


class ModelArena:
    # 增加 config 参数
    def __init__(
        self,
        model_p0_path,
        model_p1_path=None,
        device='cpu',
        deck_dir="./decks",
        config=None,
        protocol_audit=False,
        p0_deck_source=deck_utils.ARENA_SOURCE_WEIGHTED,
        p1_deck_source=deck_utils.ARENA_SOURCE_SAME_RANGE,
        arena_mode="normal",
        benchmark_seed=20260906,
        benchmark_name="baseline",
        benchmark_plan=None,
        benchmark_root="./arena_benchmarks",
        policy_mode=ARENA_POLICY_GREEDY,
        temperature=0.8,
    ):
        """初始化普通竞技场或固定赛程基准模式"""
        self.deck_dir = deck_dir
        self.model_p0_path = model_p0_path
        self.model_p1_path = model_p1_path
        self.p0_deck_source = deck_utils.parse_arena_deck_source(
            p0_deck_source,
        )
        self.p1_deck_source = deck_utils.parse_arena_deck_source(
            p1_deck_source,
            allow_follow=True,
        )
        if arena_mode not in {"normal", "benchmark"}:
            raise ValueError("arena_mode must be 'normal' or 'benchmark'")
        self.arena_mode = arena_mode
        self.benchmark_seed = int(benchmark_seed)
        self.benchmark_name = str(benchmark_name or "baseline")
        self.benchmark_plan = benchmark_plan
        self.benchmark_root = benchmark_root
        self.policy_mode, self.policy_temperature = resolve_arena_policy(
            policy_mode,
            temperature,
        )
        self.last_duel_metadata = {}
        self.deck_catalog = deck_utils.discover_arena_deck_catalog(deck_dir)

        # 1. 先处理设备
        if device == 'auto' or device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # 2. 竞技场控制参数与模型架构分离；网络结构始终以检查点内置配置为准。
        self.arena_config = dict(config or {})
        self.thought_freq = self.arena_config.get('thought_freq', 0)
        self.record_trajectory = bool(self.arena_config.get('record_trajectory', False))
        self.record_evaluations = bool(self.arena_config.get('record_evaluations', False))
        self.trajectory_root = self.arena_config.get('trajectory_root', DEFAULT_TRAJECTORY_ROOT)
        self._trajectory_writer = None
        self._trajectory_assets = None
        
        # 4. 初始化记录器
        p0_name = os.path.basename(model_p0_path) if model_p0_path else "P0_AI"
        p1_name = os.path.basename(model_p1_path) if model_p1_path else "RuleBot"
        self.p0_name = p0_name
        self.p1_name = p1_name
        if protocol_audit:
            configure_protocol_v3_audit(
                source="arena",
                run_label=f"{os.path.splitext(p0_name)[0]}_vs_{os.path.splitext(p1_name)[0]}",
            )
        self.logger = AIThoughtLogger(player_name=p0_name, opponent_name=p1_name)
        
        # P0
        self.p0_bot = AiBot(device=self.device, initialize_network=False)
        self._require_model_loaded(self.p0_bot, model_p0_path, "P0", self.record_evaluations)
        self.p0_bot.net.eval()
        self.net_config = {
            'd_model': self.p0_bot.net.d_model,
            'n_heads': self.p0_bot.net.n_heads,
            'n_layers': self.p0_bot.net.n_layers,
            'vocab_size': self.p0_bot.net.vocab_size,
            'model_protocol_version': MODEL_PROTOCOL_VERSION,
            'protocol_schema_revision': self.p0_bot.net.protocol_schema_revision,
            'protocol_schema_hash': self.p0_bot.net.protocol_schema_hash,
            'card_vocab_hash': self.p0_bot.net.card_vocab_hash,
            'card_vocab_size': self.p0_bot.net.card_vocab_size,
            'card_vocab_card_count': self.p0_bot.net.card_vocab_card_count,
            'semantic_lookup_format_version': (
                self.p0_bot.net.semantic_lookup_format_version
            ),
            'semantic_lookup_hash': self.p0_bot.net.semantic_lookup_hash,
            'semantic_lookup_card_count': (
                self.p0_bot.net.semantic_lookup_card_count
            ),
        }
        print(f"⚙️ [Arena] P0 模型架构（检查点）: {self.net_config}")
        print(f"🤖 [AiBot] 成功加载模型权重: {model_p0_path}")

        # P1: 对手
        self.p1_bot = None
        if model_p1_path:
            self.p1_bot = AiBot(device=self.device, initialize_network=False)
            self._require_model_loaded(self.p1_bot, model_p1_path, "P1", self.record_evaluations)
            self.p1_bot.net.eval()
            print(f"🤖 [Opponent] 成功加载模型权重: {model_p1_path}")
        else:
            print(f"🤖 [Opponent] 使用 RuleBot (内置规则脚本)")

        # Model lineage, rather than the local BC epoch or a renamed filename,
        # identifies the model in new replays.
        self.p0_name = getattr(self.p0_bot, 'model_metadata', {}).get('display_name', p0_name)
        self.p1_name = (getattr(self.p1_bot, 'model_metadata', {}).get('display_name', p1_name)
                        if self.p1_bot is not None else p1_name)
        self.logger.player_name, self.logger.opponent_name = self.p0_name, self.p1_name

        self.env = GalateaEnv()
        if self.record_trajectory or self.record_evaluations:
            # 权重摘要每个竞技场实例仅计算一次，不重复读取每局检查点
            for bot, path in ((self.p0_bot, model_p0_path), (self.p1_bot, model_p1_path)):
                if bot is not None:
                    try:
                        bot.model_metadata['checkpoint_sha256'] = file_sha256(path)
                    except OSError as error:
                        print(f'⚠️ 检查点诊断摘要不可用：{error}')

    def _inference_metadata(self):
        """生成终端、基准结果与 WebUI 共用的竞技场策略元数据"""
        policy_mode = getattr(self, "policy_mode", ARENA_POLICY_GREEDY)
        policy_temperature = getattr(self, "policy_temperature", None)
        return {
            "policy_mode": policy_mode,
            "temperature": policy_temperature,
            "candidate_proposal": MODEL_CANDIDATE_PROPOSAL,
            **ArenaBranchRetry.metadata(),
        }

    def _inference_description(self):
        """生成便于人工核对的竞技场策略说明"""
        metadata = self._inference_metadata()
        if metadata["policy_mode"] == ARENA_POLICY_TRAINING:
            return "训练同分布采样 (T=1.0)"
        if metadata["policy_mode"] == ARENA_POLICY_DEPLOYMENT:
            return f"部署温度采样 (T={metadata['temperature']:g})"
        return "贪心决策 (Argmax)"

    @staticmethod
    def _require_model_loaded(bot, path, player_label, record_evaluations=False):
        """确保指定玩家模型成功加载，失败时立即终止初始化"""
        if not path:
            raise ValueError(f"{player_label} model path is required")
        if not bot.load_model(path, record_evaluations=record_evaluations):
            raise RuntimeError(f"{player_label} model failed to load: {path}")

    @staticmethod
    def _validate_action_indices(tensor_dict):
        """校验动作卡片索引，同时保留 MAX_CARDS 作为无目标哨兵"""
        indices = tensor_dict['act_card_idx']
        if torch.any(indices < 0) or torch.any(indices > MAX_CARDS):
            minimum = int(indices.min().item())
            maximum = int(indices.max().item())
            raise ValueError(
                f"act_card_idx outside [0, {MAX_CARDS}]: min={minimum}, max={maximum}"
            )

    @staticmethod
    def _describe_deck_pick(pick):
        """生成终端与基准结果共用的卡组来源摘要"""
        return {
            "range_kind": pick.range_kind,
            "range_name": pick.range_name,
            "pool_name": pick.pool_name,
            "deck_name": pick.deck_name,
        }

    def run_duel(
        self, game_idx=1, deck_pair=None, duel_seed=None, swap_model_seats=False, deal=None,
    ):
        """保持对局返回契约，并在中断时关闭可选流式记录器"""
        self._trajectory_writer = None
        try:
            return self._run_duel(game_idx, deck_pair, duel_seed, swap_model_seats, deal)
        finally:
            writer = self._trajectory_writer
            if writer is not None:
                writer.finish()
                self._trajectory_writer = None

    def _run_duel(
        self,
        game_idx=1,
        deck_pair=None,
        duel_seed=None,
        swap_model_seats=False,
        deal=None,
    ):
        """
        返回: (winner_index, reason_code, model_fallback_count)
        reason_code:
           0-4: 游戏规则胜利 (投降, 0LP, 0卡组等)
           -1: AI死锁 (Retry过多)
           -2: 超时 (Steps过多)
           -3: 初始化失败
           -4: 模型决策链失败
        """
        self.last_duel_metadata = {
            "game_index": int(game_idx),
            "duel_seed": duel_seed,
            "swap_model_seats": bool(swap_model_seats),
            "steps": 0,
        }

        def finish_result(winner, reason, fallback_count, steps=0, engine_winner=-1):
            """统一写回逐局元数据，同时保持原有三元返回契约"""
            self.last_duel_metadata.update({
                "winner": int(winner),
                "engine_winner": int(engine_winner),
                "reason": int(reason),
                "fallback_count": int(fallback_count),
                "steps": int(steps),
            })
            writer = self._trajectory_writer
            if writer is not None:
                writer.finish(winner=engine_winner, reason=reason,
                              core_terminal=engine_winner in (0, 1, 2) and reason >= 0)
                self.last_duel_metadata['trajectory_path'] = writer.path
            return int(winner), int(reason), int(fallback_count)

        try:
            logical_pair = deck_pair or deck_utils.select_arena_deck_pair(
                ydk_dir=self.deck_dir,
                p0_source=self.p0_deck_source,
                p1_source=self.p1_deck_source,
                catalog=self.deck_catalog,
            )
            self.last_duel_metadata["p0_deck"] = self._describe_deck_pick(
                logical_pair.p0
            )
            self.last_duel_metadata["p1_deck"] = self._describe_deck_pick(
                logical_pair.p1
            )

            if swap_model_seats:
                physical_picks = (logical_pair.p1, logical_pair.p0)
                physical_bots = (self.p1_bot, self.p0_bot)
                physical_names = (self.p1_name, self.p0_name)
            else:
                physical_picks = (logical_pair.p0, logical_pair.p1)
                physical_bots = (self.p0_bot, self.p1_bot)
                physical_names = (self.p0_name, self.p1_name)

            d1_pick, d2_pick = physical_picks
            d1, d2 = d1_pick.deck, d2_pick.deck
            if duel_seed is not None:
                random.seed(int(duel_seed))
            core_decks = (d1, d2)
            if deal is not None:
                logical_decks = {str(i): vars(pick.deck) for i, pick in enumerate((logical_pair.p0, logical_pair.p1))}
                ordered = ordered_core_decks(deal, logical_decks)
                core_decks = ordered[::-1] if swap_model_seats else ordered
            raw_data = self.env.reset(*core_decks, seed=duel_seed)
            if not raw_data:
                return finish_result(-1, -3, 0)

            brain = DuelState(d1.main, d1.extra, d2.main, d2.extra)
            self.logger.player_name = physical_names[0]
            self.logger.opponent_name = physical_names[1]
            self.logger.set_decklists(
                d1.main,
                d1.extra,
                d2.main,
                d2.extra,
                p0_name=d1_pick.deck_name,
                p1_name=d2_pick.deck_name,
            )
            interpreter = CoreTrajectoryInterpreter(brain)
            if self.logger.is_active and getattr(self, 'record_trajectory', False):
                try:
                    if self._trajectory_assets is None:
                        self._trajectory_assets = runtime_asset_identity(self.env)
                    header = {
                        'source': 'arena', 'visibility': 'omniscient_local_core',
                        'framework_version': framework_version(), 'assets': self._trajectory_assets,
                        'core_message_protocol': CORE_MESSAGE_PROTOCOL,
                        'reset': self.env.last_reset_metadata,
                        'decks': {str(p): {'main': list(deck.main), 'extra': list(deck.extra),
                                          'side': list(getattr(deck, 'side', []))}
                                  for p, deck in enumerate((d1, d2))},
                        'models': {str(p): dict(getattr(bot, 'model_metadata', {}))
                                   if bot is not None else {'kind': 'rule'}
                                   for p, bot in enumerate(physical_bots)},
                        'policy': self._inference_metadata(),
                        'swap_model_seats': bool(swap_model_seats),
                    }
                    self._trajectory_writer = CoreTrajectoryWriter(header, self.trajectory_root)
                    interpreter.writer = self._trajectory_writer
                except Exception as error:
                    print(f'⚠️ 规范轨迹不可用，正常对局继续：{error}')
            self.logger.set_recording_metadata({
                **self._inference_metadata(),
                'models': {str(p): dict(getattr(bot, 'model_metadata', {}))
                           if bot is not None else {'kind': 'rule'}
                           for p, bot in enumerate(physical_bots)},
                'trajectory_path': self._trajectory_writer.path if self._trajectory_writer else None,
            })
            msg_queue = interpreter.parse_chunk(raw_data)
        except Exception as error:
            print(f"\n❌ [Arena] 对局初始化失败: {error}")
            traceback.print_exc()
            return finish_result(-1, -3, 0)
        
        consecutive_retries = 0
        current_step_ignore_list = []
        last_decision_value = None
        last_decision_index = None
        last_interaction_msg = None
        current_macro_pool = None

        ai_fallback_count = 0

        last_model_state_key = None
        action_history = []

        # 合法死锁断路器
        retry_bans_for_state = {}
        loop_bans_for_state = {}
        branch_retry = ArenaBranchRetry(loop_bans_for_state, retry_bans_for_state, audit=deal is not None)
        if branch_retry.audit:
            self.last_duel_metadata['retry_audit'] = branch_retry.audit
        
        # 结果通知不进入决策链；Type 132 猜拳提示仍由 RuleBot 回复
        STATE_CHANGE_MSGS = {40, 41, 50, 53, 54, 55, 56, 60, 61, 62, 70, 90, 91, 92, 94}
        INTERACTION_MSGS = frozenset(MODEL_ACTION_MSGS) | {132}
        DECISION_MSGS = frozenset(MODEL_ACTION_MSGS) | {132}
        AI_MANAGED_MSGS = MODEL_ACTION_MSGS
        macro_rng = np.random.default_rng(
            int(duel_seed) if duel_seed is not None else game_idx
        )
        # 采样策略使用独立生成器；固定赛程下同一决斗种子可复现动作采样流
        policy_generator = None
        if self.policy_mode != ARENA_POLICY_GREEDY:
            policy_seed = (
                int(duel_seed)
                if duel_seed is not None
                else random.randrange(0, 2**63 - 1)
            )
            policy_generator = torch.Generator(device=self.device)
            policy_generator.manual_seed(policy_seed)
            self.last_duel_metadata["policy_seed"] = policy_seed

        steps = 0
        state_evaluator = None
        if self.logger.is_active and getattr(self, 'record_evaluations', False):
            from arena_evaluation import ArenaStateEvaluator
            state_evaluator = ArenaStateEvaluator(physical_bots, self._inference_metadata(),
                                                 (brain.p0_deck_profile, brain.p1_deck_profile))
            self.logger.recording_metadata['evaluation_sampling'] = 'recorded_frames'
            self.logger.recording_metadata['opponent_style_status'] = state_evaluator.style_status
        if self.logger.is_active:
            self.logger.recording_metadata.update({
                'policy_seed': self.last_duel_metadata.get('policy_seed'),
                'macro_seed': int(duel_seed) if duel_seed is not None else game_idx,
            })
        if interpreter.writer:
            interpreter.writer.write('runtime', policy={
                **self._inference_metadata(),
                'policy_seed': self.last_duel_metadata.get('policy_seed'),
                'macro_seed': int(duel_seed) if duel_seed is not None else game_idx,
            })
        # 增加步数上限到 5000，防止慢速卡组被误判
        while steps < 5000: 
            if not msg_queue:
                raw_data = self.env.step()
                if not raw_data: break
                msg_queue = interpreter.parse_chunk(raw_data)
                # 只要新来的数据包不是以 RETRY (1) 开头，说明上一回合的动作必定被引擎接受了！
                if msg_queue and msg_queue[0][0] != 1:
                    consecutive_retries = 0
                    current_step_ignore_list.clear()
                    current_macro_pool = None
                continue
            
            msg = msg_queue.pop(0)
            msg_type = msg[0]
            engine_retry = msg_type == 1
            interpreter.apply_message(msg)
            branch_retry.observe_message(msg)

            # 自动应答完整留痕，但不采样、不消耗决策预算、不分割学习事件
            if is_empty_chain_prompt(msg_type, msg[1:]):
                branch_retry.end_selection()
                self.env.send_action(-1)
                interpreter.record_automatic_response(msg[1:], msg[1])
                continue

            # 回放 V2 同时记录 Core 状态事件，避免只看到模型决策而看不到移动与结算。
            if self.logger.is_active and msg_type in REPLAY_EVENT_MSGS:
                event_snapshot = interpreter.snapshot()
                previous_frame_count = len(self.logger.thoughts)
                self.logger.log_core_event(
                    turn=brain.turn,
                    phase_id=brain.phase,
                    snapshot=event_snapshot,
                    msg_type=msg_type,
                    payload=msg[1:],
                )
                if state_evaluator is not None:
                    from arena_evaluation import record_frame_evaluations
                    record_frame_evaluations(
                        self.logger, state_evaluator, event_snapshot,
                        brain.transition_recorder.completed_event_count,
                        previous_frame_count=previous_frame_count,
                    )

            if msg_type in DECISION_MSGS:
                current_macro_pool = None
                last_interaction_msg = msg

            # 状态重置：如果发生局势变动，清空 Retry 计数和黑名单
            if msg_type in STATE_CHANGE_MSGS:
                consecutive_retries = 0
                current_step_ignore_list.clear()
                if msg_type in [40, 41]:
                    retry_bans_for_state.clear()
            elif msg_type in INTERACTION_MSGS:
                if consecutive_retries == 0:
                    current_step_ignore_list.clear()
            
            if msg_type == 5: # 胜利 MSG_WIN
                # msg格式通常是 [5, winner, reason]
                winner = msg[1:][0]
                reason = msg[1:][1] if len(msg[1:]) > 1 else 0

                # 🌟 修复 4：翻译底层的胜利原因代码
                r_map = {0: "投降 (Surrender)", 1: "LP 归零", 2: "卡组抽干 (Deck Out)", 3: "时间耗尽", 4: "特殊胜利"}
                reason_str = r_map.get(reason, f"未知代码({reason})")
                # 🚨 [黑匣子] 抓取异常胜利代码
                if reason not in [0, 1, 2, 3, 4]:
                    print(f"\n🚨 [黑匣子触发] 捕获异常 WIN_REASON: {reason} | 赢家: P{winner}")
                    print(f"   -> 崩溃前的最近 5 次底层动作记录: {action_history}")
                    print(f"   -> 原始封包 MSG 字节内容: {msg}")
                    # 如果有记录器，保留它以供事后尸检
                    if self.logger.is_active:
                        path = self.logger.save(winner, game_idx, core_terminal=True,
                            terminal_event_count=brain.transition_recorder.completed_event_count)
                        print(f"   -> 尸检报告已保存至: {path}")

                # [新增] 比赛结束，保存这局的日记
                elif self.logger.is_active:
                    # 将 reason_str 透传给记录器
                    saved_path = self.logger.save(winner, game_idx, reason_str, core_terminal=True,
                        terminal_event_count=brain.transition_recorder.completed_event_count)
                    print(f"\n🧠 [AI 读心] 第 {game_idx} 局的心声已保存至 {saved_path}")
                logical_winner = (
                    1 - winner if swap_model_seats and winner in (0, 1)
                    else winner
                )
                return finish_result(
                    logical_winner,
                    reason,
                    ai_fallback_count,
                    steps=steps,
                    engine_winner=winner,
                )

            # --- Retry 处理 ---
            if msg_type == 1:
                consecutive_retries += 1
                if last_decision_value is not None:
                    current_step_ignore_list.append(last_decision_value)

                if last_decision_index is not None and last_model_state_key is not None:
                    retry_bans_for_state.setdefault(last_model_state_key, set()).add(
                        last_decision_index
                    )

                # [犯罪现场记录仪] 如果连 RuleBot 都卡死了，立刻在终端打印尸检报告
                if consecutive_retries > 6:
                    print(f"\n   [🚨 深度追凶] 连续被引擎拒绝 {consecutive_retries} 次！")
                    print(f"      - 引擎正在追问的 MsgType: {last_interaction_msg[0] if last_interaction_msg else 'Unknown'}")
                    print(f"      - 刚被引擎拒绝的动作代码 (Raw Bytes/Int): {last_decision_value}")
                    print(f"      - 当前 RuleBot 忽略名单 (黑名单): {current_step_ignore_list}")
                    if brain.current_valid_actions:
                        print(f"      - 当前回合可用的合法选项: {[f'类型:{a.action_type}_索引:{a.index}' for a in brain.current_valid_actions]}")
                
                current_limit = 100 if (last_interaction_msg and last_interaction_msg[0] == 142) else 20
                if consecutive_retries > current_limit:
                    return finish_result(
                        -1,
                        -1,
                        ai_fallback_count,
                        steps=steps,
                    )
                
                # 时空回溯
                if last_interaction_msg is not None:
                    msg = last_interaction_msg
                    msg_type = msg[0]
                else:
                    continue

            # --- 决策 ---
            if msg_type in DECISION_MSGS:
                player_to_act = decision_player_from_message(msg_type, msg[1:])
                response_snapshot = None
                response_observation = None
                response_index = None
                evaluation = None
                active_bot = physical_bots[player_to_act]
                model_should_act = active_bot is not None and msg_type in AI_MANAGED_MSGS

                if model_should_act:
                    try:
                        snap = interpreter.snapshot(self.env)
                        player = snap.global_data.to_play

                        if msg_type in MACRO_ACTION_MSGS:
                            if current_macro_pool is None:
                                base_actions = list(brain.current_valid_actions)
                                base_tensor_dict = active_bot.encoder.encode(snap, player_id=player)
                                self._validate_action_indices(base_tensor_dict)
                                base_infer_dict = {
                                    key: value.to(self.device)
                                    for key, value in base_tensor_dict.items()
                                }
                                with torch.no_grad():
                                    base_logits, _, _ = active_bot.net(base_infer_dict)
                                    base_probabilities = F.softmax(
                                        base_logits.squeeze(0), dim=-1
                                    )

                                current_macro_pool = build_macro_action_pool(
                                    msg_type,
                                    msg[1:],
                                    brain,
                                    base_actions,
                                    base_probabilities,
                                    rng=macro_rng,
                                )
                                if not current_macro_pool:
                                    raise RuntimeError(
                                        f"no legal macro actions generated for message {msg_type}"
                                    )

                            brain.current_valid_actions = current_macro_pool
                            # Map raw macro locations to entity indices exactly as training does.
                            snap = interpreter.snapshot(self.env)

                        if not snap.valid_actions:
                            raise RuntimeError(f"model received no valid actions for message {msg_type}")

                        current_state_key = build_action_state_key(snap, msg_type)
                        report_arena_branch_retry(branch_retry.enter(current_state_key,
                            payload=project_selection_payload(msg_type, msg[1:], brain.selection_candidate_code),
                            engine_retry=engine_retry))
                        if current_state_key != last_model_state_key:
                            last_model_state_key = current_state_key
                            current_step_ignore_list.clear()
                            action_history.clear()

                        tensor_dict = active_bot.encoder.encode(snap, player_id=player)
                        self._validate_action_indices(tensor_dict)
                        infer_dict = {
                            key: value.to(self.device)
                            for key, value in tensor_dict.items()
                        }

                        with torch.no_grad():
                            evaluate = self.logger.is_active and getattr(self, 'record_evaluations', False)
                            if evaluate:
                                try:
                                    output = active_bot.net(infer_dict, return_evaluation=True)
                                except Exception as error:
                                    print(f'⚠️ 状态诊断不可用，改用原有推理路径：{error}')
                                    evaluate = False
                                    output = active_bot.net(infer_dict)
                            else:
                                output = active_bot.net(infer_dict)
                            logits = output[0]
                            valid_count = min(
                                len(snap.valid_actions), logits.shape[-1]
                            )
                            if valid_count == 0:
                                raise RuntimeError("model produced no encodable actions")
                            valid_logits = logits[0, :valid_count].clone()
                            sel_idx, ignored_loop_bans = branch_retry.select_and_record(
                                current_state_key, snap, valid_logits,
                                policy_mode=self.policy_mode,
                                temperature=(
                                    self.policy_temperature
                                    if self.policy_temperature is not None
                                    else 0.8
                                ),
                                generator=policy_generator,
                            )
                            if ignored_loop_bans:
                                fallback_action = snap.valid_actions[sel_idx]
                                fallback_description = (
                                    fallback_action.desc_str
                                    or f"Type={fallback_action.action_type}"
                                )
                                print(
                                    "⚠️ [Arena] 防循环软禁用已覆盖全部候选，"
                                    "本次改选重复次数最低的合法候选\n"
                                    f"   ↳ 本次选择: [{sel_idx}] {fallback_description}\n"
                                    f"   ↳ {describe_arena_loop_state(snap, msg_type, branch_retry.visits.counts_for(current_state_key))}"
                                )

                        if self.logger.is_active:
                            if evaluate:
                                try:
                                    evaluation = state_evaluator.serialize_prediction(
                                        player_to_act, brain.transition_recorder.next_sequence_id,
                                        output[1], output[2], output[3])
                                except Exception as error:
                                    print(f'⚠️ 状态预测记录跳过：{error}')
                            probs = F.softmax(logits.squeeze(0), dim=-1)
                            previous_frame_count = len(self.logger.thoughts)
                            self.logger.log_decision(
                                turn=brain.turn,
                                phase_id=brain.phase,
                                snapshot=snap,
                                probs=probs,
                                chosen_index=sel_idx,
                                player_id=player_to_act,
                                msg_type=msg_type,
                                agent_name=physical_names[player_to_act],
                                evaluation=evaluation,
                            )
                            if state_evaluator is not None:
                                from arena_evaluation import record_frame_evaluations
                                record_frame_evaluations(
                                    self.logger, state_evaluator, snap,
                                    brain.transition_recorder.next_sequence_id,
                                    previous_frame_count=previous_frame_count,
                                    existing={player_to_act: evaluation} if evaluation is not None else None,
                                    observations={player_to_act: tensor_dict},
                                    snapshot_source='decision_query',
                                )

                        chosen = snap.valid_actions[sel_idx]
                        response_snapshot, response_observation = snap, tensor_dict
                        response_index = sel_idx
                        last_decision_index = sel_idx
                        resp = active_bot._pack_response(
                            chosen,
                            msg_type=msg_type,
                            msg_args=msg[1:],
                        )
                        last_decision_value = resp
                        action_history.append((msg_type, sel_idx, resp))
                        action_history[:] = action_history[-5:]

                    except Exception as e:
                        ai_fallback_count += 1
                        print(f"\n❌ [Arena] 模型决策链失败，拒绝 RuleBot 代打: {e}")
                        traceback.print_exc()
                        if self.logger.is_active:
                            self.logger.save(-1, game_idx, f"模型决策链失败: {e}")
                        return finish_result(
                            -1,
                            -4,
                            ai_fallback_count,
                            steps=steps,
                        )
                else:
                    branch_retry.end_selection()
                    clean_ignore = []
                    for value in current_step_ignore_list:
                        clean_ignore.append(value)
                        if isinstance(value, bytes):
                            if len(value) >= 4:
                                clean_ignore.append(struct.unpack('<I', value[:4])[0])
                            elif len(value) >= 1:
                                clean_ignore.append(value[0])

                    rule_bot.sync_valid_actions(brain.current_valid_actions)
                    resp = rule_bot.get_rule_decision(
                        player_to_act,
                        msg_type,
                        msg,
                        brain,
                        clean_ignore,
                    )
                    last_decision_value = resp
                    if self.logger.is_active:
                        rule_snapshot = interpreter.snapshot(self.env)
                        rule_chosen_index = find_matching_action_index(
                            rule_snapshot,
                            resp,
                            msg_type,
                            msg[1:],
                            self.p0_bot,
                        )
                        previous_frame_count = len(self.logger.thoughts)
                        self.logger.log_external_decision(
                            turn=brain.turn,
                            phase_id=brain.phase,
                            snapshot=rule_snapshot,
                            msg_type=msg_type,
                            response=resp,
                            player_id=player_to_act,
                            agent_name=physical_names[player_to_act],
                            chosen_index=rule_chosen_index,
                        )
                        if state_evaluator is not None:
                            from arena_evaluation import record_frame_evaluations
                            record_frame_evaluations(
                                self.logger, state_evaluator, rule_snapshot,
                                brain.transition_recorder.next_sequence_id,
                                previous_frame_count=previous_frame_count,
                                snapshot_source='decision_query',
                            )
                        response_snapshot = rule_snapshot
                        response_index = rule_chosen_index
                        if interpreter.writer and not interpreter.writer.stopped:
                            # 仅录像轨迹需要规则局的观测摘要，不改规则决策流程
                            try:
                                response_observation = self.p0_bot.encoder.encode(
                                    rule_snapshot, player_id=player_to_act)
                            except Exception as error:
                                interpreter.writer.flag(f'rule_observation_failed: {error}')

                if interpreter.writer and response_snapshot is not None:
                    # 对手真实开局只用于录像评分，规范轨迹保留行动方当时可计算的预测
                    trajectory_evaluation = evaluation
                    if evaluation is not None and 'opponent_style_mse' in evaluation:
                        trajectory_evaluation = evaluation.copy()
                        del trajectory_evaluation['opponent_style_mse']
                    interpreter.record_response(
                        response_snapshot, resp, msg_type, msg[1:], player_to_act,
                        chosen_index=response_index, observation=response_observation,
                        evaluation=trajectory_evaluation, source='model' if model_should_act else 'rule',
                    )
                    if msg_queue:
                        interpreter.writer.flag('messages_discarded_after_response')
                self.env.send_action(resp)
                brain.begin_transition_event(
                    player_to_act,
                    msg_type,
                    resp,
                )
                msg_queue = []
                steps += 1
        
        # [防漏电] 如果因为超时或死锁非正常退出，强制关闭录像机
        if self.logger.is_active:
            self.logger.save(-1, game_idx, "超时强制截断/死锁熔断")
        
        return finish_result(
            -1,
            -2,
            ai_fallback_count,
            steps=steps,
        ) # 超时

    @staticmethod
    def _resolve_reason(reason):
        """把引擎与竞技场异常代码转换为稳定的统计标签"""
        reason_map = {
            0: ("Surrender", "Surrender", False),
            1: ("LP -> 0", "LP_0", False),
            2: ("Deck -> 0", "Deck_0", False),
            3: ("Time Limit", "TimeLimit", False),
            -1: ("❌ AI Deadlock", "Deadlock", True),
            -2: ("⌛ Steps Limit", "StepsOut", True),
            -3: ("⚠️ Init Fail", "InitFail", True),
            -4: ("❌ Model Decision Error", "ModelError", True),
        }
        if reason in reason_map:
            return reason_map[reason]
        label = f"Special({reason})"
        return label, label, False

    def _prepare_benchmark(self, n_games):
        """创建或加载固定竞技场赛程，并返回计划、卡组与文件位置"""
        if self.benchmark_plan:
            plan, pairs = load_benchmark_plan(
                self.benchmark_plan,
                self.deck_dir,
                catalog=self.deck_catalog,
            )
            plan_path = os.path.realpath(self.benchmark_plan)
            return plan, pairs, plan_path

        plan, pairs = build_benchmark_plan(
            deck_dir=self.deck_dir,
            p0_source=self.p0_deck_source,
            p1_source=self.p1_deck_source,
            n_games=n_games,
            seed=self.benchmark_seed,
            name=self.benchmark_name,
            catalog=self.deck_catalog,
        )
        plan_path = save_benchmark_plan(plan, root=self.benchmark_root)
        return plan, pairs, plan_path

    def run_tournament(self, n_games=10):
        """运行普通随机竞技，或执行可复现且交替先后手的固定基准"""
        n_games = int(n_games)
        if (
            not (self.arena_mode == "benchmark" and self.benchmark_plan)
            and not 1 <= n_games <= 100000
        ):
            raise ValueError("竞技场对局数必须位于 1～100000")

        benchmark_plan = None
        benchmark_pairs = None
        benchmark_plan_path = None
        benchmark_games = []
        if self.arena_mode == "benchmark":
            benchmark_plan, benchmark_pairs, benchmark_plan_path = (
                self._prepare_benchmark(n_games)
            )
            n_games = len(benchmark_pairs)
            print(
                f"🧪 基准计划: {benchmark_plan_path} | "
                f"种子: {benchmark_plan.get('selection_seed')} | "
                f"交替 P0/P1 物理座位"
            )
        else:
            print(
                "🎴 普通选池: "
                f"P0={deck_utils.format_arena_deck_source(self.p0_deck_source)} | "
                f"P1={deck_utils.format_arena_deck_source(self.p1_deck_source)}"
            )

        print(f"🎛️ 决策策略: {self._inference_description()}")

        print(f"🚀 开始 {n_games} 场对决...")
        p0_wins = 0
        p1_wins = 0
        draws = 0
        
        # [新增] 统计 AI 掉线/回退次数
        total_ai_fallbacks = 0

        # 统计详细原因
        reasons = {
            'Surrender': 0, 
            'LP_0': 0, 
            'Deck_0': 0, 
            'TimeLimit': 0,
            'Deadlock': 0,
            'StepsOut': 0,
            'InitFail': 0,
            'ModelError': 0,
        }
        
        for i in range(n_games):
            # [新增] 如果开启了记录，并且到达了指定的间隔局数，唤醒 Logger
            if self.thought_freq > 0 and (i + 1) % self.thought_freq == 0:
                self.logger.start_recording()

            if benchmark_plan is not None:
                schedule = benchmark_plan["games"][i]
                w, r, fallback_cnt = self.run_duel(
                    game_idx=i + 1,
                    deck_pair=benchmark_pairs[i],
                    duel_seed=schedule["duel_seed"],
                    swap_model_seats=schedule["swap_model_seats"],
                    **({'deal': benchmark_plan['deals'][schedule['deal_index']]}
                       if benchmark_plan.get('benchmark_plan_schema_version') == 2 else {}),
                )
            else:
                schedule = None
                w, r, fallback_cnt = self.run_duel(game_idx=i + 1)

            # 初始化阶段若未产生任何帧，也必须关闭本局录像状态，避免串入下一局。
            if self.logger.is_active:
                self.logger.save(-1, i + 1, "对局未产生可保存的回放帧")

            total_ai_fallbacks += fallback_cnt
            
            reason_str, reason_key, is_abnormal = self._resolve_reason(r)
            reasons[reason_key] = reasons.get(reason_key, 0) + 1
            
            if w == 0: p0_wins += 1
            elif w == 1: p1_wins += 1
            else: draws += 1

            if schedule is not None:
                game_result = dict(schedule)
                if 'retry_audit' in self.last_duel_metadata:
                    game_result['retry_audit'] = self.last_duel_metadata['retry_audit']
                game_result.update({
                    "winner": int(w),
                    "engine_winner": int(
                        self.last_duel_metadata.get("engine_winner", -1)
                    ),
                    "reason": int(r),
                    "reason_label": reason_key,
                    "abnormal": bool(is_abnormal),
                    "fallback_count": int(fallback_cnt),
                    "steps": int(self.last_duel_metadata.get("steps", 0)),
                })
                benchmark_games.append(game_result)
            
            # 删除了冗余的双重打印逻辑，只保留带 Fallback 信息的最完美输出格式
            score_str = f"Score: {p0_wins}-{p1_wins}"
            fallback_info = f" | ⚠️ AI Fallbacks: {fallback_cnt}" if fallback_cnt > 0 else ""
            
            if is_abnormal:
                print(f"⚠️ Game {i+1}: Aborted ({reason_str}) | {score_str}{fallback_info}")
            else:
                # 正常局使用 \r 覆盖打印，保持控制台整洁
                print(f"   Game {i+1}: Winner P{w} ({reason_str}) | {score_str}{fallback_info}", end="\r")
        
        print(f"\n\n🏆 最终比分: {self.p0_name}(P0) {p0_wins} : {p1_wins} {self.p1_name}(P1)")
        print("📊 胜负原因统计:")
        for k, v in reasons.items():
            if v > 0: print(f"   - {k}: {v}")
        if total_ai_fallbacks:
            print(f"⚠️ 模型决策回退总数: {total_ai_fallbacks}")

        benchmark_result_path = None
        if benchmark_plan is not None:
            benchmark_result_path = save_benchmark_result(
                plan=benchmark_plan,
                plan_path=benchmark_plan_path,
                p0_model_path=self.model_p0_path,
                p1_model_path=self.model_p1_path,
                games=benchmark_games,
                root=self.benchmark_root,
                inference=self._inference_metadata(),
            )
            print(f"📈 竞技场基准结果已保存: {benchmark_result_path}")
        audit_path = flush_protocol_v3_audit(force=True)
        if audit_path is not None:
            print(f"🧪 V3 观测审计已保存: {audit_path}")
        return {
            "p0_wins": p0_wins,
            "p1_wins": p1_wins,
            "draws_or_aborts": draws,
            "reasons": reasons,
            "model_fallbacks": total_ai_fallbacks,
            "benchmark_plan": (
                str(benchmark_plan_path) if benchmark_plan_path else None
            ),
            "benchmark_result": (
                str(benchmark_result_path) if benchmark_result_path else None
            ),
        }
