"""维护决策之间的公开状态转移事件，并执行生命周期与可见性校验"""

from collections import deque
from dataclasses import dataclass, replace
from itertools import count
from typing import Iterable, Optional

from data_types import (
    ACTION_TARGET_SLOTS,
    ActionOperation,
    GameAction,
    StateTransitionEvent,
    SummonMethod,
    TRANSITION_EVENT_HISTORY_SIZE,
    TRANSITION_ZONE_COUNT,
    TransitionBoundary,
    TransitionResultFlag,
)
from game_constants import Zone
from core_message_protocol import (
    confirm_visibility_mask, hint_visibility_mask, parse_card_hint, parse_confirm_cards, parse_hint,
)
from selection_protocol import PRIVATE_CARD_SELECTION_MSGS, selection_target_order


TRANSITION_EVENT_FORMAT_VERSION = 2
MAX_PUBLIC_NOTIFICATIONS = 8
MAX_RECORDED_MESSAGE_TYPES = 32
ALL_PLAYERS_VISIBILITY_MASK = 0b11
TRANSITION_MESSAGE_GROUP_NAMES = (
    "turn_phase",
    "move_position",
    "field_control",
    "summon",
    "chain",
    "target_equip",
    "draw",
    "life_points",
    "counter",
    "battle",
    "public_notifications",
)
TRANSITION_MESSAGE_GROUP_COUNT = len(TRANSITION_MESSAGE_GROUP_NAMES)
TRANSITION_ZONE_ORDER = (
    Zone.DECK,
    Zone.HAND,
    Zone.MZONE,
    Zone.SZONE,
    Zone.GRAVE,
    Zone.REMOVED,
    Zone.EXTRA,
    Zone.OVERLAY,
)
TRANSITION_ZONE_NAMES = (
    "deck",
    "hand",
    "monster",
    "spell_trap",
    "grave",
    "removed",
    "extra",
    "overlay",
)

_PUBLIC_INTENT_OPERATIONS = {
    int(ActionOperation.NORMAL_SUMMON),
    int(ActionOperation.TRIBUTE_SUMMON),
    int(ActionOperation.SPECIAL_SUMMON),
    int(ActionOperation.CHANGE_POSITION),
    int(ActionOperation.MONSTER_SET),
    int(ActionOperation.SPELL_TRAP_SET),
    int(ActionOperation.ACTIVATE),
    int(ActionOperation.CHAIN),
    int(ActionOperation.PHASE),
    int(ActionOperation.DIRECT_ATTACK),
    int(ActionOperation.ATTACK),
}
_PUBLIC_SOURCE_MESSAGES = {60, 62, 64, 70}
_PUBLIC_EVENT_MESSAGES = {
    40, 41, 50, 53, 54, 55, 56,
    60, 61, 62, 63, 64, 65,
    70, 71, 72, 73, 74, 75, 76,
    83, 90, 91, 92, 93, 94, 95, 96, 97,
    100, 101, 102, 110, 111, 112, 113, 114,
    120, 160, 165,
}
_TRANSITION_MESSAGE_GROUPS = (
    {40, 41},
    {50, 53, 54, 55},
    {56},
    {60, 61, 62, 63, 64, 65},
    {70, 71, 72, 73, 74, 75, 76},
    {83, 93, 95, 96, 97},
    {90},
    {91, 92, 94, 100},
    {101, 102},
    {110, 111, 112, 113, 114},
    {120, 160, 165},
)


# 每个消息可以属于多个类别，按原类别顺序预先合并位标志
_MESSAGE_GROUP_BITS = {}
for _bit, _group in enumerate(_TRANSITION_MESSAGE_GROUPS):
    for _message in _group:
        _MESSAGE_GROUP_BITS[_message] = _MESSAGE_GROUP_BITS.get(_message, 0) | (1 << _bit)


@dataclass(frozen=True)
class TransitionStateDigest:
    """保存事件边界所需的轻量状态摘要"""

    lp_p0: int
    lp_p1: int
    zone_counts: tuple
    chain_depth: int

    def resource_delta_from(self, start):
        """以同一动作的起点计算本席与对席的公开资源变化"""
        zones = tuple(
            int(after) - int(before)
            for before, after in zip(start.zone_counts, self.zone_counts)
        )
        return int(self.lp_p0) - int(start.lp_p0), int(self.lp_p1) - int(start.lp_p1), zones


@dataclass
class _PendingTransition:
    sequence_id: int
    actor: int
    turn_count: int
    phase_id: int
    prompt_type: int
    operation_id: int
    summon_method_id: int
    source_code: int
    source_location_raw: int
    effect_slot: int
    target_locations: tuple
    target_codes: tuple
    target_count: int
    event_visibility_mask: int
    intent_visibility_mask: int
    source_visibility_mask: int
    target_visibility_mask: int
    start_digest: TransitionStateDigest
    result_flags: int
    message_types: list
    message_count: int
    max_chain_depth: int
    boundary: Optional[int] = None
    public_notifications: list = None
    processing_chain: int = 0
    extra_reset_start: Optional[int] = None

    def insert_reset_location(self, raw, subtype, value):
        """同批撤销按额外区序号插入，只移动位置，保留每个通知槽的消息偏移"""
        start = self.extra_reset_start
        notices = self.public_notifications
        if subtype != 7 or (raw >> 8) & 0xFF != Zone.EXTRA:
            self.extra_reset_start = None
            return raw
        if start == len(notices):
            return raw
        # 只允许序号字节不同，控制者、区域、表示形式和描述值都要相同
        first = notices[start]
        if (first[2] ^ raw) & 0xFF00FFFF or first[6] != value:
            self.extra_reset_start = None
            return raw
        # 满八槽后仍要比较后来撤销的位置，保证先整理再截断，重复撤销仍逐次计数
        for slot in range(start, len(notices)):
            item = notices[slot]
            if raw < item[2]:
                notices[slot] = (*item[:2], raw, *item[3:])
                raw = item[2]
        return raw


class TransitionEventRecorder:
    """按席保留各自最近 16 条可见的已完成转移"""

    # 进程内各记录器共用编号，深拷贝保留原值，新局或重载分配新值
    _scopes = count()

    def __init__(self, retain_completed_events=False):
        # 两席共享不可变事件，按完成顺序保存两个窗口的并集
        self._history = {}
        self.history_scope = next(self._scopes)
        self._visible_ids = (deque(), deque())
        # 完整列表仅在单局结束时构建后验辅助标签
        self._completed_events = [] if retain_completed_events else None
        self.turn_end_deltas = {}
        self.chain_end_deltas = {}
        self._pending = None
        self._next_sequence_id = 0

    @property
    def has_pending(self):
        return self._pending is not None

    @property
    def has_pending_boundary(self):
        return self._pending is not None and self._pending.boundary is not None

    def _clear_history(self):
        self._history.clear()
        self.history_scope = next(self._scopes)
        for window in self._visible_ids:
            window.clear()

    def reset(self):
        """清空单局事件与未完成转移"""
        self._clear_history()
        if self._completed_events is not None:
            self._completed_events.clear()
        self.turn_end_deltas.clear()
        self.chain_end_deltas.clear()
        self._pending = None
        self._next_sequence_id = 0

    @property
    def next_sequence_id(self):
        """读取下一次动作转移编号，不保留额外历史"""
        return self._next_sequence_id

    @property
    def completed_event_count(self):
        """读取本局已完成的转移数量，供终局后验对照使用"""
        return self._next_sequence_id - int(self._pending is not None)

    def begin(
        self,
        *,
        actor,
        turn_count,
        phase_id,
        prompt_type,
        action,
        start_digest,
        source_visibility_mask,
        target_visibility_mask,
    ):
        """在动作已成功提交给 Core 后开启一个转移事件"""
        if self._pending is not None:
            raise RuntimeError("previous transition event has not reached a boundary")
        if actor not in (0, 1):
            raise ValueError(f"transition actor must be 0 or 1, got {actor}")

        action = action or GameAction(action_type=0, index=-1)
        operation_id = int(getattr(action, "operation_id", ActionOperation.DEFAULT))
        summon_method_id = int(
            getattr(action, "summon_method_id", SummonMethod.NONE)
        )
        actor_mask = 1 << actor
        if prompt_type in PRIVATE_CARD_SELECTION_MSGS:
            # 私发的点选结果只交给响应者，后续双方可见的公告独立进入事件和场面
            source_visibility_mask = target_visibility_mask = actor_mask
        elif prompt_type == 23 and operation_id == ActionOperation.MACRO_SELECT:
            # 凑数没有独立发动源，整理后的首张素材只能按整组的可见范围展示
            source_visibility_mask = target_visibility_mask
        intent_visibility = (
            ALL_PLAYERS_VISIBILITY_MASK
            if operation_id in _PUBLIC_INTENT_OPERATIONS
            else actor_mask
        )
        # Type26 撤选的焦点只标识被撤的卡，不能用它补写撤选后的集合或剩余卡的身份
        unselect = prompt_type == 26 and operation_id == ActionOperation.UNSELECT
        target_locations = tuple(
            int(value)
            for value in (getattr(action, "macro_target_locations", None) or ())
        )
        if not target_locations and not unselect:
            location = int(getattr(action, "target_location_raw", -1))
            if location >= 0:
                target_locations = (location,)
        target_codes = tuple(
            int(value) & 0x7FFFFFFF
            for value in (getattr(action, "macro_target_codes", None) or ())
        )
        if not target_codes and target_locations and not unselect:
            action_code = int(getattr(action, "code", 0)) & 0x7FFFFFFF
            target_codes = (action_code,) if action_code else ()
        target_count = max(len(target_locations), len(target_codes))
        source_location = int(getattr(action, "target_location_raw", -1))
        # 先按行动席可见信息整理完整集合，再截取历史槽，保留每张卡的原始位置
        order = selection_target_order(
            prompt_type, target_locations, target_codes,
            mandatory=action.prompt_value, values=action.macro_target_values or (),
        )
        if order is not None:
            target_locations = tuple(target_locations[i] for i in order)
            target_codes = tuple(target_codes[i] if i < len(target_codes) else 0 for i in order)
            # 选卡宏的来源是首目标，逐项撤选的来源则可能已不在结果集合里
            if prompt_type in (15, 20, 23) and operation_id == ActionOperation.MACRO_SELECT:
                source_location = target_locations[0]
        # 保留正常事件既有占位布局，只补齐缺失身份的一侧，避免改变旧输入掩码
        target_width = min(target_count * 2, ACTION_TARGET_SLOTS)
        target_locations = (
            target_locations + (-1,) * target_width
        )[:target_width]
        target_codes = (
            target_codes + (0,) * target_width
        )[:target_width]

        result_flags = TransitionResultFlag.NONE
        if operation_id == int(ActionOperation.CANCEL):
            result_flags |= TransitionResultFlag.CANCELLED
        elif operation_id == int(ActionOperation.NO):
            result_flags |= TransitionResultFlag.DECLINED
        elif operation_id == int(ActionOperation.FINISH):
            result_flags |= TransitionResultFlag.SELECTION_FINISHED

        sequence_id = self._next_sequence_id
        self._pending = _PendingTransition(
            sequence_id=sequence_id,
            actor=int(actor),
            turn_count=int(turn_count),
            phase_id=int(phase_id),
            prompt_type=int(prompt_type),
            operation_id=operation_id,
            summon_method_id=summon_method_id,
            source_code=int(getattr(action, "code", 0)) & 0x7FFFFFFF,
            source_location_raw=source_location,
            effect_slot=int(getattr(action, "effect_slot", -1)),
            target_locations=target_locations,
            target_codes=target_codes,
            target_count=target_count,
            event_visibility_mask=int(intent_visibility),
            intent_visibility_mask=int(intent_visibility),
            source_visibility_mask=int(source_visibility_mask | actor_mask),
            target_visibility_mask=int(target_visibility_mask | actor_mask),
            start_digest=start_digest,
            result_flags=int(result_flags),
            message_types=[],
            message_count=0,
            max_chain_depth=int(start_digest.chain_depth),
            public_notifications=[],
        )
        self._next_sequence_id += 1
        return sequence_id

    def observe_message(self, msg_type, payload, current_chain_depth):
        """吸收动作之后、下一决策之前的 Core 消息标签"""
        pending = self._pending
        if pending is None or pending.boundary is not None:
            return
        msg_type = int(msg_type)
        if msg_type not in _PUBLIC_EVENT_MESSAGES:
            # 洗牌等公开操作也会中断同批撤销，不能让私发提示改变另一席的排序
            if pending.extra_reset_start is not None:
                if msg_type == 2 and hint_visibility_mask(*parse_hint(payload)[:2]) != ALL_PLAYERS_VISIBILITY_MASK:
                    return
                if msg_type == 31 and confirm_visibility_mask(parse_confirm_cards(payload)) != ALL_PLAYERS_VISIBILITY_MASK:
                    return
                pending.extra_reset_start = None
            return
        if msg_type == 160:
            raw_hint, hint_subtype, hint_value, has_host = parse_card_hint(payload)
            if not has_host:
                # 初始化阶段的空位置提示没有玩家可见宿主，不占历史通知槽
                return
            if pending.extra_reset_start is not None:
                raw_hint = pending.insert_reset_location(raw_hint, hint_subtype, hint_value)
        else:
            # 仅处理紧随连锁结束的第一组公开撤销，不跨越其他事件或决策
            pending.extra_reset_start = len(pending.public_notifications) if msg_type == 74 else None
        pending.event_visibility_mask = ALL_PLAYERS_VISIBILITY_MASK
        pending.message_count += 1
        if msg_type not in pending.message_types:
            if len(pending.message_types) < MAX_RECORDED_MESSAGE_TYPES:
                pending.message_types.append(msg_type)
            else:
                pending.result_flags |= int(TransitionResultFlag.MESSAGE_OVERFLOW)
        pending.max_chain_depth = max(
            pending.max_chain_depth,
            int(current_chain_depth),
        )
        if msg_type == 72 and payload:
            pending.processing_chain = int(payload[0])
        elif msg_type == 74:
            pending.processing_chain = 0
        if msg_type in (120, 160, 165):
            code, raw, subtype, value = 0, -1, 0, 0
            if msg_type == 120:
                raw = int.from_bytes(payload[:4], 'little')
                code = int.from_bytes(payload[4:8], 'little') & 0x7FFFFFFF
                pending.result_flags |= int(TransitionResultFlag.MISSED_TIMING)
            elif msg_type == 160:
                raw, subtype, value = raw_hint, hint_subtype, hint_value
            else:
                raw, subtype, value = payload[0], payload[1], int.from_bytes(payload[2:6], 'little')
            if len(pending.public_notifications) < MAX_PUBLIC_NOTIFICATIONS:
                pending.public_notifications.append((msg_type, code, raw, pending.processing_chain, pending.message_count, subtype, value))
            else:
                pending.result_flags |= int(TransitionResultFlag.MESSAGE_OVERFLOW)
        if msg_type == 75:
            pending.result_flags |= int(TransitionResultFlag.CHAIN_NEGATED)
        elif msg_type == 76:
            pending.result_flags |= int(TransitionResultFlag.CHAIN_DISABLED)

        # 召唤与连锁消息会公开来源卡；只在编号确实匹配时提升可见性
        if (msg_type in _PUBLIC_SOURCE_MESSAGES and len(payload) >= 4
                and pending.prompt_type not in PRIVATE_CARD_SELECTION_MSGS
                and pending.prompt_type != 23):
            revealed_code = int.from_bytes(payload[:4], "little") & 0x7FFFFFFF
            if revealed_code and (
                pending.source_code == 0 or pending.source_code == revealed_code
            ):
                pending.source_code = revealed_code
                pending.source_visibility_mask = ALL_PLAYERS_VISIBILITY_MASK

    def mark_boundary(self, boundary):
        """登记下一决策、重试或终局边界，等待状态查询校准后结算"""
        if self._pending is None:
            return
        boundary = int(boundary)
        if boundary not in {int(item) for item in TransitionBoundary}:
            raise ValueError(f"unknown transition boundary: {boundary}")
        self._pending.boundary = boundary
        if boundary == int(TransitionBoundary.RETRY):
            self._pending.result_flags |= int(TransitionResultFlag.RETRY)
        elif boundary == int(TransitionBoundary.TERMINAL):
            self._pending.result_flags |= int(TransitionResultFlag.TERMINAL)

    def mark_resource_boundary(self, msg_type, read_digest):
        """仅训练记录同一转移内首个连锁末与回合末的资源，完整事件照常延续"""
        pending = self._pending
        if self._completed_events is None or pending is None or pending.boundary is not None:
            return
        if msg_type == 40:
            deltas = self.turn_end_deltas
        elif msg_type == 74:
            deltas = self.chain_end_deltas
        else:
            raise ValueError(f"unsupported resource boundary {msg_type}")
        if pending.sequence_id not in deltas:
            deltas[pending.sequence_id] = read_digest().resource_delta_from(pending.start_digest)

    def finalize(self, end_digest):
        """用同步后的状态摘要完成已抵达边界的事件"""
        pending = self._pending
        if pending is None or pending.boundary is None:
            return None
        lp_delta_p0, lp_delta_p1, zone_deltas = end_digest.resource_delta_from(pending.start_digest)
        flags = int(pending.result_flags)
        if pending.boundary != int(TransitionBoundary.RETRY):
            flags |= int(TransitionResultFlag.RESOLVED)
        if (
            lp_delta_p0
            or lp_delta_p1
            or any(zone_deltas)
            or int(end_digest.chain_depth) != int(pending.start_digest.chain_depth)
            or pending.message_count
        ):
            flags |= int(TransitionResultFlag.STATE_CHANGED)
            pending.event_visibility_mask = ALL_PLAYERS_VISIBILITY_MASK

        event = StateTransitionEvent(
            sequence_id=pending.sequence_id,
            actor=pending.actor,
            turn_count=pending.turn_count,
            phase_id=pending.phase_id,
            prompt_type=pending.prompt_type,
            operation_id=pending.operation_id,
            summon_method_id=pending.summon_method_id,
            source_code=pending.source_code,
            source_location_raw=pending.source_location_raw,
            effect_slot=pending.effect_slot,
            target_locations=pending.target_locations,
            target_codes=pending.target_codes,
            target_count=pending.target_count,
            event_visibility_mask=pending.event_visibility_mask,
            intent_visibility_mask=pending.intent_visibility_mask,
            source_visibility_mask=pending.source_visibility_mask,
            target_visibility_mask=pending.target_visibility_mask,
            boundary=int(pending.boundary),
            result_flags=flags,
            message_types=tuple(pending.message_types),
            message_count=pending.message_count,
            lp_delta_p0=lp_delta_p0,
            lp_delta_p1=lp_delta_p1,
            zone_deltas=zone_deltas,
            chain_depth_before=int(pending.start_digest.chain_depth),
            chain_depth_after=int(end_digest.chain_depth),
            max_chain_depth=max(
                pending.max_chain_depth,
                int(end_digest.chain_depth),
            ),
            public_notifications=tuple(pending.public_notifications),
        )
        if self._completed_events is not None:
            self._completed_events.append(event)
        # 私下选择可能产生公开结果，必须等结算后再决定占用哪一席的窗口
        self._history[event.sequence_id] = event
        for seat, window in enumerate(self._visible_ids):
            if event.event_visibility_mask & (1 << seat):
                window.append(event.sequence_id)
                if len(window) > TRANSITION_EVENT_HISTORY_SIZE:
                    expired = window.popleft()
                    if expired not in self._visible_ids[1 - seat]:
                        del self._history[expired]
        self._pending = None
        return event

    def snapshot(self):
        """返回按时序去重的双席窗口，编码时再按观察席截取和脱敏"""
        return list(self._history.values())

    def invalidate_context(self, digest):
        """场面重载时终结旧转移并清空近期上下文，不复用已分配事件编号"""
        if self._pending is not None:
            self.mark_boundary(TransitionBoundary.RETRY)
            self.finalize(digest)
        self._clear_history()

    def completed_snapshot(self):
        """返回本局完整事件引用，供局末构建训练后验标签"""
        if self._completed_events is None:
            raise RuntimeError("complete transition retention is not enabled")
        return list(self._completed_events)


def mask_transition_event_for_player(event, player_id):
    """按玩家视角抹除事件中的私有意图、来源和目标字段"""
    if player_id not in (0, 1):
        raise ValueError(f"player_id must be 0 or 1, got {player_id}")
    player_mask = 1 << player_id
    if not (event.event_visibility_mask & player_mask):
        return None
    updates = {}
    if not (event.intent_visibility_mask & player_mask):
        updates.update(
            prompt_type=0,
            operation_id=int(ActionOperation.DEFAULT),
            summon_method_id=int(SummonMethod.NONE),
            effect_slot=-1,
        )
        if event.prompt_type in PRIVATE_CARD_SELECTION_MSGS:
            private_flags = TransitionResultFlag.CANCELLED | TransitionResultFlag.SELECTION_FINISHED
            updates['result_flags'] = event.result_flags & ~int(private_flags)
    if not (event.source_visibility_mask & player_mask):
        updates.update(source_code=0, source_location_raw=-1)
    if not (event.target_visibility_mask & player_mask):
        updates.update(target_locations=(), target_codes=(), target_count=0)
    return replace(event, **updates) if updates else event


def visible_transition_history(events, player_id):
    """过滤对指定玩家完全不可见的内部选择，并抹除字段级隐私"""
    if player_id not in (0, 1):
        raise ValueError(f"player_id must be 0 or 1, got {player_id}")
    player_mask = 1 << player_id
    visible = [event for event in events if event.event_visibility_mask & player_mask]
    return [mask_transition_event_for_player(event, player_id)
            for event in visible[-TRANSITION_EVENT_HISTORY_SIZE:]]


_VALID_BOUNDARIES = frozenset(int(item) for item in TransitionBoundary)


def validate_transition_history(events: Iterable[StateTransitionEvent]):
    """校验事件顺序、边界、长度及可见性掩码，发现污染时立即拒绝"""
    if not isinstance(events, (list, tuple)):
        events = list(events)
    if len(events) > 2 * TRANSITION_EVENT_HISTORY_SIZE:
        raise ValueError("transition history exceeds its fixed capacity")
    if len(events) > TRANSITION_EVENT_HISTORY_SIZE:
        # 每一条都应属于至少一席的最近窗口，不能把额外容量当成公共历史
        counts = [0, 0]
        for event in reversed(events):
            mask = event.event_visibility_mask
            if not ((mask & 1 and counts[0] < TRANSITION_EVENT_HISTORY_SIZE)
                    or (mask & 2 and counts[1] < TRANSITION_EVENT_HISTORY_SIZE)):
                raise ValueError("transition history exceeds its fixed capacity")
            counts[0] += mask & 1
            counts[1] += (mask >> 1) & 1
    previous_sequence = -1
    for event in events:
        if event.sequence_id <= previous_sequence:
            raise ValueError("transition sequence ids must be strictly increasing")
        previous_sequence = event.sequence_id
        if event.actor not in (0, 1):
            raise ValueError("transition actor is invalid")
        actor_mask = 1 << event.actor
        for mask in (
            event.event_visibility_mask,
            event.intent_visibility_mask,
            event.source_visibility_mask,
            event.target_visibility_mask,
        ):
            if mask & ~ALL_PLAYERS_VISIBILITY_MASK or not (mask & actor_mask):
                raise ValueError("transition visibility mask is invalid")
        if event.boundary not in _VALID_BOUNDARIES:
            raise ValueError("transition boundary is invalid")
        if len(event.zone_deltas) != 2 * TRANSITION_ZONE_COUNT:
            raise ValueError("transition zone delta width is invalid")
        if len(event.target_locations) > ACTION_TARGET_SLOTS:
            raise ValueError("transition target capacity is invalid")
        if len(event.target_codes) != len(event.target_locations):
            raise ValueError("transition target identities are not aligned")
        if len(event.message_types) > MAX_RECORDED_MESSAGE_TYPES:
            raise ValueError("transition message label capacity is invalid")
        if event.message_count < len(event.message_types):
            raise ValueError("transition message count is inconsistent")
        if len(event.public_notifications) > MAX_PUBLIC_NOTIFICATIONS:
            raise ValueError("public notification capacity is invalid")
        previous_offset = 0
        for notification in event.public_notifications:
            if len(notification) != 7 or notification[0] not in (120, 160, 165):
                raise ValueError("invalid public notification")
            if not previous_offset < notification[4] <= event.message_count:
                raise ValueError("public notification order is invalid")
            previous_offset = notification[4]
    return True


def encode_transition_message_groups(message_types):
    """把公开 Core 消息集合压缩为稳定的语义类别位图"""
    result = 0
    for value in message_types:
        result |= _MESSAGE_GROUP_BITS.get(int(value), 0)
    return result


def get_transition_event_protocol_descriptor():
    """返回由 3.11.2 网络消费的决策间事件协议说明"""
    return {
        "format_version": TRANSITION_EVENT_FORMAT_VERSION,
        "history_size": TRANSITION_EVENT_HISTORY_SIZE,
        "zone_count_per_player": TRANSITION_ZONE_COUNT,
        "zone_order": TRANSITION_ZONE_NAMES,
        "target_slots": ACTION_TARGET_SLOTS,
        "type_26_unselect": "source_is_removed_card_targets_are_expected_remaining_selection_including_empty",
        "message_type_slots": MAX_RECORDED_MESSAGE_TYPES,
        "message_groups": TRANSITION_MESSAGE_GROUP_NAMES,
        "public_notification_slots": MAX_PUBLIC_NOTIFICATIONS,
        "public_notification_order": "message_offset_with_last_processing_chain_context_not_cause",
        "extra_hint_removal_order": "first_public_run_after_chain_end_same_controller_position_desc_by_sequence_before_cap",
        "order": "oldest_to_newest",
        "visibility": "field_level_player_bitmask",
        "network_consumed": True,
    }
