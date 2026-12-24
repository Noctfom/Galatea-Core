# ==================================================================================
#  Galatea Feature Encoder（V4 精确卡片身份已启用）
# ==================================================================================

from copy import copy
from itertools import islice
from functools import cached_property, lru_cache

import torch
import numpy as np
from card_reader import ATTRIBUTE_MASK, RACE_MASK, model_card_metadata, read_deck_card_metadata
from card_vocab import FIRST_CARD_TOKEN_ID, get_default_card_vocabulary
from deck_protocol import (
    MAX_DECK_PROFILE_ENTRIES,
    DeckProfile,
    DeckSection,
)
from data_types import (
    ACTION_CONTEXT_DIM,
    ACTION_OPERATION_COUNT,
    ACTION_RESPONSE_BUCKETS,
    ACTION_SIGNATURE_BYTES,
    ACTION_TARGET_SLOTS,
    CHAIN_CONTEXT_DIM,
    CARD_ADDITIONAL_OVERLAY_SLOTS,
    CARD_COUNTER_SLOTS,
    CARD_COUNTER_TYPE_BYTES,
    CARD_NUMERIC_FEATURE_DIM,
    CARD_REASON_BYTES,
    CARD_RELATION_SLOTS,
    CARD_STATUS_BITS,
    TURN_NAME_BYTES,
    PUBLIC_CHAIN_ROWS, PUBLIC_CHAIN_WIDTH,
    FIELD_ZONE_BYTES,
    GLOBAL_FEATURE_DIM,
    PHASE_CATEGORY_COUNT,
    PLAYER_CONTEXT_SLOTS,
    POSITION_CATEGORY_COUNT,
    SUMMON_METHOD_COUNT,
    TRANSITION_BOUNDARY_COUNT,
    TRANSITION_EVENT_CHAIN_DIM,
    TRANSITION_EVENT_COUNT_DIM,
    TRANSITION_EVENT_HISTORY_SIZE,
    TRANSITION_EVENT_LOCATION_DIM,
    TRANSITION_EVENT_LP_DIM,
    TRANSITION_EVENT_MESSAGE_BYTES,
    TRANSITION_EVENT_RESULT_BYTES,
    TRANSITION_EVENT_TARGET_SLOTS,
    TRANSITION_ZONE_COUNT,
    ZONE_CATEGORY_COUNT,
    ActionOperation,
    CardRelationType,
    GameSnapshot,
)
from event_history import (
    encode_transition_message_groups,
    visible_transition_history,
)
from game_constants import LocationInfo, Position, Zone
from semantic_lookup import register_static_semantic_runtime_catalog
from public_observation import (
    PUBLIC_INPUT_SPECS, MAX_PUBLIC_HINTS, DECK_POSITION_CAPACITY,
    CURRENT_CONTEXT_INPUT_SPECS, CURRENT_CONTEXT_CAPACITY, HAND_MEMORY_KIND,
)
from public_hint_semantics import resolve_public_hint
from selection_protocol import PRIVATE_CARD_SELECTION_MSGS, is_extra_location, selection_target_order

# --- 配置参数 ---
MAX_CARDS = 120
MAX_DECK_CARDS = 75
MAX_ACTIONS = 120
HIDDEN_OPPONENT_ZONES = {
    Zone.HAND,
    Zone.DECK,
    Zone.MZONE,
    Zone.SZONE,
    Zone.REMOVED,
    Zone.EXTRA,
}


def _batched(array):
    """先给连续数组补上批维，再一次性包装为共享存储的张量"""
    return torch.from_numpy(array.reshape((1,) + array.shape))


def entity_identity_visible(entity, player_id, grave_blocked=False):
    """场面编码与查重共用持有方、公开表示和墓地查看限制"""
    if grave_blocked and entity.location == Zone.GRAVE:
        return False
    return entity.owner == player_id or entity.location not in HIDDEN_OPPONENT_ZONES or bool(entity.is_public)


def visible_card_relations(source, entities, player_id, grave_blocked):
    """从本席已可见的实体读取关系，按原始实体索引判断原因卡是否仍可见"""
    for kind, index in zip(getattr(source, 'relation_types', ()), getattr(source, 'relation_indices', ())):
        if kind == CardRelationType.REASON_CARD:
            # 内核指针会跟随洗牌后的实例，不能用于定位暗牌
            if not 0 <= index < len(entities):
                continue
            target = entities[index]
            if not entity_identity_visible(target, player_id, grave_blocked):
                continue
            # 对手展示手牌只确认卡名，不据此把关系绑定到手牌格位
            if ((target.location == Zone.HAND and target.owner != player_id)
                    or (source.location == Zone.HAND and source.owner != player_id)):
                continue
        yield kind, index


def visible_chain_target(target, player_id):
    """按接收方投影公告位置、当前追踪状态与已知卡名"""
    tracked = bool(target.get('tracked', False))
    visible = bool(int(target.get('visibility_mask', 0)) & (1 << player_id))
    return (
        int(target.get('announcement_location', -1)),
        int(target.get('current_location', -1)) if tracked else -1,
        tracked, visible, int(target.get('code', 0)) if visible else 0,
    )


@lru_cache(maxsize=512)
def _visible_card_flags(card_type, link_marker):
    """仅复用当前可见类型和连接标记的位展开，不缓存实体状态"""
    return (tuple(float((card_type >> idx) & 1) for idx in range(32))
            + tuple(float((link_marker >> idx) & 1) for idx in range(9)))


class GalateaEncoder:
    def __init__(self, vocab_size=None, card_vocabulary=None):
        self.card_vocabulary = card_vocabulary or get_default_card_vocabulary()
        if vocab_size is not None and vocab_size != self.card_vocabulary.capacity:
            raise ValueError(
                "encoder vocab_size must equal the exact card vocabulary capacity"
            )
        self.vocab_size = self.card_vocabulary.capacity
        self.global_dim = GLOBAL_FEATURE_DIM
        self.card_feat_dim = 7
        self._deck_profile_cache = {}
        # spawn Worker 只加载轻量效果槽目录，不复制模型侧静态语义大表
        register_static_semantic_runtime_catalog(
            card_vocabulary=self.card_vocabulary,
        )

    @cached_property
    def _artwork_sources(self):
        from card_reader import card_db

        return card_db.model_artwork_sources(self.card_vocabulary)

    def _model_code(self, code):
        """在可见性处理之后合并异画，保留实体、报文和实际应答的卡密"""
        return self._artwork_sources.get(code, code)

    def _encode_card_code(self, code):
        return self.card_vocabulary.encode(self._model_code(code))

    @staticmethod
    def _entry_age(entity, snapshot, player_id):
        # 即使对方暂时展示手牌，也不把暗手排列当作可以追溯的个体身份
        if entity.location == Zone.HAND and entity.owner != player_id:
            return 0
        entered = getattr(entity, 'entered_zone_turn', -1)
        if entered < 0:
            return 0
        turn = snapshot.global_data.turn_count
        return 1 if entered == turn else 2 if entered < turn else 0

    def _turn_name_rows(self, snapshot, player_id):
        """只按已投影的模型卡号查公开发动，未知卡共用的保留编号不参与匹配"""
        rows = {}
        for (seat, code), (flags, mask) in getattr(snapshot, 'turn_activations', {}).items():
            token = self._encode_card_code(code)
            if token < FIRST_CARD_TOKEN_ID:
                continue
            row = rows.setdefault(token, [0] * TURN_NAME_BYTES)
            offset = 0 if seat == player_id else 2
            # 异画合并后多次发动也要计入重复标志
            row[offset] |= flags | (2 if row[offset] & 1 else 0)
            row[offset + 1] |= mask
        return rows

    def _encode_public_chain_facts(self, snapshot, player_id):
        """把本席已经看见的处理事实按模型词号合并，保留最近的不同记录"""
        data = np.zeros((PUBLIC_CHAIN_ROWS, PUBLIC_CHAIN_WIDTH), dtype=np.int16)
        facts = getattr(snapshot, 'public_chain_facts', ((), ()))[player_id]
        if not facts:
            return _batched(data)

        def role(seat):
            return 0 if seat not in (0, 1) else 1 if seat == player_id else 2

        merged = {}
        for fact in reversed(facts):
            age = snapshot.global_data.turn_count - fact.turn
            if age not in (0, 1):
                continue
            # 同一张卡的不同公开描述不能因槽位未知而合并
            key = (
                self._encode_card_code(fact.source) if fact.source else 0,
                self._encode_effect_slot(fact.effect_slot), role(fact.controller), age + 1, fact.flags,
                self._encode_card_code(fact.moved) if fact.moved else 0,
                role(fact.old_controller), fact.old_location, role(fact.new_controller), fact.new_location,
                fact.desc,
            )
            if len(merged) == PUBLIC_CHAIN_ROWS and key not in merged:
                data[0, 11] = 1
                continue
            merged[key] = min(255, merged.get(key, 0) + fact.count)
        for i, (key, count) in enumerate(merged.items()):
            data[i, :10] = key[:10]
            data[i, 10] = count
            data[i, 12:] = [(key[-1] >> shift) & 255 for shift in (0, 8, 16, 24)]
        return _batched(data)

    def _encode_decks(self, snapshot, player_id):
        """按开局分区查静态属性，当前余牌顺序和各条目余量每步重建"""
        if player_id == 0:
            initial_main = snapshot.p0_initial_deck_codes
            initial_extra = snapshot.p0_initial_extra_codes
            remaining_main = snapshot.p0_deck_codes
            remaining_extra = snapshot.p0_extra_codes
        else:
            initial_main = snapshot.p1_initial_deck_codes
            initial_extra = snapshot.p1_initial_extra_codes
            remaining_main = snapshot.p1_deck_codes
            remaining_extra = snapshot.p1_extra_codes

        cache_key = (tuple(initial_main), tuple(initial_extra))
        cached = self._deck_profile_cache.get(cache_key)
        if cached is None:
            profile = DeckProfile(
                main=tuple(initial_main),
                extra=tuple(initial_extra),
            )
            entries = profile.entries(artwork_sources=self._artwork_sources)
            if len(entries) > MAX_DECK_PROFILE_ENTRIES:
                raise ValueError(
                    f"deck profile has {len(entries)} unique entries; "
                    f"maximum is {MAX_DECK_PROFILE_ENTRIES}"
                )

            card_idx = np.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=np.int64)
            race = np.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=np.int64)
            attribute = np.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=np.int64)
            setcodes = np.zeros(
                (MAX_DECK_PROFILE_ENTRIES, 4),
                dtype=np.int64,
            )
            section = np.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=np.uint8)
            initial_count = np.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=np.uint8)
            mask = np.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=np.bool_)
            entry_rows = {DeckSection.MAIN: {}, DeckSection.EXTRA: {}}
            for index, entry in enumerate(entries):
                card_idx[index] = self.card_vocabulary.encode(entry.code)
                race[index], attribute[index], setcodes[index] = (
                    read_deck_card_metadata(entry.code)
                )
                section[index] = int(entry.section)
                initial_count[index] = min(int(entry.copies), 255)
                mask[index] = True
                entry_rows[entry.section][entry.code] = index
            arrays = {
                "deck_profile_card_idx": card_idx,
                "deck_profile_race": race,
                "deck_profile_attr": attribute,
                "deck_profile_setcodes": setcodes,
                "deck_profile_section": section,
                "deck_profile_initial_count": initial_count,
                "deck_profile_mask": mask,
            }
            cached = arrays, entry_rows
            self._deck_profile_cache[cache_key] = cached

        arrays, entry_rows = cached
        # 同名卡可能同时出现在两区，余量按区分开计算，统计范围不受余牌槽数限制
        counts = [0] * MAX_DECK_PROFILE_ENTRIES
        rows = []
        outside = []
        for section, codes in ((DeckSection.MAIN, remaining_main), (DeckSection.EXTRA, remaining_extra)):
            lookup = entry_rows[section]
            for raw_code in codes:
                code = self._model_code(int(raw_code))
                row = lookup.get(code)
                if row is not None:
                    counts[row] = min(counts[row] + 1, 255)
                if len(rows) < MAX_DECK_CARDS:
                    if row is None:
                        outside.append((len(rows), code))
                    rows.append(row if row is not None else 0)

        n = len(rows)
        indices = np.asarray(rows, dtype=np.intp)
        deck_idx = np.full(MAX_DECK_CARDS, self.card_vocabulary.padding_id, dtype=np.int64)
        deck_race = np.zeros(MAX_DECK_CARDS, dtype=np.int64)
        deck_attr = np.zeros(MAX_DECK_CARDS, dtype=np.int64)
        deck_setcodes = np.zeros((MAX_DECK_CARDS, 4), dtype=np.int64)
        deck_masks = np.zeros(MAX_DECK_CARDS, dtype=np.bool_)
        deck_idx[:n] = arrays["deck_profile_card_idx"][indices]
        deck_race[:n] = arrays["deck_profile_race"][indices]
        deck_attr[:n] = arrays["deck_profile_attr"][indices]
        deck_setcodes[:n] = arrays["deck_profile_setcodes"][indices]
        deck_masks[:n] = True
        # 效果加入的卡、跨区卡和没有开局画像的快照仍按原卡号查询
        for index, code in outside:
            deck_idx[index] = self.card_vocabulary.encode(code)
            deck_race[index], deck_attr[index], deck_setcodes[index] = read_deck_card_metadata(code)

        deck = {
            'deck_idx': _batched(deck_idx),
            'deck_race': _batched(deck_race),
            'deck_attr': _batched(deck_attr),
            'deck_setcodes': _batched(deck_setcodes),
            'deck_mask': _batched(deck_masks),
        }
        # 输出不与静态查找表共用可写内存
        profile = {key: _batched(value.copy()) for key, value in arrays.items()}
        profile["deck_profile_remaining_count"] = _batched(np.asarray(counts, dtype=np.uint8))
        return deck, profile

    @staticmethod
    def _encode_effect_slot(effect_slot):
        """把内部 0～7 效果槽编码为 1～8，并以 0 表示未知槽位"""
        try:
            slot_index = int(effect_slot)
        except (TypeError, ValueError):
            return 0
        return slot_index + 1 if 0 <= slot_index < 8 else 0

    @staticmethod
    def _hash_action_response(value):
        """把任意整数响应稳定映射到动作响应词表，并保留 0 作为空值"""
        if value is None:
            return 0
        return 1 + (int(value) & 0xFFFFFFFF) % (ACTION_RESPONSE_BUCKETS - 1)

    @staticmethod
    def _scale_action_context(value):
        """压缩动作约束数值，避免异常大值破坏网络数值范围"""
        return max(-4.0, min(4.0, float(value) / 16.0))

    @staticmethod
    def _split_target_value(value):
        """把素材的普通值或双值字段拆成两个紧凑的无符号特征"""
        if isinstance(value, (tuple, list)):
            low = int(value[0]) if value else 0
            high = int(value[1]) if len(value) > 1 else 0
        else:
            raw = int(value or 0) & 0xFFFFFFFF
            low = raw & 0xFFFF
            high = (raw >> 16) & 0xFFFF
        return [max(0, min(low, 255)), max(0, min(high, 255))]

    @staticmethod
    def _selection_view(action, extra_states, extra_ages=None):
        """仅向模型投影选牌集合及额外特召，提交和查重继续使用原动作"""
        kind = action.action_type
        if kind not in (15, 20, 23, 26) and not (kind == 1 and action.operation_id == ActionOperation.SPECIAL_SUMMON):
            return None
        locations = action.macro_target_locations or ()
        # 同名同状态的额外区素材按入区时间类别区分，原始序号和回合数不进入动作签名
        states = [(extra_states[idx], (extra_ages or {}).get(idx, 0)) if idx in extra_states else ()
                  for idx in action.macro_targets or ()] if extra_states else ()
        order = selection_target_order(
            kind, locations, action.macro_target_codes or (), mandatory=action.prompt_value,
            states=states, values=action.macro_target_values or (),
        )
        direct = is_extra_location(action.target_location_raw)
        if not direct and order is None:
            return None

        view = copy(action)
        if direct or kind in (15, 20, 23):
            # 特召的动作类别仍由操作与召唤方式提供，选卡响应里的数字只用于寻址
            view.response_value = view.decision_value = None
            view.decision_bytes = b''
        if order is not None:
            # 实体指针、卡号、数值和位置必须一起换槽，不能分别排序
            for name in ('macro_targets', 'macro_target_codes', 'macro_target_values'):
                values = getattr(action, name)
                if values:
                    setattr(view, name, [values[i] for i in order])
            view.macro_target_locations = [
                locations[i] & ~(0xff << 16) if is_extra_location(locations[i]) else locations[i]
                for i in order
            ]
            if kind in (15, 20, 23):
                view.target_location_raw = view.macro_target_locations[0]
        return view

    def _action_signature(self, action, *, extra_states=None):
        """对完整动作语义生成稳定签名，继续区分超过显式目标槽的组合"""
        values = [
            action.action_type,
            getattr(action, 'operation_id', 0),
            getattr(action, 'summon_method_id', 0),
            getattr(action, 'response_value', None),
            getattr(action, 'desc_id', 0),
            self._model_code(getattr(action, 'code', 0)),
            getattr(action, 'selection_min', 0),
            getattr(action, 'selection_max', 0),
            getattr(action, 'selection_count', 0),
            int(bool(getattr(action, 'finishable', False))),
            int(bool(getattr(action, 'cancelable', False))),
            getattr(action, 'context_value', 0),
            getattr(action, 'prompt_flags', 0),
            getattr(action, 'prompt_value', 0),
            getattr(action, 'prompt_value2', 0),
            getattr(action, 'decision_value', None),
        ]
        values.extend(bytes(getattr(action, 'decision_bytes', b'')))
        # 撤选时焦点卡已不在结果集合中，必须另行保留它的可见状态
        if (extra_states and is_extra_location(action.target_location_raw)
                and action.target_entity_idx in extra_states):
            values.extend(extra_states[action.target_entity_idx])
        for attr_name in (
            'macro_targets',
            'macro_target_codes',
            'macro_target_values',
            'macro_target_locations',
            'macro_places',
        ):
            items = getattr(action, attr_name, None) or ()
            if extra_states is not None and attr_name == 'macro_targets' and items:
                # 完整集合保留可见个体差异，包括第五个显式指针之后的目标
                items = [extra_states.get(idx, -1) if is_extra_location(raw) else idx
                         for idx, raw in zip(items, action.macro_target_locations)]
            for item in items:
                if attr_name == 'macro_target_codes':
                    item = self._model_code(item)
                if isinstance(item, (tuple, list)):
                    values.extend(item)
                else:
                    values.append(item)

        # FNV-1a 避免 Python hash 的进程随机盐导致 Worker 间编码不一致
        signature = 2166136261
        for value in values:
            normalized = -1 if value is None else int(value)
            signature ^= normalized & 0xFFFFFFFF
            signature = (signature * 16777619) & 0xFFFFFFFF
        return [
            (signature >> (byte_index * 8)) & 0xFF
            for byte_index in range(ACTION_SIGNATURE_BYTES)
        ]

    @staticmethod
    def _encode_target_location(action, player_id, *, unordered_extra=False):
        """把引擎原始位置转成行动方视角的控制者、区域与序号"""
        raw_location = getattr(action, 'target_location_raw', -1)
        if raw_location is None or raw_location < 0:
            return 0, 0, 0, 0
        controller, location, sequence, position = LocationInfo.decode(raw_location)
        relative_controller = 1 if controller == player_id else 2
        return (
            relative_controller,
            GalateaEncoder._encode_zone_category(location),
            0 if unordered_extra and location == Zone.EXTRA else min(int(sequence), 31) + 1,
            GalateaEncoder._encode_position_category(position),
        )

    @staticmethod
    def _encode_transition_location(raw_location, player_id, *, unordered_extra=False):
        """把事件中的原始位置编码为当前观察者视角的紧凑四元组"""
        if raw_location is None or int(raw_location) < 0:
            return 0, 0, 0, 0
        controller, location, sequence, position = LocationInfo.decode(
            int(raw_location)
        )
        if controller not in (0, 1):
            relative_controller = 0
        else:
            relative_controller = 1 if controller == player_id else 2
        return (
            relative_controller,
            GalateaEncoder._encode_zone_category(location),
            0 if unordered_extra and location == Zone.EXTRA else min(max(int(sequence), 0), 31) + 1,
            GalateaEncoder._encode_position_category(position),
        )

    @staticmethod
    def _encode_public_location(raw_location, player_id):
        """公开通知保留完整8位序号；素材层序不能误当普通表示类别"""
        if raw_location is None or int(raw_location) < 0:
            return 0, 0, 0, 0
        controller, zone, sequence, position = LocationInfo.decode(int(raw_location))
        role = 1 if controller == player_id else 2 if controller in (0, 1) else 0
        if zone == 0:
            return role, 0, 0, 0
        encoded_position = position if zone & Zone.OVERLAY else GalateaEncoder._encode_position_category(position)
        return role, GalateaEncoder._encode_zone_category(zone), sequence, encoded_position

    @staticmethod
    def _pack_transition_bits(value, width):
        """把非负位图按小端顺序压缩为固定宽度字节"""
        value = max(int(value), 0)
        return [(value >> (index * 8)) & 0xFF for index in range(width)]

    def _encode_transition_history(self, snapshot, player_id):
        """按观察者可见性编码最近的决策间状态转移历史"""
        events = visible_transition_history(
            getattr(snapshot, "transition_history", ()),
            player_id,
        )
        # 仅复用同局同席已脱敏的事件行，重载场面和新局都会更换标识
        scope = getattr(snapshot, '_history_scope', None)
        previous = self._history_windows.get(player_id)
        offset = overlap = 0
        if scope is not None and events and previous is not None and previous[0] == scope:
            _, old_events, old_arrays = previous
            # 序号只用于寻找起点，整个重叠段的内容也必须逐项相同
            for offset, old in enumerate(old_events):
                if old.sequence_id == events[0].sequence_id:
                    count = min(len(old_events) - offset, len(events))
                    if old_events[offset:offset + count] == events[:count]:
                        overlap = count
                    break

        arrays = self._encode_transition_rows(events, player_id, overlap)
        if overlap:
            # 旧行已按本席换向和裁剪，放在新行处理完后复制，未占用的尾部仍为零
            for name, values in arrays.items():
                values[:overlap] = old_arrays[name][offset:offset + overlap]
        if scope is not None and events:
            # 返回给调用方的张量可以原地修改，窗口只保留一份独立的数组副本
            self._history_windows[player_id] = scope, events, {k: v.copy() for k, v in arrays.items()}
        else:
            self._history_windows.pop(player_id, None)
        return {name: _batched(value) for name, value in arrays.items()}

    @cached_property
    def _history_windows(self):
        return {}

    def _encode_transition_rows(self, events, player_id, start):
        """保留既有窗口布局，只计算尚未编码的行"""
        notifications = {
            name: np.zeros(shape, dtype=dtype)
            for name, (shape, dtype) in PUBLIC_INPUT_SPECS.items()
            if name.startswith('event_public_')
        }
        event_mask = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.bool_,
        )
        event_card_idx = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.int32,
        )
        event_effect_slot = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_actor_role = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_prompt = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_operation = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_summon_method = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_phase = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_boundary = np.zeros(
            TRANSITION_EVENT_HISTORY_SIZE,
            dtype=np.uint8,
        )
        event_result_bytes = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_RESULT_BYTES),
            dtype=np.uint8,
        )
        event_message_bytes = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_MESSAGE_BYTES),
            dtype=np.uint8,
        )
        event_source_context = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_LOCATION_DIM),
            dtype=np.uint8,
        )
        event_target_card_idx = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_TARGET_SLOTS),
            dtype=np.int32,
        )
        event_target_context = np.zeros(
            (
                TRANSITION_EVENT_HISTORY_SIZE,
                TRANSITION_EVENT_TARGET_SLOTS,
                TRANSITION_EVENT_LOCATION_DIM,
            ),
            dtype=np.uint8,
        )
        event_target_mask = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_TARGET_SLOTS),
            dtype=np.bool_,
        )
        event_lp_delta = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_LP_DIM),
            dtype=np.float32,
        )
        event_zone_delta = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, 2 * TRANSITION_ZONE_COUNT),
            dtype=np.int64,
        )
        event_chain = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_CHAIN_DIM),
            dtype=np.int64,
        )
        event_counts = np.zeros(
            (TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_COUNT_DIM),
            dtype=np.uint8,
        )

        for index in range(start, len(events)):
            event = events[index]
            for slot, (kind, code, raw, chain, offset, subtype, value) in enumerate(event.public_notifications):
                notifications['event_public_mask'][index, slot] = True
                notifications['event_public_kind'][index, slot] = kind
                notifications['event_public_code'][index, slot] = self._encode_card_code(code) if code else 0
                notifications['event_public_location'][index, slot] = self._encode_public_location(raw, player_id)
                notifications['event_public_chain'][index, slot] = min(chain, 255)
                notifications['event_public_offset'][index, slot] = offset
                notifications['event_public_subtype'][index, slot] = subtype
                notifications['event_public_value'][index, slot] = [(value >> (8 * byte)) & 255 for byte in range(4)]
            event_mask[index] = True
            if event.source_code:
                event_card_idx[index] = self._encode_card_code(
                    event.source_code
                )
            event_effect_slot[index] = self._encode_effect_slot(
                event.effect_slot
            )
            event_actor_role[index] = 1 if event.actor == player_id else 2
            event_prompt[index] = min(max(int(event.prompt_type), 0), 255)
            if 0 <= int(event.operation_id) < ACTION_OPERATION_COUNT:
                event_operation[index] = int(event.operation_id)
            if 0 <= int(event.summon_method_id) < SUMMON_METHOD_COUNT:
                event_summon_method[index] = int(event.summon_method_id)
            event_phase[index] = self._encode_phase_category(event.phase_id)
            if 0 <= int(event.boundary) < TRANSITION_BOUNDARY_COUNT:
                event_boundary[index] = int(event.boundary)
            event_result_bytes[index] = self._pack_transition_bits(
                event.result_flags,
                TRANSITION_EVENT_RESULT_BYTES,
            )
            event_message_bytes[index] = self._pack_transition_bits(
                encode_transition_message_groups(event.message_types),
                TRANSITION_EVENT_MESSAGE_BYTES,
            )
            unordered_extra = event.prompt_type in (15, 20, 23, 26) or (
                event.prompt_type == 11 and event.operation_id == ActionOperation.SPECIAL_SUMMON
            )
            event_source_context[index] = self._encode_transition_location(
                event.source_location_raw,
                player_id,
                unordered_extra=unordered_extra,
            )

            for target_index, (code, raw_location) in enumerate(
                zip(event.target_codes, event.target_locations)
            ):
                if target_index >= TRANSITION_EVENT_TARGET_SLOTS:
                    break
                if code:
                    event_target_card_idx[index, target_index] = (
                        self._encode_card_code(code)
                    )
                event_target_context[index, target_index] = (
                    self._encode_transition_location(raw_location, player_id, unordered_extra=unordered_extra)
                )
                event_target_mask[index, target_index] = True

            event_lp_delta[index] = event.lp_delta_p0, event.lp_delta_p1
            event_zone_delta[index] = event.zone_deltas
            event_chain[index] = (
                event.chain_depth_before, event.chain_depth_after, event.max_chain_depth
            )
            event_counts[index] = [
                min(int(event.target_count), 255),
                min(int(event.message_count), 255),
            ]

        # 按窗口统一换席和裁剪，保留原有的浮点计算精度
        if player_id == 1:
            event_lp_delta = event_lp_delta[:, ::-1]
            event_zone_delta = np.roll(event_zone_delta, TRANSITION_ZONE_COUNT, axis=1)
        event_lp_delta = np.clip(event_lp_delta / 8000.0, -8.0, 8.0).astype(np.float16)
        event_zone_delta = np.clip(event_zone_delta, -127, 127).astype(np.int8)
        event_chain = np.clip(event_chain, 0, 255).astype(np.uint8)

        arrays = {
            "event_mask": event_mask,
            "event_card_idx": event_card_idx,
            "event_effect_slot": event_effect_slot,
            "event_actor_role": event_actor_role,
            "event_prompt": event_prompt,
            "event_operation": event_operation,
            "event_summon_method": event_summon_method,
            "event_phase": event_phase,
            "event_boundary": event_boundary,
            "event_result_bytes": event_result_bytes,
            "event_message_bytes": event_message_bytes,
            "event_source_context": event_source_context,
            "event_target_card_idx": event_target_card_idx,
            "event_target_context": event_target_context,
            "event_target_mask": event_target_mask,
            "event_lp_delta": event_lp_delta,
            "event_zone_delta": event_zone_delta,
            "event_chain": event_chain,
            "event_counts": event_counts,
        }
        arrays.update(notifications)
        return arrays

    @staticmethod
    def _encode_chain_context(item, player_id):
        """把连锁位置与已确认的 Lua 效果槽压缩为行动方视角特征"""
        trigger_controller = int(item.get('c', -1))
        trigger_sequence = int(item.get('s', 0))
        handler_controller = int(item.get('hc', trigger_controller))
        handler_sequence = int(item.get('hs', trigger_sequence))
        effect_slot = int(item.get('effect_slot', -1))
        chain_index = int(item.get('ct', 0))

        def relative_controller(controller):
            """把绝对玩家编号转换为己方、对方或未知标量"""
            if controller not in (0, 1):
                return 0.0
            return 1.0 if controller == player_id else -1.0

        return [
            relative_controller(handler_controller),
            min(max(handler_sequence, 0), 31) / 10.0,
            relative_controller(trigger_controller),
            min(max(trigger_sequence, 0), 31) / 10.0,
            min(max(chain_index, 0), 12) / 12.0,
            (effect_slot + 1) / 8.0 if 0 <= effect_slot < 8 else 0.0,
        ]

    @staticmethod
    def _encode_phase_category(phase_id):
        """把 Core 阶段常量映射为紧凑且稳定的离散类别"""
        phase_ids = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x100, 0x200)
        try:
            return phase_ids.index(int(phase_id)) + 1
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _encode_zone_category(location):
        """把单一区域位映射为未知、卡组、手牌等九类离散编号"""
        zone_ids = (0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80)
        try:
            return zone_ids.index(int(location)) + 1
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _encode_position_category(position):
        """只保留 Core 的单一实际表示及其公开标记，非法组合归入未知类别"""
        try:
            category = int(position)
        except (TypeError, ValueError):
            return 0
        if not 0 <= category < POSITION_CATEGORY_COUNT:
            return 0
        base_position = category & ~Position.REVEAL
        if base_position not in (
            0,
            Position.FACEUP_ATTACK,
            Position.FACEDOWN_ATTACK,
            Position.FACEUP_DEFENSE,
            Position.FACEDOWN_DEFENSE,
        ):
            return 0
        return category

    @staticmethod
    def _encode_global_vector(g, player_id):
        """把绝对全局状态转换为当前决策玩家的相对连续特征"""
        if player_id not in (0, 1):
            raise ValueError(f"player_id must be 0 or 1, got {player_id}")

        resource_pairs = [
            (g.my_lp, g.op_lp, 8000.0),
            (g.my_hand_len, g.op_hand_len, 10.0),
            (g.my_deck_len, g.op_deck_len, 40.0),
            (g.my_grave_len, g.op_grave_len, 20.0),
            (g.my_removed_len, g.op_removed_len, 10.0),
            (g.my_extra_len, g.op_extra_len, 15.0),
        ]

        if player_id == 1:
            resource_pairs = [(op, me, scale) for me, op, scale in resource_pairs]

        turn_player = getattr(g, 'turn_player', -1)
        if turn_player not in (0, 1):
            turn_player = g.to_play
        starting_player = getattr(g, 'starting_player', -1)
        turn_counts = [
            getattr(g, 'p0_turn_count', 0),
            getattr(g, 'p1_turn_count', 0),
        ]
        if player_id == 1:
            turn_counts.reverse()

        global_vec = [
            min(g.turn_count / 20.0, 5.0),
            1.0 if turn_player == player_id else 0.0,
            1.0 if starting_player == player_id else 0.0,
            min(turn_counts[0] / 10.0, 5.0),
            min(turn_counts[1] / 10.0, 5.0),
        ]
        for me, opponent, scale in resource_pairs:
            global_vec.extend([me / scale, opponent / scale])
        return global_vec

    @staticmethod
    def _encode_player_context(g, player_id):
        """将决策者、回合玩家和先手玩家编码为未知/己方/对方三类角色"""
        if player_id not in (0, 1):
            raise ValueError(f"player_id must be 0 or 1, got {player_id}")

        def relative_role(absolute_player):
            if absolute_player not in (0, 1):
                return 0
            return 1 if absolute_player == player_id else 2

        decision_player = getattr(g, 'decision_player', -1)
        if decision_player not in (0, 1):
            decision_player = g.to_play
        roles = [
            relative_role(decision_player),
            relative_role(getattr(g, 'turn_player', -1)),
            relative_role(getattr(g, 'starting_player', -1)),
        ]
        if len(roles) != PLAYER_CONTEXT_SLOTS:
            raise RuntimeError("player context slot count does not match the protocol")
        return roles

    @staticmethod
    def _encode_field_zone_mask(raw_mask, player_id):
        """把 Core 的双方禁用区域位转换为当前玩家视角的 32 位掩码"""
        mask = int(raw_mask or 0) & 0xFFFFFFFF
        if player_id == 1:
            mask = ((mask & 0xFFFF) << 16) | ((mask >> 16) & 0xFFFF)
        return np.asarray(
            [(mask >> (byte_index * 8)) & 0xFF for byte_index in range(FIELD_ZONE_BYTES)],
            dtype=np.uint8,
        )

    _is_entity_visible_to_player = staticmethod(entity_identity_visible)
    
    def _get_coords(self, player_id, owner, location, sequence):
        """将一维的 location 和 sequence 转换为二维平面坐标 (X, Y)"""
        # 非场上卡片，放入异次元坐标
        if location not in [Zone.MZONE, Zone.SZONE]:
            return -1.0, -1.0
            
        x, y = -1.0, -1.0
        is_mine = (owner == player_id)
        
        if location == Zone.MZONE:
            y = 0.3 if is_mine else 0.7
            if sequence <= 4:
                # 主怪兽区 0~4
                x = 0.1 + 0.2 * sequence if is_mine else 0.9 - 0.2 * sequence
            elif sequence == 5:
                # 左侧额外怪兽区 (对于控制者来说在 1 号位上方)
                x, y = (0.3, 0.5) if is_mine else (0.7, 0.5)
            elif sequence == 6:
                # 右侧额外怪兽区 (对于控制者来说在 3 号位上方)
                x, y = (0.7, 0.5) if is_mine else (0.3, 0.5)
                
        elif location == Zone.SZONE:
            y = 0.1 if is_mine else 0.9
            if sequence <= 4:
                # 魔陷区 0~4
                x = 0.1 + 0.2 * sequence if is_mine else 0.9 - 0.2 * sequence
            elif sequence == 5:
                # 场地区
                x, y = (0.0, 0.2) if is_mine else (1.0, 0.8)
                
        return x, y

    def _extra_entity_layout(self, snapshot, player_id):
        """额外库存通常没有实体，移回额外的实体只按本席可见属性分配模型槽"""
        entities = getattr(snapshot, 'entities', ())
        groups, states = {}, {}
        for index, entity in enumerate(entities):
            if entity.location != Zone.EXTRA:
                continue
            groups.setdefault(entity.owner, []).append(index)
            if entity_identity_visible(entity, player_id):
                state = (
                    entity.position, self._model_code(entity.code), self._model_code(entity.current_code),
                    entity.original_owner, entity.properly_summoned, entity.is_disabled,
                    entity.is_forbidden, entity.used_effect_mask, entity.reason,
                )
                if entity.counter_count or entity.counter_items:
                    state += (entity.counter_count, *(value for pair in entity.counter_items for value in pair))
                states[index] = state

        def visible_key(index):
            age = self._entry_age(entities[index], snapshot, player_id) if index in states else 0
            return states.get(index, (entities[index].position, 0)), age

        remap = {}
        for slots in groups.values():
            if len(slots) > 1:
                for old, new in zip(sorted(slots, key=visible_key), slots):
                    if old != new:
                        remap[old] = new
        return remap, states

    def encode_actions(self, valid_actions, snapshot, player_id, *, entity_slots=None, extra_states=None, turn_rows=None):
        """把合法动作编码为动作协议 V2 的固定形状张量"""
        actor = getattr(getattr(snapshot, 'global_data', None), 'decision_player', -1)
        if actor in (0, 1) and actor != player_id:
            valid_actions = [act for act in valid_actions if act.action_type not in PRIVATE_CARD_SELECTION_MSGS]
        if entity_slots is None or extra_states is None:
            slots, extra_states = self._extra_entity_layout(snapshot, player_id)
            if entity_slots is None:
                entity_slots = slots
        max_materials = ACTION_TARGET_SLOTS
        act_card_idxs, act_types, act_descs, act_effect_slots, masks = [], [], [], [], []
        act_races, act_attrs, act_codes, act_places = [], [], [], []
        act_operations, act_summon_methods, act_responses, act_signatures = [], [], [], []
        act_contexts, act_target_codes, act_target_values = [], [], []
        act_controllers, act_locations, act_sequences, act_positions = [], [], [], []

        if turn_rows is None:
            turn_rows = self._turn_name_rows(snapshot, player_id)
        act_turn_facts = np.zeros((MAX_ACTIONS, 1 + max_materials, TURN_NAME_BYTES), dtype=np.uint8)
        extra_ages = {idx: self._entry_age(snapshot.entities[idx], snapshot, player_id)
                      for idx in extra_states} if extra_states else None
        for index, act in enumerate(valid_actions[:MAX_ACTIONS]):
            view = self._selection_view(act, extra_states, extra_ages)
            if view is not None:
                act = view
            # 用原实体索引查可见状态，之后才把网络指针改到新实体槽
            act_signatures.append(self._action_signature(act, extra_states=extra_states if view is not None else None))
            if entity_slots:
                act = copy(act)
                act.target_entity_idx = entity_slots.get(act.target_entity_idx, act.target_entity_idx)
                if act.macro_targets:
                    act.macro_targets = [entity_slots.get(idx, idx) for idx in act.macro_targets]
            if getattr(act, 'macro_targets', None):
                t_idxs = [
                    target if 0 <= target < MAX_CARDS else MAX_CARDS
                    for target in act.macro_targets[:max_materials]
                ]
                t_idxs.extend([MAX_CARDS] * (max_materials - len(t_idxs)))
            else:
                target = act.target_entity_idx
                target = target if 0 <= target < MAX_CARDS else MAX_CARDS
                t_idxs = [target] + [MAX_CARDS] * (max_materials - 1)
            act_card_idxs.append(t_idxs)

            if getattr(act, 'macro_places', None):
                places = list(act.macro_places[:max_materials])
                places.extend([0] * (max_materials - len(places)))
            else:
                place = (act.desc_id % 32) + 1 if act.action_type in [18, 24] else 0
                places = [place] + [0] * (max_materials - 1)
            act_places.append(places)

            raw_codes = list(getattr(act, 'macro_target_codes', None) or ())[:max_materials]
            target_codes = [self._encode_card_code(code) if code else 0 for code in raw_codes]
            target_codes.extend([0] * (max_materials - len(target_codes)))
            act_target_codes.append(target_codes)

            raw_values = list(getattr(act, 'macro_target_values', None) or ())[:max_materials]
            target_values = [self._split_target_value(value) for value in raw_values]
            target_values.extend([[0, 0]] * (max_materials - len(target_values)))
            act_target_values.append(target_values)

            act_types.append(act.action_type)
            act_descs.append(act.desc_id % 1024)
            effect_slot = int(getattr(act, 'effect_slot', -1))
            act_effect_slots.append(effect_slot + 1 if 0 <= effect_slot < 8 else 0)
            masks.append(True)
            operation_id = int(getattr(act, 'operation_id', 0))
            if not 0 <= operation_id < ACTION_OPERATION_COUNT:
                raise ValueError(f"action operation id is out of range: {operation_id}")
            summon_method_id = int(getattr(act, 'summon_method_id', 0))
            if not 0 <= summon_method_id < SUMMON_METHOD_COUNT:
                raise ValueError(
                    f"summon method id is out of range: {summon_method_id}"
                )
            act_operations.append(operation_id)
            act_summon_methods.append(summon_method_id)
            act_responses.append(
                self._hash_action_response(getattr(act, 'response_value', None))
            )
            act_contexts.append([
                self._scale_action_context(getattr(act, 'selection_min', 0)),
                self._scale_action_context(getattr(act, 'selection_max', 0)),
                self._scale_action_context(getattr(act, 'selection_count', 0)),
                float(bool(getattr(act, 'finishable', False))),
                float(bool(getattr(act, 'cancelable', False))),
                self._scale_action_context(getattr(act, 'context_value', 0)),
            ])
            controller, location, sequence, position = self._encode_target_location(
                act,
                player_id,
                unordered_extra=view is not None,
            )
            act_controllers.append(controller)
            act_locations.append(location)
            act_sequences.append(sequence)
            act_positions.append(position)

            race_value, attr_value, code_value = 0, 0, 0
            if act.action_type in (140, 141):
                # 单项和多选都按实际宣言位编码，不受宏目标槽数限制
                declared = getattr(act, 'response_value', None)
                if declared is None:
                    declared = getattr(act, 'decision_value', None)
                mask = int(act.desc_id if declared is None else declared)
                if act.action_type == 140:
                    race_value = mask & RACE_MASK
                else:
                    attr_value = mask & ATTRIBUTE_MASK
            elif act.action_type == 142:
                code_value = self._encode_card_code(act.desc_id)
            elif getattr(act, 'code', 0):
                code_value = self._encode_card_code(act.code)
            act_races.append(race_value)
            act_attrs.append(attr_value)
            act_codes.append(code_value)
            # 与已脱敏、已整理顺序的卡号逐槽对应，不借实体指针还原未公开的卡名
            if turn_rows:
                if code_value in turn_rows:
                    act_turn_facts[index, 0] = turn_rows[code_value]
                for slot, token in enumerate(target_codes[:len(raw_codes)], 1):
                    if token in turn_rows:
                        act_turn_facts[index, slot] = turn_rows[token]

        # 只转换有效候选，补位由连续数组一次完成，每次调用保留独立存储
        def pack(rows, dtype, *tail_shape, fill=0):
            shape = (1, MAX_ACTIONS, *tail_shape)
            values = np.full(shape, fill, dtype=dtype) if fill else np.zeros(shape, dtype=dtype)
            if rows:
                values[0, :len(rows)] = rows
            return torch.from_numpy(values)

        # 约束值沿用原来的 PyTorch 半精度舍入路径
        contexts = torch.zeros((1, MAX_ACTIONS, ACTION_CONTEXT_DIM), dtype=torch.float16)
        if act_contexts:
            contexts[0, :len(act_contexts)] = torch.tensor(act_contexts, dtype=torch.float16)

        return {
            'act_card_idx': pack(act_card_idxs, np.int64, max_materials, fill=MAX_CARDS),
            'act_type': pack(act_types, np.int64),
            'act_desc': pack(act_descs, np.int64),
            'act_effect_slot': pack(act_effect_slots, np.uint8),
            'act_mask': pack(masks, np.bool_),
            'act_race': pack(act_races, np.int64),
            'act_attr': pack(act_attrs, np.int64),
            'act_code': pack(act_codes, np.int64),
            'act_place': pack(act_places, np.int64, max_materials),
            'act_operation': pack(act_operations, np.uint8),
            'act_summon_method': pack(act_summon_methods, np.uint8),
            'act_response': pack(act_responses, np.int16),
            'act_signature': pack(act_signatures, np.uint8, ACTION_SIGNATURE_BYTES),
            'act_context': contexts,
            'act_turn_facts': _batched(act_turn_facts),
            'act_target_code': pack(act_target_codes, np.int32, max_materials),
            'act_target_value': pack(act_target_values, np.uint8, max_materials, 2),
            'act_controller': pack(act_controllers, np.uint8),
            'act_location': pack(act_locations, np.uint8),
            'act_sequence': pack(act_sequences, np.uint8),
            'act_position': pack(act_positions, np.uint8),
        }

    def _encode_public_observation(self, snapshot, player_id):
        """编码当前提示与公开位置；身份、参数和提示生命周期保持分离"""
        arrays = {
            name: np.zeros(shape, dtype=dtype)
            for name, (shape, dtype) in PUBLIC_INPUT_SPECS.items()
            if not name.startswith(('event_public_', 'current_context_'))
        }
        hints = [hint for hint in snapshot.public_hints if hint.visibility & (1 << player_id)]
        if len(hints) > MAX_PUBLIC_HINTS:
            raise ValueError(f'公开提示 {len(hints)} 超过观测容量 {MAX_PUBLIC_HINTS}，拒绝静默丢弃；请提升协议容量')
        if hints:
            hosts = {(entity.owner, entity.location, entity.sequence): index
                     for index, entity in enumerate(snapshot.entities[:MAX_CARDS])}
        for index, hint in enumerate(hints):
            arrays['hint_mask'][index] = True
            arrays['hint_kind'][index] = hint.kind
            arrays['hint_role'][index] = 1 if hint.player == player_id else 2
            arrays['hint_host'][index] = MAX_CARDS
            arrays['hint_location'][index] = self._encode_public_location(hint.location, player_id)
            if hint.location >= 0:
                c, l, s, _ = LocationInfo.decode(hint.location)
                if not l & Zone.OVERLAY:
                    host = hosts.get((c, l, s), MAX_CARDS)
                    arrays['hint_host'][index] = host
                    if l == Zone.EXTRA and host != MAX_CARDS:
                        # 位置只用于查找实例，已经绑定的宿主由模型槽位标识
                        arrays['hint_location'][index, 2] = 0
            arrays['hint_value_bytes'][index] = [(hint.value >> (8 * byte)) & 255 for byte in range(4)]
            if hint.kind == 2:
                arrays['hint_card_idx'][index] = self._encode_card_code(hint.value & 0x7FFFFFFF)
            if hint.kind in (6, 8):
                card, slot, binding = resolve_public_hint(hint.value)
                arrays['hint_semantic_card_idx'][index] = self._encode_card_code(card) if card else 0
                arrays['hint_semantic_slot'][index] = slot + 1 if slot >= 0 else 0
                arrays['hint_binding'][index] = binding
            if not 0 < hint.count <= 0x7FFFFFFF:
                raise ValueError('public hint reference count exceeds storage capacity')
            arrays['hint_count'][index] = hint.count
            arrays['hint_age'][index] = min(max(snapshot.global_data.turn_count - hint.turn, 0), 65504)
        counts = (snapshot.global_data.my_deck_len, snapshot.global_data.op_deck_len)
        for card in snapshot.known_deck_cards:
            if not card.visibility & (1 << player_id):
                continue
            offset = counts[card.player] - 1 - card.sequence
            if not 0 <= offset < DECK_POSITION_CAPACITY:
                raise ValueError('known deck position disagrees with current public count')
            role = 0 if card.player == player_id else 1
            arrays['known_deck_idx'][role, offset] = self._encode_card_code(card.code)
            arrays['known_deck_flags'][role, offset] = 1 | (int(card.faceup) << 1)
        flags = list(snapshot.public_state_flags)
        if player_id == 1:
            flags[3], flags[4] = flags[4], flags[3]
        arrays['public_state_flags'][:] = flags
        return {name: _batched(value) for name, value in arrays.items()}

    def _encode_current_context(self, snapshot, player_id):
        """编码决策前已有的询问与连锁事实，不伪造动作或未来监督"""
        arrays = {
            name: np.zeros(shape, dtype=dtype)
            for name, (shape, dtype) in CURRENT_CONTEXT_INPUT_SPECS.items()
        }
        viewer_mask = 1 << player_id
        index = 0

        def append(kind, chain=0, *, code=0, location=None, offset=0, subtype=0, value=0):
            """完整写入一项事实，容量不足时拒绝产生静默缺失的观测"""
            nonlocal index
            if index >= CURRENT_CONTEXT_CAPACITY:
                raise ValueError(f'当前询问与连锁上下文超过容量 {CURRENT_CONTEXT_CAPACITY}，拒绝静默丢弃')
            if not (0 <= int(kind) <= 255 and 0 <= int(chain) <= 255
                    and 0 <= int(subtype) <= 255 and 0 <= int(offset) <= 0x7FFFFFFF):
                raise ValueError('当前上下文字段超出固定存储范围')
            arrays['current_context_mask'][index] = True
            arrays['current_context_kind'][index] = kind
            arrays['current_context_code'][index] = self._encode_card_code(code) if code else 0
            arrays['current_context_location'][index] = location or (0, 0, 0, 0)
            arrays['current_context_chain'][index] = chain
            arrays['current_context_offset'][index] = offset
            arrays['current_context_subtype'][index] = subtype
            arrays['current_context_value'][index] = (
                value if isinstance(value, (tuple, list))
                else self._pack_transition_bits(value, 4)
            )
            index += 1

        def append_targets(targets, chain):
            """公告位置保持不变，当前位置只在实例仍可追踪时给出"""
            for target_index, target in enumerate(targets):
                raw, current, tracked, visible, code = visible_chain_target(target, player_id)
                if raw < 0:
                    announcement = (0, 0, 0, 0)
                else:
                    owner, zone, sequence, position = LocationInfo.decode(raw)
                    role = 1 if owner == player_id else 2 if owner in (0, 1) else 0
                    announcement = (role, zone, sequence, position)
                append(
                    83, chain,
                    code=code,
                    location=self._encode_public_location(current, player_id),
                    offset=target_index,
                    subtype=int(tracked) | (int(visible) << 1),
                    value=announcement,
                )

        resolving = int(getattr(snapshot, 'resolving_chain_index', 0))
        for item in getattr(snapshot, 'chain_stack', ()):
            chain = int(item.get('ct', 0))
            status = sum(int(bool(item.get(name, False))) << bit for bit, name in enumerate((
                'status_known', 'confirmed', 'solving', 'solved',
                'activation_negated', 'effect_disabled', 'targets_known',
            )))
            status |= int(chain > 0 and chain == resolving) << 7
            targets = item.get('targets', ())
            append(70, chain, code=int(item.get('code', 0)),
                   offset=len(targets), subtype=status, value=int(item.get('desc', 0)))
            append_targets(targets, chain)
        append_targets(getattr(snapshot, 'recent_chain_targets', ()), 0)
        for hint in getattr(snapshot, 'prompt_context', ()):
            if not int(hint.get('visibility_mask', 0)) & viewer_mask:
                continue
            wire_player = int(hint.get('wire_player', -1))
            role = 1 if wire_player == player_id else 2 if wire_player in (0, 1) else 0
            # 该角色仅表示原始字段，相应子类型决定其是接收者还是被公告的一方
            append(int(hint.get('kind', 2)), int(hint.get('chain', 0)),
                   code=int(hint.get('code', 0)), location=(role, 0, 0, 0),
                   offset=int(hint.get('prompt_type', 0)),
                   subtype=int(hint.get('subtype', 0)), value=int(hint.get('value', 0)))
        # 位置与序号均保留为零，记牌不能替代实际询问或当前连锁事实
        hand = getattr(snapshot, 'opponent_hand_memory', ((), ()))[1 - player_id]
        for code, lower_bound in hand[:CURRENT_CONTEXT_CAPACITY - index]:
            append(HAND_MEMORY_KIND, code=code, subtype=1 if lower_bound else 2, value=lower_bound)
        return {name: _batched(value) for name, value in arrays.items()}

    def encode(self, snapshot: GameSnapshot, player_id: int) -> dict:
        slots, extra_states = self._extra_entity_layout(snapshot, player_id)
        turn_rows = self._turn_name_rows(snapshot, player_id)
        state = self.encode_state(snapshot, player_id, entity_slots=slots, turn_rows=turn_rows)
        state.update(self.encode_actions(snapshot.valid_actions, snapshot, player_id,
                                         entity_slots=slots, extra_states=extra_states, turn_rows=turn_rows))
        return state

    def encode_state(self, snapshot: GameSnapshot, player_id: int, *, entity_slots=None, turn_rows=None) -> dict:
        """只编码本席局面，逐帧评估无需构造空的动作张量"""
        original_entities = snapshot.entities
        grave_blocked = snapshot.public_state_flags[3 + player_id]
        if entity_slots is None:
            entity_slots, _ = self._extra_entity_layout(snapshot, player_id)
        if entity_slots:
            # 提示按原位置查找宿主，模型表和关系指针必须使用同一套新槽位
            entities = list(snapshot.entities)
            for old, new in entity_slots.items():
                entities[new] = snapshot.entities[old]
            snapshot = copy(snapshot)
            snapshot.entities = entities
        g = snapshot.global_data
        global_vec = self._encode_global_vector(g, player_id)
        player_context = self._encode_player_context(g, player_id)
        phase_category = self._encode_phase_category(g.phase_id)
        
        # 核心优化：直接预分配全量固定形状的 NumPy 数组，天然自带 Padding
        card_indices = np.full(
            MAX_CARDS,
            self.card_vocabulary.padding_id,
            dtype=np.int64,
        )
        card_overlay_indices = np.full(
            MAX_CARDS,
            self.card_vocabulary.padding_id,
            dtype=np.int64,
        )
        card_alias_indices = np.full(
            MAX_CARDS,
            self.card_vocabulary.padding_id,
            dtype=np.int16,
        )
        card_overlay_rest_indices = np.full(
            (MAX_CARDS, CARD_ADDITIONAL_OVERLAY_SLOTS),
            self.card_vocabulary.padding_id,
            dtype=np.int16,
        )
        card_reason_bytes = np.zeros(
            (MAX_CARDS, CARD_REASON_BYTES), dtype=np.uint8
        )
        if turn_rows is None:
            turn_rows = self._turn_name_rows(snapshot, player_id)
        card_turn_facts = np.zeros((MAX_CARDS, 1 + TURN_NAME_BYTES), dtype=np.uint8)
        card_status_bits = np.zeros(
            (MAX_CARDS, CARD_STATUS_BITS), dtype=np.uint8
        )
        card_owner_roles = np.zeros(MAX_CARDS, dtype=np.uint8)
        card_relation_indices = np.full(
            (MAX_CARDS, CARD_RELATION_SLOTS),
            MAX_CARDS,
            dtype=np.uint8,
        )
        card_relation_types = np.zeros(
            (MAX_CARDS, CARD_RELATION_SLOTS), dtype=np.uint8
        )
        card_counter_type_bytes = np.zeros(
            (MAX_CARDS, CARD_COUNTER_SLOTS, CARD_COUNTER_TYPE_BYTES),
            dtype=np.uint8,
        )
        card_counter_values = np.zeros(
            (MAX_CARDS, CARD_COUNTER_SLOTS), dtype=np.float16
        )
        card_races = np.zeros(MAX_CARDS, dtype=np.int64)
        card_attrs = np.zeros(MAX_CARDS, dtype=np.int64)
        card_setcodes = np.zeros((MAX_CARDS, 4), dtype=np.int64)
        card_feats = np.zeros(
            (MAX_CARDS, CARD_NUMERIC_FEATURE_DIM),
            dtype=np.float32,
        )
        card_zones = np.zeros(MAX_CARDS, dtype=np.int64)
        card_positions = np.zeros(MAX_CARDS, dtype=np.int64)
        masks = np.zeros(MAX_CARDS, dtype=np.bool_)

        # ==========================================
        # 1. 处理场上/手牌/墓地实体 
        # ==========================================
        for i, e in enumerate(snapshot.entities[:MAX_CARDS]):
            card_zones[i] = self._encode_zone_category(e.location)
            card_positions[i] = self._encode_position_category(e.position)
            is_visible = self._is_entity_visible_to_player(e, player_id, grave_blocked)
            if is_visible:
                card_indices[i] = self._encode_card_code(e.code)
                if card_indices[i] >= FIRST_CARD_TOKEN_ID:
                    card_turn_facts[i, 0] = self._entry_age(e, snapshot, player_id)
                    if turn_rows and card_indices[i] in turn_rows:
                        card_turn_facts[i, 1:] = turn_rows[card_indices[i]]
                pos_x, pos_y = self._get_coords(player_id, e.owner, e.location, e.sequence)

                visible_type = e.type_mask
                visible_race = e.race
                visible_attr = e.attribute
                visible_level = e.level
                visible_rank = e.rank
                visible_link_rating = e.link_rating
                visible_lscale = e.lscale
                visible_rscale = e.rscale
                visible_link_marker = e.link_marker
                visible_current_atk = e.current_atk
                visible_current_def = e.current_def
                visible_base_atk = e.base_atk
                visible_base_def = e.base_def
                visible_overlay_count = e.overlay_count
                visible_counter_count = e.counter_count
                visible_is_equipped = e.is_equipped
                visible_setcodes = e.setcodes
                mask = getattr(e, 'used_effect_mask', 0)

                used_eff_0 = 1.0 if (mask & (1 << 0)) else 0.0
                used_eff_1 = 1.0 if (mask & (1 << 1)) else 0.0
                used_eff_2 = 1.0 if (mask & (1 << 2)) else 0.0
                used_eff_3 = 1.0 if (mask & (1 << 3)) else 0.0
                used_eff_4 = 1.0 if (mask & (1 << 4)) else 0.0
                used_eff_5 = 1.0 if (mask & (1 << 5)) else 0.0
                used_eff_6 = 1.0 if (mask & (1 << 6)) else 0.0
                used_eff_7 = 1.0 if (mask & (1 << 7)) else 0.0

                feat_numeric = [
                    1.0 if e.owner == player_id else -1.0, 0.0 if e.location == Zone.EXTRA else e.sequence / 10.0,
                    visible_current_atk / 4000.0, visible_current_def / 4000.0,
                    visible_base_atk / 4000.0, visible_base_def / 4000.0,
                    pos_x, pos_y, visible_level / 12.0,
                    visible_lscale / 13.0, visible_rscale / 13.0,
                    1.0 if e.is_public else 0.0,
                    min(visible_overlay_count / 5.0, 1.0),
                    min(visible_counter_count / 10.0, 1.0),
                    1.0 if visible_is_equipped else 0.0,
                    used_eff_0, used_eff_1, used_eff_2, used_eff_3, used_eff_4, used_eff_5, used_eff_6, used_eff_7,
                    visible_rank / 13.0, visible_link_rating / 8.0,
                ]
                feat_numeric.extend(_visible_card_flags(visible_type, visible_link_marker))
                card_feats[i] = feat_numeric

                card_races[i], card_attrs[i], card_setcodes[i] = model_card_metadata(
                    visible_race, visible_attr, visible_setcodes
                )
                masks[i] = True
                overlay_code = getattr(e, 'top_overlay_code', 0)
                card_overlay_indices[i] = (
                    self._encode_card_code(overlay_code)
                    if overlay_code
                    else self.card_vocabulary.padding_id
                )

                current_code = int(getattr(e, 'current_code', 0) or 0)
                if current_code and self._model_code(current_code) != self._model_code(int(e.code)):
                    card_alias_indices[i] = self._encode_card_code(current_code)

                overlays = getattr(e, 'overlay_codes', ())
                if overlays:
                    for slot, overlay_code in enumerate(islice(overlays, 1, 1 + CARD_ADDITIONAL_OVERLAY_SLOTS)):
                        card_overlay_rest_indices[i, slot] = self._encode_card_code(overlay_code)

                reason = int(getattr(e, 'reason', 0) or 0) & 0xFFFFFFFF
                if reason:
                    card_reason_bytes[i] = self._pack_transition_bits(reason, CARD_REASON_BYTES)
                card_status_bits[i] = [
                    int(bool(getattr(e, 'is_disabled', False))),
                    int(bool(getattr(e, 'properly_summoned', False))),
                    int(bool(getattr(e, 'is_forbidden', False))),
                ]
                original_owner = int(getattr(e, 'original_owner', -1))
                if original_owner in (0, 1):
                    card_owner_roles[i] = 1 if original_owner == player_id else 2

                # 先过滤再限长，隐藏原因卡既不占槽也不挤掉后续公开关系
                if getattr(e, 'relation_types', ()):
                    relations = visible_card_relations(e, original_entities, player_id, grave_blocked)
                    for slot, (relation_type, target_index) in enumerate(relations):
                        if slot >= CARD_RELATION_SLOTS:
                            break
                        target_index = entity_slots.get(target_index, target_index)
                        if 0 <= int(target_index) < MAX_CARDS:
                            card_relation_indices[i, slot] = int(target_index)
                            card_relation_types[i, slot] = int(relation_type)

                counters = getattr(e, 'counter_items', ())
                for slot, (counter_type, counter_count) in enumerate(islice(counters, CARD_COUNTER_SLOTS)):
                    counter_type = int(counter_type) & 0xFFFF
                    card_counter_type_bytes[i, slot] = [
                        (counter_type >> (byte_index * 8)) & 0xFF
                        for byte_index in range(CARD_COUNTER_TYPE_BYTES)
                    ]
                    card_counter_values[i, slot] = min(
                        max(float(counter_count) / 10.0, 0.0),
                        25.0,
                    )

            else:
                if e.location == Zone.HAND:
                    card_indices[i] = self.card_vocabulary.hidden_hand_id
                elif e.location == Zone.SZONE:
                    card_indices[i] = self.card_vocabulary.hidden_szone_id
                else:
                    card_indices[i] = self.card_vocabulary.unknown_id
                card_overlay_indices[i] = self.card_vocabulary.padding_id
                masks[i] = True
                card_feats[i, :4] = [-1.0, 0.0 if e.location == Zone.EXTRA else e.sequence / 10.0, -1.0, -1.0]

        # ==========================================
        # 2. 读取本席开局画像和当前余牌
        # ==========================================
        deck, profile = self._encode_decks(snapshot, player_id)

        # ==========================================
        # 2.5 处理连锁堆栈 (MAX_CHAIN = 12)
        # ==========================================
        MAX_CHAIN = 12
        c_masks = np.zeros(MAX_CHAIN, dtype=np.bool_)
        c_card_idx = np.zeros(MAX_CHAIN, dtype=np.int64)
        c_effect_slots = np.zeros(MAX_CHAIN, dtype=np.uint8)
        c_desc = np.zeros(MAX_CHAIN, dtype=np.int64)
        c_context = np.zeros((MAX_CHAIN, CHAIN_CONTEXT_DIM), dtype=np.float16)
        c_zones = np.zeros((MAX_CHAIN, 2), dtype=np.int64)
        c_positions = np.zeros(MAX_CHAIN, dtype=np.int64)
        if hasattr(snapshot, 'chain_stack'):
            for i, item in enumerate(snapshot.chain_stack[:MAX_CHAIN]):
                c_card_idx[i] = self._encode_card_code(item['code'])
                c_effect_slots[i] = self._encode_effect_slot(
                    item.get('effect_slot', -1)
                )
                c_desc[i] = int(item.get('desc', 0)) % 1024
                c_context[i] = self._encode_chain_context(item, player_id)
                c_zones[i] = [
                    self._encode_zone_category(item.get('hl', 0)),
                    self._encode_zone_category(item.get('l', 0)),
                ]
                c_positions[i] = self._encode_position_category(item.get('hp', 0))
                c_masks[i] = True

        # ==========================================
        # 2.6 处理动作历史雷达 (MAX_HISTORY = 8)
        # ==========================================
        MAX_HISTORY = 8
        h_masks = np.zeros(MAX_HISTORY, dtype=np.bool_)
        h_card_idx = np.zeros(MAX_HISTORY, dtype=np.int64)
        h_effect_slots = np.zeros(MAX_HISTORY, dtype=np.uint8)

        if hasattr(snapshot, 'history_stack'):
            for i, item in enumerate(snapshot.history_stack[:MAX_HISTORY]):
                h_card_idx[i] = self._encode_card_code(item['code'])
                h_effect_slots[i] = self._encode_effect_slot(
                    item.get('effect_slot', -1)
                )
                h_masks[i] = True

        # ==========================================
        # 3. 最终打包 (直接包装为 Tensor)
        # ==========================================
        # 哨兵雷达：在强转和 clip 之前，进行深度数值自检，绝不静默隐藏 Bug
        has_nan = np.isnan(card_feats).any()
        has_inf = np.isinf(card_feats).any()
        has_pos_extreme = (card_feats > 65500.0).any()
        has_neg_extreme = (card_feats < -65500.0).any() # 捕获异常负向数值（Underflow）

        if has_nan or has_inf or has_pos_extreme or has_neg_extreme:
            print("\n🛑 [FeatureEncoder 核心警报] 决斗管线中惊现破坏性投毒特征数据！已自动动态拦截排毒！")
            print("   -> 🔍 毒素成因: " + 
                  ("【NaN 空值】 " if has_nan else "") + 
                  ("【Inf 无穷大】 " if has_inf else "") + 
                  ("【正向超界 Max限】 " if has_pos_extreme else "") + 
                  ("【负向超界 Min限】" if has_neg_extreme else ""))
            
            # 开启全息追踪，遍历当前盘面实体，精准揪出下毒的卡片
            from card_reader import card_db
            found_culprit = False
            for idx, e in enumerate(snapshot.entities[:MAX_CARDS]):
                # 采用 abs() 绝对值判定，同时将正向膨胀与负向脏内存（如未初始化内存里的负数）一网打尽
                if abs(e.current_atk) > 260000000 or abs(e.current_def) > 260000000 or abs(e.base_atk) > 260000000 or abs(e.base_def) > 260000000 or e.code < 0:
                    found_culprit = True
                    c_name = "未知卡片"
                    try: c_name = card_db.get_card_name(e.code)
                    except Exception as ex:
                        print(f"   -> ⚠️ 追踪异常: 无法查询卡片代码 {e.code} 的名称，可能是非法代码或数据库未收录 | 错误详情: {ex}")
                    print(f"   ├─🎯 涉案实体索引: [{idx}] | 区域: {Zone.get_str(e.location)} | 槽位序号: {e.sequence}")
                    print(f"   ├─🃏 涉案卡片身份: 【{c_name}】 (真实卡密 Code: {e.code}) | 实际拥有者: 玩家 {e.owner}")
                    print(f"   └─📊 崩溃现场面板: 当前ATK={e.current_atk} | 当前DEF={e.current_def} | 原始ATK={e.base_atk} | 原始DEF={e.base_def}")
            
            if not found_culprit:
                print(f"   -> 💡 提示: 异常未源于可见怪兽面板，可能由于全局常数计算或隐藏特征通道越界（特征矩阵极值跨度: {np.min(card_feats)} ~ {np.max(card_feats)}）")
            print("   -> 🛡️ 安全状态: 雷达已强制重置该高维特征至 float16 物理极限安全带宽，对局继续，主进程 GPU 运算图保持绝对纯净。\n")

        # 有多大拉多大：利用 float16 临界区安全上限进行动态截断，吸收极值，阻止管道崩溃
        card_feats = np.clip(card_feats, -65500.0, 65500.0)
        
        base_dict = {
            'global': torch.tensor(global_vec, dtype=torch.float32).unsqueeze(0),
            'phase': torch.tensor(
                [phase_category],
                dtype=torch.long,
            ).unsqueeze(0),
            'player_context': torch.tensor(
                player_context,
                dtype=torch.long,
            ).unsqueeze(0),
            # 部署/竞技默认启用；训练 Worker 会按整局覆写并把同一掩码存入 PPO
            'deck_film_mask': torch.ones((1, 1), dtype=torch.bool),
            
            'card_idx': _batched(card_indices),
            'card_alias_idx': _batched(card_alias_indices),
            'card_overlay_idx': _batched(card_overlay_indices),
            'card_overlay_rest_idx': _batched(card_overlay_rest_indices),
            'card_reason_bytes': _batched(card_reason_bytes),
            'card_status_bits': _batched(card_status_bits),
            'card_turn_facts': _batched(card_turn_facts),
            'public_chain_facts': self._encode_public_chain_facts(snapshot, player_id),
            'card_owner_role': _batched(card_owner_roles),
            'card_relation_idx': _batched(card_relation_indices),
            'card_relation_type': _batched(card_relation_types),
            'card_counter_type_bytes': _batched(card_counter_type_bytes),
            'card_counter_value': _batched(card_counter_values),
            'field_zone_mask': _batched(
                self._encode_field_zone_mask(
                    getattr(g, 'disabled_field_mask', 0),
                    player_id,
                )
            ),
            'card_race': _batched(card_races),
            'card_attr': _batched(card_attrs),
            'card_setcodes': _batched(card_setcodes),
            'card_feats': _batched(card_feats),
            'card_zone': _batched(card_zones),
            'card_position': _batched(card_positions),
            'padding_mask': _batched(masks),
            
            **deck,

            'c_mask': _batched(c_masks),
            'c_card_idx': _batched(c_card_idx),
            'c_effect_slot': _batched(c_effect_slots),
            'c_desc': _batched(c_desc),
            'c_context': _batched(c_context),
            'c_zone': _batched(c_zones),
            'c_position': _batched(c_positions),
            'h_mask': _batched(h_masks),
            'h_card_idx': _batched(h_card_idx),
            'h_effect_slot': _batched(h_effect_slots),
        }

        base_dict.update(profile)
        base_dict.update(self._encode_transition_history(snapshot, player_id))
        base_dict.update(self._encode_public_observation(snapshot, player_id))
        base_dict.update(self._encode_current_context(snapshot, player_id))
        return base_dict

if __name__ == "__main__":
    enc = GalateaEncoder()
    print("Encoder (with Semantic Active) Ready.")
