# 本文件统一维护 V4 模型协议字段清单与结构哈希

import hashlib
import json

from auxiliary_heads import (
    AUXILIARY_BACKBONE_SCALE_MAX,
    AUXILIARY_BOUNDARY_CLASS_COUNT,
    AUXILIARY_COMPONENT_WEIGHTS,
    AUXILIARY_FUTURE_DELTA_WIDTH,
    AUXILIARY_FUTURE_HORIZONS,
    AUXILIARY_HEAD_HIDDEN_DIM,
    AUXILIARY_IMMEDIATE_DELTA_WIDTH,
    AUXILIARY_LOSS_COEF,
    AUXILIARY_MESSAGE_GROUP_COUNT,
    AUXILIARY_PROBE_STEPS,
    AUXILIARY_RAMP_STEPS,
    AUXILIARY_RESULT_BIT_COUNT,
    AUXILIARY_TERMINAL_OUTCOME_CLASS_COUNT,
)
from auxiliary_targets import AUXILIARY_TARGET_FORMAT_VERSION
from goal_planner import (
    PLAN_CONSISTENCY_WEIGHT,
    PLAN_HIDDEN_DIM,
    PLAN_LATENT_DIM,
    PLAN_MAX_AMPLITUDE,
    PLANNING_COMPONENT_WEIGHTS,
    PLANNING_LOSS_COEF,
)
from card_vocab import (
    CARD_VOCAB_FORMAT_VERSION,
    CARD_VOCAB_RESERVED_TOKENS,
    FIRST_CARD_TOKEN_ID,
    get_default_card_vocabulary,
)
from deck_encoder import DECK_LATENT_COUNT, DECK_SECTION_COUNT
from deck_protocol import MAX_DECK_PROFILE_ENTRIES, DeckSection
from data_types import (
    ACTION_OPERATION_COUNT,
    ACTION_TARGET_SLOTS,
    CARD_ADDITIONAL_OVERLAY_SLOTS,
    CARD_COUNTER_SLOTS,
    CARD_COUNTER_TYPE_BYTES,
    CARD_RELATION_SLOTS,
    CARD_REASON_BYTES,
    CARD_STATUS_BITS,
    TURN_NAME_BYTES,
    PUBLIC_CHAIN_ROWS,
    PUBLIC_CHAIN_WIDTH,
    FIELD_ZONE_BITS,
    FIELD_ZONE_BYTES,
    GLOBAL_FEATURE_DIM,
    PHASE_CATEGORY_COUNT,
    POSITION_CATEGORY_COUNT,
    SUMMON_METHOD_COUNT,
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
    SummonMethod,
)
from event_history import get_transition_event_protocol_descriptor
from public_observation import public_observation_descriptor
from semantic_lookup import (
    STATIC_SEMANTIC_LOOKUP_FORMAT_VERSION,
    get_static_semantic_lookup,
)


class SemanticLookupMismatchError(ValueError):
    """区分语义内容身份变化，避免将其与协议结构或模型文件损坏混淆"""


class ObservationProtocolMismatchError(ValueError):
    """区分可迁移权重的旧观测合同与不能直接复用的静态计算图"""


MODEL_PROTOCOL_VERSION = 4
PROTOCOL_SCHEMA_REVISION = 28
CANDIDATE_CONTEXT_VERSION = 1
OPPONENT_FILM_VERSION = 2
SELF_STYLE_VERSION = 3


def candidate_context_version(config):
    """读取策略头架构，未标记的 V4 检查点使用原独立候选评分"""
    version = config.get("candidate_context_version", 0)
    if type(version) is not int or version not in (0, CANDIDATE_CONTEXT_VERSION):
        raise ValueError(f"unsupported candidate_context_version: {version!r}")
    return version


def opponent_film_version(config):
    """0 无调制，1 读取旧场面快照，2 使用独立的对手开局构筑输入"""
    version = config.get("opponent_film_version", 0)
    if type(version) is not int or version not in (0, 1, OPPONENT_FILM_VERSION):
        raise ValueError(f"unsupported opponent_film_version: {version!r}")
    if version == 2 and not self_style_version(config):
        raise ValueError("对手开局风格调制要求 self_style_version 为 1、2 或 3")
    return version


def self_style_version(config):
    """0 只读当前画像，1 双路，2 增加逐卡表示，3 补充无实体指针的己方额外特召"""
    version = config.get("self_style_version", 0)
    if type(version) is not int or version not in (0, 1, 2, SELF_STYLE_VERSION):
        raise ValueError(f"unsupported self_style_version: {version!r}")
    return version


def _schema_descriptor(card_vocabulary):
    """生成当前 V4 开发阶段实际启用的模型协议描述"""
    return {
        "model_protocol_version": MODEL_PROTOCOL_VERSION,
        "schema_revision": PROTOCOL_SCHEMA_REVISION,
        "public_observation": public_observation_descriptor(),
        "card_features": {
            "race_mask_bits": 26,
            "attribute_mask_bits": 7,
            "physical_and_declaration": "mean_of_active_bits_zero_when_empty",
            "lua_constants": "one_based_bit_index_then_all",
            "setcode": "four_uint16_slots_family_low12_variant_high4_paired",
        },
        "card_identity": {
            "mapping": "append_only_exact_v1",
            "alternate_art_projection": {
                "physical_identity": "preserve_ydk_and_entity_codes",
                "model_identity": "cdb_alias_if_eligible_else_raw_code",
                "alias_must_exist_in_cdb": True,
                "both_codes_must_exist_in_vocabulary": True,
                "absolute_code_difference_inclusive": [1, 19],
                "excluded_source_codes": [5405695],
                "deck_profile_counts": "sum_initial_and_remaining_by_section_and_model_identity",
            },
            "vocabulary_format_version": CARD_VOCAB_FORMAT_VERSION,
            "capacity": card_vocabulary.capacity,
            "first_card_token_id": FIRST_CARD_TOKEN_ID,
            "reserved_tokens": CARD_VOCAB_RESERVED_TOKENS,
            "indexed_inputs": [
                "card_idx",
                "card_alias_idx",
                "card_overlay_idx",
                "card_overlay_rest_idx",
                "deck_idx",
                "deck_profile_card_idx",
                "c_card_idx",
                "h_card_idx",
                "act_code",
                "act_target_code",
                "event_card_idx",
                "event_target_card_idx",
                "hint_card_idx",
                "hint_semantic_card_idx",
                "known_deck_idx",
                "event_public_code",
                "current_context_code",
                "public_chain_facts",
            ],
        },
        "global_state": {
            "continuous_input": "global",
            "continuous_dim": GLOBAL_FEATURE_DIM,
            "continuous_fields": [
                "turn_count",
                "is_current_players_turn",
                "current_player_went_first",
                "current_player_turn_count",
                "opponent_turn_count",
                "relative_resource_pairs",
            ],
            "player_context_input": "player_context",
            "player_context_slots": [
                "decision_player",
                "turn_player",
                "starting_player",
            ],
            "player_role_encoding": {
                "unknown": 0,
                "self": 1,
                "opponent": 2,
            },
            "categorical_phase_input": {
                "name": "phase",
                "shape": [1],
                "categories": PHASE_CATEGORY_COUNT,
            },
        },
        "categorical_locations": {
            "zone_categories": ZONE_CATEGORY_COUNT,
            "position_categories": POSITION_CATEGORY_COUNT,
            "card_inputs": ["card_zone", "card_position"],
            "chain_inputs": ["c_zone", "c_position"],
            "action_inputs": ["act_location", "act_position"],
        },
        "turn_facts": {
            "card_turn_facts": [120, 1 + TURN_NAME_BYTES],
            "act_turn_facts": [120, 1 + ACTION_TARGET_SLOTS, TURN_NAME_BYTES],
            "storage": "uint8",
            "entry": "controller_zone_unknown_0_this_turn_1_earlier_2_no_opponent_hand",
            "activation": "MSG70_trigger_controller_original_card_model_identity_reset_40_162",
            "name_bytes": ["self_flags", "self_slot_mask", "opponent_flags", "opponent_slot_mask"],
            "flags": ["observed", "repeated", "unbound_slot"],
            "slots": "exact_zero_based_lsb_first_8",
            "action_rows": "visible_action_code_then_aligned_explicit_target_codes",
        },
        "public_chain_facts": {
            "shape": [PUBLIC_CHAIN_ROWS, PUBLIC_CHAIN_WIDTH],
            "storage": "int16",
            "columns": [
                "source_token", "effect_slot_plus_one", "trigger_role", "turn_age", "status_bits",
                "moved_token", "old_role", "old_zone_mask", "new_role", "new_zone_mask",
                "count", "overflow", "description_byte_0", "description_byte_1",
                "description_byte_2", "description_byte_3",
            ],
            "token_columns": [0, 5],
            "roles": "unknown_0_self_1_opponent_2",
            "turn_age": "current_1_previous_2",
            "status_bits": ["MSG73_processed", "MSG75_activation_negated", "MSG76_effect_disabled"],
            "scope": "per_viewer_MSG74_completed_chains_reset_on_reload",
            "movement": "MSG50_reason_effect_to_public_zone_during_MSG72_processing",
            "absence": "explicit_negation_without_movement_zeroes_columns_5_to_9",
            "description": "uint32_little_endian",
            "retention": "most_recent_distinct_rows_count_saturates_255_overflow_only_first_row",
        },
        "public_card_state": {
            "source": "public_legacy_ygopro_core_query_card",
            "query_mode": "full_snapshot_without_cache",
            "visibility": "masked_per_decision_player_after_query",
            "dynamic_identity_input": "card_alias_idx",
            "reason_bits_input": {
                "name": "card_reason_bytes",
                "shape": [120, CARD_REASON_BYTES],
                "storage": "little_endian_packed_bits",
                "expanded_bits": 32,
            },
            "status_bits_input": {
                "name": "card_status_bits",
                "shape": [120, CARD_STATUS_BITS],
                "values": ["disabled", "proc_complete", "forbidden"],
            },
            "original_owner_input": "card_owner_role",
            "relations": {
                "index_input": "card_relation_idx",
                "type_input": "card_relation_type",
                "slots": CARD_RELATION_SLOTS,
                "reason_card_projection": "filter_untrackable_locations_per_viewer_before_slot_limit",
                "values": [
                    "none",
                    "equip_target",
                    "effect_target",
                    "reason_card",
                    "equip_source",
                ],
            },
            "overlay_inputs": {
                "first": "card_overlay_idx",
                "additional": "card_overlay_rest_idx",
                "additional_slots": CARD_ADDITIONAL_OVERLAY_SLOTS,
            },
            "typed_counters": {
                "type_bits_input": "card_counter_type_bytes",
                "type_bytes": CARD_COUNTER_TYPE_BYTES,
                "value_input": "card_counter_value",
                "slots": CARD_COUNTER_SLOTS,
            },
            "disabled_field_input": {
                "name": "field_zone_mask",
                "shape": [FIELD_ZONE_BYTES],
                "storage": "little_endian_packed_bits",
                "expanded_bits": FIELD_ZONE_BITS,
            },
            "dynamic_numeric_fields": [
                "level",
                "rank",
                "link_rating",
                "left_scale",
                "right_scale",
                "link_marker",
                "attack",
                "defense",
                "base_attack",
                "base_defense",
            ],
            "summon_state_boundary": {
                "available": "status_proc_complete_only",
                "unavailable": ["summon_type", "summon_location", "summon_player"],
                "policy": "do_not_infer_or_require_private_core_fork",
                "upstream_action": "track_public_api_or_submit_upstream_pr",
            },
        },
        "static_semantics": {
            "lookup_format_version": STATIC_SEMANTIC_LOOKUP_FORMAT_VERSION,
            "index": "exact_card_token_and_lua_effect_slot",
            "effect_slots": 8,
            "lookup_owner": "model_side_registered_buffers",
            "trajectory_mode": "card_and_effect_slot_ids_only",
            "card_identity_inputs": [
                "card_idx",
                "deck_idx",
                "c_card_idx",
                "h_card_idx",
                "event_card_idx",
                "event_target_card_idx",
            ],
            "effect_slot_inputs": [
                "c_effect_slot",
                "h_effect_slot",
                "act_effect_slot",
                "event_effect_slot",
            ],
            "removed_expanded_prefixes": [
                "sem_",
                "d_sem_",
                "c_sem_",
                "h_sem_",
            ],
            "identity_policy": "append_only_card_prefix_with_logical_vectors",
        },
        "deck_profile": {
            "max_entries": MAX_DECK_PROFILE_ENTRIES,
            "identity_input": "deck_profile_card_idx",
            "section_input": "deck_profile_section",
            "section_categories": DECK_SECTION_COUNT,
            "section_values": {
                section.name.lower(): int(section)
                for section in DeckSection
            },
            "initial_count_input": "deck_profile_initial_count",
            "remaining_count_input": "deck_profile_remaining_count",
            "mask_input": "deck_profile_mask",
            "static_card_inputs": [
                "deck_profile_race",
                "deck_profile_attr",
                "deck_profile_setcodes",
            ],
            "latent_count": DECK_LATENT_COUNT,
            "encoder": "permutation_invariant_latent_cross_attention_v1",
            "semantic_summary": "masked_mean_of_all_lua_code_vectors",
            "current_policy_sections": [
                int(DeckSection.MAIN),
                int(DeckSection.EXTRA),
            ],
            "side_policy": "reserved_for_upper_layer_not_emitted_to_bo1_policy",
            "dynamic_overflow_fallback": "legacy_remaining_deck_sequence",
            "policy_fusion": "direct_policy_and_value_intent_summary",
        },
        "layered_film": {
            "scope": "per_transformer_layer_and_sublayer",
            "sublayers": ["attention", "ffn"],
            "parameters": ["gamma", "beta"],
            "global_condition": ["global", "phase_context"],
            "deck_condition": "deck_style",
            "deck_gate": "zero_initialized_per_layer_sublayer_parameter_channel",
            "deck_condition_dropout": {
                "probability": 0.1,
                "scope": "whole_training_duel",
                "mask_input": {
                    "name": "deck_film_mask",
                    "dtype": "bool",
                    "shape": [1],
                    "false_meaning": "disable_deck_film_only",
                },
                "ppo_consistency": "sampled_once_and_stored_per_step",
                "deployment_default": True,
            },
            "maximum_absolute_modulation": 0.5,
            "combination": "0.5*tanh(global_raw+tanh(deck_gate)*deck_raw)",
            "direct_deck_intent_path": True,
        },
        "action_semantics": {
            "overflow_exits": {
                "phase": "10_m2_ep_11_bp_ep_reserve_legal_before_limit",
                "chain": "16_reserve_cancel_only_when_optional",
                "order": "move_excess_after_exits_keep_wire_indices",
            },
            "selection_state": {
                "material_sets": "15_20_23_multi_sort_aligned_targets_before_limit_omit_wire",
                "mandatory": "23_mandatory_and_optional_sorted_separately",
                "extra_instances": "visible_state_tiebreak_and_signature_including_unselect_focus",
                "extra_moves": "shift_sparse_slots_drop_facedown_tracking_on_shuffle",
                "sort_card": "25_reply_rank_per_original_index",
            },
            "unordered_extra": {
                "scope": ["11_special_summon", "15_select_card", "26_select_unselect"],
                "sequence": "zero_in_action_and_transition_for_extra_only",
                "response": "omit_extra_menu_indices_and_select_card_macro_wire",
                "targets": "controller_zone_nonextra_sequence_position_visible_code_before_truncation",
                "signature": "omit_extra_sequence_and_extra_entity_slot",
                "entities": "visible_order_per_owner_zero_sequence_remap_references",
            },
            "operation_input": {
                "name": "act_operation",
                "shape": [120],
                "dtype": "uint8",
                "categories": ACTION_OPERATION_COUNT,
                "values": {
                    operation.name.lower(): int(operation)
                    for operation in ActionOperation
                },
                "visibility": "public_prompt",
                "source": "core_message_candidate_family",
                "lifecycle": "current_legal_action_snapshot",
                "missing_value": int(ActionOperation.DEFAULT),
                "consumers": [
                    "action_signature",
                    "policy_network",
                    "onnx",
                    "replay",
                ],
            },
            "summon_method_input": {
                "name": "act_summon_method",
                "shape": [120],
                "dtype": "uint8",
                "categories": SUMMON_METHOD_COUNT,
                "values": {
                    method.name.lower(): int(method)
                    for method in SummonMethod
                },
                "visibility": "public_prompt",
                "source": "core_message_or_verified_runtime_evidence",
                "lifecycle": "current_legal_action_snapshot",
                "missing_value": int(SummonMethod.NONE),
                "unknown_special_value": int(SummonMethod.SPECIAL_UNKNOWN),
                "consumers": [
                    "action_signature",
                    "policy_network",
                    "onnx",
                    "replay",
                ],
            },
            "selection_state_machines": {
                "iterative_messages": [26],
                "complete_combination_messages": [15, 20, 23],
                "type_15_cancel_source": "core_cancelable_flag",
                "type_20_legality": "max_card_count_and_min_release_value",
                "type_23_cancelable": False,
                "type_26_terminal_response": "int32_minus_one",
                "core_response_buffer_bytes": 512,
            },
        },
        "transition_history": {
            "event_protocol": get_transition_event_protocol_descriptor(),
            "history_size": TRANSITION_EVENT_HISTORY_SIZE,
            "retention": "latest_visible_per_player_before_history_limit",
            "order": "oldest_to_newest_after_visibility_filtering",
            "visibility": "field_level_player_mask_before_tensor_encoding",
            "inputs": {
                "mask": [TRANSITION_EVENT_HISTORY_SIZE],
                "source_card": [TRANSITION_EVENT_HISTORY_SIZE],
                "source_effect_slot": [TRANSITION_EVENT_HISTORY_SIZE],
                "source_context": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_LOCATION_DIM,
                ],
                "target_card": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_TARGET_SLOTS,
                ],
                "target_context": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_TARGET_SLOTS,
                    TRANSITION_EVENT_LOCATION_DIM,
                ],
                "target_mask": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_TARGET_SLOTS,
                ],
                "result_bytes": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_RESULT_BYTES,
                ],
                "message_bytes": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_MESSAGE_BYTES,
                ],
                "lp_delta": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_LP_DIM,
                ],
                "zone_delta": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    2 * TRANSITION_ZONE_COUNT,
                ],
                "chain": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_CHAIN_DIM,
                ],
                "counts": [
                    TRANSITION_EVENT_HISTORY_SIZE,
                    TRANSITION_EVENT_COUNT_DIM,
                ],
            },
            "source_semantics": "exact_card_and_lua_effect_slot",
            "target_semantics": "card_identity_and_all_lua_code_mean",
            "encoder": "target_pool_then_ordered_depthwise_context_pool_v1",
            "policy_value_fusion": "zero_initialized_bounded_residual_gate",
            "empty_history": "all_zero_masked_vector",
        },
        "training_auxiliary_heads": {
            "target_format_version": AUXILIARY_TARGET_FORMAT_VERSION,
            "inputs": ["shared_state", "selected_option"],
            "result_bits": AUXILIARY_RESULT_BIT_COUNT,
            "message_groups": AUXILIARY_MESSAGE_GROUP_COUNT,
            "boundary_classes": AUXILIARY_BOUNDARY_CLASS_COUNT,
            "terminal_outcome_classes": AUXILIARY_TERMINAL_OUTCOME_CLASS_COUNT,
            "head_hidden_dim": AUXILIARY_HEAD_HIDDEN_DIM,
            "immediate_delta_width": AUXILIARY_IMMEDIATE_DELTA_WIDTH,
            "future_horizons": [
                item.name.lower() for item in AUXILIARY_FUTURE_HORIZONS
            ],
            "future_resource_width": AUXILIARY_FUTURE_DELTA_WIDTH,
            "loss_coefficient": AUXILIARY_LOSS_COEF,
            "component_weights": AUXILIARY_COMPONENT_WEIGHTS,
            "policy_value_feedback": False,
            "standard_onnx_output": False,
            "backbone_gradient": {
                "method": "trainer_scaled_stop_gradient_bridge",
                "probe_updates": AUXILIARY_PROBE_STEPS,
                "ramp_updates": AUXILIARY_RAMP_STEPS,
                "maximum_scale": AUXILIARY_BACKBONE_SCALE_MAX,
            },
        },
        "goal_planner": {
            "inputs": ["shared_state", "deck_style", "global_context"],
            "latent_dim": PLAN_LATENT_DIM,
            "hidden_dim": PLAN_HIDDEN_DIM,
            "recompute": "every_decision",
            "policy_value_fusion": "separate_zero_initialized_bounded_gates",
            "maximum_residual_amplitude": PLAN_MAX_AMPLITUDE,
            "future_horizons": [
                item.name.lower() for item in AUXILIARY_FUTURE_HORIZONS
            ],
            "planning_loss_coefficient": PLANNING_LOSS_COEF,
            "component_weights": PLANNING_COMPONENT_WEIGHTS,
            "same_turn_phase_consistency_weight": PLAN_CONSISTENCY_WEIGHT,
            "consistency_pairing": (
                "adjacent_same_actor_turn_phase_nonoverlapping"
            ),
            "ppo_shuffle": "two_sample_units_even_minibatch",
            "backbone_gradient": "shared_auxiliary_probe_ramp",
            "persistent_option": False,
            "tree_search": False,
            "standard_onnx_internal": True,
            "standard_onnx_output": False,
        },
        "inherited_protocol": "galatea_model_protocol_v3",
    }


def _protocol_descriptor_hash(descriptor):
    """以统一规范计算结构身份，不混入运行路径或训练轮次"""
    encoded = json.dumps(descriptor, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _revision_27_descriptor(card_vocabulary):
    """重建超长动作菜单直接按前缀截取的旧观测描述"""
    descriptor = _schema_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 27
    descriptor['action_semantics'].pop('overflow_exits')
    return descriptor


def _revision_26_descriptor(card_vocabulary):
    """重建撤选到空集时仍把焦点卡记作目标的旧观测描述"""
    descriptor = _revision_27_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 26
    descriptor['transition_history']['event_protocol'].pop('type_26_unselect')
    return descriptor


def _revision_25_descriptor(card_vocabulary):
    """重建先截取双方最近事件再按席过滤的旧观测描述"""
    descriptor = _revision_26_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 25
    descriptor['transition_history'].pop('retention')
    return descriptor


def _revision_24_descriptor(card_vocabulary):
    """重建按内核位置直接引用原因卡的旧观测描述"""
    descriptor = _revision_25_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 24
    descriptor['public_card_state']['relations'].pop('reason_card_projection')
    return descriptor


def _revision_23_descriptor(card_vocabulary):
    """重建未保留跨回合公开链节事实的观测描述"""
    descriptor = _revision_24_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 23
    descriptor.pop('public_chain_facts')
    descriptor['card_identity']['indexed_inputs'].remove('public_chain_facts')
    return descriptor


def _revision_22_descriptor(card_vocabulary):
    """重建尚未加入本次入区时间和同名发动记录的观测描述"""
    descriptor = _revision_23_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 22
    descriptor.pop('turn_facts')
    return descriptor


def _revision_21_descriptor(card_vocabulary):
    """重建连锁结束时额外区提示按内核到达顺序编码的观测描述"""
    descriptor = _revision_22_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 21
    descriptor['transition_history']['event_protocol'].pop('extra_hint_removal_order')
    return descriptor


def _revision_20_descriptor(card_vocabulary):
    """重建普通多选仍保留生成顺序的观测描述"""
    descriptor = _revision_21_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 20
    descriptor['action_semantics'].pop('selection_state')
    return descriptor


def _revision_19_descriptor(card_vocabulary):
    """重建额外卡组候选仍带协议序号的旧观测描述"""
    descriptor = _revision_20_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 19
    descriptor['action_semantics'].pop('unordered_extra')
    return descriptor


def _revision_18_descriptor(card_vocabulary):
    """重建种族、属性与系列仍按旧表取模时的观测描述"""
    descriptor = _revision_19_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 18
    descriptor.pop('card_features')
    return descriptor


def _revision_17_descriptor(card_vocabulary):
    """重建尚未区分实体原号与模型异画映射的观测描述"""
    descriptor = _revision_18_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 17
    descriptor['card_identity'].pop('alternate_art_projection')
    return descriptor


def _revision_16_descriptor(card_vocabulary):
    """重建尚未按接收方投影选卡询问的观测描述"""
    descriptor = _revision_17_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 16
    descriptor['public_observation'].pop('selection_candidates')
    return descriptor


def _revision_15_descriptor(card_vocabulary):
    """重建无独立手牌记忆事实的旧观测描述"""
    descriptor = _revision_16_descriptor(card_vocabulary)
    descriptor['schema_revision'] = 15
    descriptor['public_observation'].pop('opponent_hand_memory')
    return descriptor


def _revision_14_schema_hash(card_vocabulary):
    """仅重建已知的108输入合同，其他结构差异仍会使旧哈希校验失败"""
    descriptor = _revision_15_descriptor(card_vocabulary)
    descriptor["schema_revision"] = 14
    public = dict(descriptor["public_observation"])
    public.pop("current_context", None)
    public["inputs"] = {key: value for key, value in public["inputs"].items()
                        if not key.startswith("current_context_")}
    descriptor["public_observation"] = public
    descriptor["card_identity"]["indexed_inputs"].remove("current_context_code")
    return _protocol_descriptor_hash(descriptor)


def observation_protocol_update(container, *, card_vocabulary=None):
    """仅允许已知旧合同接续，保留来源身份而不改写文件"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    source = container.get('protocol_schema_revision')
    if (container.get('model_protocol_version') != MODEL_PROTOCOL_VERSION
            or type(source) is not int or source not in (14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)):
        return None
    if source == 14:
        previous = _revision_14_schema_hash(vocabulary)
    else:
        describe = {15: _revision_15_descriptor, 16: _revision_16_descriptor,
                    17: _revision_17_descriptor, 18: _revision_18_descriptor,
                    19: _revision_19_descriptor, 20: _revision_20_descriptor,
                    21: _revision_21_descriptor, 22: _revision_22_descriptor,
                    23: _revision_23_descriptor, 24: _revision_24_descriptor,
                    25: _revision_25_descriptor, 26: _revision_26_descriptor,
                    27: _revision_27_descriptor}[source]
        previous = _protocol_descriptor_hash(describe(vocabulary))
    if container.get('protocol_schema_hash') != previous:
        return None
    return {
        "source_protocol_schema_revision": source,
        "source_protocol_schema_hash": container["protocol_schema_hash"],
        "runtime_protocol_schema_revision": PROTOCOL_SCHEMA_REVISION,
        "runtime_protocol_schema_hash": _protocol_descriptor_hash(_schema_descriptor(vocabulary)),
        "status": {14: "current_context_input_extension", 15: "position_free_public_hand_memory",
                   16: "receiver_visible_selection_candidates", 17: "alternate_art_projection",
                   18: "card_feature_encoding", 19: "unordered_extra_selection",
                   20: "selection_state_and_sort_order", 21: "extra_hint_removal_order",
                   22: "visible_card_turn_facts", 23: "public_chain_facts",
                   24: "viewer_visible_reason_card_positions", 25: "viewer_visible_transition_history",
                   26: "type_26_unselect_result_targets",
                   27: "legal_overflow_exits"}[source],
        "weights_preserved": True,
        "message": ("" if source >= 19 else "模型合并确认的异画，种族和属性按位拆分旧权重，子系列补充向量从零输出开始，")
                   + ("" if source >= 21 else "额外区个体状态、多选组合和排序应答已更新，")
                   + ("" if source >= 22 else "连锁结束时的同组额外区提示撤销已按序号整理，原模型出招可能变化，")
                   + ("" if source >= 23 else "新增可见卡片的入区时间和同名发动记录，")
                   + ("" if source >= 24 else "新增本回合与上一回合的公开链节事实，新增分支从零输出开始，空实体池化修正可能影响这类局面的出招，")
                   + ("" if source >= 25 else "按本席可见性过滤原因卡位置引用，")
                   + ("" if source >= 26 else f"各席保留最近 {TRANSITION_EVENT_HISTORY_SIZE} 条可见事件，")
                   + ("" if source >= 27 else "Type26 撤选历史保留被撤卡作为来源，撤空后目标数为零，")
                   + "超长菜单保留合法阶段出口和放弃连锁，旧 ONNX 需从对应 PTH 重导出",
    }


def get_current_protocol_metadata(card_vocabulary=None, *, semantic_root="."):
    """返回检查点、ONNX 和部署包共用的 V4 协议身份"""
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    semantic_lookup = get_static_semantic_lookup(
        semantic_root,
        card_vocabulary=vocabulary,
    )
    descriptor = _schema_descriptor(vocabulary)
    return {
        "model_protocol_version": MODEL_PROTOCOL_VERSION,
        "protocol_schema_revision": PROTOCOL_SCHEMA_REVISION,
        "protocol_schema_hash": _protocol_descriptor_hash(descriptor),
        "card_vocab_hash": vocabulary.vocabulary_hash,
        "card_vocab_size": vocabulary.capacity,
        "card_vocab_card_count": vocabulary.card_count,
        "semantic_lookup_format_version": STATIC_SEMANTIC_LOOKUP_FORMAT_VERSION,
        "semantic_lookup_hash": semantic_lookup.prefix_hash(),
        "semantic_lookup_card_count": vocabulary.card_count,
    }


def apply_current_protocol_metadata(
    config,
    *,
    card_vocabulary=None,
    semantic_root=".",
):
    """校验已有协议字段后，为新网络配置补全当前协议身份"""
    if not isinstance(config, dict):
        raise ValueError("network config must be a dictionary")
    metadata = get_current_protocol_metadata(
        card_vocabulary,
        semantic_root=semantic_root,
    )
    normalized = dict(config)
    candidate_context_version(normalized)
    opponent_film_version(normalized)
    self_style_version(normalized)
    present_keys = [key for key in metadata if key in normalized]
    if present_keys and len(present_keys) != len(metadata):
        raise ValueError("network config contains incomplete protocol metadata")
    if present_keys:
        validate_protocol_metadata(
            normalized,
            label="network config",
            card_vocabulary=card_vocabulary,
            semantic_root=semantic_root,
            allow_semantic_updates=True,
            allow_observation_updates=True,
        )
        update = observation_protocol_update(normalized, card_vocabulary=card_vocabulary)
        if update:
            history = list(normalized.get("observation_protocol_updates", []))
            if not history or history[-1] != update:
                history.append(update)
            normalized["observation_protocol_updates"] = history
    normalized.update(metadata)
    from semantic_lookup import semantic_compatibility_descriptor
    compatibility = semantic_compatibility_descriptor(get_static_semantic_lookup(semantic_root, card_vocabulary=card_vocabulary))
    if compatibility is not None:
        normalized['semantic_compatibility'] = compatibility
    vocab_size = normalized.get("vocab_size", metadata["card_vocab_size"])
    if vocab_size != metadata["card_vocab_size"]:
        raise ValueError(
            "network vocab_size must equal the exact card vocabulary capacity"
        )
    normalized["vocab_size"] = metadata["card_vocab_size"]
    return normalized


def validate_protocol_metadata(
    container,
    *,
    label="artifact",
    card_vocabulary=None,
    semantic_root=".",
    allow_semantic_updates=False,
    allow_observation_updates=False,
):
    """校验结构一致且词表是当前只追加前缀的产物"""
    if not isinstance(container, dict):
        raise ValueError(f"{label} protocol metadata must be a dictionary")
    vocabulary = card_vocabulary or get_default_card_vocabulary()
    expected = get_current_protocol_metadata(
        vocabulary,
        semantic_root=semantic_root,
    )
    observation_update = observation_protocol_update(container, card_vocabulary=vocabulary)
    if observation_update and not allow_observation_updates:
        raise ObservationProtocolMismatchError(
            f"{label} 使用旧观测合同 revision {observation_update['source_protocol_schema_revision']}，当前为 {PROTOCOL_SCHEMA_REVISION}；"
            "PTH可保留权重接续，ONNX须从对应PTH重新导出，精确轨迹须由完整原始捕获重新生成"
        )
    for key in (
        "model_protocol_version",
        "protocol_schema_revision",
        "protocol_schema_hash",
        "card_vocab_size",
        "semantic_lookup_format_version",
    ):
        if observation_update and key in ("protocol_schema_revision", "protocol_schema_hash"):
            continue
        expected_value = expected[key]
        if container.get(key) != expected_value:
            raise ValueError(
                f"{label} {key} does not match the current protocol: "
                f"file={container.get(key)!r}, current={expected_value!r}"
            )
    card_count = container.get("card_vocab_card_count")
    if isinstance(card_count, bool) or not isinstance(card_count, int):
        raise ValueError(f"{label} card_vocab_card_count must be an integer")
    if card_count < 0 or card_count > vocabulary.card_count:
        raise ValueError(
            f"{label} card vocabulary is not a prefix of the current vocabulary"
        )
    prefix_hash = vocabulary.prefix(card_count).vocabulary_hash
    if container.get("card_vocab_hash") != prefix_hash:
        raise ValueError(
            f"{label} card_vocab_hash does not match the current append-only prefix"
        )
    semantic_card_count = container.get("semantic_lookup_card_count")
    if semantic_card_count != card_count:
        raise ValueError(
            f"{label} semantic_lookup_card_count must equal card_vocab_card_count"
        )
    semantic_lookup = get_static_semantic_lookup(
        semantic_root,
        card_vocabulary=vocabulary,
    )
    expected_semantic_hash = semantic_lookup.prefix_hash(card_count)
    if container.get("semantic_lookup_hash") != expected_semantic_hash:
        if not allow_semantic_updates:
            raise SemanticLookupMismatchError(
                f"{label} semantic_lookup_hash does not match the current semantic prefix"
            )
        from semantic_lookup import validate_semantic_update_compatibility
        try:
            validate_semantic_update_compatibility(container, semantic_lookup, directory=semantic_root)
        except ValueError as error:
            raise ValueError(f'{label} semantic_lookup_hash changed incompatibly: {error}') from error
    return expected
