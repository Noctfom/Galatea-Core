# 训练检查点协议版本、身份校验、严格恢复与规范化导出

import os
import re
import stat
import uuid
import warnings
from contextlib import nullcontext
from pathlib import Path

import torch

from data_types import (
    ACTION_TURN_FEATURE_DIM, CARD_TURN_FEATURE_DIM, PUBLIC_CHAIN_HIDDEN, PUBLIC_CHAIN_META_DIM,
)
from deck_protocol import OPPONENT_EVIDENCE_MODE
from semantic_lookup import LEGACY_SEMANTIC_REQUIREMENT_CAPACITY, SEMANTIC_REQUIREMENT_CAPACITY
from protocol_schema import (
    CANDIDATE_CONTEXT_VERSION,
    OPPONENT_FILM_VERSION,
    SELF_STYLE_VERSION,
    MODEL_PROTOCOL_VERSION,
    apply_current_protocol_metadata,
    candidate_context_version,
    opponent_film_version,
    self_style_version,
    get_current_protocol_metadata,
    observation_protocol_update,
    validate_protocol_metadata,
)
from training_validation import validate_model_prefix


# 仅表示训练检查点数据协议，必须独立于 app.py 中的框架版本维护
CHECKPOINT_FORMAT_VERSION = 3
OPPONENT_STYLE_TARGET_MODE = 'current_opening_v1'
OPPONENT_EVIDENCE_TARGET_MODE = 'current_opening_public_v2'
DEFAULT_MODEL_PREFIX = "galatea"
MAX_CHECKPOINT_FILE_BYTES = 32 * 1024 * 1024 * 1024
LEGACY_CARD_EMBEDDING_LAYOUT = 'modulo_v1'
LEGACY_TURN_FACT_LAYOUT = 'absent_v1'
LEGACY_CHAIN_FACT_LAYOUT = 'absent_v1'
_CHAIN_PROJECTIONS = ('chain_fact_in', 'chain_fact_out')
_TURN_PROJECTIONS = {'card_turn_proj': CARD_TURN_FEATURE_DIM, 'action_turn_proj': ACTION_TURN_FEATURE_DIM}
# 旧表行数和可单独表示的位数，末行另留给 Lua 的全种族或全属性条件
_CARD_EMBEDDING_ROWS = {'race_embed.weight': (30, 26), 'attr_embed.weight': (10, 7)}
_REQUIREMENT_WEIGHT = 'sem_req_proj.0.weight'
_LEGACY_REQUIREMENT_SHAPE = (256, LEGACY_SEMANTIC_REQUIREMENT_CAPACITY)
_REQUIREMENT_SHAPE = (256, SEMANTIC_REQUIREMENT_CAPACITY)

REQUIRED_TRAINING_CHECKPOINT_KEYS = {
    "checkpoint_format_version",
    "model_protocol_version",
    "protocol_schema_revision",
    "protocol_schema_hash",
    "card_vocab_hash",
    "card_vocab_size",
    "card_vocab_card_count",
    "semantic_lookup_format_version",
    "semantic_lookup_hash",
    "semantic_lookup_card_count",
    "model_id",
    "model_prefix",
    "run_id",
    "model_state_dict",
    "optimizer_state_dict",
    "scaler_state_dict",
    "net_config",
    "iteration",
    "train_step",
    "global_step",
}


def validate_model_id(model_id):
    """校验框架自动生成的模型 UUID，并返回规范字符串"""
    if not isinstance(model_id, str):
        raise ValueError("model_id must be a UUID string")
    try:
        normalized = str(uuid.UUID(model_id))
    except (ValueError, AttributeError) as error:
        raise ValueError("model_id must be a valid UUID") from error
    if model_id != normalized:
        raise ValueError("model_id must use canonical lowercase UUID format")
    return normalized


def generate_model_id():
    """为全新模型生成不可手动指定的随机 UUID"""
    return str(uuid.uuid4())


def validate_ppo_resume_stage(checkpoint):
    """Inference can load BC weights, but PPO must not restore a BC optimizer."""
    if checkpoint.get('training_stage', 'ppo') != 'ppo':
        raise ValueError('该检查点属于独立模仿学习，不能作为 PPO --resume；继续 PPO 请使用 train --init-from，只载入权重并创建新的 PPO 优化器。')
    return checkpoint


def get_training_lineage(checkpoint, _depth=0):
    """Keep cumulative PPO iterations and BC epochs separate from local counters."""
    if _depth > 16:
        raise ValueError('legacy training lineage is cyclic or too deep')
    lineage = checkpoint.get('training_lineage')
    if lineage is not None:
        if (not isinstance(lineage, dict) or type(lineage.get('format_version')) is not int or lineage.get('format_version') != 1
                or any(type(lineage.get(k)) is not int or lineage[k] < 0 for k in ('ppo_iteration', 'bc_epochs'))):
            raise ValueError('invalid training lineage counters')
        validate_model_prefix(lineage.get('base_prefix'))
        if checkpoint.get('training_stage') == 'imitation' and lineage['bc_epochs'] < checkpoint['iteration']:
            raise ValueError('cumulative BC count is less than local BC epoch')
        if (checkpoint.get('training_stage', 'ppo') == 'ppo'
                and lineage['ppo_iteration'] != checkpoint['iteration']):
            raise ValueError('PPO lineage iteration differs from checkpoint iteration')
        return dict(lineage)
    prefix, ppo, bc = checkpoint['model_prefix'], checkpoint['iteration'], 0
    if checkpoint.get('training_stage') == 'imitation':
        info = checkpoint.get('imitation') or {}
        parent = info.get('parent') or {}
        if parent.get('training_lineage'):
            prior = parent['training_lineage']
            prefix, ppo, bc = prior['base_prefix'], prior['ppo_iteration'], prior['bc_epochs']
        else:
            # Original 3.15.3 stored the parent filename and local BC iteration.
            # Use recorded provenance; never reinterpret the BC epoch as PPO age.
            parent_name = str(parent.get('checkpoint', '')).replace('\\', '/').rsplit('/', 1)[-1]
            match = re.fullmatch(r'(.+)_iter_(\d+)(?:_bc_(\d+))?\.pth', parent_name)
            if not match:
                raise ValueError('legacy BC checkpoint lacks recoverable PPO parent lineage')
            prefix, ppo, bc = match[1], int(match[2]), int(match[3] or 0)
            parent_file = Path(parent.get('checkpoint', ''))
            if prefix == checkpoint['model_prefix'] and parent_file.is_file() and not parent_file.is_symlink():
                previous = safe_load_torch_checkpoint(parent_file, materialize_tensors=False)
                if previous.get('model_id') == parent.get('model_id'):
                    prior = get_training_lineage(previous, _depth + 1)
                    prefix, ppo, bc = prior['base_prefix'], prior['ppo_iteration'], prior['bc_epochs']
        bc += checkpoint['iteration']
    validate_model_prefix(prefix)
    return {'format_version': 1, 'base_prefix': prefix, 'ppo_iteration': ppo, 'bc_epochs': bc}


def checkpoint_stem(checkpoint):
    """Display/save dual counters when lineage is explicitly present or inferred."""
    if checkpoint.get('training_lineage') is not None or checkpoint.get('training_stage') == 'imitation':
        info = get_training_lineage(checkpoint)
        suffix = f"_bc_{info['bc_epochs']}" if info['bc_epochs'] else ''
        return f"{info['base_prefix']}_iter_{info['ppo_iteration']}{suffix}"
    return f"{checkpoint['model_prefix']}_iter_{checkpoint['iteration']}"


def get_checkpoint_format_warning(checkpoint):
    """返回检查点协议版本告警；版本一致时返回空值"""
    actual = checkpoint.get("checkpoint_format_version")
    if (
        isinstance(actual, int)
        and not isinstance(actual, bool)
        and actual == CHECKPOINT_FORMAT_VERSION
    ):
        return None
    return (
        "检查点协议版本不兼容: "
        f"文件={actual!r}, 当前={CHECKPOINT_FORMAT_VERSION}。"
        "该版本独立于 Galatea 框架版本，且当前没有对应迁移规则。"
    )


def get_model_protocol_warning(checkpoint):
    """返回模型内部协议版本告警；一致时返回空值"""
    actual = checkpoint.get("model_protocol_version")
    if (
        isinstance(actual, int)
        and not isinstance(actual, bool)
        and actual == MODEL_PROTOCOL_VERSION
    ):
        return None
    return (
        "模型输入/动作协议版本不兼容: "
        f"文件={actual!r}, 当前={MODEL_PROTOCOL_VERSION}。"
        "该协议决定网络权重与动作张量结构，不能混用。"
    )


def safe_load_torch_checkpoint(
    path,
    map_location="cpu",
    *,
    materialize_tensors=True,
):
    """在固定文件句柄上预检危险全局对象，并用受限反序列化器加载检查点"""
    if not path:
        raise FileNotFoundError(f"training checkpoint does not exist: {path}")
    checkpoint_path = Path(path)
    if checkpoint_path.suffix.casefold() != ".pth":
        raise ValueError("training checkpoint filename must end with .pth")
    if checkpoint_path.is_symlink():
        raise ValueError("symbolic-link checkpoints are not allowed")

    try:
        with open(checkpoint_path, "rb") as stream:
            file_stat = os.fstat(stream.fileno())
            if not stat.S_ISREG(file_stat.st_mode):
                raise ValueError("training checkpoint must be a regular file")
            if file_stat.st_size <= 0:
                raise ValueError("training checkpoint must not be empty")
            if file_stat.st_size > MAX_CHECKPOINT_FILE_BYTES:
                raise ValueError(
                    "training checkpoint exceeds the 32 GiB safety limit"
                )

            unsafe_globals = torch.serialization.get_unsafe_globals_in_checkpoint(
                stream
            )
            if unsafe_globals:
                preview = ", ".join(sorted(unsafe_globals)[:5])
                raise ValueError(
                    "training checkpoint contains non-allowlisted globals: "
                    f"{preview}"
                )
            stream.seek(0)
            if materialize_tensors:
                load_context = nullcontext()
            else:
                from torch._subclasses.fake_tensor import FakeTensorMode

                load_context = FakeTensorMode()
            with load_context:
                return torch.load(
                    stream,
                    map_location=map_location,
                    weights_only=True,
                    mmap=False,
                )
    except FileNotFoundError:
        raise FileNotFoundError(
            f"training checkpoint does not exist: {checkpoint_path}"
        ) from None


def checkpoint_semantic_update(checkpoint, *, semantic_root='.'):
    """区分兼容内容更新与只追加卡密，记录来源但不修改已保存的检查点"""
    from semantic_lookup import get_static_semantic_lookup
    lookup = get_static_semantic_lookup(semantic_root)
    count = checkpoint.get('semantic_lookup_card_count')
    source = checkpoint.get('semantic_lookup_hash')
    if type(count) is not int or not 0 <= count <= lookup.card_vocabulary.card_count:
        return None
    if source == lookup.prefix_hash(count):
        return None
    return {'source_semantic_lookup_hash': source, 'runtime_semantic_lookup_hash': lookup.prefix_hash(),
        'status': 'compatible_content_update',
        'message': '已核验语义编号与向量编码器兼容，保留模型权重并使用更新后的语义；预测可能随新知识变化'}


def checkpoint_semantic_history(checkpoint, *, semantic_root='.'):
    """接续保存时保留语义资产变更来源，同一次兼容更新只记录一次"""
    history = list(checkpoint.get('semantic_asset_updates', []))
    update = checkpoint_semantic_update(checkpoint, semantic_root=semantic_root)
    if update and (not history or history[-1] != update):
        history.append(update)
    return history


def checkpoint_observation_history(checkpoint, *, card_vocabulary=None):
    """保留已知观测合同的接续来源，不改模型权重或原检查点身份"""
    history = list(checkpoint.get('observation_protocol_updates',
                                 (checkpoint.get('net_config') or {}).get('observation_protocol_updates', [])))
    update = observation_protocol_update(checkpoint, card_vocabulary=card_vocabulary)
    if update and (not history or history[-1] != update):
        history.append(update)
    return history


def uses_legacy_card_embeddings(config):
    """资产刷新会更新观测协议，旧权重布局只由原合同或显式标记识别"""
    if 'legacy_card_embedding_layout' in config:
        if config['legacy_card_embedding_layout'] != LEGACY_CARD_EMBEDDING_LAYOUT:
            raise ValueError('检查点的卡片嵌入布局标记无效')
        return True
    revision = config.get('protocol_schema_revision')
    return type(revision) is int and 14 <= revision <= 18


def uses_legacy_turn_facts(config):
    """重导出会刷新协议号，仍需辨认原文件中没有回合属性投影的旧布局"""
    if 'legacy_turn_fact_layout' in config:
        if config['legacy_turn_fact_layout'] != LEGACY_TURN_FACT_LAYOUT:
            raise ValueError('检查点的回合属性布局标记无效')
        return True
    revision = config.get('protocol_schema_revision')
    return type(revision) is int and 14 <= revision <= 22


def uses_legacy_chain_facts(config):
    """修订 23 已有回合属性，公开链节投影的缺失需单独判断"""
    if 'legacy_chain_fact_layout' in config:
        if config['legacy_chain_fact_layout'] != LEGACY_CHAIN_FACT_LAYOUT:
            raise ValueError('检查点的公开链节布局标记无效')
        return True
    revision = config.get('protocol_schema_revision')
    return type(revision) is int and 14 <= revision <= 23


def _opening_style_shapes(config):
    """双方开局分支具有相同的分层调制、场面和规划投影形状"""
    # v1 的分层投影宽度和规划维度为固定值，读取外部检查点时无需构造网络
    width, layers = config.get('d_model', 512), config.get('n_layers', 6)
    hidden, plan = 128, 128
    return {
        'film_gate': (1, layers, 2, 2, width),
        'film_gen.layer_scale': (1, layers, 2, hidden),
        'film_gen.condition_proj.0.weight': (hidden, width),
        'film_gen.condition_proj.2.weight': (hidden,),
        'film_gen.condition_proj.2.bias': (hidden,),
        'film_gen.output_proj.weight': (2 * width, hidden),
        'film_gen.output_proj.bias': (2 * width,),
        'state_proj.weight': (width, width),
        'plan_proj.weight': (plan, width),
    }


def _validate_opening_style_weights(config, weights):
    """开局分支独立于对手调制版本，校验元数据时也能发现缺失或错配的张量"""
    version = self_style_version(config)
    cards = {key for key in weights if key.startswith('opening_cards.')}
    if version < 2 and cards:
        raise ValueError('检查点包含未标记的自身开局逐卡权重')
    if version >= 2 and (
        cards != {'opening_cards.entity_gate', 'opening_cards.action_gate'}
        or any(not torch.is_tensor(weights[k]) or weights[k].shape != (config.get('d_model', 512),)
               for k in cards)
    ):
        raise ValueError('检查点的自身开局逐卡权重不完整或维度不符')
    prefix = 'opening_style.'
    keys = {key[len(prefix):] for key in weights if key.startswith(prefix)}
    if not version:
        if keys:
            raise ValueError('检查点包含未标记的自身开局风格权重')
        return
    shapes = _opening_style_shapes(config)
    if keys != shapes.keys() or any(
        not torch.is_tensor(weights[prefix + key]) or tuple(weights[prefix + key].shape) != shape
        for key, shape in shapes.items()
    ):
        raise ValueError('检查点的自身开局风格权重不完整或维度不符')


def _requirement_shape(weights):
    """语义刷新可能只更新元数据。条件投影布局由原权重的实际宽度决定。"""
    value = weights.get(_REQUIREMENT_WEIGHT)
    if not torch.is_tensor(value) or tuple(value.shape) not in (_LEGACY_REQUIREMENT_SHAPE, _REQUIREMENT_SHAPE):
        raise ValueError(f'检查点的 {_REQUIREMENT_WEIGHT} 形状不符')
    return tuple(value.shape)


def _validate_policy_weights(checkpoint):
    config = checkpoint['net_config']
    weights = checkpoint['model_state_dict']
    if any(name.startswith('sem_req_proj.') for name in weights):
        _requirement_shape(weights)
    _validate_opening_style_weights(config, weights)
    legacy_turn = uses_legacy_turn_facts(config)
    present_turn = {k for k in weights if k.startswith(('card_turn_proj.', 'action_turn_proj.'))}
    if present_turn or 'card_status_proj.weight' in weights:
        shapes = {} if legacy_turn else {f'{k}.weight': (config.get('d_model', 512), size)
                                        for k, size in _TURN_PROJECTIONS.items()}
        if present_turn != shapes.keys() or any(
            not torch.is_tensor(weights[k]) or tuple(weights[k].shape) != shape
            for k, shape in shapes.items()
        ):
            raise ValueError('检查点的回合属性投影与权重布局不符')
    legacy_chain = uses_legacy_chain_facts(config)
    present_chain = {k for k in weights if k.startswith(('chain_fact_in.', 'chain_fact_out.'))}
    if present_chain or present_turn or 'card_status_proj.weight' in weights:
        width = config.get('d_model', 512)
        shapes = {} if legacy_chain else {
            'chain_fact_in.weight': (PUBLIC_CHAIN_HIDDEN, 2 * width + PUBLIC_CHAIN_META_DIM),
            'chain_fact_out.weight': (width, PUBLIC_CHAIN_HIDDEN),
        }
        if present_chain != shapes.keys() or any(
            not torch.is_tensor(weights[k]) or tuple(weights[k].shape) != shape
            for k, shape in shapes.items()
        ):
            raise ValueError('检查点的公开链节投影与权重布局不符')
    legacy = uses_legacy_card_embeddings(config)
    if any(name in weights for name in _CARD_EMBEDDING_ROWS):
        for name, (old_rows, bits) in _CARD_EMBEDDING_ROWS.items():
            shape = (old_rows if legacy else bits + 2, config.get('d_model', 512))
            if not torch.is_tensor(weights.get(name)) or tuple(weights[name].shape) != shape:
                raise ValueError(f'检查点的 {name} 与卡片嵌入布局不符')
        required = set() if legacy else {'family.weight', 'variant.weight', 'physical.weight', 'semantic.weight'}
        present = {key.removeprefix('subseries.') for key in weights if key.startswith('subseries.')}
        if present != required:
            raise ValueError('检查点的子系列权重与卡片嵌入布局不符')
    if 'opponent_style_film' in checkpoint and type(checkpoint['opponent_style_film']) is not bool:
        raise ValueError("检查点的对手风格调制开关必须为布尔值")
    name = 'candidate_set_scorer.weight'
    if bool(candidate_context_version(config)) != (name in weights):
        raise ValueError("检查点的候选集合评分版本与实际权重不符")
    if name in weights and (not torch.is_tensor(weights[name]) or
                            tuple(weights[name].shape) != (config.get('d_model', 512),)):
        raise ValueError("检查点的候选集合评分权重与网络宽度不符")
    _validate_opponent_style_weights(config, weights)


def _validate_opponent_style_weights(config, weights):
    """旧版只认场面调制快照，新版只认公开证据分支，不能混用"""
    version = opponent_film_version(config)
    if ((version != 1 and any(name.startswith('opponent_policy_film.') for name in weights))
            or (version != 2 and any(name.startswith('opponent_opening.') for name in weights))):
        raise ValueError("检查点包含未标记的对手风格调制权重")
    if not version:
        return
    prefix = 'opponent_policy_film.' if version == 1 else 'opponent_opening.'
    film_keys = {key[len(prefix):] for key in weights if key.startswith(prefix)}
    width = config.get('d_model', 512)
    hidden, rank = min(128, width), min(64, width)
    shapes = {'predictor.layers.0.weight': (hidden, width if version == 1 else 3 * width + 3),
              'predictor.layers.0.bias': (hidden,), 'predictor.layers.2.weight': (width, hidden),
              'predictor.layers.2.bias': (width,)}
    if version == 1:
        shapes.update({'strength': (), 'condition.weight': (rank, width), 'output.weight': (2 * width, rank)})
    else:
        shapes.update(_opening_style_shapes(config))
        shapes.update({'enabled': (), 'ready': ()})
    if film_keys != shapes.keys() or any(
        not torch.is_tensor(weights[prefix + key]) or tuple(weights[prefix + key].shape) != shape
        for key, shape in shapes.items()
    ):
        raise ValueError("检查点的对手风格调制权重不完整或维度不符")
    if version == 2:
        for name in ('enabled', 'ready'):
            flag = weights[prefix + name]
            if flag.dtype != torch.float32 or (not flag.is_meta and getattr(flag, 'fake_mode', None) is None
                                               and flag.item() not in (0., 1.)):
                raise ValueError(f'检查点的对手风格调制 {name} 须为 FP32 的 0 或 1')
        return
    strength = weights[prefix + 'strength']
    if strength.dtype != torch.float32:
        raise ValueError("检查点的对手风格调制强度须为 FP32")
    if not strength.is_meta and getattr(strength, 'fake_mode', None) is None:
        if not 0.0 <= strength.item() <= 1.0:
            raise ValueError("检查点的对手风格调制强度须在 0 到 1 之间")


def inspect_training_checkpoint(path, map_location="cpu"):
    """安全读取 WebUI 所需的检查点身份和架构元数据，不修改文件"""
    checkpoint = safe_load_torch_checkpoint(
        path,
        map_location=map_location,
        materialize_tensors=False,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("training checkpoint must be a dictionary")
    format_warning = get_checkpoint_format_warning(checkpoint)
    model_protocol_warning = get_model_protocol_warning(checkpoint)
    if format_warning is None and model_protocol_warning is None:
        validate_protocol_metadata(checkpoint, label="checkpoint", allow_semantic_updates=True,
                                   allow_observation_updates=True)
        validate_model_id(checkpoint.get("model_id"))
        validate_model_prefix(checkpoint.get("model_prefix"))
        net_config = checkpoint.get("net_config")
        apply_current_protocol_metadata(net_config)
        _validate_policy_weights(checkpoint)
        for key in get_current_protocol_metadata():
            if checkpoint.get(key) != net_config.get(key):
                raise ValueError(f"checkpoint top-level {key} does not match checkpoint net_config")
        if (
            isinstance(checkpoint.get("iteration"), bool)
            or not isinstance(checkpoint.get("iteration"), int)
            or checkpoint["iteration"] < 0
        ):
            raise ValueError("checkpoint iteration must be a non-negative integer")
    metadata = {
        "checkpoint_format_version": checkpoint.get("checkpoint_format_version"),
        "model_protocol_version": checkpoint.get("model_protocol_version"),
        "format_warning": format_warning,
        "model_protocol_warning": model_protocol_warning,
        "model_id": checkpoint.get("model_id"),
        "model_prefix": checkpoint.get("model_prefix"),
        'semantic_update': checkpoint_semantic_update(checkpoint) if format_warning is None and model_protocol_warning is None else None,
        'observation_update': observation_protocol_update(checkpoint) if format_warning is None and model_protocol_warning is None else None,
        'observation_protocol_updates': checkpoint_observation_history(checkpoint) if format_warning is None and model_protocol_warning is None else [],
        'semantic_compatibility': checkpoint.get('semantic_compatibility') or (checkpoint.get('net_config') or {}).get('semantic_compatibility'),
        "iteration": checkpoint.get("iteration"),
        "run_id": checkpoint.get("run_id"),
        "net_config": checkpoint.get("net_config", {}),
        "training_stage": checkpoint.get("training_stage", "ppo"),
        "windbot_training": checkpoint.get("windbot_training"),
        "league_weights": checkpoint.get("league_weights"),
    }
    for key in get_current_protocol_metadata():
        metadata[key] = checkpoint.get(key)
    if checkpoint.get('training_stage') == 'imitation':
        info = checkpoint.get('imitation', {})
        metadata['imitation'] = {key: info.get(key) for key in ('dataset', 'dataset_sha256', 'config', 'parent', 'counter_units')}
    metadata['training_lineage'] = get_training_lineage(checkpoint)
    metadata['display_name'] = checkpoint_stem(checkpoint)
    return metadata


def validate_training_checkpoint(
    checkpoint,
    *,
    source_path=None,
    card_vocabulary=None,
    semantic_root=".",
    allow_semantic_updates=True,
    allow_observation_updates=True,
):
    """校验已加载检查点的协议、UUID、结构和可选文件名一致性"""
    if not isinstance(checkpoint, dict):
        raise TypeError("training checkpoint must be a dictionary")

    format_warning = get_checkpoint_format_warning(checkpoint)
    if format_warning:
        warnings.warn(format_warning, RuntimeWarning, stacklevel=2)
        raise ValueError(format_warning)

    model_protocol_warning = get_model_protocol_warning(checkpoint)
    if model_protocol_warning:
        warnings.warn(model_protocol_warning, RuntimeWarning, stacklevel=2)
        raise ValueError(model_protocol_warning)

    validate_protocol_metadata(
        checkpoint,
        label="checkpoint",
        card_vocabulary=card_vocabulary,
        semantic_root=semantic_root,
        allow_semantic_updates=allow_semantic_updates,
        allow_observation_updates=allow_observation_updates,
    )

    missing = sorted(REQUIRED_TRAINING_CHECKPOINT_KEYS.difference(checkpoint))
    if missing:
        raise KeyError(f"training checkpoint is missing required keys: {missing}")

    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise ValueError("model_state_dict must be a non-empty dictionary")

    compiled_keys = [key for key in state_dict if key.startswith("_orig_mod.")]
    if compiled_keys:
        raise ValueError(
            "checkpoint model_state_dict must use canonical uncompiled keys; "
            f"found compiled key {compiled_keys[0]!r}"
        )

    validate_model_id(checkpoint["model_id"])
    validate_model_prefix(checkpoint["model_prefix"])
    net_config = checkpoint["net_config"]
    _validate_policy_weights(checkpoint)
    validate_protocol_metadata(
        net_config,
        label="checkpoint net_config",
        card_vocabulary=card_vocabulary,
        semantic_root=semantic_root,
        allow_semantic_updates=allow_semantic_updates,
        allow_observation_updates=allow_observation_updates,
    )
    for key in get_current_protocol_metadata(
        card_vocabulary,
        semantic_root=semantic_root,
    ):
        if checkpoint.get(key) != net_config.get(key):
            raise ValueError(
                f"checkpoint top-level {key} does not match checkpoint net_config"
            )
    if (
        isinstance(checkpoint["iteration"], bool)
        or not isinstance(checkpoint["iteration"], int)
        or checkpoint["iteration"] < 0
    ):
        raise ValueError("checkpoint iteration must be a non-negative integer")
    if not isinstance(checkpoint["run_id"], str) or not checkpoint["run_id"]:
        raise ValueError("checkpoint run_id must be a non-empty string")

    if checkpoint.get('training_lineage') is not None:
        get_training_lineage(checkpoint)
    expected_name = (checkpoint_stem(checkpoint) if checkpoint.get('training_lineage') is not None else
                     f"{checkpoint['model_prefix']}_iter_{checkpoint['iteration']}") + '.pth'
    if source_path is not None and Path(source_path).name != expected_name:
        warnings.warn(
            f"检查点文件名 {Path(source_path).name!r} 与内部身份不一致；"
            f"内部元数据 {expected_name!r} 将作为恢复依据。",
            RuntimeWarning,
            stacklevel=2,
        )

    history = checkpoint_observation_history(checkpoint, card_vocabulary=card_vocabulary)
    return dict(checkpoint, observation_protocol_updates=history) if history else checkpoint


def load_training_checkpoint(path, map_location="cpu", *, allow_semantic_updates=True,
                             allow_observation_updates=True):
    """加载并校验当前训练框架生成的完整检查点"""
    checkpoint = safe_load_torch_checkpoint(path, map_location=map_location)
    return validate_training_checkpoint(checkpoint, source_path=path, allow_semantic_updates=allow_semantic_updates,
                                        allow_observation_updates=allow_observation_updates)


def validate_training_checkpoint_file(
    path,
    map_location="cpu",
    *,
    card_vocabulary=None,
    semantic_root=".",
):
    """不分配真实张量存储地校验外部检查点的完整协议与模型身份"""
    checkpoint = safe_load_torch_checkpoint(
        path,
        map_location=map_location,
        materialize_tensors=False,
    )
    return validate_training_checkpoint(
        checkpoint,
        source_path=path,
        card_vocabulary=card_vocabulary,
        semantic_root=semantic_root,
    )


def _expand_card_embedding(name, table, target):
    """按旧单值所在行分别继承权重和 Adam 动量，空位与未识别过的 ALL 保持零值"""
    old_rows, bits = _CARD_EMBEDDING_ROWS[name]
    if (not torch.is_tensor(table) or tuple(table.shape) != (old_rows, target.shape[1])
            or target.shape[0] != bits + 2):
        raise ValueError(f'旧检查点的 {name} 权重或动量形状不符')
    result = table.new_zeros(target.shape)
    result[1:-1] = table[[(1 << bit) % old_rows for bit in range(bits)]]
    return result


def _expand_requirement_columns(tensor):
    """原编号逐列保留，新增条件对旧策略的初始贡献及 Adam 动量均为零。"""
    result = tensor.new_zeros(_REQUIREMENT_SHAPE)
    result[:, :_LEGACY_REQUIREMENT_SHAPE[1]] = tensor
    return result


def restore_model_state_strict(model, checkpoint):
    """在 torch.compile 包装前严格恢复模型参数"""
    weights = checkpoint["model_state_dict"]
    if _REQUIREMENT_WEIGHT in weights and _requirement_shape(weights) == _LEGACY_REQUIREMENT_SHAPE:
        weights = {**weights, _REQUIREMENT_WEIGHT: _expand_requirement_columns(weights[_REQUIREMENT_WEIGHT])}
    subseries = getattr(model, 'subseries', None)
    if subseries is not None and uses_legacy_card_embeddings(checkpoint['net_config']):
        if any(key.startswith('subseries.') for key in weights):
            raise ValueError('旧卡片嵌入布局不应包含子系列权重')
        weights = dict(weights)
        for name in _CARD_EMBEDDING_ROWS:
            weights[name] = _expand_card_embedding(name, weights.get(name), model.get_parameter(name))
        # 保留确定性编码基底，旧模型首次使用时两个投影均无额外贡献
        for name, value in subseries.state_dict().items():
            if name in ('physical.weight', 'semantic.weight'):
                value = torch.zeros_like(value)
            weights[f'subseries.{name}'] = value
    scorer = getattr(model, "candidate_set_scorer", None)
    if scorer is not None and candidate_context_version(checkpoint.get("net_config", {})) == 0:
        if "candidate_set_scorer.weight" in weights:
            raise ValueError("旧策略头标记与检查点中的候选集合权重不符")
        weights = {**weights, "candidate_set_scorer.weight": torch.zeros_like(scorer.weight)}
    film = getattr(model, 'opponent_policy_film', None)
    if film is not None and not opponent_film_version(checkpoint.get('net_config', {})):
        if any(key.startswith('opponent_policy_film.') for key in weights):
            raise ValueError("旧策略标记与检查点中的对手风格调制权重不符")
        # 接续时只补齐新增分支，零强度和零输出保证首个动作沿用旧策略
        defaults = film.state_dict()
        defaults['strength'] = torch.zeros_like(defaults['strength'])
        defaults['output.weight'] = torch.zeros_like(defaults['output.weight'])
        weights = {**weights, **{f'opponent_policy_film.{key}': value for key, value in defaults.items()}}
    opening = getattr(model, 'opening_style', None)
    if opening is not None and not self_style_version(checkpoint.get('net_config', {})):
        if any(key.startswith('opening_style.') for key in weights):
            raise ValueError('旧策略标记与检查点中的自身开局风格权重不符')
        # 只为旧模型补齐新分支，保留分层生成器的非零基底，三条新增出口从零开始
        defaults = opening.state_dict()
        for key in ('film_gate', 'state_proj.weight', 'plan_proj.weight'):
            defaults[key] = torch.zeros_like(defaults[key])
        weights = {**weights, **{f'opening_style.{key}': value for key, value in defaults.items()}}
    opponent = getattr(model, 'opponent_opening', None)
    migrate_opponent = opponent is not None and opponent_film_version(checkpoint['net_config']) != 2
    if migrate_opponent:
        # 旧场面预测、投影和动态强度只在原模型推理时保留，不能当作公开证据分支使用
        _validate_opponent_style_weights(checkpoint['net_config'], weights)
        weights = {key: value for key, value in weights.items() if not key.startswith('opponent_policy_film.')}
        defaults = opponent.state_dict()
        for key in ('film_gate', 'state_proj.weight', 'plan_proj.weight', 'ready'):
            defaults[key] = torch.zeros_like(defaults[key])
        defaults['enabled'] = torch.full_like(defaults['enabled'], float(checkpoint.get('opponent_style_film', True)))
        weights.update({f'opponent_opening.{key}': value for key, value in defaults.items()})
    cards = getattr(model, 'opening_cards', None)
    if cards is not None and self_style_version(checkpoint['net_config']) < 2:
        if any(key.startswith('opening_cards.') for key in weights):
            raise ValueError('旧策略标记与检查点中的自身开局逐卡权重不符')
        # 旧模型已有逐卡注意力参数，只需为两条新出口补零
        weights = {**weights, **{f'opening_cards.{key}': torch.zeros_like(value)
                                for key, value in cards.state_dict().items()}}
    if uses_legacy_turn_facts(checkpoint.get('net_config', {})):
        # 只给确实没有该输入的旧模型补零，新模型缺失参数仍由严格加载报错
        if any(key.startswith(('card_turn_proj.', 'action_turn_proj.')) for key in weights):
            raise ValueError('旧回合属性布局不应包含回合属性投影')
        weights = {**weights, **{f'{name}.weight': torch.zeros_like(getattr(model, name).weight)
                                for name in _TURN_PROJECTIONS if hasattr(model, name)}}
    if uses_legacy_chain_facts(checkpoint.get('net_config', {})):
        if any(key.startswith(('chain_fact_in.', 'chain_fact_out.')) for key in weights):
            raise ValueError('旧公开链节布局不应包含链节投影')
        if hasattr(model, 'chain_fact_in'):
            from galatea_net import initial_chain_fact_weights
            # 复用网络实例切回旧模型时也要恢复确定性基底，只有出口补零
            basis, output = initial_chain_fact_weights(model.d_model)
            weights = {**weights, 'chain_fact_in.weight': basis.weight.detach(),
                       'chain_fact_out.weight': output.weight.detach()}
    model.load_state_dict(weights, strict=True)
    if opponent is not None:
        if migrate_opponent:
            saved = current_opponent_style_predictor(checkpoint)
            if saved and saved['target_mode'] == OPPONENT_EVIDENCE_TARGET_MODE and saved['update_steps'] > 0:
                opponent.install_predictor(saved['model_state_dict'])
        # 缓存依赖刚恢复的卡片参数，不写入文件，也不能沿用初始化时的值
        model.refresh_opponent_evidence()


def training_network_config(config):
    """为新训练或接续训练选择当前策略头，推理仍按文件中记录的架构"""
    normalized = apply_current_protocol_metadata(config)
    normalized.pop('legacy_card_embedding_layout', None)
    normalized.pop('legacy_turn_fact_layout', None)
    normalized.pop('legacy_chain_fact_layout', None)
    normalized["candidate_context_version"] = CANDIDATE_CONTEXT_VERSION
    normalized["opponent_film_version"] = OPPONENT_FILM_VERSION
    normalized["self_style_version"] = SELF_STYLE_VERSION
    return normalized


def _restore_requirement_moments(state, optimizer, model, weights):
    """在参数编号迁移完成后按参数对象定位投影，兼容 BC 过滤冻结参数及稀疏的 Adam 状态。"""
    shape = _requirement_shape(weights)
    target = model.get_parameter(_REQUIREMENT_WEIGHT)
    for saved, current in zip(state['param_groups'], optimizer.param_groups):
        for key, parameter in zip(saved['params'], current['params']):
            if parameter is not target:
                continue
            entry = state['state'].get(key)
            if not entry:
                return state
            entry = dict(entry)
            for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                if name == 'max_exp_avg_sq' and not saved.get('amsgrad') and name not in entry:
                    continue
                value = entry.get(name)
                if not torch.is_tensor(value) or tuple(value.shape) != shape:
                    raise ValueError(f'检查点的 {_REQUIREMENT_WEIGHT} 与 Adam {name} 形状不符')
                if shape == _LEGACY_REQUIREMENT_SHAPE:
                    entry[name] = _expand_requirement_columns(value)
            return {**state, 'state': {**state['state'], key: entry}}
    return state


def restore_training_optimizer(optimizer, model, checkpoint):
    """按原参数编号迁移 Adam 动量，移除旧场面调制分支并为新尾部参数补空槽"""
    state = checkpoint["optimizer_state_dict"]
    scorer = getattr(model, "candidate_set_scorer", None)
    new_params = []
    if scorer is not None and not candidate_context_version(checkpoint['net_config']):
        new_params.append(scorer.weight)
    film = getattr(model, 'opponent_policy_film', None)
    if film is not None and not opponent_film_version(checkpoint['net_config']):
        new_params.extend(film.parameters())
    subseries = getattr(model, 'subseries', None)
    migrate_embeddings = subseries is not None and uses_legacy_card_embeddings(checkpoint['net_config'])
    if migrate_embeddings:
        new_params.extend(subseries.parameters())
    opening = getattr(model, 'opening_style', None)
    if opening is not None and not self_style_version(checkpoint['net_config']):
        new_params.extend(opening.parameters())
    opponent = getattr(model, 'opponent_opening', None)
    source_version = opponent_film_version(checkpoint.get('net_config', {}))
    if opponent is not None and source_version != 2:
        new_params.extend(opponent.parameters())
    cards = getattr(model, 'opening_cards', None)
    keep_cards = cards is not None and self_style_version(checkpoint['net_config']) >= 2
    if cards is not None and not keep_cards:
        new_params.extend(cards.parameters())
    if uses_legacy_turn_facts(checkpoint.get('net_config', {})):
        new_params.extend(getattr(model, name).weight for name in _TURN_PROJECTIONS if hasattr(model, name))
    if uses_legacy_chain_facts(checkpoint.get('net_config', {})):
        new_params.extend(getattr(model, name).weight for name in _CHAIN_PROJECTIONS if hasattr(model, name))
    if new_params:
        groups = state["param_groups"]
        if len(groups) != 1 or len(optimizer.param_groups) != 1:
            raise ValueError("旧检查点的 Adam 参数分组与策略迁移不符")
        current = optimizer.param_groups[0]["params"]
        old_ids = groups[0]["params"]
        current_ids = {id(p) for p in current}
        # 新层可能同时出现在旧逐卡门的前后，跳过新参数后按原注册顺序恢复旧编号
        added = {id(p) for p in new_params}
        retained_ids = {}
        retired = 0
        tail = set()
        if opponent is not None and source_version == 1:
            # v1 在子系列和己方开局分支之前注册两个投影，PPO 还登记四个冻结预测参数，BC 不登记
            retired = 6 if id(next(opponent.predictor.parameters())) in current_ids else 2
            tail = {id(p) for name, p in model.named_parameters()
                    if name.startswith(('subseries.', 'opening_style.', 'opening_cards.',
                                        'card_turn_proj.', 'action_turn_proj.',
                                        'chain_fact_in.', 'chain_fact_out.'))}
        for index, param in enumerate(current):
            if id(param) not in added:
                retained_ids[index] = len(retained_ids) + (retired if id(param) in tail else 0)
        if (old_ids != list(range(len(retained_ids) + retired))
                or [id(p) for p in current] != [id(p) for p in model.parameters() if id(p) in current_ids]
                or not set(state["state"]).issubset(old_ids)):
            raise ValueError("旧检查点的 Adam 参数顺序与策略迁移不符")
        # 部分参数未收到梯度，没有状态条目，不能按 state 的遍历顺序匹配
        slots = {index: state['state'][old_id] for index, old_id in retained_ids.items()
                 if old_id in state['state']}
        state = {**state, 'state': slots, "param_groups": [{**groups[0], "params": list(range(len(current)))}]}
        if migrate_embeddings:
            names = {id(model.get_parameter(name)): name for name in _CARD_EMBEDDING_ROWS}
            for index, parameter in enumerate(current):
                name = names.get(id(parameter))
                if name is None or index not in slots:
                    continue
                entry = dict(slots[index])
                for key in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
                    if key in entry:
                        entry[key] = _expand_card_embedding(name, entry[key], parameter)
                slots[index] = entry
    if _REQUIREMENT_WEIGHT in checkpoint.get('model_state_dict', {}):
        state = _restore_requirement_moments(state, optimizer, model, checkpoint['model_state_dict'])
    optimizer.load_state_dict(state)


def canonical_model_state_dict(model, *, to_cpu=False):
    """导出不受 torch.compile 包装前缀影响的规范权重字典"""
    canonical = {}
    for key, value in model.state_dict().items():
        clean_key = key.removeprefix("_orig_mod.")
        if clean_key in canonical:
            raise ValueError(f"duplicate canonical model key: {clean_key!r}")
        canonical[clean_key] = value.cpu() if to_cpu else value
    return canonical


def current_opponent_style_predictor(checkpoint):
    """按记录的输入协议读取开局预测头，调用方据此选择共享状态或公开证据"""
    saved = checkpoint.get('opponent_style_predictor')
    if saved is None:
        return None
    if not isinstance(saved, dict):
        raise ValueError('检查点中的对手风格预测器记录不是字典')
    # 先按输入协议区分独立预测头与旧场面头，避免旧读取器把新头接回策略
    mode = saved.get('target_mode')
    if mode == OPPONENT_EVIDENCE_TARGET_MODE:
        if saved.get('input_mode') != OPPONENT_EVIDENCE_MODE:
            raise ValueError('对手风格预测器的公开证据输入标记缺失或不受支持')
    elif mode == OPPONENT_STYLE_TARGET_MODE:
        if 'input_mode' in saved:
            raise ValueError('旧版对手风格预测器不能带有独立输入标记')
    else:
        return None
    if (not isinstance(saved.get('model_state_dict'), dict)
            or not saved['model_state_dict']
            or type(saved.get('update_steps')) is not int or saved['update_steps'] < 0
            or not isinstance(saved.get('reference_decks'), list)):
        raise ValueError('当期对手风格预测器缺少有效的权重、更新次数或参考牌表')
    return saved


def inherit_opponent_style_predictor(checkpoint, payload, *, reset_optimizer=False):
    """派生分支时携带当期风格头与参考牌表，权重初始化分支重置动量"""
    if 'opponent_style_film' in checkpoint:
        payload['opponent_style_film'] = checkpoint['opponent_style_film']
    saved = current_opponent_style_predictor(checkpoint)
    if saved is None or saved['target_mode'] != OPPONENT_EVIDENCE_TARGET_MODE:
        return
    inherited = dict(saved)
    if reset_optimizer:
        inherited.pop('optimizer_state_dict', None)
    payload['opponent_style_predictor'] = inherited


def initialize_ppo_from_weights(source_path, output_root='./models', *, learning_rate=1e-4,
                                model_prefix=None, checkpoint=None):
    """Create a separate PPO branch; never restore a BC optimizer or counters."""
    from galatea_net import GalateaNet
    from model_artifacts import write_checkpoint_artifact_manifest
    from core_trajectory import file_sha256
    checkpoint = (load_training_checkpoint(source_path) if checkpoint is None else
                  validate_training_checkpoint(checkpoint, source_path=source_path))
    lineage = get_training_lineage(checkpoint)
    prefix = validate_model_prefix(model_prefix or lineage['base_prefix'])
    lineage = dict(lineage, base_prefix=prefix)
    config = training_network_config(checkpoint['net_config'])
    network = GalateaNet(config).cpu()
    restore_model_state_strict(network, checkpoint)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    model_id, run_id = generate_model_id(), uuid.uuid4().hex
    root = Path(output_root).resolve() / 'ppo_branches' / run_id
    root.mkdir(parents=True, exist_ok=False)
    payload = {'checkpoint_format_version': CHECKPOINT_FORMAT_VERSION, **get_current_protocol_metadata(),
        'net_config': config, 'model_id': model_id, 'model_prefix': prefix, 'run_id': run_id,
        'semantic_compatibility': config.get('semantic_compatibility'),
        'semantic_asset_updates': checkpoint_semantic_history(checkpoint),
        'observation_protocol_updates': checkpoint_observation_history(checkpoint),
        'training_stage': 'ppo', 'training_lineage': lineage,
        'iteration': lineage['ppo_iteration'], 'train_step': 0, 'global_step': 0,
        'model_state_dict': canonical_model_state_dict(network, to_cpu=True),
        'optimizer_state_dict': optimizer.state_dict(), 'scaler_state_dict': {},
        'initialization': {'checkpoint': str(Path(source_path).resolve()), 'sha256': file_sha256(source_path),
            'model_id': checkpoint['model_id'], 'training_stage': checkpoint.get('training_stage', 'ppo'),
            'optimizer_reset': True, 'ppo_update_counters_reset': True}}
    inherit_opponent_style_predictor(checkpoint, payload, reset_optimizer=True)
    path = root / (checkpoint_stem(payload) + '.pth')
    temporary = path.with_suffix('.pth.tmp')
    torch.save(payload, temporary)
    temporary.rename(path)
    write_checkpoint_artifact_manifest(path, payload['iteration'], model_id=model_id, model_prefix=prefix,
                                      training_stage='ppo', training_lineage=lineage, network_config=config)
    return str(path), payload
