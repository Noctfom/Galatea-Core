# ==================================================================================
#  Galatea PPO Trainer (Deep Fix Version)
#  结合了 run_self_play 的鲁棒交互逻辑与 PPO 的训练管线
# ==================================================================================

import torch
import torch.nn as nn
import torch.optim as optim
import json
import math
import os
import time
import datetime
import numpy as np
import random
import re
import gc
import threading
import tempfile
import glob
import pandas as pd
import zmq
import psutil
import sys
from contextlib import nullcontext
from multiprocessing.connection import wait as wait_connections
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
import torch.multiprocessing as mp

from auxiliary_targets import (
    AUXILIARY_TARGET_BYTES_PER_STEP,
    summarize_auxiliary_targets,
)
from auxiliary_heads import (
    AUXILIARY_BACKBONE_SCALE_MAX,
    AUXILIARY_LOSS_COEF,
    AUXILIARY_PROBE_STEPS,
    AUXILIARY_RAMP_STEPS,
    compute_structured_auxiliary_loss,
)
from goal_planner import (
    PLANNING_LOSS_COEF,
    build_pair_preserving_indices,
    compute_goal_planning_loss,
)
from ppo_control import (
    DEFAULT_GAE_LAMBDA,
    DEFAULT_PPO_EPOCHS,
    DEFAULT_TARGET_KL,
    TARGET_KL_STOP_MULTIPLIER,
    PPOUpdateAudit,
    full_policy_shift,
    policy_shift_statistics,
)
from galatea_env import GalateaEnv
from worker import ROLLOUT_WRITE_FAILED, worker_process
from rollout_cursor import (
    COLLECTION_SOURCES, COLLECTION_SLOT_SIZE, ROLLOUT_DRAIN_SECONDS,
    summarize_collection_slots, accepted_source_steps, SampleQuotaScheduler, saved_collection_counts,
    read_worker_profile, rollout_chunk_counts,
)
from ai_bot import AiBot
from data_types import (
    ACTION_CONTEXT_DIM,
    ACTION_SIGNATURE_BYTES,
    ACTION_TARGET_SLOTS,
    CHAIN_CONTEXT_DIM,
    CARD_ADDITIONAL_OVERLAY_SLOTS,
    CARD_COUNTER_SLOTS,
    CARD_COUNTER_TYPE_BYTES,
    CARD_NUMERIC_FEATURE_DIM,
    CARD_RELATION_SLOTS,
    CARD_REASON_BYTES,
    CARD_STATUS_BITS,
    TURN_NAME_BYTES,
    PUBLIC_CHAIN_ROWS, PUBLIC_CHAIN_WIDTH,
    FIELD_ZONE_BYTES,
    GLOBAL_FEATURE_DIM,
    PLAYER_CONTEXT_SLOTS,
    TRANSITION_EVENT_CHAIN_DIM,
    TRANSITION_EVENT_COUNT_DIM,
    TRANSITION_EVENT_HISTORY_SIZE,
    TRANSITION_EVENT_LOCATION_DIM,
    TRANSITION_EVENT_LP_DIM,
    TRANSITION_EVENT_MESSAGE_BYTES,
    TRANSITION_EVENT_RESULT_BYTES,
    TRANSITION_EVENT_TARGET_SLOTS,
    TRANSITION_ZONE_COUNT,
)
from checkpoint_utils import (
    CHECKPOINT_FORMAT_VERSION,
    DEFAULT_MODEL_PREFIX,
    MODEL_PROTOCOL_VERSION,
    canonical_model_state_dict,
    generate_model_id,
    load_training_checkpoint,
    restore_model_state_strict,
    restore_training_optimizer,
    training_network_config,
    OPPONENT_EVIDENCE_TARGET_MODE,
    current_opponent_style_predictor,
    validate_training_checkpoint,
)
from protocol_schema import get_current_protocol_metadata
from public_observation import PUBLIC_INPUT_SPECS
from deck_trajectory import (
    DECK_PROFILE_STATIC_OBSERVATION_KEYS,
    LEGACY_DECK_STATIC_OBSERVATION_KEYS,
    DeckProfileCatalog,
    OpponentDeckCatalog,
    is_deck_static_observation,
    reconstruct_deck_profile_observations,
    reconstruct_deck_static_observations,
)
from deck_encoder import (
    OPPONENT_EVIDENCE_KEYS, OPPONENT_EVIDENCE_MODE, OpponentStylePredictor,
    encode_current_opening_styles, encode_opponent_evidence, opponent_evidence_groups, opening_card_statistics,
)
from deck_protocol import DECK_PROTOCOL_FORMAT_VERSION, DeckProfile, MAX_DECK_PROFILE_ENTRIES
from inference_protocol import (
    InferenceProtocolError,
    CentralInferenceDiagnostics,
    PackedObservationLayout,
    decode_inference_envelope,
    encode_inference_error,
    encode_inference_success,
)
from model_artifacts import (
    assert_checkpoint_target_identity,
    describe_onnx_artifact,
    discover_checkpoint_artifacts,
    find_model_prefix_namespace_files,
    find_prefix_identity_conflicts,
    model_artifact_stem,
    tag_onnx_model_identity,
    write_checkpoint_artifact_manifest,
)
from training_validation import (
    resolve_league_weights,
    resolve_training_target,
    validate_model_prefix,
    validate_training_config,
    validate_collection_allocation,
)
# [新增] 头部
import warnings
warnings.filterwarnings("ignore", category=UserWarning) # 屏蔽 PyTorch 2.0 啰嗦的警告


def cuda_compile_backend_available():
    """检查 CUDA Inductor 所需的 Triton 后端是否能够实际使用"""
    try:
        from torch.utils._triton import has_triton
        return bool(has_triton())
    except (ImportError, RuntimeError):
        return False

if sys.platform == 'win32':
    # Windows 不完全支持 IPC，使用 TCP
    ZMQ_ADDR = "tcp://127.0.0.1:" 
else:
    # Linux 完美支持 IPC，走 /tmp 内存盘极速通信
    ZMQ_ADDR = "ipc:///tmp/galatea_zmq_"

# === 超参数配置 ===
LR = 1e-4               # Learning Rate: 步长，决定学得有多快（太快容易震荡）
GAMMA = 0.998            # Discount Factor: 远视眼程度，0.998表示很看重未来收益
GAE_LAMBDA = DEFAULT_GAE_LAMBDA  # 训练入口和 Worker 共用同一默认值
UPDATE_TIMESTEPS = 2048 # Batch Size: 攒多少经验升一级
EPOCHS = DEFAULT_PPO_EPOCHS  # PPO 每批最多更新四个 epoch
MINIBATCH_SIZE = 128    # Mini-batch: 梯度下降时的切片大小
CLIP_EPS = 0.2          # PPO Clip: 限制更新幅度，防止学“飘”了
ENTROPY_COEF = 0.03     # 熵正则化: 鼓励探索，防止过早收敛到局部最优
VALUE_LOSS_COEF = 0.5   # 价值网络权中
MAX_EPISODE_STEPS = 1500 # 单局最大步数，防止死循环
WORKER_PROCESS_COMMIT_RESERVE_BYTES = 2 * 1024**3
TRAINER_COMMIT_SAFETY_BYTES = 2 * 1024**3


class OpponentStyleCalibration:
    """用前两轮可见证据校准策略快照，保留监督头与优化器的原始坐标"""

    MAX_GAMES = 128
    MAX_POINTS = 3
    RIDGE = 0.1

    def __init__(self):
        self.history = {}

    @staticmethod
    def _weights(episodes):
        """先对同一局的有效时点取平均，再对各局取平均"""
        _, groups, counts = episodes.unique(return_inverse=True, return_counts=True)
        return counts[groups].double().reciprocal() / len(counts)

    @classmethod
    def fit(cls, predictions, targets, episodes):
        """用历史局的原头输出和监督目标分别求中心，只对中心化差值拟合岭回归"""
        weights = cls._weights(episodes)
        x, y = predictions.double(), targets.double()
        # 常数目标减去加权均值后可能残留舍入误差，不能据此发布仅输出偏置的预测器
        if torch.equal(y, y[:1].expand_as(y)):
            return None
        x_mean, y_mean = weights @ x, weights @ y
        x, y = x - x_mean, y - y_mean
        cov = (x.T * weights) @ x
        energy = cov.trace()
        if not torch.isfinite(energy) or energy <= 1e-16 or not torch.isfinite(y).all():
            return None
        # 按预测总方差归一，保持换一套向量尺度时的正则比例
        cov.diagonal().add_(cls.RIDGE * energy)
        factor, info = torch.linalg.cholesky_ex(cov)
        if info.item():
            return None
        matrix = torch.cholesky_solve((x.T * weights) @ y, factor)
        if torch.isfinite(matrix).all() and matrix.any():
            return x_mean, y_mean, matrix
        return None

    @staticmethod
    def _fold_output(head, fit):
        """把行向量的仿射校准折入线性层副本，不改动独立监督头或其动量"""
        x_mean, center, matrix = fit
        state = head.state_dict()
        weight, bias = state['layers.2.weight'], state['layers.2.bias']
        adjusted_weight = (matrix.T @ weight.cpu().double()).to(weight.dtype)
        adjusted_bias = (center + (bias.cpu().double() - x_mean) @ matrix).to(bias.dtype)
        if (not torch.isfinite(adjusted_weight).all() or not adjusted_weight.any()
                or not torch.isfinite(adjusted_bias).all()):
            return None
        state['layers.2.weight'] = adjusted_weight.to(weight.device)
        state['layers.2.bias'] = adjusted_bias.to(bias.device)
        return state

    @staticmethod
    def _evenly_spaced(items, limit):
        if len(items) <= limit:
            return items
        return [items[(2 * i + 1) * len(items) // (2 * limit)] for i in range(limit)]

    def _remember(self, iteration, samples, positions, observations, catalog):
        """只保留代表性拟合局的可见卡名组和独立监督牌表，避免引用跨轮复用的轨迹池"""
        training = ~samples['heldout'] & torch.isin(samples['episode'], samples['reference_episodes'])
        selected = positions[training[positions]]
        by_game = {}
        for episode, row in zip(samples['episode'][selected].tolist(), samples['rows'][selected].tolist()):
            by_game.setdefault(episode, []).append(row)
        profiles, games, rows = [], [], []
        for episode in self._evenly_spaced(list(by_game), self.MAX_GAMES):
            points = self._evenly_spaced(by_game[episode], self.MAX_POINTS)
            games.extend([len(profiles)] * len(points))
            profiles.append(catalog.profiles[catalog.episodes[episode][3]])
            rows.extend(points)
        if rows:
            visible = opponent_evidence_groups({key: observations[key][rows] for key in OPPONENT_EVIDENCE_KEYS})
            self.history[iteration] = (profiles, games, visible)
        return {'Calibration_Saved_Games': len(profiles), 'Calibration_Saved_Rows': len(rows)}

    @torch.no_grad()
    def publish(self, iteration, model, head, samples, states, observations, catalog, targets, reference):
        """先取出严格早于本轮的样本，校准成功后原位发布，评分不参与发布选择"""
        present = states[:, -3:].gt(0).any(dim=-1)
        positions = (present & samples['mirror'].eq(0)).nonzero().flatten()
        profiles, games, visible = [], [], []
        previous = [self.history[i] for i in (iteration - 2, iteration - 1) if i in self.history]
        for decks, indices, groups in previous:
            games.extend(len(profiles) + i for i in indices)
            profiles.extend(decks)
            visible.extend(groups)
        self.history = {k: v for k, v in self.history.items() if k == iteration - 1}
        known = {p.profile_id for p in profiles}
        metrics = {'Calibration_Fit_Rounds': len(previous), 'Calibration_Fit_Games': len(profiles),
                   'Calibration_Fit_Rows': len(games), 'Calibration_Fit_Decks': len(known)}
        metrics.update(self._remember(iteration, samples, positions, observations, catalog))
        if len(known) < 2:
            metrics['Calibration_Skipped_Insufficient_History'] = 1
            return metrics

        # 当轮权重已更新，旧的预测向量和目标向量均不可直接复用
        missing = {p.profile_id: p for p in profiles if p.profile_id not in targets}
        current = dict(targets)
        if missing:
            current.update(encode_current_opening_styles(model, list(missing.values())))
        if not known.issubset(current):
            metrics['Calibration_Skipped_Missing_Target'] = 1
            return metrics
        y = torch.stack([current[p.profile_id] for p in profiles])[games]
        table = model.opponent_opening.evidence
        batches = [head(table.encode_visible_groups(visible[i:i + 128])).cpu()
                   for i in range(0, len(visible), 128)]
        fit = self.fit(torch.cat(batches), y, torch.tensor(games))
        state = self._fold_output(head, fit) if fit is not None else None
        if state is None:
            metrics['Calibration_Skipped_Invalid_Fit'] = 1
            return metrics

        opening = model.opponent_opening
        opening.install_predictor(state)
        metrics.update(Calibration_Published=1, Policy_FiLM_Published=1)
        if iteration % 10 == 0:
            test = positions[samples['heldout'][positions]]
            metrics.update(Calibration_Rows=len(test), Calibration_Games=samples['episode'][test].unique().numel())
            if len(test):
                # 直接测量下一轮会用的实际快照，评分失败不能撤销已完成的发布
                try:
                    inputs = states[test].to(table.features.device)
                    raw = head(inputs).cpu().double()
                    calibrated = opening.predictor(inputs).cpu().double()
                    metrics.update(self._score(test, samples, catalog, known, raw, fit[1], calibrated, reference))
                except torch.cuda.OutOfMemoryError:
                    metrics['Calibration_Score_Skipped_OOM'] = 1
        return metrics

    def _score(self, test, samples, catalog, known, raw, center, calibrated, reference):
        """原头、中心和已发布快照共用同一批留出时点"""
        truth = samples['targets'][samples['target_indices'][test]].double()
        if not all(torch.isfinite(t).all() for t in (raw, calibrated, truth)):
            return {'Calibration_Score_Skipped_Nonfinite': 1}
        episodes = samples['episode'][test]
        unseen = torch.tensor([catalog.profiles[catalog.episodes[i][3]].profile_id not in known
                               for i in episodes.tolist()])
        metrics = {'Calibration_Unseen_Games': episodes[unseen].unique().numel()}
        for prefix, mask in (('Calibration', torch.ones_like(unseen)), ('Calibration_Unseen', unseen)):
            if not mask.any():
                continue
            weights = self._weights(episodes[mask])
            for name, value in (('Raw', raw), ('Center', center), ('Adjusted', calibrated),
                                ('Reference', reference)):
                if value is not None:
                    err = (truth - value).square().mean(dim=1)
                    metrics[f'{prefix}_{name}_MSE'] = (weights @ err[mask]).item()
            for name in ('Raw', 'Center'):
                metrics[f'{prefix}_Gain_Over_{name}'] = (
                    metrics[f'{prefix}_{name}_MSE'] - metrics[f'{prefix}_Adjusted_MSE'])
        return metrics


class OpponentStyleLearner:
    """只用本席可见的对手卡片线索回归同一模型的开局构筑向量"""

    REFERENCE_GAMES = 64
    SCOPES = ('All', 'Early', 'Middle', 'Late', 'Nonmirror',
              'Nonmirror_Early', 'Nonmirror_Middle', 'Nonmirror_Late')

    def __init__(self, width, device, saved=None):
        self.head = OpponentStylePredictor(width, input_mode=OPPONENT_EVIDENCE_MODE).to(device)
        self.optimizer = optim.Adam(self.head.parameters(), lr=1e-3)
        self.update_steps = 0
        self.reference_decks = []
        self.calibration = OpponentStyleCalibration()
        if saved is not None:
            self.head.load_state_dict(saved['model_state_dict'], strict=True)
            if 'optimizer_state_dict' in saved:
                self.optimizer.load_state_dict(saved['optimizer_state_dict'])
            self.update_steps = saved['update_steps']
            records = saved['reference_decks']
            if len(records) > self.REFERENCE_GAMES:
                raise ValueError('对手风格预测器的参考牌表超出保存上限')
            for record in records:
                if (not isinstance(record, dict) or record.get('format_version') != DECK_PROTOCOL_FORMAT_VERSION
                        or not all(isinstance(record.get(key), list) for key in ('main', 'extra'))):
                    raise ValueError('对手风格预测器的参考牌表格式无效')
                profile = DeckProfile(record['main'], record['extra'])
                if profile.profile_id != record.get('profile_id'):
                    raise ValueError('对手风格预测器的参考牌表身份不匹配')
                self.reference_decks.append(profile)

    def checkpoint(self):
        return {
            'target_mode': OPPONENT_EVIDENCE_TARGET_MODE, 'input_mode': OPPONENT_EVIDENCE_MODE,
            'model_state_dict': self.head.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(), 'update_steps': self.update_steps,
            'reference_decks': [profile.to_payload() for profile in self.reference_decks],
        }

    def _loss_metrics(self, states, samples, positions, reference, *, predictor=None):
        """在全部和每个阶段内分别按局等权计算预测与盲均值误差"""
        targets = samples['targets'][samples['target_indices'][positions]]
        episodes = samples['episode'][positions]
        _, groups, counts = episodes.unique(return_inverse=True, return_counts=True)
        weights = counts[groups].float().reciprocal()
        device = next(self.head.parameters()).device
        predictor = self.head if predictor is None else predictor
        errors = (predictor(states[positions].to(device)) - targets.to(device)).square().mean(dim=-1)
        measured = errors.detach().cpu()
        loss = (errors * weights.to(device)).sum() / len(counts)
        if not torch.isfinite(measured).all():
            return loss, {'Skipped_Nonfinite': 1}

        reference_error = (targets - reference).square().mean(dim=-1) if reference is not None else None
        phase = samples['phase'][positions]
        nonmirror = samples['mirror'][positions] == 0
        scopes = {'All': torch.ones_like(nonmirror), 'Nonmirror': nonmirror}
        for index, name in enumerate(('Early', 'Middle', 'Late')):
            scopes[name] = phase == index
            scopes[f'Nonmirror_{name}'] = nonmirror & (phase == index)
        metrics = {}
        for name, mask in scopes.items():
            metrics[f'{name}_Rows'] = rows = int(mask.sum())
            if rows:
                if name in ('All', 'Nonmirror'):
                    w = weights[mask]
                else:
                    _, ids, sizes = episodes[mask].unique(return_inverse=True, return_counts=True)
                    w = sizes[ids].float().reciprocal()
                w = w / w.sum()
                metrics[f'{name}_MSE'] = mse = torch.dot(w, measured[mask]).item()
                if reference_error is not None:
                    baseline = torch.dot(w, reference_error[mask]).item()
                    metrics[f'{name}_Reference_MSE'] = baseline
                    metrics[f'{name}_MSE_Gain'] = baseline - mse
        return loss, metrics

    @torch.no_grad()
    def _measure_heldout_evidence(self, states, samples, heldout_positions, metrics):
        """同一批非镜像留出样本只改变可见证据，按局等权比较有卡与空输入"""
        positions = heldout_positions[samples['mirror'][heldout_positions] == 0]
        targets = samples['targets'][samples['target_indices'][positions].unique()]
        metrics['Heldout_Nonmirror_Games'] = samples['episode'][positions].unique().numel()
        metrics['Heldout_Nonmirror_Deck_Dispersion'] = (
            targets.var(dim=0, unbiased=False).mean().item() if len(targets) > 1 else 0.0)
        present = states[positions, -3:].ne(0).any(dim=-1)
        metrics['Heldout_Nonmirror_Evidence_Rows'] = int(present.sum())
        mse = metrics.get('Heldout_Nonmirror_MSE')
        if mse is None:
            return
        # 空输入保留预测器学到的偏置，与历史牌表均值基线分别报告
        device = next(self.head.parameters()).device
        prior = self.head(states.new_zeros((1, states.shape[1]), device=device)).cpu()
        truth = samples['targets'][samples['target_indices'][positions]]
        _, groups, counts = samples['episode'][positions].unique(return_inverse=True, return_counts=True)
        per_row = (prior - truth).square().mean(dim=-1)
        blind_mse = (per_row / counts[groups]).sum().item() / len(counts)
        metrics['Heldout_Nonmirror_Empty_MSE'] = blind_mse
        metrics['Heldout_Nonmirror_Evidence_Gain'] = blind_mse - mse

    def fit(self, states, samples, fit_positions, heldout_positions, reference, catalog):
        """训练局先评分再更新一次，留出局使用已更新的头评分"""
        loss, metrics = self._loss_metrics(states, samples, fit_positions, reference)
        self.optimizer.zero_grad(set_to_none=True)
        if not metrics.get('Skipped_Nonfinite'):
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
            if torch.isfinite(grad_norm):
                self.optimizer.step()
                self.update_steps += 1
                # 盲基线仅来自原来按局等距抽到的拟合对局，额外补的稀有构筑不会改变基准
                games = samples['reference_episodes'].tolist()
                if len(games) > self.REFERENCE_GAMES:
                    games = [games[(2 * i + 1) * len(games) // (2 * self.REFERENCE_GAMES)]
                             for i in range(self.REFERENCE_GAMES)]
                self.reference_decks.extend(catalog.profiles[catalog.episodes[i][3]] for i in games)
                self.reference_decks = self.reference_decks[-self.REFERENCE_GAMES:]
            else:
                metrics['Skipped_Nonfinite'] = 1
        self.optimizer.zero_grad(set_to_none=True)
        if heldout_positions.numel():
            with torch.no_grad():
                _, heldout = self._loss_metrics(states, samples, heldout_positions, reference)
            metrics.update({f'Heldout_{key}': value for key, value in heldout.items()})
            self._measure_heldout_evidence(states, samples, heldout_positions, metrics)
        return metrics


def get_auxiliary_backbone_scale(train_step):
    """先纯探针训练辅助头，再平滑开放最多 20% 的主干梯度"""
    train_step = int(train_step)
    if train_step < AUXILIARY_PROBE_STEPS:
        return 0.0
    progress = (
        train_step - AUXILIARY_PROBE_STEPS + 1
    ) / max(1, AUXILIARY_RAMP_STEPS)
    return AUXILIARY_BACKBONE_SCALE_MAX * min(1.0, max(0.0, progress))


def split_auxiliary_parameter_groups(network):
    """把辅助头与 PPO 主干参数分开，避免两类梯度共享裁剪额度"""
    base_parameters, planning_parameters, auxiliary_parameters = (
        split_training_parameter_groups(network)
    )
    return base_parameters + planning_parameters, auxiliary_parameters


def split_training_parameter_groups(network):
    """拆分既有 PPO 主干、目标规划器和纯训练解码器参数"""
    base_network = getattr(network, '_orig_mod', network)
    auxiliary_modules = []
    auxiliary_head = getattr(base_network, 'auxiliary_heads', None)
    if auxiliary_head is not None:
        auxiliary_modules.append(auxiliary_head)
    goal_planner = getattr(base_network, 'goal_planner', None)
    if goal_planner is not None:
        auxiliary_modules.append(goal_planner.target_decoder)
    auxiliary_parameters = [
        parameter
        for module in auxiliary_modules
        for parameter in module.parameters()
    ]
    auxiliary_parameter_ids = {
        id(parameter) for parameter in auxiliary_parameters
    }
    planning_parameters = []
    if goal_planner is not None:
        planning_parameters.extend(
            parameter
            for parameter in goal_planner.parameters()
            if id(parameter) not in auxiliary_parameter_ids
        )
        for name in (
            'plan_policy_proj',
            'plan_value_proj',
        ):
            planning_parameters.extend(
                getattr(base_network, name).parameters()
            )
        planning_parameters.extend([
            base_network.plan_policy_gate,
            base_network.plan_value_gate,
        ])
        opening_style = getattr(base_network, 'opening_style', None)
        if opening_style is not None:
            planning_parameters.extend(opening_style.plan_proj.parameters())
        opponent = getattr(base_network, 'opponent_opening', None)
        if opponent is not None:
            planning_parameters.extend(opponent.plan_proj.parameters())
    planning_parameter_ids = {
        id(parameter) for parameter in planning_parameters
    }
    base_parameters = [
        parameter
        for parameter in network.parameters()
        if (
            id(parameter) not in auxiliary_parameter_ids
            and id(parameter) not in planning_parameter_ids
        )
    ]
    return base_parameters, planning_parameters, auxiliary_parameters


def _linux_cpu_quota(proc=Path('/proc/self')):
    """读取当前进程及可见父组中最紧的 CPU 带宽上限，兼容 cgroup v1 和 v2"""
    try:
        groups = (proc / 'cgroup').read_text(errors='replace').splitlines()
        mounts = (proc / 'mountinfo').read_text(errors='replace').splitlines()
    except OSError:
        return None, None

    locations = {}
    for line in groups:
        parts = line.split(':', 2)
        if len(parts) != 3 or not parts[2].startswith('/'):
            continue
        if not parts[1]:
            locations['cgroup2'] = parts[2]
        elif 'cpu' in parts[1].split(','):
            locations['cgroup'] = parts[2]
    candidates = []
    for line in mounts:
        left, _, right = line.partition(' - ')
        fields, fs = left.split(), right.split()
        if len(fields) < 5 or len(fs) < 3 or fs[0] not in locations:
            continue
        if fs[0] == 'cgroup' and 'cpu' not in fs[2].split(','):
            continue
        root, mount = [re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), x) for x in fields[3:5]]
        group = locations[fs[0]]
        matched = root == '/' or group == root or group.startswith(root + '/')
        candidates.append((fs[0], mount, group[len(root):] if matched else group, matched))

    # 优先匹配本进程的层级，避免误读并列挂载的其他容器配额
    direct = {kind for kind, _, _, matched in candidates if matched}
    best, directory = None, None
    for kind, mount, group, matched in candidates:
        if not matched and kind in direct:
            continue
        # 成员路径可能相对于容器命名空间，最多回溯到挂载点
        parts = group.strip('/').split('/') if group.strip('/') else []
        if '..' in parts:
            parts = []
        base = Path(mount)
        for depth in range(len(parts), -1, -1):
            node = base.joinpath(*parts[:depth])
            try:
                if kind == 'cgroup2':
                    quota, period = (node / 'cpu.max').read_text().split()
                    if quota == 'max':
                        continue
                else:
                    quota = (node / 'cpu.cfs_quota_us').read_text()
                    period = (node / 'cpu.cfs_period_us').read_text()
                amount, interval = int(quota), int(period)
                if amount > 0 and interval > 0 and (best is None or amount / interval < best):
                    best, directory = amount / interval, node
            except (OSError, ValueError, OverflowError):
                continue
    return best, directory


def _cpu_periods(directory):
    """只在采集开始和结束时读取限额组的周期数，权限不足时省略统计"""
    if directory is None:
        return None
    try:
        fields = dict(line.split() for line in (directory / 'cpu.stat').read_text().splitlines())
        return int(fields['nr_periods']), int(fields['nr_throttled'])
    except (OSError, KeyError, ValueError):
        return None


def _training_cpu_budget(device, workers):
    """使用可见 CPU 和配额估算并行度，保留较低的启动线程上限"""
    logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
    physical = psutil.cpu_count(logical=False) or logical
    try:
        affinity = len(os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else psutil.Process().cpu_affinity())
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        affinity = 0
    quota, directory = _linux_cpu_quota() if sys.platform.startswith('linux') else (None, None)
    available = max(1, min(logical, affinity or logical, int(quota) if quota is not None else logical))
    initial = torch.get_num_threads()
    capacity = min(available, physical) if device == 'cpu' else available
    collection = min(initial, max(1, capacity // (workers + 1)))
    # CUDA 采集保留原有的单进程并行上限，避免少量历史对手占用所有空闲核
    worker = collection if device == 'cpu' else min(collection, max(1, logical // physical))
    return dict(logical=logical, physical=physical, affinity=affinity or None, quota=quota,
                available=available, initial=initial, collection=collection, worker=worker,
                policy=min(initial, capacity)), directory


def _start_rollout_process(process, threads):
    """仅在启动采集子进程时传递线程上限，在导入计算库之前限制独立线程池"""
    limits = {'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
              'OMP_NUM_THREADS': str(threads), 'MKL_NUM_THREADS': str(threads)}
    previous = {key: os.environ.get(key) for key in limits}
    try:
        os.environ.update(limits)
        process.start()
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def get_windows_commit_status():
    """读取 Windows 系统提交量与提交上限，其他平台返回空值"""
    if os.name != "nt":
        return None

    import ctypes
    from ctypes import wintypes

    class PerformanceInformation(ctypes.Structure):
        """映射 Windows GetPerformanceInfo 所需的内存统计结构"""

        _fields_ = [
            ("cb", wintypes.DWORD),
            ("CommitTotal", ctypes.c_size_t),
            ("CommitLimit", ctypes.c_size_t),
            ("CommitPeak", ctypes.c_size_t),
            ("PhysicalTotal", ctypes.c_size_t),
            ("PhysicalAvailable", ctypes.c_size_t),
            ("SystemCache", ctypes.c_size_t),
            ("KernelTotal", ctypes.c_size_t),
            ("KernelPaged", ctypes.c_size_t),
            ("KernelNonpaged", ctypes.c_size_t),
            ("PageSize", ctypes.c_size_t),
            ("HandleCount", wintypes.DWORD),
            ("ProcessCount", wintypes.DWORD),
            ("ThreadCount", wintypes.DWORD),
        ]

    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    get_performance_info = psapi.GetPerformanceInfo
    get_performance_info.argtypes = [
        ctypes.POINTER(PerformanceInformation),
        wintypes.DWORD,
    ]
    get_performance_info.restype = wintypes.BOOL
    if not get_performance_info(ctypes.byref(info), info.cb):
        raise ctypes.WinError(ctypes.get_last_error())

    page_size = int(info.PageSize)
    return {
        "total_bytes": int(info.CommitTotal) * page_size,
        "limit_bytes": int(info.CommitLimit) * page_size,
        "available_bytes": max(
            0,
            (int(info.CommitLimit) - int(info.CommitTotal)) * page_size,
        ),
    }


def check_rollout_space(buffer, target_steps):
    """按实际落盘的张量估算本轮轨迹所需空间，不预分配文件"""
    # 每步另存画像索引、动作和三个 float32 标量，静态画像按块去重
    row_bytes = 4 + 8 + 3 * 4 + AUXILIARY_TARGET_BYTES_PER_STEP
    row_bytes += sum(t.numel() * t.element_size() for key, t in buffer.items()
                     if not is_deck_static_observation(key))
    required = row_bytes * target_steps
    try:
        free = psutil.disk_usage('.').free
    except OSError as error:
        print(f'⚠️ 无法读取轨迹目录剩余空间，继续采集并检查写入结果，{error}')
        return
    if free < required:
        raise RuntimeError(
            f'轨迹目录 {os.getcwd()} 可用 {free / 1024**3:.2f} GiB，'
            f'本轮 {target_steps} 步轨迹张量预计需要 {required / 1024**3:.2f} GiB，'
            '请释放空间或降低总经验池大小后再启动')


def check_rollout_size(iteration, steps, target, mini_batch):
    """按合并后的有效行数检查，采集目标和各来源配额保持不变"""
    minimum = max(mini_batch, math.ceil(target * 0.6))
    if (steps or 0) < minimum:
        raise RuntimeError(
            f'第 {iteration} 轮仅合并 {steps or 0}/{target} 步，至少需要 {minimum} 步'
            '（目标的 60% 且够一个小批次），已停止训练，本轮未更新或存档。'
            '请检查磁盘空间、Worker 日志及采集超时设置，从最近有效检查点接续')
    if steps < target:
        print(f'⚠️ [采集] 第 {iteration} 轮实收 {steps}/{target} 步（{steps / target:.1%}），按实收样本进行 PPO 更新')


def _wait_for_workers(processes, connections, active_workers, remaining):
    """等任务报文或进程退出，定期复核中央服务和时间预算"""
    handles = [connections[i] if i in connections else processes[i].sentinel for i in active_workers]
    if not handles or remaining <= 0:
        return
    # Windows 单次等待的句柄数有限，超大组只在首组短等，其他组由主循环统一检查
    if os.name == 'nt' and len(handles) > 60:
        wait_connections(handles[:60], timeout=min(0.01, remaining))
    else:
        wait_connections(handles, timeout=min(0.25, remaining))


def _reap_workers(processes, ended_at, write_failures):
    """向未退出进程一起发信号，每轮共用等待预算，防止逐个超时累加"""
    for method, seconds in (('terminate', 5.0), ('kill', 2.0)):
        alive = [i for i, proc in enumerate(processes) if proc.is_alive()]
        if not alive:
            break
        print(f'⏳ [Trainer] 回收未退出的 Worker {alive} ({method})')
        for i in alive:
            try:
                getattr(processes[i], method)()
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + seconds
        for i in alive:
            processes[i].join(timeout=max(0.0, deadline - time.monotonic()))

    survivors = []
    for i, proc in enumerate(processes):
        if proc.is_alive():
            survivors.append(i)
            continue
        proc.join(timeout=0)
        if proc.exitcode == ROLLOUT_WRITE_FAILED:
            write_failures.add(i)
        ended_at.setdefault(i, time.monotonic())
        proc.close()
    return survivors


def _remove_rollout(path):
    """清理本轮临时轨迹，避免清理失败掩盖原始错误"""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as error:
        print(f'⚠️ 无法清理临时轨迹 {path}，{error}')


def estimate_rollout_commit_requirement(
    input_specs,
    *,
    steps_per_worker,
    num_workers,
    kl_first_pass=False,
):
    """估算全部 Worker 轨迹池、进程基础空间和 Trainer 安全余量"""
    bytes_per_step = 0
    uses_deck_profile_index = False
    for key, (shape, dtype) in input_specs.items():
        if is_deck_static_observation(key):
            uses_deck_profile_index = True
            continue
        elements = 1
        for dimension in shape:
            elements *= int(dimension)
        bytes_per_step += elements * torch.empty((), dtype=dtype).element_size()
    if uses_deck_profile_index:
        # Worker 轨迹不再逐步复制三组静态字段，仅保存一个 int32 画像引用。
        bytes_per_step += torch.empty((), dtype=torch.int32).element_size()
    # 3.12.0 Worker 还会保存独立于观测的紧凑后验标签
    bytes_per_step += AUXILIARY_TARGET_BYTES_PER_STEP
    if kl_first_pass and 'act_mask' in input_specs:
        bytes_per_step += input_specs['act_mask'][0][-1] * torch.empty((), dtype=torch.float32).element_size()

    max_worker_steps = int(steps_per_worker) + MAX_EPISODE_STEPS + 100
    rollout_pool_bytes = bytes_per_step * max_worker_steps * int(num_workers)
    process_reserve_bytes = WORKER_PROCESS_COMMIT_RESERVE_BYTES * int(num_workers)
    return rollout_pool_bytes + process_reserve_bytes + TRAINER_COMMIT_SAFETY_BYTES


def get_process_memory_status():
    """读取当前 Trainer 进程的常驻集、私有提交量和存活子进程数"""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    private_bytes = getattr(
        memory_info,
        "private",
        getattr(memory_info, "pagefile", memory_info.rss),
    )
    return {
        "rss_bytes": int(memory_info.rss),
        "private_bytes": int(private_bytes),
        "child_count": len(process.children(recursive=True)),
    }


def get_tensor_tree_bytes(value):
    """统计嵌套字典中张量实际占用的字节数，不复制张量数据"""
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(get_tensor_tree_bytes(item) for item in value.values())
    return 0


def resolve_training_device(requested_device):
    """解析训练设备，并在显式请求不可用 CUDA 时提前拒绝启动"""
    if requested_device not in {"auto", "cpu", "cuda"}:
        raise ValueError("training_device must be 'auto', 'cpu' or 'cuda'")
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已选择 CUDA 训练，但当前 PyTorch 环境无法使用 CUDA")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested_device)


def training_autocast(device, amp_dtype):
    """仅在 CUDA 训练时启用混合精度，CPU 始终保持 FP32"""
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return nullcontext()


def _sample_central_actions(logits):
    """保留分布校验和原抽样顺序，从同一分布取回选中动作的对数概率"""
    distribution = torch.distributions.Categorical(logits=logits)
    actions = distribution.sample()
    # 索引由本分布刚刚生成，无需再次校验并等待 GPU 回传布尔值
    log_probs = distribution.logits.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return actions, log_probs


@torch.no_grad()
def central_inference_results(network, observation, device, amp_dtype, graph_runner, measurement, return_logits,
                              *, value_only_rows=()):
    """只向服务循环返回CPU结果，避免跨批保留图输出及其私有池"""
    if value_only_rows:
        batch_size = next(iter(observation.values())).shape[0]
        value_rows = sorted(set(value_only_rows))
        if any(type(row) is not int or not 0 <= row < batch_size for row in value_rows):
            raise ValueError('invalid value-only inference row')
        action_rows = [row for row in range(batch_size) if row not in value_rows]
        results = torch.zeros((batch_size, 3), device=device)
        logits = torch.zeros((batch_size, 120), device=device)
        with training_autocast(device, amp_dtype):
            value_index = torch.tensor(value_rows, device=device)
            value_obs = {name: value.index_select(0, value_index) for name, value in observation.items()}
            values, _, _ = network.evaluate_state(value_obs)
            results[value_index, 2] = values.reshape(-1).float()
            if action_rows:
                action_index = torch.tensor(action_rows, device=device)
                action_obs = {name: value.index_select(0, action_index) for name, value in observation.items()}
                # 混合批的动作行来自临时副本，不能用它替换常规批次绑定的固定地址
                actor = graph_runner.network if graph_runner is not None else network
                scores, values, _ = actor(action_obs)
                logits[action_index] = scores.float()
            if measurement is not None:
                measurement.forward_execution = ('mixed_bootstrap' if action_rows else 'eager_bootstrap')
                measurement.mark('forwarded')
            # 截断取值不采样动作，也不消耗采样随机数或创建动作图缓存
            if action_rows:
                actions, log_probs = _sample_central_actions(scores)
                results[action_index] = torch.stack((actions.float(), log_probs.float(),
                                                     values.reshape(-1).float()), dim=1)
        if measurement is not None:
            measurement.mark('sampled')
        if return_logits:
            combined = torch.cat((results, logits), dim=1).cpu()
            return combined[:, :3], combined[:, 3:]
        return results.cpu(), None
    with training_autocast(device, amp_dtype):
        logits, values, state = graph_runner.forward(observation) if graph_runner is not None else network(observation)
        if measurement is not None:
            measurement.forward_execution = graph_runner.last_execution if graph_runner is not None else 'eager'
            measurement.mark('forwarded')
        actions, log_probs = _sample_central_actions(logits)
    if measurement is not None:
        measurement.mark('sampled')
    results = torch.stack((actions.float(), log_probs.float(), values.reshape(-1).float()), dim=1)
    if return_logits:
        combined = torch.cat((results, logits.float()), dim=1).cpu()
        return combined[:, :3], combined[:, 3:]
    return results.cpu(), None


_INFERENCE_BATCH_WAIT_MS = 1


def _fill_inference_batch(requests, live_limit, stop_event, poller, receive_request):
    """读完已排队请求后只补等一次，后到请求共用同一个截止时间"""
    if len(requests) >= live_limit:
        return
    deadline_ns = time.perf_counter_ns() + _INFERENCE_BATCH_WAIT_MS * 1_000_000
    while len(requests) < live_limit and not stop_event.is_set():
        remaining_ns = deadline_ns - time.perf_counter_ns()
        if remaining_ns <= 0:
            break
        # Windows 短轮询可能被放大到系统时钟粒度，改为无定时让出时间片
        if poller.poll(0 if os.name == 'nt' else (remaining_ns + 999_999) // 1_000_000):
            try:
                receive_request()
            except zmq.Again:
                pass
        elif os.name == 'nt':
            time.sleep(0)


class CentralInferenceCudaGraph:
    """仅重放中央推理前向，采样和 PPO 仍由原流程处理"""

    MAX_CACHED_BATCHES = 16
    # 至少四个位置随本轮到达顺序分配，过期的预留不能一直占着空位
    MAX_PREFERRED = 12
    # 只有稳定多出的请求才值得重新预热，每轮限制额外捕获次数
    REPLACEMENT_LEAD = 64
    MAX_REPLACEMENTS = 4

    def __init__(self, device, amp_dtype):
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.enabled = self.device.type == 'cuda' and hasattr(torch.cuda, 'CUDAGraph')
        self.disabled_reason = None if self.enabled else '当前设备不支持 CUDA 图，使用常规前向'
        self.network = None
        self._binding = None
        self._graphs = {}
        self._capture_stream = None
        self.captures = self.replays = self.eager_batches = self.failures = 0
        self.rebindings = 0
        self.policy_releases = 0
        self.released_graphs = 0
        self.capture_ms = 0.0
        self._round_capture_start = 0.0
        self._collection_key = None
        self._size_counts = {}
        self._preferred = self._next_preferred = ()
        self._pending = []
        self._deferred = 0
        self._replacements = []
        self._growth_block = None
        self._round_start = (0, 0, 0)
        self.last_execution = 'eager'

    def prepare(self, network):
        """采集屏障处绑定当前网络，存储替换后丢弃原地址对应的图"""
        network = getattr(network, '_orig_mod', network)
        binding = (id(network), tuple((name, id(value), value.data_ptr(), tuple(value.shape), value.stride(),
            value.dtype, value.device) for name, value in
            (*network.named_parameters(), *network.named_buffers())))
        if self._binding is not None and binding != self._binding:
            self._graphs.clear()
            self._clear_preferences()
            self.rebindings += 1
        self.network, self._binding = network, binding

    def _clear_preferences(self):
        self._size_counts.clear()
        self._preferred = self._next_preferred = ()
        self._pending.clear()
        self._deferred = 0
        self._replacements.clear()
        self._growth_block = None

    def begin_collection(self, key):
        """仅在新一轮启动前领取上轮的批量编号，动态配置变化时重新统计"""
        preferred = self._next_preferred if key == self._collection_key else ()
        self._clear_preferences()
        self._collection_key = key
        self._round_capture_start = self.capture_ms
        self._round_start = (self.captures, self.replays, self.eager_batches)
        self._preferred = preferred
        self._pending.extend(preferred)

    def _allow_capture(self, batch_size):
        """为上轮常用批量预留空位，未命中的批量仍按原大小立即执行"""
        if len(self._graphs) >= self.MAX_CACHED_BATCHES:
            return False
        if not self._pending:
            return True
        if batch_size in self._pending:
            self._pending.remove(batch_size)
            return True
        if len(self._graphs) + len(self._pending) < self.MAX_CACHED_BATCHES:
            return True
        # 同一新批量最多因预留转一次普通前向，再次出现可接替尚未到达的最低优先项
        if self._size_counts[batch_size] > 1:
            self._pending.pop()
            return True
        self._deferred += 1
        return False

    def _replace_cold_graph(self, batch_size):
        """缓存满时按本轮真实批次数纠正过早占位，先释放旧图再捕获新图"""
        count = self._size_counts[batch_size]
        if (len(self._graphs) < self.MAX_CACHED_BATCHES or count < self.REPLACEMENT_LEAD
                or len(self._replacements) >= self.MAX_REPLACEMENTS):
            return None
        cold = min(self._graphs, key=lambda size: (self._size_counts.get(size, 0), -size))
        cold_count = self._size_counts.get(cold, 0)
        if count - cold_count < self.REPLACEMENT_LEAD:
            return None
        if batch_size > cold and self.device.type == 'cuda':
            # 只在确实要换入更大批量时查询余量，按当前每行保留量为预热和新图各留一份
            if self._growth_block is not None:
                return None
            try:
                free, _ = torch.cuda.mem_get_info(self.device)
                reserve = torch.cuda.memory_reserved(self.device)
                required = math.ceil(2 * batch_size * reserve / sum(self._graphs))
                if free < required:
                    self._growth_block = dict(free_bytes=free, estimated_bytes=required)
                    return None
            except RuntimeError:
                self._growth_block = dict(unavailable=True)
                return None
        # 上一批结果已经同步返回 CPU，只保留数字，避免诊断延长图私有池的寿命
        del self._graphs[cold]
        row = dict(evicted=cold, admitted=batch_size, old_batches=cold_count, new_batches=count,
                   captured=False, capture_ms=0., replays=0)
        self._replacements.append(row)
        return row

    @staticmethod
    def _contiguous_inputs(observation):
        """保持原前向的浮点布局，图内完成整理以固定地址并减少逐项调度"""
        return {name: value.contiguous() if value.is_floating_point() else value
                for name, value in observation.items()}

    @staticmethod
    def _input_binding(observation):
        return tuple((name, value.data_ptr(), tuple(value.shape), value.stride(), value.dtype, value.device)
                     for name, value in observation.items())

    def _capture(self, observation):
        """侧流预热并核对首次输出，禁用 AMP 权重缓存以读取后续 PPO 的新权重"""
        current = torch.cuda.current_stream(self.device)
        if self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=self.device)
        warmup = self._capture_stream
        warmup.wait_stream(current)
        device_index = self.device.index if self.device.index is not None else torch.cuda.current_device()
        with torch.cuda.device(self.device), torch.random.fork_rng(devices=[device_index]), torch.no_grad(), \
                torch.amp.autocast('cuda', dtype=self.amp_dtype, cache_enabled=False):
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    reference = self.network(self._contiguous_inputs(observation))
            current.wait_stream(warmup)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            # 预热与捕获共用同一流，避免库工作区首次分配落入图私有池
            with torch.cuda.graph(graph, stream=warmup):
                outputs = self.network(self._contiguous_inputs(observation))
            graph.replay()
            if not all(torch.equal(left, right) for left, right in zip(reference, outputs)):
                raise RuntimeError('CUDA 图首次输出与常规前向不一致')
        return graph, outputs, dict(observation)

    @torch.no_grad()
    def forward(self, observation):
        """按真实批量复用前向图，首次捕获失败后本进程回退常规前向"""
        if self.network.training:
            raise RuntimeError('CUDA 图中央推理要求模型处于 eval 模式')
        self.last_execution = 'eager'
        if self.enabled:
            batch_size = next(iter(observation.values())).shape[0]
            self._size_counts[batch_size] = self._size_counts.get(batch_size, 0) + 1
            entry = self._graphs.get(batch_size)
            # 确定走普通前向时跳过逐字段地址检查，已有图始终校验绑定
            replacement = self._replace_cold_graph(batch_size) if entry is None else None
            if entry is not None or replacement is not None or self._allow_capture(batch_size):
                binding = self._input_binding(observation)
                if entry is not None:
                    if entry[0] == binding:
                        entry[1].replay()
                        self.replays += 1
                        if entry[4] is not None:
                            entry[4]['replays'] += 1
                        self.last_execution = 'cuda_graph'
                        return entry[2]
                    del self._graphs[batch_size]
                    del entry
                    self.rebindings += 1
                started = time.perf_counter()
                try:
                    graph, outputs, inputs = self._capture(observation)
                    self._graphs[batch_size] = (binding, graph, outputs, inputs, replacement)
                    if replacement is not None:
                        replacement['captured'] = True
                    self.captures += 1
                    self.last_execution = 'cuda_graph_setup'
                    return outputs
                except RuntimeError as error:
                    self.enabled = False
                    self.failures += 1
                    self._graphs.clear()
                    self._pending.clear()
                    self.disabled_reason = str(error)[:240]
                    self.last_execution = 'cuda_graph_setup_fallback'
                    print(f'⚠️ [中央推理/CUDA图] 捕获未启用，已回退常规前向: {self.disabled_reason}')
                finally:
                    elapsed = (time.perf_counter() - started) * 1000
                    self.capture_ms += elapsed
                    if replacement is not None:
                        replacement['capture_ms'] = elapsed
        self.eager_batches += 1
        return self.network(self._contiguous_inputs(observation))

    def summary(self):
        """复用既有分段诊断报告，不保存输入、预测或额外模型资产"""
        return {'requested': True, 'enabled': self.enabled, 'disabled_reason': self.disabled_reason,
            'cached_batch_sizes': sorted(self._graphs), 'captures_total': self.captures,
            'replays_total': self.replays, 'eager_batches_total': self.eager_batches,
            'failures_total': self.failures, 'rebindings_total': self.rebindings,
            'policy_releases_total': self.policy_releases, 'released_graphs_total': self.released_graphs,
            'capture_ms_total': self.capture_ms, 'sampling_in_graph': False,
            'round_capture_ms': self.capture_ms - self._round_capture_start,
            'round_captures': self.captures - self._round_start[0],
            'round_replays': self.replays - self._round_start[1],
            'round_eager_batches': self.eager_batches - self._round_start[2],
            'round_replacements': [dict(row) for row in self._replacements],
            'round_growth_block': self._growth_block,
            'preferred_batch_sizes': list(self._preferred), 'deferred_batches': self._deferred,
            'pending_batch_sizes': sorted(self._pending), 'cached_batch_size_sum': sum(self._graphs)}

    def release_for_policy_update(self):
        """采集结束后释放图私有池，下一轮按当前权重自动重新捕获"""
        count = len(self._graphs)
        self._graphs.clear()
        # 未遇到容量竞争时维持原先到达顺序，竞争时仅传递重复出现的批量编号
        counts = self._size_counts
        self._next_preferred = ()
        if self.enabled and len(counts) > self.MAX_CACHED_BATCHES:
            ranked = sorted((size for size in counts if counts[size] > 1), key=lambda size: (-counts[size], size))
            self._next_preferred = tuple(ranked[:self.MAX_PREFERRED])
        counts.clear()
        if count:
            self.policy_releases += 1
            self.released_graphs += count
        return count

    def close(self):
        """推理线程结束后释放图及其固定输入输出"""
        self._graphs.clear()
        self._clear_preferences()
        self._collection_key = None
        self.network = self._binding = None
        self._capture_stream = None


def select_league_opponent_config(roll, historical_models, model_id, weights=None):
    """按联盟权重选择 Worker 基础对手，新模型无历史池时自动回落到 self"""
    weights = weights or resolve_league_weights()
    if roll < weights['rule']:
        return {"mode": "rule", "type": "rule", "path": None}
    if roll < weights['rule'] + weights['windbot']:
        return {'mode': 'external', 'type': 'windbot', 'path': None}
    if roll < weights['rule'] + weights['windbot'] + weights['hist'] and historical_models:
        return {
            "mode": "ai",
            "type": "hist",
            "path": random.choice(historical_models),
            "model_id": model_id,
        }
    return {"mode": "ai", "type": "self", "path": None}


def ensure_rule_opponent_coverage(worker_opp_configs, iteration):
    """当本轮没有 Rule Worker 时，为轮换的 AI Worker 追加一局 Rule 配额。"""
    if not worker_opp_configs:
        return None
    if any(config.get("type") == "rule" for config in worker_opp_configs):
        return None

    ai_worker_indexes = [
        index
        for index, config in enumerate(worker_opp_configs)
        if config.get("mode") == "ai"
    ]
    if not ai_worker_indexes:
        ai_worker_indexes = [index for index, config in enumerate(worker_opp_configs)
                             if config.get('mode') == 'external']
    if not ai_worker_indexes:
        raise ValueError("本轮没有可承载强制 Rule 对局的 AI Worker")

    rotation_index = (max(1, int(iteration)) - 1) % len(ai_worker_indexes)
    worker_index = ai_worker_indexes[rotation_index]
    worker_config = dict(worker_opp_configs[worker_index])
    worker_config["forced_rule_games"] = 1
    worker_opp_configs[worker_index] = worker_config
    return worker_index

class PPOTrainer:
    def __init__(self, save_dir="./models", deck_dir="./decks", net_config=None, resume_path=None,
                 update_timesteps=4096, mini_batch_size=512, num_workers=4, training_device='auto', compile_model=True, worker_timeout=300, gamma=0.998, lr=1e-4, entropy=0.03, gae_lambda=DEFAULT_GAE_LAMBDA, clip_eps=0.2, use_onnx=False, model_prefix=None, preloaded_resume_checkpoint=None, protocol_audit=False, ppo_epochs=DEFAULT_PPO_EPOCHS, target_kl=DEFAULT_TARGET_KL, windbot_training=None, league_weights=None, inference_profile_batches=0, inference_transport='packed', inference_cuda_graph=False, collection_allocation='worker_probability', opponent_style_film=None, kl_first_pass=False):
        self.save_dir = save_dir
        self.deck_dir = deck_dir
        self.update_timesteps = update_timesteps
        self.mini_batch_size = mini_batch_size
        self.num_workers = num_workers
        self.collection_allocation = validate_collection_allocation(collection_allocation)
        self.collection_rate_estimates = {}
        self.requested_training_device = training_device
        self.use_onnx = use_onnx
        self.protocol_audit = bool(protocol_audit)
        if type(inference_profile_batches) is not int or not 0 <= inference_profile_batches <= 10000:
            raise ValueError('inference_profile_batches must be 0..10000')
        self.inference_diagnostics = CentralInferenceDiagnostics(inference_profile_batches) if inference_profile_batches else None
        if inference_transport not in ('packed', 'fields'):
            raise ValueError('inference_transport must be packed or fields')
        self.inference_transport = inference_transport
        if type(inference_cuda_graph) is not bool:
            raise ValueError('inference_cuda_graph must be bool')
        self.inference_cuda_graph = inference_cuda_graph
        self.server_stop_event = threading.Event()
        self.inference_lock = threading.RLock()
        self.infer_thread = None
        self._closed = False

        # 默认配置
        if net_config is None:
            net_config = {'d_model': 256, 'n_heads': 4, 'n_layers': 2, 'vocab_size': 20000}
        net_config = dict(net_config)
        net_config = training_network_config(net_config)

        self.net_config = net_config
        self.worker_timeout = worker_timeout
        self.gamma = gamma
        self.lr = lr
        self.entropy = entropy
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.ppo_epochs = ppo_epochs
        self.target_kl = target_kl
        self.kl_first_pass = bool(kl_first_pass and target_kl > 0)
        self.windbot_training = None
        self.league_weights = resolve_league_weights(league_weights, windbot_enabled=windbot_training is not None,
            legacy_windbot_rate=(windbot_training or {}).get('rate'))
        if self.league_weights['windbot'] > 0:
            from integrations.windbot.training import prepare_training_config
            self.windbot_training = prepare_training_config(**dict(windbot_training, rate=self.league_weights['windbot']))

        resume_checkpoint = None
        self.training_lineage = None
        self.initialization_source = None
        self.semantic_asset_updates = []
        self.observation_protocol_updates = []
        self.runtime_monitor = None
        self.runtime_config_history = []
        requested_model_prefix = (
            validate_model_prefix(model_prefix) if model_prefix is not None else None
        )
        if resume_path:
            print(f"📥 正在从 {resume_path} 恢复训练...")
            resume_checkpoint = (
                validate_training_checkpoint(
                    preloaded_resume_checkpoint,
                )
                if preloaded_resume_checkpoint is not None
                else load_training_checkpoint(resume_path, map_location="cpu")
            )
            from checkpoint_utils import validate_ppo_resume_stage
            validate_ppo_resume_stage(resume_checkpoint)
            from checkpoint_utils import checkpoint_semantic_history, checkpoint_observation_history
            self.semantic_asset_updates = checkpoint_semantic_history(resume_checkpoint)
            self.observation_protocol_updates = checkpoint_observation_history(resume_checkpoint)
            self.runtime_config_history = list(resume_checkpoint.get('runtime_config_history', []))
            if self.observation_protocol_updates:
                print(f"♻️ [观测接续] {self.observation_protocol_updates[-1]['message']}")
            if self.semantic_asset_updates:
                print(f"♻️ [语义兼容] {self.semantic_asset_updates[-1]['message']}")
            # 词表合法追加后，恢复训练立即升级运行时身份；下一检查点应覆盖新卡映射
            self.net_config = training_network_config(
                resume_checkpoint['net_config']
            )
            self.model_id = resume_checkpoint['model_id']
            self.model_prefix = resume_checkpoint['model_prefix']
            self.training_lineage = resume_checkpoint.get('training_lineage')
            self.initialization_source = resume_checkpoint.get('initialization')
            self.resume_source_record = {
                'model_id': self.model_id,
                'model_prefix': self.model_prefix,
                'iteration': int(resume_checkpoint['iteration']),
                'checkpoint_path': os.path.abspath(resume_path),
            }
            if (
                requested_model_prefix is not None
                and requested_model_prefix != self.model_prefix
            ):
                raise ValueError(
                    "恢复训练不得改写 model_prefix；"
                    f"检查点={self.model_prefix!r}, 请求={requested_model_prefix!r}"
                )
        else:
            if preloaded_resume_checkpoint is not None:
                raise ValueError(
                    "preloaded_resume_checkpoint requires a resume_path"
                )
            self.model_id = generate_model_id()
            self.model_prefix = requested_model_prefix or DEFAULT_MODEL_PREFIX
            self.resume_source_record = None

        if opponent_style_film is None:
            opponent_style_film = (resume_checkpoint or {}).get('opponent_style_film', True)
        if type(opponent_style_film) is not bool:
            raise ValueError('opponent_style_film must be bool')
        self.opponent_style_film = opponent_style_film

        # 在模型、共享内存和日志资源分配前统一拒绝非法配置
        validate_training_config(
            self.net_config,
            update_timesteps=self.update_timesteps,
            mini_batch_size=self.mini_batch_size,
            num_workers=self.num_workers,
            training_device=self.requested_training_device,
            worker_timeout=self.worker_timeout,
            gamma=self.gamma,
            learning_rate=self.lr,
            entropy=self.entropy,
            gae_lambda=self.gae_lambda,
            clip_eps=self.clip_eps,
            ppo_epochs=self.ppo_epochs,
            target_kl=self.target_kl,
        )
        os.makedirs(save_dir, exist_ok=True)
        prefix_conflicts = find_prefix_identity_conflicts(
            self.save_dir,
            self.model_prefix,
            self.model_id,
        )
        if prefix_conflicts:
            conflict_ids = sorted({item['model_id'] for item in prefix_conflicts})
            print(
                f"⚠️ 模型目录中存在同前缀 {self.model_prefix!r} 的其他 UUID: "
                f"{conflict_ids}。历史池和写入操作将严格按当前 UUID 隔离。"
            )
            if resume_checkpoint is None:
                raise PermissionError(
                    "新模型不得占用已有模型前缀，请修改 --model-prefix"
                )
        if resume_checkpoint is None:
            namespace_files = find_model_prefix_namespace_files(
                self.save_dir,
                self.model_prefix,
            )
            if namespace_files:
                raise PermissionError(
                    "新模型前缀的输出文件名空间已被占用，请修改 --model-prefix: "
                    f"{namespace_files}"
                )

        # 训练主进程可选 CPU/CUDA，所有采集 Worker 固定使用 CPU
        self.device = resolve_training_device(self.requested_training_device)
        self.amp_dtype = torch.float32
        self.transfer_non_blocking = self.device.type == 'cuda'
        self.enable_compile = compile_model
        self.cpu_budget, self._cpu_quota_dir = _training_cpu_budget(self.device.type, self.num_workers)
        budget = self.cpu_budget
        self.collection_cpu_threads = budget['collection']
        self.worker_cpu_threads = budget['worker']
        self.cpu_period_delta = None
        print(f"🧮 [CPU 预算] 宿主逻辑 {budget['logical']} | 亲和性 {budget['affinity'] or '未知'} | "
              f"可见配额 {budget['quota'] or '未检测到'} | 可用 {budget['available']} | "
              f"采集主线程与中央推理各 {self.collection_cpu_threads} | "
              f"每 Worker {self.worker_cpu_threads} | 合并与 PPO {budget['policy']}")
        if self.num_workers + 1 > budget['available']:
            print("⚠️ [CPU 预算] Worker 和中央推理将共享 CPU 时间，若采集吞吐偏低可尝试减少 Worker")

        if self.device.type == 'cuda':
            self.amp_dtype = torch.float16 # 默认兼容老显卡
            # 1. 开启 TF32 (30/40/50系福利)
            if torch.cuda.get_device_capability()[0] >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                torch.backends.cudnn.benchmark = True
                print("⚡ [Auto] Ampere+ 架构: 已开启 TF32 加速")
            
            # 2. 开启 BF16 (5070Ti 杀手锏)
            if torch.cuda.is_bf16_supported():
                self.amp_dtype = torch.bfloat16
                print("⚡ [Auto] 支持 BF16: 已启用 BFloat16 混合精度")
            else:
                print("ℹ️ [Auto] 不支持 BF16: 回退至 Float16")

        # 探针：看看实例化模型前，显卡到底还有多少空余显存
        if self.device.type == 'cuda':
            free, total = torch.cuda.mem_get_info()
            print(f"🖥️ 探针报告 -> 当前显卡可用显存: {free / 1024**3:.2f} GB / {total / 1024**3:.2f} GB")
        print(
            f"🧭 训练设备: {self.device.type.upper()} | "
            "Worker: CPU | 中央批量推理: 固定启用"
        )
        
        # 清理上一次意外中断留下的临时文件
        print("🧹 正在清理上一次训练遗留的临时通讯文件...")
        # 修复：加上 .pt* 就能同时匹配 .pt 和 .pt.tmp
        for f in glob.glob("tmp_rollout_*.pt*") + glob.glob("tmp_weights_*.pt*"):
            try: os.remove(f)
            except Exception as e: 
                print(f"[trainer]⚠️ 无法删除临时文件 {f}: {e}")

        # 始终先在未编译模型上严格恢复参数，再创建优化器并启用编译
        self.agent = AiBot(device=self.device, net_config=self.net_config)
        self.agent.net.train()
        if resume_checkpoint is not None:
            restore_model_state_strict(self.agent.net, resume_checkpoint)
        if not self.opponent_style_film and self.agent.net.opponent_policy_film is not None:
            self.agent.net.opponent_policy_film.strength.zero_()
        opening = getattr(self.agent.net, 'opponent_opening', None)
        if opening is not None:
            opening.enabled.fill_(float(self.opponent_style_film))
            opening.allow_training_override = self.opponent_style_film

        (
            self.base_parameters,
            self.planning_parameters,
            self.auxiliary_parameters,
        ) = split_training_parameter_groups(self.agent.net)
        self.optimizer = optim.Adam(self.agent.net.parameters(), lr=self.lr)
        # 只有 CUDA FP16 需要梯度缩放；CPU 与 CUDA BF16 均保持关闭
        self.scaler = torch.amp.GradScaler(
            'cuda',
            enabled=(self.device.type == 'cuda' and self.amp_dtype == torch.float16),
        )

        self.global_step = 0
        self.iteration = 0
        self.train_step = 0

        if resume_checkpoint is not None:
            self._restore_training_state(resume_checkpoint, self.agent.net)

        self._initialize_opponent_style(resume_checkpoint)
        del resume_checkpoint

        # 编译必须发生在严格恢复之后；OptimizedModule 与基础模型共享参数对象。
        if self.enable_compile and self.device.type == 'cuda':
            if not cuda_compile_backend_available():
                self.enable_compile = False
                print("ℹ️ [编译] 当前环境缺少可用 Triton，已安全使用 CUDA eager 模式")
            else:
                try:
                    print("🚀 [编译] 正在启用 torch.compile...")
                    self.agent.net = torch.compile(self.agent.net, mode='default')
                except Exception as e:
                    self.enable_compile = False
                    print(f"⚠️ 编译跳过: {e}")

        # 主进程校验内核接口，只有真正开局的进程才需要读入脚本
        self.env = GalateaEnv(defer_scripts=True)
        
        # [静态内存池] 预先设定最大容量，彻底消灭内存碎片
        self.buffer_allocated = False
        self.merged_memory = None
        self.deck_profile_catalog = None
        # 容量 = 目标步数 + 容错余量
        self.max_buffer_steps = self.update_timesteps + (self.num_workers * 1000)

        # 初始化 TensorBoard 记录器
        # log_dir 可以按时间戳命名，方便区分不同次训练
        time_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.writer = SummaryWriter(log_dir=f"./runs/{self.model_prefix}_{time_str}")
        self.writer.add_text(
            'Configuration/PPO',
            json.dumps({
                'gamma': self.gamma,
                'gae_lambda': self.gae_lambda,
                'requested_learning_rate': self.lr,
                'optimizer_learning_rates': [
                    group['lr'] for group in self.optimizer.param_groups
                ],
                'entropy': self.entropy,
                'clip_eps': self.clip_eps,
                'ppo_epochs': self.ppo_epochs,
                'target_kl': self.target_kl,
                'kl_first_pass': self.kl_first_pass,
                'kl_stop_multiplier': TARGET_KL_STOP_MULTIPLIER,
                'mini_batch_size': self.mini_batch_size,
                'league_weights': self.league_weights,
                'collection_allocation': self.collection_allocation,
                'runtime': {
                    'workers': self.num_workers, 'rollout_steps': self.update_timesteps,
                    'cpu_budget': self.cpu_budget,
                    'worker_timeout': self.worker_timeout, 'device': str(self.device),
                    'torch_version': str(torch.__version__), 'cuda_version': torch.version.cuda,
                    'compile': self.enable_compile, 'inference_cuda_graph': self.inference_cuda_graph,
                    'inference_transport': self.inference_transport,
                },
            }, indent=2),
            self.train_step,
        )
        print(
            f"⚙️ [PPO] Gamma={self.gamma} | GAE Lambda={self.gae_lambda} | "
            f"Epochs≤{self.ppo_epochs} | Target KL={self.target_kl} "
            f"(停止阈值 {self.target_kl * TARGET_KL_STOP_MULTIPLIER:g}，0 表示关闭) | "
            f"首遍完整分布确认={'开' if self.kl_first_pass else '关'}"
        )
        self.run_id = time_str
        if self.windbot_training is not None:
            self.writer.add_text('Configuration/WindBot', json.dumps(self.windbot_training,
                ensure_ascii=False, sort_keys=True), self.train_step)
            print(f"🤖 [WindBot训练] Worker比例={self.windbot_training['rate']:.0%} | "
                  f"卡组选法={self.windbot_training['deck_mode']} | "
                  f"每局镜像概率={100 * self.windbot_training['mirror_probability']:g}% | "
                  f"训练执行器={len(self.windbot_training['training'])} | 留出={len(self.windbot_training['holdouts'])}")
        os.environ['GALATEA_RUN_ID'] = self.run_id
        print(f"📊 TensorBoard 日志将保存至: ./runs/{self.model_prefix}_{time_str}")
        print(
            f"🔐 模型身份: {self.model_prefix} | UUID: {self.model_id} | "
            f"检查点协议: {CHECKPOINT_FORMAT_VERSION} | 模型协议: {MODEL_PROTOCOL_VERSION}"
        )

        # Windows 必须设置
        try:
            mp.set_start_method('spawn', force=True)
        except RuntimeError:
            pass # 已经设置过了就算了

        # 根据 feature_encoder.py 的最大常数，精准定义共享内存规格
        self.shared_buffers = []
        self.shared_outputs = []
        self.shared_logits = []
        self.shared_response_ids = []
        
        # 严密对齐特工的观测维度 specs
        input_specs = {
            'global': ((GLOBAL_FEATURE_DIM,), torch.float32),
            'phase': ((1,), torch.long),
            'player_context': ((PLAYER_CONTEXT_SLOTS,), torch.long),
            'deck_film_mask': ((1,), torch.bool),
            'card_idx': ((120,), torch.long),
            'card_alias_idx': ((120,), torch.int16),
            'card_overlay_idx': ((120,), torch.long),
            'card_overlay_rest_idx': ((120, CARD_ADDITIONAL_OVERLAY_SLOTS), torch.int16),
            'card_reason_bytes': ((120, CARD_REASON_BYTES), torch.uint8),
            'card_status_bits': ((120, CARD_STATUS_BITS), torch.uint8),
            'card_turn_facts': ((120, 1 + TURN_NAME_BYTES), torch.uint8),
            'public_chain_facts': ((PUBLIC_CHAIN_ROWS, PUBLIC_CHAIN_WIDTH), torch.int16),
            'card_owner_role': ((120,), torch.uint8),
            'card_relation_idx': ((120, CARD_RELATION_SLOTS), torch.uint8),
            'card_relation_type': ((120, CARD_RELATION_SLOTS), torch.uint8),
            'card_counter_type_bytes': ((120, CARD_COUNTER_SLOTS, CARD_COUNTER_TYPE_BYTES), torch.uint8),
            'card_counter_value': ((120, CARD_COUNTER_SLOTS), torch.float16),
            'field_zone_mask': ((FIELD_ZONE_BYTES,), torch.uint8),
            'card_race': ((120,), torch.long),
            'card_attr': ((120,), torch.long),
            'card_setcodes': ((120, 4), torch.long),
            'card_feats': ((120, CARD_NUMERIC_FEATURE_DIM), torch.float32),
            'card_zone': ((120,), torch.long),
            'card_position': ((120,), torch.long),
            'padding_mask': ((120,), torch.bool),
            
            'deck_idx': ((75,), torch.long),
            'deck_race': ((75,), torch.long),
            'deck_attr': ((75,), torch.long),
            'deck_setcodes': ((75, 4), torch.long),
            'deck_mask': ((75,), torch.bool),

            'deck_profile_card_idx': ((MAX_DECK_PROFILE_ENTRIES,), torch.long),
            'deck_profile_race': ((MAX_DECK_PROFILE_ENTRIES,), torch.long),
            'deck_profile_attr': ((MAX_DECK_PROFILE_ENTRIES,), torch.long),
            'deck_profile_setcodes': ((MAX_DECK_PROFILE_ENTRIES, 4), torch.long),
            'deck_profile_section': ((MAX_DECK_PROFILE_ENTRIES,), torch.uint8),
            'deck_profile_initial_count': ((MAX_DECK_PROFILE_ENTRIES,), torch.uint8),
            'deck_profile_remaining_count': ((MAX_DECK_PROFILE_ENTRIES,), torch.uint8),
            'deck_profile_mask': ((MAX_DECK_PROFILE_ENTRIES,), torch.bool),
            
            'c_mask': ((12,), torch.bool),
            'c_card_idx': ((12,), torch.long),
            'c_effect_slot': ((12,), torch.uint8),
            'c_desc': ((12,), torch.long),
            'c_context': ((12, CHAIN_CONTEXT_DIM), torch.float16),
            'c_zone': ((12, 2), torch.long),
            'c_position': ((12,), torch.long),

            'h_mask': ((8,), torch.bool),
            'h_card_idx': ((8,), torch.long),
            'h_effect_slot': ((8,), torch.uint8),

            'event_mask': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.bool),
            'event_card_idx': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.int32),
            'event_effect_slot': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_actor_role': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_prompt': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_operation': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_summon_method': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_phase': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_boundary': ((TRANSITION_EVENT_HISTORY_SIZE,), torch.uint8),
            'event_result_bytes': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_RESULT_BYTES), torch.uint8),
            'event_message_bytes': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_MESSAGE_BYTES), torch.uint8),
            'event_source_context': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_LOCATION_DIM), torch.uint8),
            'event_target_card_idx': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_TARGET_SLOTS), torch.int32),
            'event_target_context': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_TARGET_SLOTS, TRANSITION_EVENT_LOCATION_DIM), torch.uint8),
            'event_target_mask': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_TARGET_SLOTS), torch.bool),
            'event_lp_delta': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_LP_DIM), torch.float16),
            'event_zone_delta': ((TRANSITION_EVENT_HISTORY_SIZE, 2 * TRANSITION_ZONE_COUNT), torch.int8),
            'event_chain': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_CHAIN_DIM), torch.uint8),
            'event_counts': ((TRANSITION_EVENT_HISTORY_SIZE, TRANSITION_EVENT_COUNT_DIM), torch.uint8),

            'act_card_idx': ((120, ACTION_TARGET_SLOTS), torch.long),
            'act_type': ((120,), torch.long),
            'act_desc': ((120,), torch.long),
            'act_effect_slot': ((120,), torch.uint8),
            'act_mask': ((120,), torch.bool),
            'act_race': ((120,), torch.long),
            'act_attr': ((120,), torch.long),
            'act_code': ((120,), torch.long),
            'act_place': ((120, ACTION_TARGET_SLOTS), torch.long),
            'act_operation': ((120,), torch.uint8),
            'act_summon_method': ((120,), torch.uint8),
            'act_response': ((120,), torch.int16),
            'act_signature': ((120, ACTION_SIGNATURE_BYTES), torch.uint8),
            'act_context': ((120, ACTION_CONTEXT_DIM), torch.float16),
            'act_turn_facts': ((120, 1 + ACTION_TARGET_SLOTS, TURN_NAME_BYTES), torch.uint8),
            'act_target_code': ((120, ACTION_TARGET_SLOTS), torch.int32),
            'act_target_value': ((120, ACTION_TARGET_SLOTS, 2), torch.uint8),
            'act_controller': ((120,), torch.uint8),
            'act_location': ((120,), torch.uint8),
            'act_sequence': ((120,), torch.uint8),
            'act_position': ((120,), torch.uint8),
        }
        input_specs.update({
            name: (shape, getattr(torch, dtype))
            for name, (shape, dtype) in PUBLIC_INPUT_SPECS.items()
        })
        if opening is not None and self.opponent_style_film:
            # 真值局逐行保存采集时的向量，PPO 各轮复算不重新编码对手牌表
            input_specs['opponent_opening_override'] = ((self.agent.net.d_model + 1,), torch.float32)
        self.input_specs = input_specs

        print("🧠 [Shared Memory] 正在开辟高带宽零拷贝多进程超导通道...")
        self.observation_layout = PackedObservationLayout(input_specs) if self.inference_transport == 'packed' else None
        if self.observation_layout is not None:
            self.shared_input_blocks = self.observation_layout.allocate(self.num_workers, shared=True)
            self.shared_buffers = self.observation_layout.worker_views(self.shared_input_blocks, self.num_workers)
        for worker_id in range(self.num_workers):
            # 输入槽
            if self.observation_layout is None:
                buf = {}
                for k, (shape, dtype) in input_specs.items():
                    t = torch.zeros(shape, dtype=dtype)
                    t.share_memory_()
                    buf[k] = t
                self.shared_buffers.append(buf)
            
            # 前四项保留原决策结果，开局回复独占尾部，迟到的回复不能写入下一局观测
            override = self.shared_buffers[worker_id].get('opponent_opening_override')
            opening_size = override.numel() if override is not None else 0
            out_t = torch.zeros(4 + opening_size, dtype=torch.float32)
            out_t.share_memory_()
            self.shared_outputs.append(out_t)

            # 开辟 120 维全量动作分数共享内存，专为降维套餐设计
            logits_t = torch.zeros((120,), dtype=torch.float32)
            logits_t.share_memory_()
            self.shared_logits.append(logits_t)

            # 完成号必须使用 int64，避免浮点精度导致请求号误判
            response_id_t = torch.full((), -1, dtype=torch.int64)
            response_id_t.share_memory_()
            self.shared_response_ids.append(response_id_t)

        self.pinned_batch_buffers = {}
        if self.device.type == 'cuda':
            print("📌 [Pinned Memory] 正在创建 CUDA 锁页聚合缓冲区...")
        else:
            print("📌 [CPU Staging] 正在创建 CPU 聚合缓冲区...")
        if self.observation_layout is not None:
            self.packed_batch_blocks = self.observation_layout.allocate(self.num_workers, pinned=self.device.type == 'cuda')
            self.packed_device_blocks = (self.observation_layout.allocate(self.num_workers, device=self.device)
                                         if self.device.type == 'cuda' else None)
            self.pinned_batch_buffers = self.observation_layout.batch_views(self.packed_batch_blocks, self.num_workers)
        else:
            for k, (shape, dtype) in input_specs.items():
                staging_buffer = torch.zeros((self.num_workers, *shape), dtype=dtype)
                if self.device.type == 'cuda':
                    staging_buffer = staging_buffer.pin_memory()
                self.pinned_batch_buffers[k] = staging_buffer
        self.inference_device_buffers = ({name: torch.empty_like(value, device=self.device)
            for name, value in self.pinned_batch_buffers.items()}
            if getattr(self, 'inference_cuda_graph', False) and self.device.type == 'cuda'
            and self.observation_layout is None else None)
        self.inference_graph = (CentralInferenceCudaGraph(self.device, self.amp_dtype)
                                if getattr(self, 'inference_cuda_graph', False) else None)
        print(f'📦 [推理搬运] {self.inference_transport} | 字段 {len(input_specs)} | 搬运块 {len(self.observation_layout.widths) if self.observation_layout else len(input_specs)}')
        if self.inference_graph is not None:
            print('⚡ [中央推理/CUDA图] 按实际批量自动缓存前向，首次请求含预热'
                  if self.inference_graph.enabled else f'ℹ️ [中央推理/CUDA图] {self.inference_graph.disabled_reason}')

        # [新增 ZMQ 配置]
        self.zmq_port = 55555  # 固定一个端口

        try:
            self._start_inference_server()
        except Exception:
            # 构造失败时调用方尚未拿到 Trainer，需在此释放环境和日志
            self.close()
            raise

    def _start_inference_server(self):
        """启动固定的中央批量推理线程，并接通所有共享结果槽"""
        self._inference_ready = threading.Event()
        self._inference_start_error = None
        self.infer_thread = threading.Thread(
            target=self.inference_server,
            args=(
                self.shared_buffers,
                self.shared_outputs,
                self.server_stop_event,
                self.zmq_port,
                self.shared_logits,
                self.shared_response_ids,
            ),
            daemon=True,
        )
        try:
            self.infer_thread.start()
        except Exception:
            self.infer_thread = None
            raise
        # 等待端点绑定和模型准备完成，初始化失败时在创建 Worker 前告知主线程
        if not self._inference_ready.wait(timeout=self.worker_timeout):
            self.server_stop_event.set()
            raise RuntimeError('中央推理服务启动超时')
        if self._inference_start_error is not None:
            error = self._inference_start_error
            raise RuntimeError(f'中央推理服务启动失败 {error}') from error

    def _configure_cpu_threads(self, *, for_policy_update):
        """按采集或 PPO 更新阶段调整 CPU 线程数，避免多进程过度争抢"""
        budget = getattr(self, 'cpu_budget', None)
        if budget is None:
            return
        desired_threads = budget['policy' if for_policy_update else 'collection']
        if torch.get_num_threads() != desired_threads:
            torch.set_num_threads(desired_threads)

    def _report_memory_status(self, stage):
        """输出训练关键阶段的系统、Trainer、合并池和 CUDA 内存快照"""
        details = []
        try:
            process_status = get_process_memory_status()
            details.extend([
                f"Trainer 提交 {process_status['private_bytes'] / 1024**3:.1f} GiB",
                f"RSS {process_status['rss_bytes'] / 1024**3:.1f} GiB",
                f"子进程 {process_status['child_count']}",
            ])
        except (OSError, psutil.Error) as error:
            details.append(f"Trainer 进程统计不可用: {error}")

        try:
            commit_status = get_windows_commit_status()
            if commit_status is not None:
                details.insert(
                    0,
                    f"系统提交余量 {commit_status['available_bytes'] / 1024**3:.1f} GiB",
                )
        except OSError as error:
            details.append(f"系统提交量不可用: {error}")

        merged_memory = getattr(self, "merged_memory", None)
        details.append(f"合并池 {get_tensor_tree_bytes(merged_memory) / 1024**3:.1f} GiB")
        if self.device.type == "cuda":
            details.extend([
                f"CUDA 已分配 {torch.cuda.memory_allocated() / 1024**3:.1f} GiB",
                f"CUDA 已保留 {torch.cuda.memory_reserved() / 1024**3:.1f} GiB",
            ])
        print(f"🧮 [内存快照/{stage}] " + " | ".join(details))

    def _initialize_opponent_style(self, checkpoint):
        """按当前构筑监督格式恢复预测头，旧策略可直接从头学习此项"""
        self.opponent_deck_catalog = OpponentDeckCatalog()
        saved = current_opponent_style_predictor(checkpoint or {})
        self.opponent_style_learner = None
        if saved is not None and saved['target_mode'] != OPPONENT_EVIDENCE_TARGET_MODE:
            print('🔎 旧版场面预测头不适用于可见卡片输入，本轮首次有效更新后单独新建对手构筑预测头')
            return
        if saved is not None:
            model = getattr(self.agent.net, '_orig_mod', self.agent.net)
            self.opponent_style_learner = OpponentStyleLearner(model.d_model, self.device, saved)

    def _save_policy_checkpoint(self, checkpoint, path):
        """把当期策略、对手风格预测器和参考牌表一起原子写入 PTH"""
        learner = getattr(self, 'opponent_style_learner', None)
        if learner is not None and learner.update_steps:
            checkpoint['opponent_style_predictor'] = learner.checkpoint()
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            torch.save(checkpoint, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @torch.no_grad()
    def _current_style_states(self, model, rows):
        """只读取本席卡片线索，不重跑共享场面、己方牌表或动作网络"""
        observations = self.merged_memory['obs']

        def encode_rows(indices):
            batch = {key: observations[key][indices] for key in OPPONENT_EVIDENCE_KEYS}
            return encode_opponent_evidence(model, batch).cpu()

        batches = []
        size = min(self.mini_batch_size, 128)
        offset = 0
        while offset < rows.numel():
            try:
                states = encode_rows(rows[offset:offset + size])
            except torch.cuda.OutOfMemoryError:
                if self.device.type != 'cuda' or size <= 1:
                    raise
            else:
                batches.append(states)
                offset += len(states)
                continue
            # 离开异常作用域后再让缓存分配器回收刚才失败的小批
            size = max(1, size // 2)
            torch.cuda.empty_cache()
        return torch.cat(batches)

    def _log_opponent_style_metrics(self, metrics):
        """常用指标写入标量面板，完整记录按轮保存在同一事件文件的文本面板"""
        for key in ('All_MSE', 'Heldout_Nonmirror_MSE_Gain', 'Heldout_Nonmirror_Games',
                    'Calibration_Gain_Over_Raw', 'Calibration_Gain_Over_Center',
                    'Distinct_Deck_Dispersion', 'Policy_FiLM_Strength', 'Update_Steps'):
            if key in metrics:
                self.writer.add_scalar(f'Opponent_Style_Current/{key}', metrics[key], self.iteration)
        details = {key: value if math.isfinite(value) else str(value) for key, value in metrics.items()}
        payload = json.dumps(details, sort_keys=True, indent=2, allow_nan=False)
        self.writer.add_text('Opponent_Style_Details/Round', f'```json\n{payload}\n```', self.iteration)

    def _log_opening_cards(self, profiles, total_steps):
        """复用本轮静态表，只在更新完成后度量逐卡表示，不额外采集对局"""
        model = getattr(self.agent.net, '_orig_mod', self.agent.net)
        if getattr(model, 'opening_cards', None) is None or profiles is None:
            return
        try:
            metrics = opening_card_statistics(model, profiles, self.merged_memory['deck_profile_index'][:total_steps])
        except torch.cuda.OutOfMemoryError:
            metrics = {'Skipped_OOM': 1}
        for key in ('Context_RMS', 'Context_Ratio'):
            if key in metrics and math.isfinite(metrics[key]):
                self.writer.add_scalar(f'Opening_Cards/{key}', metrics[key], self.iteration)
        details = {key: value if math.isfinite(value) else str(value) for key, value in metrics.items()}
        payload = json.dumps(details, sort_keys=True, indent=2, allow_nan=False)
        self.writer.add_text('Opening_Cards/Details', f'```json\n{payload}\n```', self.iteration)

    def _fit_opponent_style_round(self, total_steps):
        """在 PPO 临时张量释放后固定当期参数，重算目标、基线与分阶段抽样的可见状态"""
        catalog = self.opponent_deck_catalog
        learner = self.opponent_style_learner
        model = getattr(self.agent.net, '_orig_mod', self.agent.net)
        reference_decks = learner.reference_decks if learner is not None else []
        started = time.perf_counter()
        opening = getattr(model, 'opponent_opening', None)
        if opening is not None:
            model.refresh_opponent_evidence()
        targets = encode_current_opening_styles(model, [*catalog.profiles, *reference_decks])
        target_time = time.perf_counter() - started
        previous = [targets[p.profile_id] for p in reference_decks if p.profile_id in targets]
        reference = torch.stack(previous).mean(0) if previous else None
        labeled = {i for i, profile in enumerate(catalog.profiles) if profile.profile_id in targets}
        metrics = {
            'Registered_Rows': sum(end - start for start, end, _, _ in catalog.episodes),
            'Labeled_Rows': sum(end - start for start, end, _, i in catalog.episodes if i in labeled),
            'Unique_Decks': len(catalog.profiles), 'Labeled_Decks': len(labeled),
            'Eligible_Games': sum(i in labeled for _, _, _, i in catalog.episodes),
            'Reference_Games': len(previous), 'Skipped_Nonfinite': 0, 'Skipped_No_PPO_Update': 0,
        }
        if len(labeled) > 1:
            # 每种本轮构筑等权，度量目标向量相对本轮中心的逐维均方距离
            current = torch.stack([targets[catalog.profiles[i].profile_id] for i in sorted(labeled)])
            metrics['Distinct_Deck_Dispersion'] = current.var(dim=0, unbiased=False).mean().item()
        save_round = self.iteration % 10 == 0
        samples = catalog.style_samples(targets, self.deck_profile_catalog,
                                       self.merged_memory.get('deck_profile_index'),
                                       iteration=self.iteration, evaluate=save_round)
        rows = samples['rows']
        metrics.update(Planned_States=len(rows), Observed_States=0, Fit_Games=0, Fit_Decks=0)
        for name in OpponentStyleLearner.SCOPES:
            metrics[f'{name}_Rows'] = 0
        film = getattr(model, 'opponent_policy_film', None)
        if film is not None or opening is not None:
            metrics.update(Policy_FiLM_Evaluated=0, Policy_FiLM_Published=0)
        if opening is not None:
            metrics.update(Calibration_Published=0, Policy_Predictor_Ready_At_Start=int(opening.ready.item()))
        if save_round:
            metrics['Heldout_Games'] = 0
            metrics['Heldout_Nonmirror_Games'] = 0
            metrics.update({f'Heldout_{name}_Rows': 0 for name in OpponentStyleLearner.SCOPES})
        if rows.numel():
            if int(rows.min()) < 0 or int(rows.max()) >= total_steps:
                raise ValueError('对手风格样本索引超出本轮实际接纳区间')
            states = self._current_style_states(model, rows)
            heldout = samples['heldout']
            if save_round:
                metrics['Heldout_Games'] = samples['episode'][heldout].unique().numel()
            if learner is None:
                self.opponent_style_learner = learner = OpponentStyleLearner(model.d_model, self.device)
            metrics.update(Observed_States=len(states), Fit_Games=samples['episode'][~heldout].unique().numel(),
                           Fit_Decks=samples['target_indices'][~heldout].unique().numel())
            heldout_positions = heldout.nonzero().flatten()
            previous_steps = learner.update_steps
            metrics.update(learner.fit(states, samples, (~heldout).nonzero().flatten(),
                                       heldout_positions, reference, catalog))
            if opening is not None and learner.update_steps > previous_steps:
                # 只在本轮更新结束后替换策略快照，无有效校准时沿用既有权重与就绪状态
                calibration_start = time.perf_counter()
                try:
                    metrics.update(learner.calibration.publish(
                        self.iteration, model, learner.head, samples, states,
                        self.merged_memory['obs'], catalog, targets, reference))
                except torch.cuda.OutOfMemoryError:
                    metrics['Calibration_Skipped_OOM'] = 1
                metrics['Calibration_Seconds'] = time.perf_counter() - calibration_start
            metrics['Evidence_Rows'] = int(states[:, -3:].ne(0).any(dim=-1).sum())
        # 留出误差只作诊断，不改变下轮的调制系数
        if opening is not None:
            metrics['Policy_FiLM_Strength'] = opening.SCALE * opening.enabled.item() * opening.ready.item()
        elif film is not None:
            metrics['Policy_FiLM_Strength'] = film.strength.item()
        metrics['Update_Steps'] = learner.update_steps if learner is not None else 0
        elapsed = time.perf_counter() - started
        self._log_opponent_style_metrics(metrics)
        self.writer.add_scalar('Performance/Opponent_Style_Current_Target_Seconds', target_time, self.iteration)
        self.writer.add_scalar('Performance/Opponent_Style_Current_Fit_Seconds', elapsed - target_time, self.iteration)

    def _release_merged_memory_pool(self):
        """在最终关闭或采集内存告急时释放可重建的 CPU 轨迹合并池"""
        self.merged_memory = None
        self.deck_profile_catalog = None
        self.opponent_deck_catalog = OpponentDeckCatalog()
        self.buffer_allocated = False
        gc.collect()

    def _prepare_quota_merge(self, file_list):
        """按本轮已落盘的轨迹规划合并池，超出常规容量时先释放旧池再按需分配"""
        rows = {path: sum(rollout_chunk_counts(path)) for path in file_list}
        required = sum(rows.values())
        if required > self._collection_scheduler.capacity:
            raise ValueError(f'配额轨迹总行数 {required} 超过调度预留上限 {self._collection_scheduler.capacity}')
        if required > self.max_buffer_steps:
            self._release_merged_memory_pool()
            self.max_buffer_steps = required
        return rows

    def _validate_rollout_commit_headroom(self, steps_per_worker):
        """在 Windows 启动 Worker 前校验提交内存余量，避免原生库断言崩溃"""
        try:
            status = get_windows_commit_status()
        except OSError as error:
            print(f"⚠️ [内存预检] 无法读取 Windows 提交量，继续启动: {error}")
            return
        if status is None:
            return

        required_bytes = estimate_rollout_commit_requirement(
            self.input_specs,
            steps_per_worker=steps_per_worker,
            num_workers=self.num_workers,
            kl_first_pass=getattr(self, 'kl_first_pass', False),
        )
        available_bytes = status["available_bytes"]
        if (
            available_bytes < required_bytes
            and getattr(self, "buffer_allocated", False)
        ):
            print(
                "♻️ [内存预检] Worker 启动余量不足，正在临时释放已完成训练的"
                "上一轮合并池并重新检查"
            )
            self._release_merged_memory_pool()
            status = get_windows_commit_status()
            if status is None:
                return
            available_bytes = status["available_bytes"]
        print(
            "🧮 [内存预检] "
            f"系统提交余量 {available_bytes / 1024**3:.1f} GiB | "
            f"本轮安全需求约 {required_bytes / 1024**3:.1f} GiB"
        )
        if available_bytes < required_bytes:
            raise MemoryError(
                "Windows 提交内存不足，已在启动 Worker 前安全停止："
                f"可用 {available_bytes / 1024**3:.1f} GiB，"
                f"预计至少需要 {required_bytes / 1024**3:.1f} GiB。"
                "请关闭高内存程序、扩大页面文件，或降低 Worker/批量规模。"
            )

    def _restore_training_state(self, checkpoint, model=None):
        """严格恢复优化器、混合精度和训练进度状态"""
        restore_training_optimizer(self.optimizer, model, checkpoint)
        scaler_state = checkpoint['scaler_state_dict']
        if self.scaler.is_enabled():
            if scaler_state:
                self.scaler.load_state_dict(scaler_state)
            else:
                print("ℹ️ 当前启用 CUDA FP16，但检查点没有缩放器状态，将使用全新状态。")
        elif scaler_state:
            print("ℹ️ 当前设备不需要梯度缩放，已忽略检查点中的缩放器状态。")
        self.iteration = int(checkpoint['iteration'])
        self.global_step = int(checkpoint['global_step'])
        self.train_step = int(checkpoint['train_step'])
        print(f"✅ 恢复成功! Iter: {self.iteration} | Train_Step: {self.train_step}")

    def _write_opening_metrics(self, records):
        """按有效终局合并各 Worker 的分组计数，无样本的组只写局数"""
        totals = {'normal': {}, 'no_film': {}, 'oracle': {}}
        for record in records:
            for arm, sources in record.items():
                for source, counts in sources.items():
                    row = totals[arm].setdefault(source, dict(games=0, wins=0, draws=0))
                    for key in row:
                        row[key] += counts[key]
        for arm, label in (('normal', 'Predicted'), ('no_film', 'NoDeckFiLM'), ('oracle', 'Oracle')):
            groups = totals[arm].values()
            count = sum(row['games'] for row in groups)
            self.writer.add_scalar(f'Opponent_Opening/{label}_Games', count, self.iteration)
            if count:
                wins = sum(row['wins'] for row in groups)
                self.writer.add_scalar(f'Opponent_Opening/{label}_WinRate', wins / count, self.iteration)
        payload = json.dumps(totals, sort_keys=True, indent=2)
        self.writer.add_text('Opponent_Style_Details/Opening_Groups', f'```json\n{payload}\n```', self.iteration)

    def _write_windbot_metrics(self, records):
        """按可信完成局记录胜率，异常与截断分开计数"""
        if getattr(self, 'windbot_training', None) is None:
            return
        completed = [row for row in records if row['completed'] and not row['aborted']
                     and row.get('opening_arm') != 'oracle']
        if completed:
            self.writer.add_scalar('League_Opponent/WindBot',
                sum(row['win'] for row in completed) / len(completed), self.iteration)
        windbot_scalars = {
            'Games_Completed': len(completed),
            'Games_Aborted': sum(row['aborted'] for row in records),
            'Games_Truncated': sum(not row['completed'] and not row['aborted'] for row in records),
            'Accepted_Model_Steps': sum(row.get('accepted_steps', 0) for row in records),
            'Bot_Responses': sum(row['responses'] for row in records),
            'Bot_Response_Seconds': sum(row['response_seconds'] for row in records),
        }
        for tag, value in windbot_scalars.items():
            self.writer.add_scalar(f'WindBot_Training/{tag}', value, self.iteration)
        # 镜像与常规池的对局分布不同，分开记录胜负分母与先后手
        for mode, label in (('mirror', 'Mirror'), ('training-pool', 'Pool')):
            selected_mode = [row for row in completed if row.get('deck_mode') == mode]
            prefix = f'WindBot_{label}'
            self.writer.add_scalar(f'{prefix}/Games', len(selected_mode), self.iteration)
            if selected_mode:
                self.writer.add_scalar(f'{prefix}/WinRate',
                    sum(row['win'] for row in selected_mode) / len(selected_mode), self.iteration)
                self.writer.add_scalar(f'{prefix}/DrawRate',
                    sum(row.get('draw', False) for row in selected_mode) / len(selected_mode), self.iteration)
            for first, seat in ((True, 'First'), (False, 'Second')):
                seated = [row for row in selected_mode if row.get('is_first') is first]
                self.writer.add_scalar(f'{prefix}/Games_{seat}', len(seated), self.iteration)
                if seated:
                    self.writer.add_scalar(f'{prefix}/WinRate_{seat}',
                        sum(row['win'] for row in seated) / len(seated), self.iteration)
            for name in sorted({row['executor'] for row in selected_mode}):
                selected = [row for row in selected_mode if row['executor'] == name]
                self.writer.add_scalar(f'WindBot_Executors/{label}/{name}/WinRate',
                    sum(row['win'] for row in selected) / len(selected), self.iteration)
                self.writer.add_scalar(f'WindBot_Executors/{label}/{name}/Games', len(selected), self.iteration)

    def _write_windbot_history(self, records):
        """保留独立外部对手逐局结果，供大盘分区筛选与文件管理"""
        if records:
            # 独立CSV保留真实结果和构筑来源，不将异常或截断当作负场
            fields = ('iteration', 'worker_id', 'deck_mode', 'executor', 'level',
                'model_deck', 'model_pool', 'opponent_deck', 'opponent_deck_sha256',
                'model_seat', 'is_first', 'outcome', 'accepted_steps', 'responses', 'response_seconds')
            rows = []
            for record in records:
                row = {key: record.get(key, '') for key in fields}
                row['iteration'] = self.iteration
                row['outcome'] = ('aborted' if record['aborted'] else
                    'truncated' if not record['completed'] else
                    'win' if record['win'] else 'draw' if record.get('draw') else 'loss')
                rows.append(row)
            os.makedirs('./web_data', exist_ok=True)
            path = os.path.join('./web_data', f'windbot_history_{self.run_id}.csv')
            try:
                pd.DataFrame(rows, columns=fields).to_csv(path, index=False,
                    mode='a', header=not os.path.exists(path), encoding='utf-8')
            except (OSError, ValueError) as error:
                print(f'⚠️ [WebUI] WindBot CSV写入失败: {error}')

    def attach_runtime_monitor(self, monitor):
        """发布实际生效配置，CLI和WebUI启动的训练使用同一状态入口"""
        self.runtime_monitor = monitor
        windbot = self.windbot_training or {}
        opening = getattr(self.agent.net, 'opponent_opening', None)
        self.runtime_config = {
            'model_prefix': self.model_prefix, 'model_id': self.model_id,
            'resume_source': self.resume_source_record,
            'network': {key: self.net_config[key] for key in ('d_model', 'n_heads', 'n_layers')},
            'device': str(self.device), 'workers': self.num_workers,
            'cpu_budget': getattr(self, 'cpu_budget', None),
            'rollout_steps': self.update_timesteps, 'mini_batch_size': self.mini_batch_size,
            'worker_timeout': self.worker_timeout, 'deck_dir': os.path.abspath(self.deck_dir),
            'save_dir': os.path.abspath(self.save_dir),
            'gamma': self.gamma, 'gae_lambda': self.gae_lambda, 'entropy': self.entropy,
            'clip_eps': self.clip_eps, 'ppo_epochs': self.ppo_epochs, 'target_kl': self.target_kl,
            'kl_first_pass': getattr(self, 'kl_first_pass', False),
            'requested_learning_rate': self.lr,
            'optimizer_learning_rates': [float(group['lr']) for group in self.optimizer.param_groups],
            'onnx': self.use_onnx, 'compile': self.enable_compile,
            'opponent_style_film': self.opponent_style_film,
            'opponent_style_film_strength': opening.SCALE * opening.enabled.item() if opening is not None else 0.0,
            'inference_cuda_graph': self.inference_cuda_graph, 'inference_transport': self.inference_transport,
            'allocation_mode': self.collection_allocation, 'league_weights': dict(self.league_weights),
            'sample_quota_supported': True,
            'windbot_enabled': self.windbot_training is not None,
            'windbot_mirror_probability': windbot.get('mirror_probability', 1.0),
            'windbot_executors': [entry['executor'] for entry in windbot.get('training', [])],
        }
        self._publish_runtime(force=True, phase='ready', config=self.runtime_config,
                              iteration=self.iteration, last_completed_iteration=self.iteration,
                              collection=None, ppo=None)
        self.writer.add_text('Configuration/Runtime', json.dumps(self.runtime_config, ensure_ascii=False), self.iteration)

    def _publish_runtime(self, *, force=False, **values):
        """只发布已有CPU计数，不查询CUDA或读取模型文件"""
        monitor = getattr(self, 'runtime_monitor', None)
        if monitor is not None:
            monitor.publish_runtime(force=force, **values)

    def _apply_runtime_updates(self):
        """冻结本轮配置后再启动Worker，请求不改变正在采集的对局"""
        monitor = getattr(self, 'runtime_monitor', None)
        if monitor is None:
            return
        for result in monitor.take_runtime_updates(self.runtime_config, self.iteration):
            changes = result['changes']
            if 'allocation_mode' in changes:
                self.collection_allocation = changes['allocation_mode']
            if 'league_weights' in changes:
                self.league_weights = dict(changes['league_weights'])
                if self.windbot_training is not None:
                    self.windbot_training['rate'] = self.league_weights['windbot']
            if 'windbot_mirror_probability' in changes:
                probability = changes['windbot_mirror_probability']
                self.windbot_training.update(mirror_probability=probability,
                    deck_mode='mirror' if probability == 1 else 'training-pool' if probability == 0 else 'mixed')
            self.runtime_config_history.append(dict(result, run_id=self.run_id))
            self.writer.add_text('Configuration/Runtime_Update', json.dumps(result, ensure_ascii=False), self.iteration)
            print(f"⚙️ [动态采集配置] 第 {self.iteration} 轮起生效: {json.dumps(changes, ensure_ascii=False)}")

    def _publish_collection_progress(self, active_workers=(), *, force=False):
        """共享计数最多五秒读取一次，独立于中央推理请求与文件合并"""
        now = time.monotonic()
        if not force and now - self._collection_publish_time < 5.0:
            return
        self._collection_publish_time = now
        self.collection_summary = summarize_collection_slots(
            self.collection_slots, self._collection_snapshots, active_workers,
            now=now, ended_at=self._collection_ended_at)
        self.collection_summary.update(assigned_workers=self._collection_assigned,
                                       active_workers=len(active_workers),
                                       forced_rule_worker=self._collection_forced_rule_worker)
        scheduler = getattr(self, '_collection_scheduler', None)
        if scheduler is not None:
            self.collection_summary['quota'] = scheduler.summary()
        self._publish_runtime(force=force, collection=self.collection_summary)

    def _finish_collection_metrics(self, counts, total_steps):
        """最终样本数只以成功合并行数为准，未接收文件的成本仍计入占用"""
        self._publish_collection_progress(force=True)
        summary = self.collection_summary
        summary.update(sample_stage='merged', accepted_steps=int(total_steps),
                       unattributed_steps=max(0, int(total_steps) - sum(counts.values())))
        for source, row in summary['sources'].items():
            row['accepted_steps'] = counts[source]
            row['sample_fraction'] = counts[source] / max(1, total_steps)
            row['steps_per_worker_second'] = counts[source] / max(1e-6, row['worker_seconds'])
            active = row['active_worker_seconds']
            row['steps_per_active_worker_second'] = counts[source] / active if active > 0 else None
            for tag, value in {
                'Accepted_Steps': counts[source], 'Sample_Fraction': row['sample_fraction'],
                'Worker_Seconds': row['worker_seconds'],
                'Steps_Per_Worker_Second': row['steps_per_worker_second'],
                'Aborted_Games': row['aborted_games'], 'Assigned_Workers': self._collection_assigned[source],
            }.items():
                self.writer.add_scalar(f'Collection/{source}/{tag}', value, self.iteration)
            if 'quota' in summary:
                quota = summary['quota']
                for tag, value in {
                    'Target_Steps': quota['target_steps'][source],
                    'Shortfall_Steps': max(0, quota['target_steps'][source] - counts[source]),
                    'Participating_Workers': quota['participating_workers'][source],
                }.items():
                    self.writer.add_scalar(f'Collection/{source}/{tag}', value, self.iteration)
        self._publish_runtime(force=True, collection=summary)

    def _record_worker_startup(self, launches):
        """启动里程碑均从发起该进程算起，未领到任务的进程保留空值"""
        rows = []
        for i, (start, returned) in enumerate(launches):
            entered, ready, requested = self.collection_slots[i][-3:]
            rows.append(dict(worker=i, start_call=returned - start,
                             entry=entered - start if entered else None,
                             environment_ready=ready - start if ready else None,
                             first_request=requested - start if requested else None))
        self.worker_startup_profile = rows
        ready = [r['environment_ready'] for r in rows if r['environment_ready'] is not None]
        if ready:
            print(f"⏱️ [Worker 启动] 发起全部进程 {self.collection_phase_seconds['worker_startup']:.2f}s | "
                  f"环境就绪 {len(ready)}/{len(rows)} | 从各自发起到就绪 中位 {np.median(ready):.2f}s "
                  f"最慢 {max(ready):.2f}s")

    def _worker_profile(self, started_at, launched):
        """按本轮采集起点对齐各进程的末次样本提交，等待和写盘时长单独记录"""
        rows = [dict(worker=i, **read_worker_profile(self.collection_slots[i], started_at))
                for i in range(launched)]
        last = [row.get('last_commit_seconds', {}) for row in rows]
        by_source = {source: max((r[source] for r in last if r.get(source) is not None), default=None)
                     for source in COLLECTION_SOURCES}
        finishes = sorted(max(t for t in r.values() if t is not None)
                          for r in last if any(t is not None for t in r.values()))
        return dict(workers=rows, complete_profiles=sum(bool(row.get('profile_complete')) for row in rows),
                    source_last_commit_seconds=by_source,
                    last_worker_commit_gap_seconds=finishes[-1] - finishes[-2] if len(finishes) >= 2 else None)

    def _service_collection_tasks(self, connections, pending, active_workers, config_for_source, *, deadline=math.inf):
        """父进程串行处理整局任务，避免可被终止的Worker持有共享调度锁"""
        scheduler = self._collection_scheduler
        for worker_id, connection in list(connections.items()):
            disconnected = False
            try:
                while connection.poll():
                    message = connection.recv()
                    scheduler.report(worker_id, message)
                    if message['kind'] == 'ready':
                        pending.add(worker_id)
                    else:
                        pending.discard(worker_id)
            except (EOFError, OSError):
                disconnected = True
            if disconnected or worker_id not in active_workers:
                token = getattr(self, '_collection_token', None)
                saved = saved_collection_counts(self.iteration, worker_id, token) if token else None
                scheduler.worker_exited(worker_id, saved)
                pending.discard(worker_id)
                connection.close()
                del connections[worker_id]
        # 来源和容量都由全局配额决定，席位偏好只影响有任务时的选择
        waiting_for_progress = False
        for worker_id in sorted(pending):
            accepting = time.monotonic() < deadline
            if accepting and waiting_for_progress and worker_id not in scheduler.inflight:
                continue
            source = scheduler.claim(worker_id) if accepting else None
            if accepting and source is None and not scheduler.stopped:
                # 保留等待者，下一次收完报告后重算，超时仍逐一通知退出
                waiting_for_progress = True
                continue
            try:
                connections[worker_id].send(config_for_source(worker_id, source) if source else None)
            except (EOFError, OSError):
                token = getattr(self, '_collection_token', None)
                saved = saved_collection_counts(self.iteration, worker_id, token) if token else None
                scheduler.worker_exited(worker_id, saved)
                connections[worker_id].close()
                del connections[worker_id]
            pending.discard(worker_id)

    def collect_rollouts(self):
        if self.shared_buffers:
            check_rollout_space(self.shared_buffers[0], self.update_timesteps)
        self.opponent_deck_catalog = OpponentDeckCatalog()
        graph_runner = getattr(self, 'inference_graph', None)
        diagnostics = getattr(self, 'inference_diagnostics', None)
        self.worker_backend_profile = None
        self.collection_cuda_memory = None
        if diagnostics is not None:
            diagnostics.start(self.iteration)
            if self.device.type == 'cuda':
                try:
                    torch.cuda.reset_peak_memory_stats(self.device)
                    self.collection_cuda_memory = {}
                except RuntimeError as exc:
                    print(f'⚠️ [采集诊断] 本轮无法重置显存峰值 {exc}')
        print(f"📥 [Iter {self.iteration}] 唤醒 {self.num_workers} 个工人 | 目标: {self.update_timesteps} 步")
        t0 = time.monotonic()
        self.collection_phase_seconds = {'elapsed_clock': 'monotonic'}

        # --- 联盟训练对手选择逻辑 ---
        # 只发现同一 UUID 的历史存档，禁止同前缀异模型混入联盟池
        historical_records = discover_checkpoint_artifacts(
            self.save_dir,
            model_id=self.model_id,
        )
        historical_by_path = {
            os.path.abspath(record['checkpoint_path']): record
            for record in historical_records
            if record['iteration'] < self.iteration
        }
        if (
            self.resume_source_record is not None
            and self.resume_source_record['iteration'] < self.iteration
        ):
            historical_by_path.setdefault(
                self.resume_source_record['checkpoint_path'],
                self.resume_source_record,
            )
        historical_models = list(historical_by_path)
        
        worker_opp_configs = []
        windbot_config = getattr(self, 'windbot_training', None)
        # 本轮名单和卡组只在主进程写入一次，任务管道仅传各自的进程登记路径
        windbot_snapshot = None
        if windbot_config is not None:
            payload = json.dumps(windbot_config, ensure_ascii=False).encode('utf-8')
            windbot_snapshot = mp.RawArray('B', len(payload))
            memoryview(windbot_snapshot).cast('B')[:] = payload
        weights = getattr(self, 'league_weights', None) or resolve_league_weights(
            windbot_enabled=windbot_config is not None, legacy_windbot_rate=(windbot_config or {}).get('rate'))
        quota_mode = getattr(self, 'collection_allocation', 'worker_probability') == 'sample_quota'
        if graph_runner is not None:
            with getattr(self, 'inference_lock', None) or nullcontext():
                self.agent.net.eval()
                graph_runner.prepare(self.agent.net)
                graph_runner.begin_collection((self.num_workers, self.update_timesteps, quota_mode,
                    tuple(sorted(weights.items())), bool(historical_models),
                    (windbot_config or {}).get('mirror_probability')))
        self._collection_scheduler = None
        # 两种模式都只合并本次启动的轨迹，避免同轮接续时读到上次残留
        collection_token = f'{os.getpid()}_{time.time_ns()}'
        self._collection_token = collection_token
        connections, pending = {}, set()
        registries = []
        forced_rule_worker = None
        required_capacity = self.update_timesteps + max(self.num_workers * 1000, 2 * MAX_EPISODE_STEPS if quota_mode else 0)
        if getattr(self, 'max_buffer_steps', required_capacity) != required_capacity:
            self._release_merged_memory_pool()
        self.max_buffer_steps = required_capacity
        if quota_mode:
            # 每个在途对局都按单局上限预留，实际合并池仍按常规容量复用
            reservation_capacity = self.update_timesteps + max(2, self.num_workers) * MAX_EPISODE_STEPS
            self._collection_scheduler = SampleQuotaScheduler(self.update_timesteps, weights,
                has_history=bool(historical_models), max_episode_steps=MAX_EPISODE_STEPS,
                capacity=reservation_capacity, estimates=self.collection_rate_estimates)
            history_paths = [random.choice(historical_models) if historical_models else None for _ in range(self.num_workers)]
            registries = [os.path.abspath(os.path.join('system_logs', 'windbot', 'processes',
                f'{self.run_id}_{collection_token}_{i}.json')) for i in range(self.num_workers)] if windbot_config else []

            def config_for_source(worker_id, source):
                if source == 'hist':
                    return {'mode': 'ai', 'type': 'hist', 'path': history_paths[worker_id], 'model_id': self.model_id}
                if source == 'windbot':
                    return {'mode': 'external', 'type': 'windbot', 'path': None,
                            'windbot': {'process_registry': registries[worker_id]}}
                return {'mode': 'rule' if source == 'rule' else 'ai', 'type': source or 'self',
                        'path': None, '_quota_idle': source is None}

            for i in range(self.num_workers):
                worker_opp_configs.append(config_for_source(i, self._collection_scheduler.claim(i)))
            print(f'⚖️ [样本配额] {self._collection_scheduler.targets} | 整局边界调度，允许完整对局超额')
        else:
            for i in range(self.num_workers):
                config = select_league_opponent_config(random.random(), historical_models, self.model_id, weights)
                if config['type'] == 'windbot':
                    registry = os.path.abspath(os.path.join('system_logs', 'windbot', 'processes',
                        f'{self.run_id}_{self.iteration}_{i}_{time.time_ns()}.json'))
                    config['windbot'] = {'process_registry': registry}
                worker_opp_configs.append(config)

            # 混合模式优先由普通AI补Rule局，100%外部对手模式不再插入其他对手
            forced_rule_worker = (None if weights['windbot'] == 1.0 else
                                 ensure_rule_opponent_coverage(worker_opp_configs, self.iteration))
            if forced_rule_worker is not None:
                print(
                    f"🎯 [Iter {self.iteration}] 本轮未抽中 Rule Worker，"
                    f"Worker {forced_rule_worker} 将先完成 1 局 Rule 对局后恢复原对手。"
                )

            registries = [config['windbot']['process_registry'] for config in worker_opp_configs if config['type'] == 'windbot']

        steps_per_worker = max(200, self.update_timesteps // self.num_workers)
        self.collection_slots = [mp.RawArray('d', COLLECTION_SLOT_SIZE) for _ in range(self.num_workers)]
        self._collection_snapshots = {}
        self._collection_ended_at = {}
        self._collection_publish_time = 0.0
        self._collection_forced_rule_worker = forced_rule_worker
        self._collection_assigned = {source: sum(c['type'] == source and not c.get('_quota_idle') for c in worker_opp_configs)
                                    for source in COLLECTION_SOURCES}
        self._publish_collection_progress(force=True)
        self._report_memory_status("Worker 启动前")
        self._validate_rollout_commit_headroom(steps_per_worker)
        phase_start = time.monotonic()
        self.collection_phase_seconds['setup'] = phase_start - t0

        # 第一批已就绪的进程可以立即采集，最后一次启动返回后统一发布截止时间
        collection_deadline = mp.RawValue('d', math.inf)
        processes = []
        write_failures = set()
        launches = []
        start_wait = None
        self._collection_live_limit = self.num_workers
        self.worker_startup_profile = []
        server = getattr(self, 'infer_thread', None)

        def service_workers():
            if server is not None and not server.is_alive():
                raise RuntimeError('中央推理线程异常退出，已停止本轮采集')
            active = set()
            for i, proc in enumerate(processes):
                if i in self._collection_ended_at:
                    continue
                if proc.is_alive():
                    active.add(i)
                else:
                    self._collection_ended_at[i] = time.monotonic()
                    if proc.exitcode == ROLLOUT_WRITE_FAILED:
                        write_failures.add(i)
            if not write_failures:
                if quota_mode:
                    self._service_collection_tasks(connections, pending, active, config_for_source,
                                                   deadline=collection_deadline.value)
                self._publish_collection_progress(active)
            return active

        quota_dir = getattr(self, '_cpu_quota_dir', None)
        periods = _cpu_periods(quota_dir)
        self.cpu_period_delta = None
        self._configure_cpu_threads(for_policy_update=False)
        try:
            last_service = time.monotonic()
            for i in range(self.num_workers):
                if server is not None and not server.is_alive():
                    raise RuntimeError('中央推理线程异常退出，已停止启动 Worker')
                child = None
                if quota_mode:
                    connections[i], child = mp.Pipe()
                launched_at = time.monotonic()
                # 保留真实编号供中央服务路由，每个子进程只接收自己的共享槽
                p = mp.Process(target=worker_process, args=(
                    # 当前模型只在中央运行，历史对手从自己的检查点读取网络配置
                    i, self.iteration, None, self.deck_dir, steps_per_worker,
                    self.zmq_port, worker_opp_configs[i], self.worker_timeout, self.gamma,
                    self.gae_lambda, self.worker_cpu_threads, {i: self.shared_buffers[i]},
                    {i: self.shared_outputs[i]}, None, self.use_onnx,
                    {i: self.shared_logits[i]}, {i: self.shared_response_ids[i]}, self.protocol_audit,
                    diagnostics is not None,
                    self.collection_slots[i], launched_at,
                    child, collection_token, collection_deadline,
                    getattr(self, 'kl_first_pass', False),
                    windbot_snapshot if quota_mode or worker_opp_configs[i]['type'] == 'windbot' else None,
                ))
                p.daemon = True
                try:
                    _start_rollout_process(p, self.worker_cpu_threads)
                    processes.append(p)
                    launches.append((launched_at, time.monotonic()))
                finally:
                    if child is not None:
                        child.close()
                # 边发起进程边响应换局，启动很快时避免逐次扫描所有进程
                if i + 1 < self.num_workers and time.monotonic() - last_service >= 0.05:
                    service_workers()
                    if write_failures:
                        break
                    last_service = time.monotonic()

            start_wait = time.monotonic()
            hard_deadline = start_wait + self.worker_timeout
            collection_deadline.value = hard_deadline - ROLLOUT_DRAIN_SECONDS
            self.collection_phase_seconds['worker_startup'] = start_wait - phase_start
            while not write_failures and time.monotonic() < hard_deadline:
                active = service_workers()
                if write_failures or not active:
                    break
                # 配额模式下空闲进程仍存活，但领到下一局之前不会发起推理
                self._collection_live_limit = (max(1, len(self._collection_scheduler.inflight))
                                               if quota_mode else len(active))
                _wait_for_workers(processes, connections, active, hard_deadline - time.monotonic())
        finally:
            reap_start = time.monotonic()
            self.collection_phase_seconds['worker_wait'] = reap_start - (start_wait or reap_start)
            self._collection_live_limit = self.num_workers
            try:
                survivors = _reap_workers(processes, self._collection_ended_at, write_failures)
            finally:
                self._configure_cpu_threads(for_policy_update=True)
            if periods is not None:
                after = _cpu_periods(quota_dir)
                if after and after[0] >= periods[0] and after[1] >= periods[1]:
                    total, throttled = after[0] - periods[0], after[1] - periods[1]
                    self.cpu_period_delta = dict(periods=total, throttled=throttled)
                    print(f'🧮 [CPU 配额组] 采集期间触发限流的周期 {throttled}/{total}')
            # 终止中的管道可能只写了一部分，最终以原子发布的轨迹文件核对未结算任务
            if quota_mode:
                for i, connection in connections.items():
                    connection.close()
                    self._collection_scheduler.worker_exited(i, saved_collection_counts(self.iteration, i, collection_token))
                self.collection_rate_estimates = self._collection_scheduler.estimates
            for registry in registries:
                from integrations.windbot.training import reap_worker_bot
                try:
                    reap_worker_bot(registry)
                except Exception as error:
                    print(f'⚠️ [Trainer] WindBot进程登记回收失败: {error}')
            if survivors:
                raise RuntimeError(f'Worker {survivors} 仍未退出，停止训练以避免合并未完成的轨迹')
            phase_start = time.monotonic()
            self.collection_phase_seconds['worker_reap'] = phase_start - reap_start
        self._record_worker_startup(launches)
        if diagnostics is not None:
            try:
                self.worker_backend_profile = self._worker_profile(t0, len(launches))
                if self.collection_cuda_memory is not None:
                    self.collection_cuda_memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
                                                       peak_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
            except (IndexError, ValueError, RuntimeError) as exc:
                print(f'⚠️ [采集诊断] 本轮部分统计不可用 {exc}')
        self._publish_runtime(force=True, phase='merging')
        self._publish_collection_progress(force=True)
        accepted_counts = dict.fromkeys(COLLECTION_SOURCES, 0)
        
        prefix = f'tmp_rollout_iter_{self.iteration}_worker_*_batch_{collection_token}_*'
        for path in glob.glob(prefix + '.pt.tmp'):
            _remove_rollout(path)

        # =========================================================================
        # [内存安全回收] 强制等待系统回收 Worker 进程的内存
        # =========================================================================
        gc.collect()
        self._report_memory_status("Worker 回收后")
        
        # 检查系统可用内存，如果过低则等待更长时间
        try:
            mem = psutil.virtual_memory()
            available_gb = mem.available / (1024**3)
            if available_gb < 1.0:  # 如果可用内存小于 1GB
                print(f"⚠️ [内存警告] 系统可用内存较低 ({available_gb:.1f}GB)，等待内存回收...")
                time.sleep(5.0)  # 额外等待 5 秒
                gc.collect()
                # 再次检查
                mem = psutil.virtual_memory()
                available_gb = mem.available / (1024**3)
                if available_gb < 1.0:
                    print(f"🚨 [内存危机] 可用内存仍然不足 ({available_gb:.1f}GB)，建议减少 Worker 数量或增加系统内存！")
        except Exception as mem_check_err:
            print(f"⚠️ 内存检查失败: {mem_check_err}")

        # 3. 直接去硬盘收割
        file_list = sorted(glob.glob(prefix + '.pt'))
        if not quota_mode:
            # 概率模式继续按 Worker 编号合并，避免字符串排序改变样本顺序
            file_list.sort(key=lambda path: int(path.split('_worker_', 1)[1].split('_', 1)[0]))

        if write_failures:
            for path in file_list:
                _remove_rollout(path)
            raise RuntimeError(
                f'第 {self.iteration} 轮 Worker {sorted(write_failures)} 保存轨迹失败，已停止训练，'
                f'本轮未更新或存档。请检查 {os.getcwd()} 的磁盘空间、写权限及 Worker 日志')
        if not file_list:
            self._finish_collection_metrics(accepted_counts, 0)
            self.collection_phase_seconds['merge'] = time.monotonic() - phase_start
            print("❌ 所有 Worker 均未能产出数据！")
            return None
        
        if quota_mode:
            try:
                quota_rows = self._prepare_quota_merge(file_list)
            except ValueError as error:
                for path in file_list:
                    _remove_rollout(path)
                raise RuntimeError(f'第 {self.iteration} 轮轨迹计数异常，本轮未更新或存档，{error}') from error

        print(f"⚡ 正在合并 {len(file_list)} 个数据块...")
        # 每轮重新建立小型画像目录，索引只在本轮 PPO 轨迹内有效
        self.deck_profile_catalog = DeckProfileCatalog()
        
        total_rewards = []
        total_lens = []
        episode_sums = dict(reward_sum=0.0, reward_count=0, length_sum=0.0, length_count=0)

        ## 统计先后手胜率的全局计数器
        t_stats = {k: 0 for k in [
            'oracle_games',
            'wins_all_first', 'games_all_first', 'wins_all_second', 'games_all_second',
            'wins_self_first', 'games_self_first', 'wins_self_second', 'games_self_second',
            'wins_hist', 'games_hist', 'wins_rule', 'games_rule','deadlocks', 'timeouts', 'draws',
            'truncated_step_limit', 'truncated_worker_budget',
        ]}

        t_deck_stats = {}
        all_match_records = []
        windbot_records = []
        opening_records = []

        cursor = 0

        collect_logits = getattr(self, 'kl_first_pass', False)
        # 逐文件加载并直接注入预分配的静态内存池，避免一次性加载全部数据导致内存暴涨
        for i, f in enumerate(file_list):
            data = None
            try:
                # 1. 仅将当前 1 个 Worker 的数据加载到物理内存
                data = torch.load(f, map_location='cpu', weights_only=True)
                windbot_records.extend(data.get('windbot_records', []))
                s = data['action'].shape[0]
                if quota_mode and s != quota_rows[f]:
                    raise ValueError(f'轨迹实际行数 {s} 与发布行数 {quota_rows[f]} 不一致')
                if s == 0:
                    continue
                profile_remap = self.deck_profile_catalog.merge_bundle(
                    data['deck_profiles']
                )
                local_profile_indices = data['deck_profile_index'].long().reshape(-1)
                if local_profile_indices.numel() != s:
                    raise ValueError(
                        "deck_profile_index length does not match rollout steps"
                    )
                if (
                    local_profile_indices.numel() > 0
                    and (
                        int(local_profile_indices.min()) < 0
                        or int(local_profile_indices.max()) >= profile_remap.numel()
                    )
                ):
                    raise ValueError("Worker deck profile index is out of range")
                global_profile_indices = profile_remap[local_profile_indices]

                # 2. 提取并累加统计信息
                r = data.get('avg_rew', np.array([0.0]))[0]
                l = data.get('avg_len', np.array([0.0]))[0]
                if r != 0: total_rewards.append(r)
                if l != 0: total_lens.append(l)
                
                # 极速自动累加所有字段
                for k in t_stats.keys():
                    t_stats[k] += data.get(f'stats_{k}', np.array([0]))[0]
                if 'opponent_opening_stats' in data:
                    opening_records.append(data['opponent_opening_stats'])

                # 提取卡组雷达数据并聚合
                for record in data.get('deck_records', []):
                    if record.get('opponent_type') == 'windbot' or str(record.get('env', '')).startswith('windbot:'):
                        continue
                    record['iteration'] = self.iteration
                    all_match_records.append(record) # 需要在读取 file_list 前声明 all_match_records = []
                    dk = record['my_deck']
                    if dk not in t_deck_stats:
                        t_deck_stats[dk] = {'g_1st':0, 'w_1st':0, 'g_2nd':0, 'w_2nd':0}

                    if record['is_first']:
                        t_deck_stats[dk]['g_1st'] += 1
                        if record['is_win']: t_deck_stats[dk]['w_1st'] += 1
                    else:
                        t_deck_stats[dk]['g_2nd'] += 1
                        if record['is_win']: t_deck_stats[dk]['w_2nd'] += 1

                # 3. 如果是第一个文件，初始化静态内存池
                if not self.buffer_allocated:
                    print(f"📦 [内存管理] 首次初始化主进程静态内存池 (容量: {self.max_buffer_steps} 步)...")
                    self.merged_memory = {'obs': {}, 'aux': {}}
                    self.merged_memory['action'] = torch.empty(self.max_buffer_steps, dtype=data['action'].dtype)
                    self.merged_memory['log_prob'] = torch.empty(self.max_buffer_steps, dtype=data['log_prob'].dtype)
                    self.merged_memory['return'] = torch.empty(self.max_buffer_steps, dtype=data['return'].dtype)
                    self.merged_memory['advantage'] = torch.empty(self.max_buffer_steps, dtype=data['advantage'].dtype)
                    self.merged_memory['deck_profile_index'] = torch.empty(
                        self.max_buffer_steps,
                        dtype=torch.int32,
                    )
                    
                    for k, v in data['obs'].items():
                        shape = list(v.shape)
                        shape[0] = self.max_buffer_steps
                        self.merged_memory['obs'][k] = torch.empty(*shape, dtype=v.dtype)
                    for k, v in data['aux'].items():
                        shape = list(v.shape)
                        shape[0] = self.max_buffer_steps
                        self.merged_memory['aux'][k] = torch.empty(*shape, dtype=v.dtype)
                        
                    self.buffer_allocated = True

                # 4. 防御性截断，防止溢出缓冲池
                if cursor + s > self.max_buffer_steps:
                    print(f"⚠️ 警告: 采集步数({cursor+s})超过缓冲容量({self.max_buffer_steps})，自动截断！")
                    s = self.max_buffer_steps - cursor
                    if s <= 0: 
                        for remaining in file_list[i + 1:]:
                            _remove_rollout(remaining)
                        break

                # 5. 零拷贝游标注入
                self.merged_memory['action'][cursor:cursor+s] = data['action'][:s]
                self.merged_memory['log_prob'][cursor:cursor+s] = data['log_prob'][:s]
                if collect_logits:
                    # 任一块缺少同一行的采集分数，整轮退回原判据，避免读到上轮残留
                    scores = data.get('old_logits')
                    width = data['obs']['act_mask'].shape[-1]
                    if scores is None or scores.shape != (len(data['action']), width):
                        self.merged_memory.pop('old_logits', None)
                        collect_logits = False
                    else:
                        if 'old_logits' not in self.merged_memory:
                            self.merged_memory['old_logits'] = torch.empty(
                                (self.max_buffer_steps, width), dtype=torch.float32
                            )
                        self.merged_memory['old_logits'][cursor:cursor+s].copy_(scores[:s])
                    del scores
                self.merged_memory['return'][cursor:cursor+s] = data['return'][:s]
                self.merged_memory['advantage'][cursor:cursor+s] = data['advantage'][:s]
                self.merged_memory['deck_profile_index'][cursor:cursor+s] = (
                    global_profile_indices[:s]
                )
                
                for k in self.merged_memory['obs'].keys():
                    self.merged_memory['obs'][k][cursor:cursor+s] = data['obs'][k][:s]
                if set(data['aux']) != set(self.merged_memory['aux']):
                    raise ValueError("Worker auxiliary target fields do not match")
                for k in self.merged_memory['aux'].keys():
                    self.merged_memory['aux'][k][cursor:cursor+s] = data['aux'][k][:s]
                    
                # 监督按实际接纳的行映射到全局，缺损的附加标签不丢弃有效 PPO 样本
                try:
                    self.opponent_deck_catalog.merge_bundle(
                        data.get('opponent_decks'), row_offset=cursor, accepted_steps=s,
                        source_steps=data['action'].shape[0])
                except (ValueError, TypeError) as error:
                    print(f'⚠️ {os.path.basename(f)} 的对手构筑标签无效，已跳过该块监督：{error}')
                cursor += s
                for key in episode_sums:
                    episode_sums[key] += data.get(key, 0)
                try:
                    source_counts = accepted_source_steps(data.get('collection_sources', {}), s)
                    for source, count in source_counts.items():
                        accepted_counts[source] += count
                except (ValueError, TypeError) as error:
                    print(f'⚠️ 采集来源统计无法归类，已保留有效训练样本: {error}')

            except Exception as error:
                for remaining in file_list[i + 1:]:
                    _remove_rollout(remaining)
                raise RuntimeError(
                    f'第 {self.iteration} 轮轨迹 {f} 读取或合并失败，本轮未更新或存档，{error}'
                ) from error
            finally:
                # 张量随当前块引用释放，避免逐块扫描整个 Python 堆
                del data
                _remove_rollout(f)

        self._write_windbot_metrics(windbot_records)
        self._write_windbot_history([r for r in windbot_records if r.get('opening_arm') != 'oracle'])
        if opening_records:
            self._write_opening_metrics(opening_records)
        self.collection_phase_seconds['merge'] = time.monotonic() - phase_start
        self._finish_collection_metrics(accepted_counts, cursor)
        if cursor == 0:
            print('❌ 本轮没有可提交的模型动作，已保留外部对手诊断统计，不执行PPO更新')
            return None
        t_cost = time.monotonic() - t0
        avg_rew = np.mean(total_rewards) if total_rewards else 0.0
        avg_len = np.mean(total_lens) if total_lens else 0.0
        if episode_sums['reward_count']:
            avg_rew = episode_sums['reward_sum'] / episode_sums['reward_count']
        if episode_sums['length_count']:
            avg_len = episode_sums['length_sum'] / episode_sums['length_count']
        print(f"✅ 采集完成! 耗时: {t_cost:.1f}s | 样本: {cursor} | Avg Reward: {avg_rew:.2f}")
        if t_stats['timeouts']:
            print(f"⏳ 截断对局: 步数上限 {t_stats['truncated_step_limit']} | "
                  f"Worker预算 {t_stats['truncated_worker_budget']} | 每局仅计一次")
        
        # 真值局剔除后可能只剩空组，跳过该组避免写入虚假的零胜率
        all_games = t_stats['games_all_first'] + t_stats['games_all_second']
        if all_games:
            wins = t_stats['wins_all_first'] + t_stats['wins_all_second']
            self.writer.add_scalar("League_Overall/WinRate_Total", wins / all_games, self.iteration)
        if t_stats['games_all_first']:
            self.writer.add_scalar("League_Overall/WinRate_First", t_stats['wins_all_first'] / t_stats['games_all_first'], self.iteration)
        if t_stats['games_all_second']:
            self.writer.add_scalar("League_Overall/WinRate_Second", t_stats['wins_all_second'] / t_stats['games_all_second'], self.iteration)

        self_games = t_stats['games_self_first'] + t_stats['games_self_second']
        if self_games:
            wins = t_stats['wins_self_first'] + t_stats['wins_self_second']
            self.writer.add_scalar("League_Self/WinRate_Total", wins / self_games, self.iteration)
        if t_stats['games_self_first']:
            self.writer.add_scalar("League_Self/WinRate_First", t_stats['wins_self_first'] / t_stats['games_self_first'], self.iteration)
        if t_stats['games_self_second']:
            self.writer.add_scalar("League_Self/WinRate_Second", t_stats['wins_self_second'] / t_stats['games_self_second'], self.iteration)

        if t_stats['games_hist']:
            self.writer.add_scalar("League_Opponent/Historical_AI", t_stats['wins_hist'] / t_stats['games_hist'], self.iteration)
        if t_stats['games_rule']:
            self.writer.add_scalar("League_Opponent/RuleBot", t_stats['wins_rule'] / t_stats['games_rule'], self.iteration)
        
        # 新增：废局率雷达 (占总对局的百分比)
        total_games = max(1, all_games + t_stats['oracle_games'])
        self.writer.add_scalar("Rollout/Deadlock_Rate", t_stats['deadlocks'] / total_games, self.iteration)
        self.writer.add_scalar("Rollout/Timeout_Rate", t_stats['timeouts'] / total_games, self.iteration)
        self.writer.add_scalar("Rollout/Draw_Rate", t_stats['draws'] / total_games, self.iteration)

        # 卡组专属雷达面板 (Deck_WinRate)
        for key, ds in t_deck_stats.items():
            g_total = ds['g_1st'] + ds['g_2nd']
            w_total = ds['w_1st'] + ds['w_2nd']
            
            # TensorBoard 会自动根据 key 的斜杠 "/" 创建子文件夹
            if g_total > 0:
              self.writer.add_scalar(f"Deck_WinRates/{key}_Total", w_total / g_total, self.iteration)
            if ds['g_1st'] > 0:
                self.writer.add_scalar(f"Deck_WinRates/{key}_First", ds['w_1st'] / ds['g_1st'], self.iteration)
            if ds['g_2nd'] > 0:
                self.writer.add_scalar(f"Deck_WinRates/{key}_Second", ds['w_2nd'] / ds['g_2nd'], self.iteration)

        self.writer.add_scalar('Rollout/Average_Reward', avg_rew, self.iteration)
        self.writer.add_scalar('Rollout/Average_Length', avg_len, self.iteration)

        # 原始标签审计与辅助头训练指标分开记录，便于判断缺失率和学习质量
        auxiliary_audit = summarize_auxiliary_targets({
            key: value[:cursor]
            for key, value in self.merged_memory['aux'].items()
        })
        for key, value in auxiliary_audit.items():
            if key == 'step_count':
                continue
            self.writer.add_scalar(
                f"Auxiliary_Targets/{key}",
                value,
                self.iteration,
            )

        # WebUI 数据脱水：将本轮卡组胜率抛出给前端，零性能损耗
        if all_match_records:
            web_data_dir = "./web_data"
            os.makedirs(web_data_dir, exist_ok=True)
            csv_filename = f"match_history_{self.run_id}.csv"
            csv_path = os.path.join(web_data_dir, csv_filename)
            
            df_new = pd.DataFrame(all_match_records)
            try:
                if not os.path.exists(csv_path):
                    df_new.to_csv(csv_path, index=False, mode='w', encoding='utf-8')
                else:
                    # 接续旧运行时保留其列序，避免新增来源字段破坏已有CSV
                    columns = pd.read_csv(csv_path, nrows=0).columns
                    df_new.reindex(columns=columns).to_csv(csv_path, index=False, mode='a', header=False, encoding='utf-8')
            except Exception as e:
                print(f"⚠️ [WebUI] CSV 数据库写入冲突: {e}")

        self._report_memory_status("轨迹合并后")

        return cursor # 核心改动：不再返回内存大字典，而是返回有效步数

    def inference_server(
        self,
        shared_buffers,
        shared_outputs,
        stop_event,
        zmq_port,
        shared_logits=None,
        shared_response_ids=None,
    ):
        """批量执行中心推理，并用请求号保护共享输出不被旧请求冒用"""
        ready = getattr(self, '_inference_ready', None)
        context = socket = None
        try:
            # 推理线程独立设置并行度，主线程修改不会可靠地传递给已有线程
            if getattr(self, 'cpu_budget', None):
                self._configure_cpu_threads(for_policy_update=False)
            context = zmq.Context()
            socket = context.socket(zmq.ROUTER)
            socket.setsockopt(zmq.ROUTER_HANDOVER, 1)
            socket.setsockopt(zmq.SNDHWM, 100)
            socket.setsockopt(zmq.RCVHWM, 100)
            socket.bind(f"{ZMQ_ADDR}{zmq_port}")

            poller = zmq.Poller()
            poller.register(socket, zmq.POLLIN)

            self.agent.net.eval()
            graph_runner = getattr(self, 'inference_graph', None)
            if graph_runner is not None:
                graph_runner.prepare(self.agent.net)
            # 只绑定本服务的 CPU 共享区，输出前三项之外的开局回复区保持独立
            result_slots = [slot[:3].numpy() for slot in shared_outputs]
            logit_slots = [slot.numpy() for slot in shared_logits] if shared_logits is not None else None
            field_rows = None
            last_completed_request_ids = [-1] * self.num_workers
            diagnostics = getattr(self, 'inference_diagnostics', None)
            observation_layout = getattr(self, 'observation_layout', None)
            inference_lock = getattr(self, 'inference_lock', None) or threading.RLock()
            print(f" [Server] ZeroMQ ROUTER 硬件级微批处理中枢启动 (Port: {zmq_port})")
        except Exception as error:
            if socket is not None:
                socket.close(linger=0)
            if context is not None:
                context.term()
            if ready is None:
                raise
            self._inference_start_error = error
            ready.set()
            return
        if ready is not None:
            ready.set()

        while not stop_event.is_set():
            pending_requests = {}
            try:
                socks = dict(poller.poll(100))
                if socket in socks:
                    sample_start_ns = time.perf_counter_ns() if diagnostics is not None and diagnostics.sample_due else 0
                    requests = []
                    diagnostic_received, diagnostic_metadata = {}, {}
                    value_only_requests = set()

                    def receive_request():
                        """接收一个请求，并在同批重复时只保留该 Worker 的最新请求"""
                        addr, empty, payload = socket.recv_multipart(flags=zmq.NOBLOCK)
                        try:
                            wid, request_id, metadata = decode_inference_envelope(payload)
                        except InferenceProtocolError:
                            socket.send_multipart(
                                [addr, b'', encode_inference_error(-1, "INVALID_REQUEST")]
                            )
                            return

                        if wid >= self.num_workers:
                            socket.send_multipart(
                                [addr, b'', encode_inference_error(request_id, "INVALID_WORKER")]
                            )
                            return

                        if request_id <= last_completed_request_ids[wid]:
                            socket.send_multipart(
                                [addr, b'', encode_inference_error(request_id, "STALE")]
                            )
                            return

                        previous = pending_requests.get(wid)
                        if previous is not None:
                            previous_request_id, previous_addr = previous
                            if request_id <= previous_request_id:
                                socket.send_multipart(
                                    [addr, b'', encode_inference_error(request_id, "STALE")]
                                )
                                return
                            socket.send_multipart(
                                [
                                    previous_addr,
                                    b'',
                                    encode_inference_error(previous_request_id, "SUPERSEDED"),
                                ]
                            )
                        if metadata and 'opening_profile' in metadata:
                            # 整局只在开局编码一次，不将对手牌表排入动作推理批次
                            if previous is not None:
                                requests.remove(wid)
                                del pending_requests[wid]
                                value_only_requests.discard(wid)
                                diagnostic_received.pop(wid, None)
                                diagnostic_metadata.pop(wid, None)
                            profile = metadata['opening_profile']
                            try:
                                with inference_lock:
                                    slot = shared_outputs[wid][4:]
                                    encoded = encode_current_opening_styles(self.agent.net, [profile])
                                    style = encoded[profile.profile_id]
                                    if style.shape != slot[1:].shape or not torch.isfinite(style).all():
                                        raise ValueError('对手开局向量无效')
                                    slot[1:].copy_(style)
                                    slot[0] = 1
                            except (KeyError, ValueError, RuntimeError) as exc:
                                print(f'⚠️ [Worker {wid}] 对手开局向量编码失败 {type(exc).__name__}')
                                socket.send_multipart([addr, b'', encode_inference_error(request_id, "INVALID_OPENING")])
                                return
                            if shared_response_ids is not None:
                                shared_response_ids[wid].fill_(request_id)
                            last_completed_request_ids[wid] = request_id
                            socket.send_multipart([addr, b'', encode_inference_success(request_id)])
                            return
                        if previous is None:
                            requests.append(wid)
                        pending_requests[wid] = (request_id, addr)
                        value_only_requests.discard(wid)
                        if metadata and metadata.get('value_only'):
                            value_only_requests.add(wid)
                        if diagnostics is not None and diagnostics.active:
                            diagnostic_received[wid] = time.perf_counter_ns()
                            diagnostic_metadata[wid] = metadata

                    while True:
                        try:
                            receive_request()
                        except zmq.Again:
                            break
                    
                    if not requests:
                        continue
                    # 已经退出的 Worker 不会再参与组批，避免尾局反复等待空槽
                    live_limit = min(self.num_workers, getattr(self, '_collection_live_limit', self.num_workers))
                    _fill_inference_batch(requests, live_limit, stop_event, poller, receive_request)
                    
                    if not requests:
                        continue

                    # --- 4. 中央设备微批推理 (动态切片) ---
                    # 密集装填有效行，基础切片保留锁页属性并避免108个字段重复索引分配
                    batch_size = len(requests)
                    sample_dispatch_ns = time.perf_counter_ns() if sample_start_ns else 0
                    measurement = (diagnostics.begin_batch(requests, diagnostic_received, diagnostic_metadata, self.device)
                                   if diagnostics is not None and diagnostics.active else None)
                    if observation_layout is not None:
                        observation_layout.gather(self.shared_input_blocks, self.packed_batch_blocks, requests)
                    else:
                        # 逐字段模式按 Worker 预建视图，只按本批请求顺序填入有效行
                        if field_rows is None:
                            destinations = {k: v.numpy() for k, v in self.pinned_batch_buffers.items()}
                            field_rows = [tuple((dst, source[k].numpy()) for k, dst in destinations.items())
                                          for source in shared_buffers]
                        for row, wid in enumerate(requests):
                            for destination, source in field_rows[wid]:
                                destination[row] = source
                    if measurement is not None:
                        measurement.mark('gathered')

                    transfer_non_blocking = getattr(
                        self,
                        'transfer_non_blocking',
                        self.device.type == 'cuda',
                    )
                    with inference_lock:
                        batch_obs = None
                        try:
                            if observation_layout is not None:
                                batch_obs = observation_layout.transfer(self.packed_batch_blocks, batch_size,
                                    self.device, non_blocking=transfer_non_blocking, device_blocks=self.packed_device_blocks,
                                    contiguous_floats=not (graph_runner is not None and graph_runner.enabled))
                            elif getattr(self, 'inference_device_buffers', None) is not None:
                                for name, destination in self.inference_device_buffers.items():
                                    destination[:batch_size].copy_(self.pinned_batch_buffers[name][:batch_size],
                                        non_blocking=transfer_non_blocking)
                                batch_obs = {name: value[:batch_size] for name, value in self.inference_device_buffers.items()}
                            else:
                                batch_obs = {name: value[:batch_size].to(self.device,
                                    non_blocking=transfer_non_blocking).detach()
                                    for name, value in self.pinned_batch_buffers.items()}
                            if measurement is not None:
                                measurement.mark('transferred')
                            cpu_results, cpu_logits = central_inference_results(self.agent.net, batch_obs,
                                self.device, self.amp_dtype, graph_runner, measurement, shared_logits is not None,
                                value_only_rows=tuple(i for i, wid in enumerate(requests) if wid in value_only_requests))
                        except Exception:
                            # 正常回传会等传输完成，异常时也要等当前流读完锁页输入才能覆盖
                            if transfer_non_blocking and self.device.type == 'cuda':
                                torch.cuda.current_stream(self.device).synchronize()
                            raise
                        finally:
                            batch_obs = None
                    if measurement is not None:
                        measurement.mark('returned')
                    if diagnostics is not None:
                        execution = graph_runner.last_execution if graph_runner is not None else 'eager'
                        if value_only_requests:
                            execution = 'eager_bootstrap' if len(value_only_requests) == batch_size else 'mixed_bootstrap'
                        diagnostics.record_forward(batch_size, execution, sample_start_ns, sample_dispatch_ns)
                    # 整批回传已完成，逐行复制结果后才允许对应 Worker 读取
                    result_rows = cpu_results.numpy()
                    logit_rows = cpu_logits.numpy() if logit_slots is not None else None
                    for i, wid in enumerate(requests):
                        request_id, addr = pending_requests[wid]
                        result_slots[wid][:] = result_rows[i]
                        if logit_slots is not None:
                            logit_slots[wid][:] = logit_rows[i]

                        # 最后写入完成号，再发送响应，保证 Worker 不会读取半写入结果
                        if shared_response_ids is not None:
                            shared_response_ids[wid].fill_(request_id)
                        last_completed_request_ids[wid] = request_id
                        socket.send_multipart([addr, b'', encode_inference_success(request_id)])
                        del pending_requests[wid]
                    if measurement is not None:
                        measurement.mark('published')

            except Exception as e:
                # 只回报尚未完成的请求，通知 Worker 立即回滚并重连
                for request_id, addr in pending_requests.values():
                    try:
                        socket.send_multipart([addr, b'', encode_inference_error(request_id, 'INFERENCE_FAILED')],
                                              flags=zmq.NOBLOCK)
                    except zmq.ZMQError:
                        pass
                print(f"\n🚨 [Server ZeroMQ 熔断] 核心推演异常已拦截: {e}")
                time.sleep(0.01)
                
        socket.close(linger=0)
        context.term()

    def _write_collection_details(self, collection_seconds, total_steps):
        """把本轮已有计数写入同一个事件文件，按运行标识和轮次核对独立报告"""
        try:
            graph = self.inference_graph.summary() if self.inference_graph is not None else None
            summary = {
                'run_id': self.run_id, 'iteration': self.iteration,
                'collection_seconds': collection_seconds, 'accepted_rollout_steps': total_steps,
                'collection_phase_seconds': self.collection_phase_seconds,
                'cpu_quota_periods': self.cpu_period_delta,
                'sources': self.collection_summary['sources'],
                'inference_execution': graph,
                'batch_wait_ms': _INFERENCE_BATCH_WAIT_MS,
            }
            if 'quota' in self.collection_summary:
                summary['quota'] = dict(self.collection_summary['quota'], merge_capacity=self.max_buffer_steps)
            # 分段诊断开启时复用进程回收后的报告，不增加逐步计时
            if self.worker_backend_profile is not None:
                profile = self.worker_backend_profile
                rows = profile['workers']
                summary['worker_backends'] = {
                    **{k: v for k, v in profile.items() if k != 'workers'},
                    'observed_workers': len(rows),
                    **{k: sum(r.get(k, 0) for r in rows) for k in (
                        'hist_loads', 'hist_onnx_attempts', 'hist_onnx_load_failures',
                        'hist_onnx_runtime_fallbacks', 'hist_onnx_seconds', 'hist_torch_seconds',
                        'task_wait_seconds', 'final_wait_seconds', 'write_seconds')},
                }
            if self.collection_cuda_memory:
                summary['collection_cuda_memory'] = self.collection_cuda_memory
            self.writer.add_text('Performance_Details/Collection',
                                 json.dumps(summary, ensure_ascii=False), self.iteration)
        except Exception as error:
            print(f'⚠️ [采集诊断] 本轮汇总未写入事件文件 {error}')

    def _write_inference_profile(self, *, collection_seconds=None, total_steps=None):
        """在采集屏障后保存有限诊断摘要，写入失败不改变训练结果"""
        diagnostics = getattr(self, 'inference_diagnostics', None)
        if diagnostics is None:
            return
        try:
            report = diagnostics.finish()
            if report is None:
                return
            report.update(run_id=self.run_id, device=str(self.device), collection_seconds=collection_seconds,
                accepted_rollout_steps=total_steps, batch_wait_ms=_INFERENCE_BATCH_WAIT_MS,
                inference_transport=getattr(self, 'inference_transport', 'fields'),
                input_fields=len(self.input_specs), model_protocol_version=MODEL_PROTOCOL_VERSION)
            report['collection_phase_seconds'] = dict(getattr(self, 'collection_phase_seconds', {}))
            report['worker_startup_seconds'] = getattr(self, 'worker_startup_profile', [])
            report['worker_backends'] = getattr(self, 'worker_backend_profile', None)
            report['collection_cuda_memory'] = getattr(self, 'collection_cuda_memory', None) or None
            report['cpu_budget'] = getattr(self, 'cpu_budget', None)
            report['cpu_quota_periods'] = getattr(self, 'cpu_period_delta', None)
            graph_runner = getattr(self, 'inference_graph', None)
            report['inference_execution'] = graph_runner.summary() if graph_runner is not None else {'requested': False}
            directory = os.path.join('system_logs', 'inference_profiles')
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f'inference_{self.run_id}_iter_{report["iteration"]}.json')
            with open(path, 'w', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
            print(f'⏱️ 中央推理诊断已保存: {path}')
        except Exception as error:
            print(f'⚠️ 中央推理诊断保存失败，不影响本轮训练: {error}')

    def update_policy(self, total_steps):
        """在训练模式完成 PPO 更新，并保证结束后恢复推理模式"""
        if total_steps == 0:
            return

        with getattr(self, 'inference_lock', None) or nullcontext():
            graph_runner = getattr(self, 'inference_graph', None)
            layout = getattr(self, 'observation_layout', None)
            if layout is not None:
                layout.clear_device_views()
            if graph_runner is not None and graph_runner._graphs:
                torch.cuda.synchronize(self.device)
                released = graph_runner.release_for_policy_update()
                torch.cuda.empty_cache()
                print(f'♻️ [CUDA图] PPO前已释放 {released} 个采集图缓存，下一轮自动重建')
            self.agent.net.train()
            previous_step = self.train_step
            try:
                profiles = self._update_policy_training(total_steps)
            finally:
                self.agent.net.eval()
            if self.train_step > previous_step and getattr(self, 'iteration', 0) % 10 == 0:
                self._log_opening_cards(profiles, total_steps)
            if getattr(self, 'opponent_deck_catalog', None) is not None:
                self.optimizer.zero_grad(set_to_none=True)
                if self.train_step > previous_step:
                    self._fit_opponent_style_round(total_steps)
                else:
                    self._log_opponent_style_metrics({
                        'Skipped_No_PPO_Update': 1,
                        'Update_Steps': getattr(self.opponent_style_learner, 'update_steps', 0),
                    })

    def _update_policy_training(self, total_steps):
        """
        在已启用训练模式的前提下，将 CPU 数据分批送入设备更新参数
        """
        print("🔥 Training PPO (Action Head Mode)...")
        self._configure_cpu_threads(for_policy_update=True)
        
        # 直接从静态缓冲池中切出有效数据
        cpu_obs = self.merged_memory['obs']
        cpu_actions = self.merged_memory['action'][:total_steps]
        cpu_log_probs = self.merged_memory['log_prob'][:total_steps]
        cpu_returns = self.merged_memory['return'][:total_steps]
        cpu_advantages = self.merged_memory['advantage'][:total_steps]
        base_network = getattr(self.agent.net, '_orig_mod', self.agent.net)
        film = getattr(base_network, 'opponent_opening', None) or getattr(base_network, 'opponent_policy_film', None)
        inactive_film_parameters = film.inactive_projection_parameters() if film is not None else ()
        use_auxiliary_heads = hasattr(base_network, 'auxiliary_heads')
        if use_auxiliary_heads and 'aux' not in self.merged_memory:
            raise RuntimeError("structured auxiliary network has no rollout targets")
        cpu_auxiliary = (
            self.merged_memory['aux']
            if use_auxiliary_heads
            else None
        )
        base_parameters = getattr(self, 'base_parameters', None)
        planning_parameters = getattr(self, 'planning_parameters', None)
        auxiliary_parameters = getattr(self, 'auxiliary_parameters', None)
        if (
            base_parameters is None
            or planning_parameters is None
            or auxiliary_parameters is None
        ):
            (
                base_parameters,
                planning_parameters,
                auxiliary_parameters,
            ) = split_training_parameter_groups(self.agent.net)

        present_static_deck_fields = (
            LEGACY_DECK_STATIC_OBSERVATION_KEYS.intersection(cpu_obs)
        )
        if present_static_deck_fields and (
            present_static_deck_fields != LEGACY_DECK_STATIC_OBSERVATION_KEYS
        ):
            raise RuntimeError(
                "PPO deck observation contains only part of the static fields"
            )
        rebuild_static_deck_fields = (
            not present_static_deck_fields
            and "deck_idx" in cpu_obs
        )
        present_static_profile_fields = (
            DECK_PROFILE_STATIC_OBSERVATION_KEYS.intersection(cpu_obs)
        )
        if present_static_profile_fields and (
            present_static_profile_fields
            != DECK_PROFILE_STATIC_OBSERVATION_KEYS
        ):
            raise RuntimeError(
                "PPO deck profile contains only part of the static fields"
            )
        rebuild_static_profile_fields = (
            not present_static_profile_fields
            and "deck_profile_remaining_count" in cpu_obs
        )
        device_deck_metadata = None
        profile_lookup = device_profile_lookup = None
        profile_references = None
        if rebuild_static_deck_fields or rebuild_static_profile_fields:
            if self.deck_profile_catalog is None:
                raise RuntimeError("compressed PPO rollout has no deck profile catalog")
            if "deck_profile_index" not in self.merged_memory:
                raise RuntimeError("compressed PPO rollout has no deck profile index")
            profile_references = self.merged_memory['deck_profile_index'][:total_steps]
            self.deck_profile_catalog.validate_references(profile_references)

        if rebuild_static_deck_fields:
            if "deck_mask" not in cpu_obs:
                raise RuntimeError("compressed PPO deck observation is missing deck_mask")
            deck_metadata = self.deck_profile_catalog.build_metadata_lookup(
                self.net_config['vocab_size']
            )

            active_tokens = cpu_obs['deck_idx'][:total_steps][
                cpu_obs['deck_mask'][:total_steps].bool()
            ].long()
            if active_tokens.numel() > 0:
                if (
                    int(active_tokens.min()) < 0
                    or int(active_tokens.max()) >= deck_metadata['known'].numel()
                ):
                    raise RuntimeError(
                        "compressed PPO deck token is outside the vocabulary"
                    )
                unknown_tokens = active_tokens[
                    ~deck_metadata['known'][active_tokens]
                ].unique()
                if unknown_tokens.numel() > 0:
                    raise RuntimeError(
                        "compressed PPO deck metadata is incomplete for tokens: "
                        f"{unknown_tokens[:16].tolist()}"
                    )
            device_deck_metadata = {
                key: value.to(self.device)
                for key, value in deck_metadata.items()
                if key != 'known'
            }
        if rebuild_static_profile_fields:
            profile_lookup = self.deck_profile_catalog.build_profile_lookup()
            device_profile_lookup = {
                key: value.to(self.device)
                for key, value in profile_lookup.items()
            }

        # 全局优势归一化，稳定训练方向
        if len(cpu_advantages) > 1:
            adv_mean = cpu_advantages.mean()
            adv_std = cpu_advantages.std()
            
            # 严密防范方差除零 NaN
            if torch.isnan(adv_std) or adv_std < 1e-5:
                print(f"⚠️ 警告: 优势标准差过小 ({adv_std:.5f})，已自动跳过归一化以防止 NaN")
                cpu_advantages = cpu_advantages - adv_mean
            else:
                cpu_advantages = (cpu_advantages - adv_mean) / (adv_std + 1e-8)
        
        batch_size = cpu_actions.shape[0]
        if use_auxiliary_heads and self.mini_batch_size % 2:
            raise RuntimeError(
                "goal planning consistency requires an even mini_batch_size"
            )

        gpu_mb_obs = {}
        for k, v in cpu_obs.items():
            dummy_slice = v[:self.mini_batch_size]
            if dummy_slice.is_floating_point():
                gpu_mb_obs[k] = torch.zeros_like(dummy_slice, device=self.device, dtype=torch.float32)
            elif dummy_slice.dtype == torch.bool:
                gpu_mb_obs[k] = torch.zeros_like(dummy_slice, device=self.device, dtype=torch.bool)
            else:
                gpu_mb_obs[k] = torch.zeros_like(dummy_slice, device=self.device, dtype=torch.long)
        if rebuild_static_deck_fields:
            deck_shape = tuple(gpu_mb_obs['deck_idx'].shape)
            gpu_mb_obs['deck_race'] = torch.zeros(
                deck_shape,
                dtype=torch.long,
                device=self.device,
            )
            gpu_mb_obs['deck_attr'] = torch.zeros(
                deck_shape,
                dtype=torch.long,
                device=self.device,
            )
            gpu_mb_obs['deck_setcodes'] = torch.zeros(
                (*deck_shape, 4),
                dtype=torch.long,
                device=self.device,
            )
        if rebuild_static_profile_fields:
            for key, value in device_profile_lookup.items():
                shape = (self.mini_batch_size, *value.shape[1:])
                dtype = torch.bool if value.dtype == torch.bool else torch.long
                gpu_mb_obs[key] = torch.zeros(
                    shape,
                    dtype=dtype,
                    device=self.device,
                )
        
        # 其他零散张量也预分配
        gpu_actions = torch.zeros(self.mini_batch_size, dtype=torch.long, device=self.device)
        gpu_old_log_probs = torch.zeros(self.mini_batch_size, dtype=torch.float32, device=self.device)
        gpu_returns = torch.zeros(self.mini_batch_size, dtype=torch.float32, device=self.device)
        gpu_advs = torch.zeros(self.mini_batch_size, dtype=torch.float32, device=self.device)
        gpu_auxiliary = None
        if use_auxiliary_heads:
            gpu_auxiliary = {
                key: torch.zeros_like(
                    value[:self.mini_batch_size],
                    device=self.device,
                )
                for key, value in cpu_auxiliary.items()
            }
        gpu_deck_profile_indices = None
        if rebuild_static_profile_fields:
            gpu_deck_profile_indices = torch.zeros(
                self.mini_batch_size,
                dtype=torch.long,
                device=self.device,
            )

        update_audit = PPOUpdateAudit(
            batch_size,
            self.mini_batch_size,
            getattr(self, 'ppo_epochs', DEFAULT_PPO_EPOCHS),
            getattr(self, 'target_kl', DEFAULT_TARGET_KL),
        )
        self.last_ppo_update_audit = update_audit
        first_pass_logits = None
        if getattr(self, 'kl_first_pass', False) and update_audit.target_kl > 0:
            first_pass_logits = self.merged_memory.get('old_logits')
            if first_pass_logits is None:
                print("⚠️ [PPO] 本轮缺少完整采集分数，首遍沿用采样 KL")
        for _ in range(update_audit.requested_epochs):
            update_audit.epochs_started += 1
            indices = (
                build_pair_preserving_indices(
                    cpu_auxiliary['plan_pair_role'][:batch_size]
                )
                if use_auxiliary_heads
                else torch.randperm(batch_size)
            )
            for start in range(0, batch_size, self.mini_batch_size):
                end = start + self.mini_batch_size
                if end > batch_size:
                    break
                mb_idx = indices[start:end]
                
                #循环内：使用 .copy_() 零拷贝写入，绝对不改变内存指针
                for k, v in cpu_obs.items():
                    gpu_mb_obs[k].copy_(
                        v[mb_idx],
                        non_blocking=self.transfer_non_blocking,
                    )
                if rebuild_static_deck_fields:
                    # 仅在网络前向前按 token 重建旧字段，保持模型输入逐值不变
                    rebuilt_deck_fields = reconstruct_deck_static_observations(
                        gpu_mb_obs['deck_idx'],
                        device_deck_metadata,
                    )
                    for key, value in rebuilt_deck_fields.items():
                        gpu_mb_obs[key].copy_(value)
                if rebuild_static_profile_fields:
                    gpu_deck_profile_indices.copy_(
                        profile_references[mb_idx],
                        non_blocking=self.transfer_non_blocking,
                    )
                    rebuilt_profile_fields = reconstruct_deck_profile_observations(
                        gpu_deck_profile_indices,
                        device_profile_lookup,
                    )
                    for key, value in rebuilt_profile_fields.items():
                        gpu_mb_obs[key].copy_(value)

                gpu_actions.copy_(cpu_actions[mb_idx], non_blocking=self.transfer_non_blocking)
                gpu_old_log_probs.copy_(cpu_log_probs[mb_idx], non_blocking=self.transfer_non_blocking)
                gpu_returns.copy_(cpu_returns[mb_idx], non_blocking=self.transfer_non_blocking)
                gpu_advs.copy_(cpu_advantages[mb_idx], non_blocking=self.transfer_non_blocking)
                if use_auxiliary_heads:
                    for key, value in cpu_auxiliary.items():
                        gpu_auxiliary[key].copy_(
                            value[mb_idx],
                            non_blocking=self.transfer_non_blocking,
                        )


                # --- 网络前向传播与反向传播 (完全保持原样) ---
                with training_autocast(self.device, self.amp_dtype):
                    auxiliary_backbone_scale_value = get_auxiliary_backbone_scale(
                        self.train_step
                    )
                    auxiliary_backbone_scale = torch.full(
                        (),
                        auxiliary_backbone_scale_value,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    if use_auxiliary_heads:
                        logits, values, v_input, auxiliary_predictions = (
                            self.agent.net(
                                gpu_mb_obs,
                                auxiliary_actions=gpu_actions,
                                auxiliary_backbone_scale=auxiliary_backbone_scale,
                            )
                        )
                    else:
                        logits, values, v_input = self.agent.net(gpu_mb_obs)
                        auxiliary_predictions = None
                    values = values.squeeze(1)

                    # 计算 RND 预测误差损失，让 Predictor 学习当前状态(暂时舍弃)
                    #rnd_loss = self.agent.net.rnd(v_input.detach()).mean()

                    dist = torch.distributions.Categorical(logits=logits)
                    new_log_probs = dist.log_prob(gpu_actions)
                    entropy = dist.entropy()
                    ratio = torch.exp(new_log_probs - gpu_old_log_probs)
                    surr1 = ratio * gpu_advs
                    surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * gpu_advs
                    
                    # 拆解 Loss，方便在图表里监控
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss_fn = nn.SmoothL1Loss()
                    value_loss = value_loss_fn(values, gpu_returns)
                    entropy_loss = -entropy.mean()
                    
                    base_loss = (
                        policy_loss
                        + VALUE_LOSS_COEF * value_loss
                        + self.entropy * entropy_loss
                    )
                    if use_auxiliary_heads:
                        auxiliary_loss, auxiliary_components, auxiliary_metrics = (
                            compute_structured_auxiliary_loss(
                                auxiliary_predictions,
                                gpu_auxiliary,
                            )
                        )
                        (
                            planning_loss,
                            planning_components,
                            planning_metrics,
                        ) = compute_goal_planning_loss(
                            auxiliary_predictions['plan_latent'],
                            auxiliary_predictions['goal_predictions'],
                            gpu_auxiliary,
                        )
                        loss = (
                            base_loss
                            + AUXILIARY_LOSS_COEF * auxiliary_loss
                            + PLANNING_LOSS_COEF * planning_loss
                        )
                    else:
                        auxiliary_loss = base_loss.detach() * 0.0
                        auxiliary_components = {}
                        auxiliary_metrics = {}
                        planning_loss = base_loss.detach() * 0.0
                        planning_components = {}
                        planning_metrics = {}
                        loss = base_loss

                approximate_kl, clip_fraction = policy_shift_statistics(
                    new_log_probs,
                    gpu_old_log_probs,
                    self.clip_eps,
                )
                # 一次小标量回传同时完成有限性与 KL 检查，不增加模型前向
                checks = (loss.detach().float(), approximate_kl, clip_fraction)
                if first_pass_logits is not None and update_audit.epochs_started == 1:
                    old_logits = first_pass_logits[mb_idx].to(self.device, non_blocking=self.transfer_non_blocking)
                    checks += full_policy_shift(logits, old_logits, gpu_actions, gpu_old_log_probs)
                loss_value, kl_value, clip_value, *confirmation = torch.stack(checks).cpu().tolist()
                stop = update_audit.observe(kl_value, clip_value, *confirmation)
                if update_audit.first_pass_fallback and first_pass_logits is not None:
                    first_pass_logits = None
                    print("⚠️ [PPO] 完整分数与采样概率不符，本轮余下更新沿用采样 KL")
                if stop:
                    full_detail = f"全候选 KL={confirmation[0]:.5f} | " if confirmation else ""
                    self.optimizer.zero_grad(set_to_none=True)
                    print(
                        "🛑 [PPO] 本轮策略更新提前停止: "
                        f"Approx KL={kl_value:.5f} | {full_detail}"
                        f"阈值={update_audit.target_kl * TARGET_KL_STOP_MULTIPLIER:.5f} | "
                        f"已更新 {update_audit.optimizer_updates} 个小批次"
                    )
                    break
                if not math.isfinite(loss_value):
                    update_audit.nonfinite_batches += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    # 跳过反向时要先释放各分支的计算图，避免和下一批前向同时占用显存
                    del logits, values, v_input, dist, new_log_probs, entropy, ratio, surr1, surr2
                    del policy_loss, value_loss, entropy_loss, base_loss, loss, auxiliary_predictions
                    del auxiliary_loss, auxiliary_components, auxiliary_metrics
                    del planning_loss, planning_components, planning_metrics
                    continue

                should_log_diagnostics = self.train_step % 20 == 0
                if should_log_diagnostics:
                    # 诊断量只在原有日志频率上计算，不参与损失和反向传播
                    with torch.no_grad():
                        approx_kl = approximate_kl
                        return_variance = torch.var(gpu_returns, unbiased=False)
                        if return_variance > 1e-8:
                            explained_variance = 1.0 - (
                                torch.var(gpu_returns - values, unbiased=False)
                                / return_variance
                            )
                        else:
                            explained_variance = torch.zeros_like(return_variance)
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                # 本轮调制关闭时保留投影权重、Adam 步数和历史动量
                for parameter in inactive_film_parameters:
                    parameter.grad = None
                self.scaler.unscale_(self.optimizer)
                card_norm = None
                if should_log_diagnostics and getattr(base_network, 'opening_cards', None) is not None:
                    # 复用既有日志频率，在主干裁剪之前读取逐卡回写层，排除两个出口门
                    encoder = base_network.deck_encoder
                    norms = [p.grad.detach().float().norm()
                             for module in (encoder.card_cross_attention, encoder.card_output_norm)
                             for p in module.parameters() if p.grad is not None]
                    if norms:
                        card_norm = torch.stack(norms).norm()
                gradient_norm = nn.utils.clip_grad_norm_(base_parameters, 0.5)
                planning_gradient_norm = (
                    nn.utils.clip_grad_norm_(planning_parameters, 1.0)
                    if planning_parameters
                    else torch.zeros((), device=loss.device)
                )
                auxiliary_gradient_norm = (
                    nn.utils.clip_grad_norm_(auxiliary_parameters, 1.0)
                    if auxiliary_parameters
                    else torch.zeros((), device=loss.device)
                )

                # 裁剪返回各组原始范数，合并检查避免逐组等待设备
                # BF16 和 FP32 通常未启用梯度缩放，损失有限也可能产生无效梯度
                group_norms = torch.stack([
                    torch.as_tensor(norm, device=loss.device)
                    for norm in (gradient_norm, planning_gradient_norm, auxiliary_gradient_norm)
                ])
                if not all(math.isfinite(norm) for norm in group_norms.tolist()):
                    update_audit.nonfinite_batches += 1
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.scaler.is_enabled():
                        # 先按 unscale_ 的检查结果退档并清理本批状态
                        # 若只有范数归约溢出，跳批不能推进缩放器的增长计数
                        previous_scaler = self.scaler.state_dict()
                        self.scaler.update()
                        if self.scaler.get_scale() >= previous_scaler['scale']:
                            self.scaler.load_state_dict(previous_scaler)
                    continue

                if should_log_diagnostics:
                    diagnostic_values = torch.stack((
                        loss.detach().float(),
                        policy_loss.detach().float(),
                        value_loss.detach().float(),
                        entropy.mean().detach().float(),
                        approx_kl.detach().float(),
                        clip_fraction.detach().float(),
                        explained_variance.detach().float(),
                        torch.as_tensor(
                            gradient_norm,
                            device=loss.device,
                        ).detach().float(),
                        *((card_norm,) if card_norm is not None else ()),
                    )).cpu().tolist()
                    diagnostic_names = (
                        'Total_Loss',
                        'Policy_Loss',
                        'Value_Loss',
                        'Entropy',
                        'Approx_KL',
                        'Clip_Fraction',
                        'Explained_Variance',
                        'Gradient_Norm',
                        *(('Opening_Card_Gradient_Norm',) if card_norm is not None else ()),
                    )
                    log_step = self.train_step
                    for metric_name, metric_value in zip(
                        diagnostic_names,
                        diagnostic_values,
                    ):
                        self.writer.add_scalar(
                            f'Train/{metric_name}',
                            metric_value,
                            log_step,
                        )
                    if use_auxiliary_heads:
                        self.writer.add_scalar(
                            'Auxiliary_Train/Total_Loss',
                            float(auxiliary_loss.detach().float().cpu()),
                            log_step,
                        )
                        self.writer.add_scalar(
                            'Auxiliary_Train/Backbone_Scale',
                            auxiliary_backbone_scale_value,
                            log_step,
                        )
                        self.writer.add_scalar(
                            'Auxiliary_Train/Gradient_Norm',
                            float(
                                torch.as_tensor(auxiliary_gradient_norm)
                                .detach()
                                .float()
                                .cpu()
                            ),
                            log_step,
                        )
                        for metric_name, metric_value in {
                            **auxiliary_components,
                            **auxiliary_metrics,
                        }.items():
                            self.writer.add_scalar(
                                f'Auxiliary_Train/{metric_name}',
                                float(metric_value.detach().float().cpu()),
                                log_step,
                            )
                        self.writer.add_scalar(
                            'Planning/Total_Loss',
                            float(planning_loss.detach().float().cpu()),
                            log_step,
                        )
                        self.writer.add_scalar(
                            'Planning/Gradient_Norm',
                            float(
                                torch.as_tensor(planning_gradient_norm)
                                .detach()
                                .float()
                                .cpu()
                            ),
                            log_step,
                        )
                        planning_scalars = {
                            **planning_components,
                            **planning_metrics,
                            'Policy_Gate_RMS': torch.tanh(
                                base_network.plan_policy_gate
                            ).float().square().mean().sqrt(),
                            'Value_Gate_RMS': torch.tanh(
                                base_network.plan_value_gate
                            ).float().square().mean().sqrt(),
                        }
                        for metric_name, metric_value in planning_scalars.items():
                            self.writer.add_scalar(
                                f'Planning/{metric_name}',
                                float(metric_value.detach().float().cpu()),
                                log_step,
                            )
                        if log_step % 200 == 0:
                            self.writer.add_histogram(
                                'Planning_Histograms/Plan_Latent',
                                auxiliary_predictions['plan_latent']
                                .detach()
                                .float()
                                .cpu(),
                                log_step,
                            )
                            self.writer.add_histogram(
                                'Planning_Histograms/Policy_Gate',
                                torch.tanh(base_network.plan_policy_gate)
                                .detach()
                                .float()
                                .cpu(),
                                log_step,
                            )
                            self.writer.add_histogram(
                                'Planning_Histograms/Value_Gate',
                                torch.tanh(base_network.plan_value_gate)
                                .detach()
                                .float()
                                .cpu(),
                                log_step,
                            )
                scale_before_update = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                if self.scaler.get_scale() >= scale_before_update:
                    self.train_step += 1
                    update_audit.record_update(self.mini_batch_size)
                else:
                    update_audit.nonfinite_batches += 1

                self._publish_runtime(ppo={'optimizer_updates': update_audit.optimizer_updates,
                    'epochs_started': update_audit.epochs_started, 'requested_epochs': update_audit.requested_epochs,
                    'kl_stopped': update_audit.kl_stopped})
                del logits, values, v_input, surr1, surr2, ratio, entropy, loss, policy_loss, value_loss, entropy_loss, base_loss
                if use_auxiliary_heads:
                    del auxiliary_predictions, auxiliary_loss, planning_loss
            if update_audit.kl_stopped:
                break
            update_audit.epochs_completed += 1

        for name, value in update_audit.scalars().items():
            self.writer.add_scalar(
                f'PPO_Update/{name}',
                value,
                getattr(self, 'iteration', 0),
            )
        return profile_lookup

    def run_training_loop(
        self,
        *,
        target_iteration=None,
        additional_iterations=None,
    ):
        """按明确的绝对目标或追加轮数执行训练，禁止隐式增加轮次"""
        target_iter = resolve_training_target(
            self.iteration,
            target_iteration=target_iteration,
            additional_iterations=additional_iterations,
        )
        print("🚦 Starting PPO Training Loop...")
        print(f"🎯 当前轮次: {self.iteration} | 明确停止轮次: {target_iter}")
        self._publish_runtime(force=True, target_iteration=target_iter)

        while self.iteration < target_iter:
            self.iteration += 1
            self._publish_runtime(force=True, phase='collecting', iteration=self.iteration, collection=None, ppo=None)
            self._apply_runtime_updates()
            iter_start = time.monotonic()

            # 1. 采集 (现在返回的是总步数)
            collection_start = time.monotonic()
            total_steps = self.collect_rollouts()
            collection_seconds = time.monotonic() - collection_start
            if getattr(self, 'inference_diagnostics', None) is not None:
                self._write_inference_profile(collection_seconds=collection_seconds, total_steps=total_steps)
            self._write_collection_details(collection_seconds, total_steps)
            self.writer.add_scalar(
                'Performance/Collection_Seconds',
                collection_seconds,
                self.iteration,
            )
            if total_steps:
                self.writer.add_scalar(
                    'Performance/Rollout_Steps_Per_Second',
                    total_steps / max(collection_seconds, 1e-6),
                    self.iteration,
                )

            # 确认整轮可用后再累计步数、更新模型和进入存档流程
            check_rollout_size(self.iteration, total_steps, self.update_timesteps, self.mini_batch_size)
            self.global_step += total_steps
            self._publish_runtime(force=True, phase='updating')
            policy_update_start = time.monotonic()
            self.update_policy(total_steps)
            audit = getattr(self, 'last_ppo_update_audit', None)
            if audit is not None:
                self._publish_runtime(force=True, ppo={'optimizer_updates': audit.optimizer_updates,
                    'epochs_started': audit.epochs_started, 'requested_epochs': audit.requested_epochs,
                    'kl_stopped': audit.kl_stopped})
            self.writer.add_scalar(
                'Performance/PPO_Update_Seconds',
                time.monotonic() - policy_update_start,
                self.iteration,
            )
            # 下一轮覆盖有效前缀，复用静态池以减少 Windows 内存提交开销
            self.optimizer.zero_grad(set_to_none=True)
            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
            print("♻️ [内存调度] PPO 静态合并池将跨轮复用，下一轮从头覆盖有效样本区")
            self._report_memory_status("PPO 更新后")

            # 3. 保存 (打包保存)
            if self.iteration % 10 == 0:
                self._publish_runtime(force=True, phase='saving')
                artifact_stem = model_artifact_stem(
                    self.model_prefix,
                    self.iteration,
                    (self.training_lineage or {}).get('bc_epochs'),
                )
                path = os.path.join(self.save_dir, f"{artifact_stem}.pth")
                assert_checkpoint_target_identity(path, self.model_id)
                
                # 在保存的源头剥离编译前缀，确保存档是纯净标准版
                clean_state = canonical_model_state_dict(self.agent.net)
                
                # 补全生命周期字段，确保 TensorBoard 曲线 100% 无缝对接
                checkpoint = {
                    'checkpoint_format_version': CHECKPOINT_FORMAT_VERSION,
                    **get_current_protocol_metadata(),
                    'model_id': self.model_id,
                    'model_prefix': self.model_prefix,
                    'run_id': self.run_id,
                    'model_state_dict': clean_state,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scaler_state_dict': self.scaler.state_dict(),
                    'net_config': self.net_config, 
                    'semantic_compatibility': self.net_config.get('semantic_compatibility'),
                    'semantic_asset_updates': getattr(self, 'semantic_asset_updates', []),
                    'observation_protocol_updates': getattr(self, 'observation_protocol_updates', []),
                    'iteration': self.iteration,
                    'train_step': self.train_step,   # TensorBoard 的 X 轴坐标
                    'global_step': self.global_step,  # 环境交互总步数
                    'gamma': self.gamma,
                    'lr': self.lr,
                    'entropy': self.entropy,
                    'gae_lambda': self.gae_lambda,
                    'clip_eps': self.clip_eps,
                    'ppo_epochs': self.ppo_epochs,
                    'target_kl': self.target_kl,
                    'kl_first_pass': getattr(self, 'kl_first_pass', False),
                    'training_stage': 'ppo',
                    'opponent_style_film': getattr(self, 'opponent_style_film', True),
                    'windbot_training': getattr(self, 'windbot_training', None),
                    'league_weights': getattr(self, 'league_weights', resolve_league_weights()),
                    'collection_allocation': getattr(self, 'collection_allocation', 'worker_probability'),
                    'runtime_config_history': getattr(self, 'runtime_config_history', []),
                }
                if self.training_lineage is not None:
                    checkpoint['training_lineage'] = dict(self.training_lineage, ppo_iteration=self.iteration)
                if self.initialization_source is not None:
                    checkpoint['initialization'] = self.initialization_source
                self._save_policy_checkpoint(checkpoint, path)

                onnx_record = None
                onnx_error = None
                # 触发 ONNX 同步导出
                if self.use_onnx:
                    # 先标记未完成，避免异常中断后误用同名旧 ONNX
                    write_checkpoint_artifact_manifest(
                        path,
                        self.iteration,
                        model_id=self.model_id,
                        model_prefix=self.model_prefix,
                        onnx_error="export_in_progress",
                        network_config=self.net_config,
                        training_stage='ppo', training_lineage=checkpoint.get('training_lineage'),
                    )
                    # 因为是同步的，主网络此时处于停滞状态，不需要克隆，直接传干净的字典即可
                    onnx_record, onnx_error = self._export_onnx_sync(clean_state, self.iteration)
                artifact_manifest = write_checkpoint_artifact_manifest(
                    path,
                    self.iteration,
                    model_id=self.model_id,
                    model_prefix=self.model_prefix,
                    onnx_record=onnx_record,
                    onnx_error=onnx_error,
                    network_config=self.net_config,
                    training_stage='ppo', training_lineage=checkpoint.get('training_lineage'),
                )
                print(f"💾 Model saved: {path}")
                print(f"🏷️ Artifact manifest saved: {artifact_manifest}")
                self._publish_runtime(force=True, last_checkpoint=os.path.abspath(path))
            
            dt = time.monotonic() - iter_start
            print(f"⏱️ Iteration {self.iteration} finished in {dt:.1f}s")
            self._publish_runtime(force=True, phase='between_iterations', last_completed_iteration=self.iteration,
                last_iteration_seconds=dt, global_step=self.global_step, train_step=self.train_step)

        print("🏁 训练结束！")
        monitor = getattr(self, 'runtime_monitor', None)
        if monitor is not None:
            monitor.finish()

    def close(self):
        """停止中央推理线程并释放日志、环境和设备资源"""
        if self._closed:
            return
        self._closed = True
        self.server_stop_event.set()
        if self.infer_thread is not None:
            self.infer_thread.join(timeout=5.0)
            if self.infer_thread.is_alive():
                print("⚠️ 中央推理线程未在 5 秒内退出，将随主进程结束。")
        budget = getattr(self, 'cpu_budget', None)
        if budget and torch.get_num_threads() != budget['initial']:
            torch.set_num_threads(budget['initial'])
        if hasattr(self, 'writer') and self.writer is not None:
            if getattr(self, 'inference_diagnostics', None) is not None:
                self._write_inference_profile()
            self.writer.flush()
            self.writer.close()
        if hasattr(self, 'env') and self.env is not None:
            self.env._close_duel()
        self._release_merged_memory_pool()
        if self.infer_thread is None or not self.infer_thread.is_alive():
            graph_runner = getattr(self, 'inference_graph', None)
            if graph_runner is not None:
                graph_runner.close()
            layout = getattr(self, 'observation_layout', None)
            if layout is not None:
                layout.clear_device_views()
            self.inference_device_buffers = None
            self.packed_device_blocks = None
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

    def _export_onnx_sync(self, clean_state, current_iter):
        """同步导出 ONNX，并核验所有外置权重文件均已生成"""
        lineage = getattr(self, 'training_lineage', None)
        artifact_stem = model_artifact_stem(self.model_prefix, current_iter, (lineage or {}).get('bc_epochs'))
        onnx_archive = os.path.join(self.save_dir, f"{artifact_stem}.onnx")
        try:
            import torch.onnx
            print(f"⏳ [ONNX] 正在主线程同步导出第 {current_iter} 轮引擎，这大约需要 3 秒钟...")
            
            # 建立临时的 CPU 感知皮层
            from galatea_net import GalateaNet
            export_net = GalateaNet(self.net_config).cpu().eval()
            export_net.load_state_dict(clean_state, strict=True)
            export_net.refresh_opponent_evidence()
            
            # 提取 Dummy Dict 
            dummy_dict = {k: v[0:1].clone().cpu() for k, v in self.pinned_batch_buffers.items()
                          if k != 'opponent_opening_override'}
            keys = list(dummy_dict.keys())
            flat_inputs = tuple(dummy_dict[k] for k in keys)
            
            # 建立展平包装器
            class ONNXWrapper(torch.nn.Module):
                def __init__(self, net, keys):
                    super().__init__()
                    self.net = net
                    self.keys = keys
                    
                def forward(self, *args):
                    batch_dict = {k: v for k, v in zip(self.keys, args)}
                    logits, values, _ = self.net(batch_dict)
                    return logits, values
            
            wrapper_net = ONNXWrapper(export_net, keys).eval()

            # 同轮次重导出时先移除旧主图与默认外置权重，防止失败后误用陈旧产物
            for stale_path in (onnx_archive, f"{onnx_archive}.data"):
                if os.path.exists(stale_path):
                    os.remove(stale_path)
            
            # 执行同步导出
            torch.onnx.export(
                wrapper_net,
                flat_inputs,        
                onnx_archive,
                export_params=True,
                opset_version=18,
                do_constant_folding=True,
                external_data=True,
                input_names=keys,
                output_names=['action_logits', 'values']
            )
            tag_onnx_model_identity(
                onnx_archive,
                model_id=self.model_id,
                model_prefix=self.model_prefix,
                iteration=current_iter,
                network_config=self.net_config,
                **({'training_lineage': dict(lineage, ppo_iteration=current_iter)} if lineage else {}),
            )
            artifact_record = describe_onnx_artifact(
                onnx_archive,
                require_complete=True,
                validate_manifest=False,
                model_id=self.model_id,
                model_prefix=self.model_prefix,
                iteration=current_iter,
            )
            print(f"✅ [ONNX] 纯净无损静态计算图导出成功！历史引擎 {os.path.basename(onnx_archive)} 已就绪！")
            return artifact_record, None
        except Exception as e:
            print(f"⚠️ [ONNX] 同步导出失败: {e}")
            for incomplete_path in (onnx_archive, f"{onnx_archive}.data"):
                try:
                    if os.path.exists(incomplete_path):
                        os.remove(incomplete_path)
                except OSError as cleanup_error:
                    print(f"⚠️ [ONNX] 无法清理不完整产物 {incomplete_path}: {cleanup_error}")
            import traceback
            traceback.print_exc()
            return None, str(e)

if __name__ == "__main__":
    # 直接运行 trainer.py 时同样遵守单 Trainer 约束
    from training_lock import TrainerProcessLock

    with TrainerProcessLock() as training_lock:
        trainer = PPOTrainer()
        try:
            training_lock.set_run_id(trainer.run_id)
            trainer.attach_runtime_monitor(training_lock)
            trainer.run_training_loop(additional_iterations=1000)
        finally:
            trainer.close()
