"""竞技场专用双视角状态评估：读取已记录快照，不查询 Core、不采样、不产生训练行"""

from dataclasses import replace
import math

import torch

from decision_evaluation import serialize_state_evaluation


class ArenaStateEvaluator:
    """为模型侧的事件/决策快照补充终局预测，保持物理玩家与快照时点一致"""

    def __init__(self, bots, policy_metadata, opening_profiles=(None, None)):
        """按物理席绑定模型，每个模型用自己的编码器计算一次对手开局目标"""
        self.bots = tuple(bots)
        self.policy_metadata = dict(policy_metadata)
        self.failures = {}
        self.style_targets = {}
        self.style_status = {}
        for player, bot in enumerate(self.bots):
            if bot is None:
                continue
            if getattr(bot, 'opponent_style_predictor', None) is None:
                self.style_status[str(player)] = (
                    'head_error' if getattr(bot, 'opponent_style_load_error', False) else 'no_trained_head')
                continue
            profile = opening_profiles[1 - player]
            if profile is None:
                self.style_status[str(player)] = 'unknown_opening'
                continue
            try:
                from deck_encoder import encode_current_opening_styles
                target = encode_current_opening_styles(bot.net, [profile]).get(profile.profile_id)
                if target is None:
                    self.style_status[str(player)] = 'unknown_opening'
                else:
                    self.style_targets[player] = target.to(bot.device)
                    self.style_status[str(player)] = 'available'
            except Exception as error:
                self.style_status[str(player)] = 'target_error'
                print(f'⚠️ [Arena] P{player} 对手开局风格对照不可用：{error}')

    def serialize_prediction(self, player, sequence_id, value, state_repr, predictions):
        """对已有单侧主干输出打分，录像只保留标量误差"""
        bot = self.bots[player]
        evaluation = serialize_state_evaluation(
            predictions, value, player=player, sequence_id=sequence_id,
            model_metadata=getattr(bot, 'model_metadata', {}), policy_metadata=self.policy_metadata)
        target = self.style_targets.get(player)
        if target is not None:
            try:
                with torch.no_grad():
                    estimate = bot.opponent_style_predictor(state_repr)
                    if estimate.shape != (1, target.numel()) or target.ndim != 1:
                        raise ValueError('构筑预测与当前开局目标维度不匹配')
                    mse = (estimate[0] - target).square().mean().item()
                if not math.isfinite(mse):
                    raise ValueError('构筑预测误差非有限')
                evaluation['opponent_style_mse'] = mse
            except Exception as error:
                key = f'opponent_style_P{player}'
                self.failures[key] = self.failures.get(key, 0) + 1
                if self.failures[key] == 1:
                    print(f'⚠️ [Arena] P{player} 本帧构筑预测对照不可用：{error}')
        return evaluation

    def evaluate(self, snapshot, sequence_id, *, existing=None, snapshot_source='message_mirror'):
        """各方按自身可见信息推理；行动方已有预测直接复用，失败只记录一次告警"""
        result = {}
        existing = existing or {}
        # 被动观测不借用当前行动者候选，避免隐藏候选泄露与伪造本方决策
        state_snapshot = replace(snapshot, valid_actions=[])
        for player, bot in enumerate(self.bots):
            if bot is None:
                continue
            try:
                evaluation = existing.get(player)
                if evaluation is None:
                    observation = bot.encoder.encode(state_snapshot, player_id=player)
                    state_input = {key: value.to(bot.device) for key, value in observation.items()}
                    with torch.no_grad():
                        value, state_repr, predictions = bot.net.evaluate_state(state_input)
                    evaluation = self.serialize_prediction(player, sequence_id, value, state_repr, predictions)
                result[str(player)] = dict(evaluation, snapshot_source=snapshot_source)
            except Exception as error:
                previous = self.failures.get(str(player), 0)
                self.failures[str(player)] = previous + 1
                if previous == 0:
                    print(f'⚠️ [Arena] P{player} 状态预测不可用，保留原对局流程：{error}')
        return result


def record_frame_evaluations(logger, evaluator, snapshot, sequence_id, *,
                             previous_frame_count, existing=None, snapshot_source='message_mirror'):
    """只向刚刚成功记录的帧附加预测，不增删帧、不调用引擎或修改决策"""
    if evaluator is None or not logger.is_active or len(logger.thoughts) != previous_frame_count + 1:
        return
    logger.thoughts[-1]['evaluations'] = evaluator.evaluate(
        snapshot, sequence_id, existing=existing, snapshot_source=snapshot_source)
    logger.recording_metadata['evaluation_failures'] = dict(evaluator.failures)
