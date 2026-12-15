"""竞技场专用双视角状态评估：读取已记录快照，不查询 Core、不采样、不产生训练行"""

from dataclasses import replace
import math

import torch

from decision_evaluation import OPPONENT_EVIDENCE_MODE, serialize_state_evaluation


class ArenaStateEvaluator:
    """为模型侧的事件/决策快照补充终局预测，保持物理玩家与快照时点一致"""

    BATCH_SIZE = 8

    def __init__(self, bots, policy_metadata, opening_profiles=(None, None)):
        """按物理席绑定模型，每个模型用自己的编码器计算一次对手开局目标"""
        self.bots = tuple(bots)
        self.policy_metadata = dict(policy_metadata)
        self.failures = {}
        self.style_targets = {}
        self.style_status = {}
        self.pending = [[], []]
        self.pending_styles = [[], []]
        self.batch_limits = [self.BATCH_SIZE, self.BATCH_SIZE]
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

    def _record_failure(self, key, message):
        previous = self.failures.get(key, 0)
        self.failures[key] = previous + 1
        if previous == 0:
            print(message)

    def _serialize(self, player, sequence_id, value, predictions):
        return serialize_state_evaluation(
            predictions, value, player=player, sequence_id=sequence_id,
            model_metadata=getattr(self.bots[player], 'model_metadata', {}), policy_metadata=self.policy_metadata)

    @torch.no_grad()
    def serialize_prediction(self, player, sequence_id, value, state_repr, predictions):
        """旧预测头仅在本席出招时读取共享状态，公开牌预测走逐帧批处理"""
        evaluation = self._serialize(player, sequence_id, value, predictions)
        target = self.style_targets.get(player)
        if target is not None and getattr(self.bots[player], 'opponent_style_input_mode', None) is None:
            try:
                estimate = self.bots[player].opponent_style_predictor(state_repr)
                if target.ndim != 1 or estimate.shape != (1, target.numel()):
                    raise ValueError('构筑预测与当前开局目标维度不匹配')
                mse = (estimate - target).square().mean().item()
                if not math.isfinite(mse):
                    raise ValueError('构筑预测误差非有限')
                evaluation['opponent_style_mse'] = mse
            except Exception as error:
                self._record_failure(f'opponent_style_P{player}', f'⚠️ [Arena] P{player} 构筑预测对照不可用：{error}')
        return evaluation

    def queue_frame(self, snapshot, sequence_id, *, existing=None, observations=None, snapshot_source='message_mirror'):
        """立即编码当时的单席可见状态，只暂存有界数量的张量，不持有可变场面"""
        result = {}
        existing = existing or {}
        observations = observations or {}
        # 被动观测不借用当前行动者候选，避免隐藏候选泄露与伪造本方决策
        state_snapshot = replace(snapshot, valid_actions=[])
        for player, bot in enumerate(self.bots):
            if bot is None:
                continue
            try:
                evaluation = existing.get(player)
                if evaluation is not None:
                    entry = dict(evaluation, snapshot_source=snapshot_source)
                    result[str(player)] = entry
                    observation = observations.get(player)
                else:
                    entry = {'snapshot_source': snapshot_source}
                    observation = bot.encoder.encode_state(state_snapshot, player_id=player)
                    self.pending[player].append((observation, result, sequence_id, entry))
                    if len(self.pending[player]) >= self.batch_limits[player]:
                        self._flush_player(player)
            except Exception as error:
                self._record_failure(str(player), f'⚠️ [Arena] P{player} 状态预测不可用：{error}')
                continue
            if (player in self.style_targets
                    and getattr(bot, 'opponent_style_input_mode', None) == OPPONENT_EVIDENCE_MODE):
                try:
                    from deck_encoder import OPPONENT_EVIDENCE_KEYS
                    # 行动席复用出招前的 CPU 观测，其他帧复用本席状态观测，队列只保留公开牌所需字段
                    if observation is None:
                        observation = bot.encoder.encode_state(state_snapshot, player_id=player)
                    evidence = {key: observation[key] for key in OPPONENT_EVIDENCE_KEYS}
                    self.pending_styles[player].append((evidence, entry))
                    if len(self.pending_styles[player]) >= self.BATCH_SIZE:
                        self._flush_styles(player)
                except Exception as error:
                    self._record_failure(f'opponent_style_P{player}', f'⚠️ [Arena] P{player} 构筑预测对照不可用：{error}')
        return result

    def _flush_styles(self, player):
        rows, self.pending_styles[player] = self.pending_styles[player], []
        if rows:
            self._score_styles(player, rows)

    @torch.no_grad()
    def _score_styles(self, player, rows):
        """两席各自合批，目标只用于误差计算，结果仅写入录像副本"""
        bot = self.bots[player]
        try:
            from deck_encoder import encode_opponent_evidence
            batch = {key: torch.cat([row[0][key] for row in rows]) for key in rows[0][0]}
            estimate = bot.opponent_style_predictor(encode_opponent_evidence(bot.net, batch))
            target = self.style_targets[player]
            if target.ndim != 1 or estimate.shape != (len(rows), target.numel()):
                raise ValueError('构筑预测与当前开局目标维度不匹配')
            errors = (estimate - target).square().mean(dim=1).cpu().tolist()
        except Exception as error:
            if len(rows) == 1:
                self._record_failure(f'opponent_style_P{player}', f'⚠️ [Arena] P{player} 构筑预测对照不可用：{error}')
                return
        else:
            for (_, entry), mse in zip(rows, errors):
                if math.isfinite(mse):
                    entry.update(opponent_style_input_mode=OPPONENT_EVIDENCE_MODE, opponent_style_mse=mse)
                else:
                    self._record_failure(f'opponent_style_P{player}', f'⚠️ [Arena] P{player} 构筑预测误差非有限')
            return
        mid = len(rows) // 2
        self._score_styles(player, rows[:mid])
        self._score_styles(player, rows[mid:])

    def _flush_player(self, player):
        rows, self.pending[player] = self.pending[player], []
        if rows:
            self._score_rows(player, rows)

    @torch.no_grad()
    def _infer_rows(self, player, rows):
        bot = self.bots[player]
        batch = {key: torch.cat([row[0][key] for row in rows]).to(bot.device, non_blocking=True)
                 for key in rows[0][0]}
        value, _, predictions = bot.net.evaluate_state(batch)
        return value.cpu(), {key: t.cpu() for key, t in predictions.items()}

    def _score_rows(self, player, rows):
        try:
            value, predictions = self._infer_rows(player, rows)
        except Exception as error:
            if len(rows) == 1:
                self._record_failure(str(player), f'⚠️ [Arena] P{player} 状态预测不可用：{error}')
                return
            if isinstance(error, torch.OutOfMemoryError):
                self.batch_limits[player] = min(self.batch_limits[player], max(1, len(rows) // 2))
        else:
            for i, (_, result, sequence_id, entry) in enumerate(rows):
                try:
                    prediction = {key: t[i:i + 1] for key, t in predictions.items()}
                    measured = self._serialize(player, sequence_id, value[i:i + 1], prediction)
                    entry.update(measured)
                    result[str(player)] = entry
                except Exception as error:
                    self._record_failure(str(player), f'⚠️ [Arena] P{player} 状态预测不可用：{error}')
            return
        # 显存不足或混入损坏帧时缩小批量，保留其余有效帧
        mid = len(rows) // 2
        self._score_rows(player, rows[:mid])
        self._score_rows(player, rows[mid:])

    def flush(self):
        for player in (0, 1):
            self._flush_player(player)
            self._flush_styles(player)

    def evaluate(self, snapshot, sequence_id, *, existing=None, observations=None, snapshot_source='message_mirror'):
        """同步读取单帧，录像路径可在保存前合批补齐同一席的多帧"""
        result = self.queue_frame(snapshot, sequence_id, existing=existing, observations=observations,
                                  snapshot_source=snapshot_source)
        self.flush()
        return result


def record_frame_evaluations(logger, evaluator, snapshot, sequence_id, *,
                             previous_frame_count, existing=None, observations=None, snapshot_source='message_mirror'):
    """只向刚刚成功记录的帧附加预测，不增删帧、不调用引擎或修改决策"""
    if evaluator is None or not logger.is_active or len(logger.thoughts) != previous_frame_count + 1:
        return
    logger.thoughts[-1]['evaluations'] = evaluator.queue_frame(
        snapshot, sequence_id, existing=existing, observations=observations, snapshot_source=snapshot_source)
    logger.frame_evaluator = evaluator
    logger.recording_metadata['evaluation_failures'] = evaluator.failures
