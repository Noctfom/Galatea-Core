# ==================================================================================
#  Galatea AI Bot (Index Logic Fix)
#  修复了导致死锁的索引映射问题
# ==================================================================================

import torch
import torch.nn as nn
import os
import random
import struct
from checkpoint_utils import load_training_checkpoint, restore_model_state_strict
from selection_protocol import SELECTION_RESPONSE_MSGS, validate_selection_response
# 引入桥接后的 FeatureEncoder
try:
    from feature_encoder import GalateaEncoder as FeatureEncoder
except ImportError:
    # 兼容旧代码或测试环境
    from galatea_net import FeatureEncoder 

from galatea_net import GalateaNet

class AiBot:
    def __init__(self, device='cpu', net_config=None, initialize_network=True):
        """初始化 AI 控制器；中心推理 Worker 可跳过本地网络以节省内存"""
        if net_config is None:
            net_config = {'d_model': 256, 'n_heads': 4, 'n_layers': 2, 'vocab_size': 20000}

        self.device = device
        # 先让编码器严格核验语义资产，再分配模型参数
        self.encoder = FeatureEncoder()
        self.net = GalateaNet(net_config).to(device) if initialize_network else None
        if self.net is not None:
            self.net.eval() # 默认推理模式

    def load_model(self, path, expected_model_id=None, *, record_evaluations=False):
        """严格加载当前检查点，并可核验联盟训练要求的模型 UUID"""
        # 重用同一控制器时，读取失败也不能沿用上一份录像预测头
        self.opponent_style_predictor = None
        self.opponent_style_input_mode = None
        self.opponent_style_load_error = False
        if not os.path.exists(path):
            print(f"⚠️ 模型文件不存在: {path}")
            return False

        try:
            checkpoint = load_training_checkpoint(path, map_location=self.device)
            from checkpoint_utils import checkpoint_semantic_update, checkpoint_observation_history
            semantic_update = checkpoint_semantic_update(checkpoint)
            if semantic_update:
                print(f"♻️ [语义兼容] {semantic_update['message']}")
            observation_history = checkpoint_observation_history(checkpoint)
            if observation_history:
                print(f"♻️ [观测接续] {observation_history[-1]['message']}")
            if (
                expected_model_id is not None
                and checkpoint['model_id'] != expected_model_id
            ):
                raise PermissionError(
                    "模型 UUID 鉴权失败: "
                    f"期望 {expected_model_id}, 实际 {checkpoint['model_id']}"
                )

            from protocol_schema import apply_current_protocol_metadata
            saved_config = apply_current_protocol_metadata(checkpoint['net_config'])
            print(f"📦 发现内嵌配置: {saved_config}")
            self.net = GalateaNet(saved_config).to(self.device)
            restore_model_state_strict(self.net, checkpoint)
            self.net.eval()
            if record_evaluations:
                from checkpoint_utils import current_opponent_style_predictor
                from deck_encoder import OpponentStylePredictor
                try:
                    opening = self.net.opponent_opening
                    if opening is not None and opening.ready.item():
                        # 录像复用已发布的公开证据预测器，关闭策略调制时仍可独立评分
                        self.opponent_style_predictor = opening.predictor
                        self.opponent_style_input_mode = opening.predictor.input_mode
                    else:
                        # 旧版或尚未发布快照的模型仍可展示独立监督头的预测
                        saved = current_opponent_style_predictor(checkpoint)
                        if saved is not None and saved['update_steps'] > 0:
                            head = OpponentStylePredictor(self.net.d_model, input_mode=saved.get('input_mode'))
                            head.load_state_dict(saved['model_state_dict'], strict=True)
                            self.opponent_style_predictor = head.to(self.device).eval()
                            self.opponent_style_input_mode = saved.get('input_mode')
                except (TypeError, ValueError, RuntimeError) as error:
                    self.opponent_style_load_error = True
                    print(f'⚠️ [Arena] 无法读取录像用构筑预测头：{error}')
            # 仅保留轻量身份，不额外保留检查点权重或优化器
            self.model_metadata = {
                key: checkpoint.get(key)
                for key in ('model_id', 'model_prefix', 'iteration', 'train_step',
                            'checkpoint_format_version', 'model_protocol_version', 'training_stage')
            }
            self.model_metadata['net_config'] = dict(saved_config)
            self.model_metadata['observation_protocol_updates'] = observation_history
            self.model_metadata['source_protocol_schema_revision'] = checkpoint['protocol_schema_revision']
            self.model_metadata['source_protocol_schema_hash'] = checkpoint['protocol_schema_hash']
            from checkpoint_utils import get_training_lineage, checkpoint_stem
            self.model_metadata['training_lineage'] = get_training_lineage(checkpoint)
            self.model_metadata['display_name'] = checkpoint_stem(checkpoint)
            self.model_metadata['training_stage'] = checkpoint.get('training_stage', 'ppo')
            print(f"✅ 网络已自动重构并加载权重。")
            return True

        except Exception as e:
            print(f"❌ 加载模型失败: {e}")
            return False

    def get_action_and_value_from_tensor(self, obs_dict, valid_actions_list=None):
        """
        [训练专用 - Action Head版] 获取动作概率和价值
        """
        if self.net is None:
            raise RuntimeError("当前 AI 控制器未加载本地推理网络")
        # 1. 前向传播
        # logits: [B, MAX_ACTIONS] (已在网络内部Mask，无效动作是 -1e9)
        # value:  [B, 1]
        logits, value, v_input = self.net(obs_dict)
        
        # 2. 构建分布
        # Categorical 会自动对 logits 做 softmax
        # -1e9 的项概率会变成 0，不会被采样到
        dist = torch.distributions.Categorical(logits=logits)
        
        # 3. 采样
        action = dist.sample()
        
        # 返回: action(索引), log_prob, entropy(平均值), value
        return action, dist.log_prob(action), dist.entropy().mean(), value, v_input

    def get_decision(self, gamestate, msg_type, msg_args=None):
        if self.net is None:
            raise RuntimeError("当前 AI 控制器未加载本地推理网络")
        self.net.eval()
        snap = gamestate.get_snapshot(self.env)
        if not snap.valid_actions: return None

        tensor_dict = self.encoder.encode(snap, player_id=snap.global_data.to_play)
        
        with torch.no_grad():
            gpu_dict = {k: v.to(self.device) for k, v in tensor_dict.items()}
            
            # Logits 现在直接就是 [1, 120] 的动作分数
            logits, value = self.net(gpu_dict) 
            
            # 网络已经内置了 act_mask 并把无效槽位变成了 -1e9
            # 不需要手动切片，直接 Argmax，不可能选到 Padding
            temperature = 0.5
            probs = torch.softmax(logits[0] / temperature, dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            sel_idx = dist.sample().item()

        if sel_idx < len(snap.valid_actions):
            chosen = snap.valid_actions[sel_idx]
        else:
            # 兜底：理论上不会走到这里，除非所有动作都被 mask 了
            chosen = random.choice(snap.valid_actions)

        resp = self._pack_response(chosen, msg_type, msg_args)
        return resp

    def _pack_response(self, action, msg_type=0, msg_args=None):
        # ==========================================================
        # 优先检查动作是否携带有物理外挂（宏动作包裹）
        # 如果有 decision_bytes，说明这是经过 RuleBot 完美打包的套餐，直接透传
        # ==========================================================
        if hasattr(action, 'decision_bytes') and action.decision_bytes:
            response = action.decision_bytes
            if msg_type in SELECTION_RESPONSE_MSGS and msg_args is not None:
                validate_selection_response(msg_type, msg_args, response)
            return response
        # 字节选择消息的 response_value 只是候选语义，不能误走 set_responsei
        if (
            getattr(action, 'decision_value', None) is not None
            and msg_type not in SELECTION_RESPONSE_MSGS
        ):
            return int(action.decision_value)
        # ==========================================================
        # 1. 整型槽类 (调用 C++ set_responsei) - 绝对不能返回 bytes
        # 包含: 10(Battle), 11(Idle), 12(EffectYN), 13(YesNo), 
        #       14(Option), 16(Chain), 140~143(各类宣言)
        # ==========================================================
        if msg_type in [10, 11, 12, 13, 14, 16, 140, 141, 142, 143]:
            if msg_type in [10, 11]:
                return int((action.index << 16) | action.action_type)
            elif msg_type in [140, 141, 142]:
                return int(action.desc_id)
            else:
                return int(action.index)

        # ==========================================================
        # 2. 字节槽类 (调用 C++ set_responseb) - 必须带 count 字节
        # 包含: 15(SelectCard), 20(Tribute), 22(Counter), 26(Unselect)
        # ==========================================================
        elif msg_type in [15, 20, 22, 26]:
            if action.index < 0:
                # Cancel 指令 (-1)，转换为 4 字节的 0xFFFFFFFF
                response = int(-1).to_bytes(4, byteorder='little', signed=True)
                if msg_type in SELECTION_RESPONSE_MSGS and msg_args is not None:
                    validate_selection_response(msg_type, msg_args, response)
                return response
            if action.index > 255:
                raise ValueError(
                    f"Type {msg_type} 的响应索引 {action.index} 超出单字节协议范围"
                )
            # 兜底：数量(Count)=1, 后接选中的索引
            response = bytes([1, action.index])
            if msg_type in SELECTION_RESPONSE_MSGS and msg_args is not None:
                validate_selection_response(msg_type, msg_args, response)
            return response
        
        # ==========================================================
        # 3. 物理格子类 (Place / Disfield) - 严格的 3 字节
        # ==========================================================
        elif msg_type in [18, 24]:
            zone_id = action.index
            p = 0; l = 0x04; s = 0
            if zone_id & 16: p = 1
            if zone_id & 8:  l = 0x08
            s = zone_id & 0x7
            
            req_p = 0
            if msg_args and len(msg_args) > 0: req_p = msg_args[0] 
            
            raw_p = req_p if p == 0 else (1 - req_p)
            final_p = 1 if raw_p == 1 else 0
            return bytes([final_p, l, s])
            
        # 兜底防护：所有未知指令全部返回整数，防止字节野指针
        return int(action.index)
