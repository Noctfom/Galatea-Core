# ==================================================================================
#  Galatea Network Architecture (Transformer-based)
#  Project Galatea V3.0 - The Semantic Brain
# ==================================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from data_types import (
    ACTION_CONTEXT_DIM,
    ACTION_OPERATION_COUNT,
    ACTION_RESPONSE_BUCKETS,
    ACTION_SIGNATURE_BYTES,
    ACTION_TARGET_SLOTS,
    ActionOperation,
    CHAIN_CONTEXT_DIM,
    CARD_NUMERIC_FEATURE_DIM,
    CARD_RELATION_TYPE_COUNT,
    CARD_STATUS_BITS,
    CARD_TURN_FEATURE_DIM,
    PUBLIC_CHAIN_HIDDEN, PUBLIC_CHAIN_META_DIM,
    ACTION_TURN_FEATURE_DIM,
    FIELD_ZONE_BITS,
    GLOBAL_FEATURE_DIM,
    PHASE_CATEGORY_COUNT,
    PLAYER_CONTEXT_SLOTS,
    PLAYER_ROLE_COUNT,
    POSITION_CATEGORY_COUNT,
    SUMMON_METHOD_COUNT,
    ZONE_CATEGORY_COUNT,
)
from protocol_schema import (
    MODEL_PROTOCOL_VERSION,
    apply_current_protocol_metadata,
    candidate_context_version,
    opponent_film_version,
    self_style_version,
)
from deck_encoder import DeckCardFeatures, DeckEncoder, OpponentEvidenceTable, OpponentStylePredictor, SelfDeckStyles
from card_vocab import FIRST_CARD_TOKEN_ID
from deck_protocol import DeckSection, OPPONENT_EVIDENCE_MODE
from event_encoder import EventHistoryEncoder
from public_context_encoder import PublicContextEncoder
from auxiliary_heads import StructuredAuxiliaryHeads, scale_auxiliary_backbone_gradient
from goal_planner import GoalPlanner, PLAN_LATENT_DIM, PLAN_MAX_AMPLITUDE
from semantic_lookup import (
    LEGACY_SEMANTIC_REQUIREMENT_CAPACITY, SEMANTIC_REQUIREMENT_CAPACITY,
    SEMANTIC_REQUIREMENT_SLOTS, get_static_semantic_lookup,
)


FILM_SUBLAYER_COUNT = 2
FILM_PARAMETER_COUNT = 2
FILM_MAX_AMPLITUDE = 0.5
OPPONENT_POLICY_FILM_MAX_AMPLITUDE = 0.10


def expand_semantic_requirements(indices, width=None):
    """还原压缩条件编号，填充项不覆盖编号为零的真实条件"""
    if width is None:
        width = (LEGACY_SEMANTIC_REQUIREMENT_CAPACITY if indices.dtype == torch.int8
                 else SEMANTIC_REQUIREMENT_CAPACITY)
    flat_indices = indices.reshape(-1, indices.shape[-1]).long()
    # 所有填充写入独立废弃列，重复真实编号也只写入相同的值
    destinations = flat_indices.masked_fill(flat_indices < 0, width)
    expanded = torch.zeros(
        flat_indices.shape[0], width + 1, device=indices.device, dtype=torch.float32,
    )
    expanded.scatter_(1, destinations, torch.ones_like(flat_indices, dtype=torch.float32))
    return expanded[:, :width].reshape(*indices.shape[:-1], width)


class SemanticRequirementProjection(nn.Sequential):
    """保持旧列初始化和随机序列，新增列从零学习。"""

    def __init__(self, output_size):
        first = nn.Linear(LEGACY_SEMANTIC_REQUIREMENT_CAPACITY, 256)
        extra = SEMANTIC_REQUIREMENT_CAPACITY - first.in_features
        first.weight = nn.Parameter(F.pad(first.weight.detach(), (0, extra)))
        first.in_features = SEMANTIC_REQUIREMENT_CAPACITY
        super().__init__(first, nn.GELU(), nn.LayerNorm(256), nn.Linear(256, output_size))

    def active_weight(self, width):
        weight = self[0].weight[:, :width].contiguous()
        # 切片不享受 AMP 的叶参数缓存。保留同一前向中各语义分支共享一次转换的累加路径。
        if weight.dtype == torch.float32 and torch.is_autocast_cache_enabled():
            device = weight.device.type
            if hasattr(torch, 'get_autocast_dtype'):
                if torch.is_autocast_enabled(device):
                    weight = weight.to(torch.get_autocast_dtype(device))
            elif device == 'cuda' and torch.is_autocast_enabled():
                weight = weight.to(torch.get_autocast_gpu_dtype())
        return weight

    def forward(self, features, weight=None):
        if weight is None:
            weight = self.active_weight(features.shape[-1])
        hidden = F.linear(features, weight, self[0].bias)
        # 大批次及时释放首层结果，避免它与后两层输出同时驻留。
        hidden = self[1](hidden)
        hidden = self[2](hidden)
        return self[3](hidden)


def sum_embedding_vectors(embedding, indices):
    """直接求和引用向量，保留重复项、padding 数值及原有权重梯度。"""
    # CPU/ONNX 保留原算子；特殊 Embedding 配置也不改变原有行为。
    if (
        not indices.is_cuda
        or torch.onnx.is_in_onnx_export()
        or embedding.max_norm is not None
        or embedding.scale_grad_by_freq
        or embedding.sparse
        or indices.numel() == 0
    ):
        return embedding(indices).sum(dim=-2)

    flat_indices = indices.reshape(-1, indices.shape[-1])
    summed = F.embedding_bag(
        flat_indices,
        embedding.weight,
        mode='sum',
        padding_idx=embedding.padding_idx,
    )
    if embedding.padding_idx is not None:
        # Embedding 的 padding 行参与前向但不参与梯度；不能直接丢掉非零 padding。
        padding_count = flat_indices.eq(embedding.padding_idx).sum(
            dim=-1,
            keepdim=True,
        ).to(summed.dtype)
        summed.addcmul_(
            padding_count,
            embedding.weight[embedding.padding_idx].detach().unsqueeze(0),
        )
    return summed.reshape(*indices.shape[:-1], embedding.embedding_dim)


class SubseriesEncoder(nn.Module):
    """保留主系列向量，按每个字段内的主系列与子系列组合学习补充信息"""

    def __init__(self, width, semantic_width):
        super().__init__()
        # 独立初始化保证旧制品重复加载一致，不改变其他模块的随机序列
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            self.family = nn.Embedding(4096, 16, device='cpu')
            self.variant = nn.Embedding(16, 16, padding_idx=0, device='cpu')
            self.physical = nn.Linear(16, width, bias=False, device='cpu')
            self.semantic = nn.Linear(16, semantic_width, bias=False, device='cpu')

    def forward(self, codes, families, *, semantic):
        # 先配对再聚合，避免两组卡片交换子系列后仍产生完全相同的特征
        if codes.is_cuda and not torch.onnx.is_in_onnx_export() and codes.numel() >= 65536:
            # 大批次在低维空间一次生成组合表，避免逐效果展开四份向量并保存反传中间量
            variants = torch.cat((self.variant.weight[:1].detach(), self.variant.weight[1:]))
            pairs = (variants[:, None, :] * self.family.weight[None, :, :]).flatten(0, 1)
            pooled = F.embedding_bag(codes.reshape(-1, codes.shape[-1]), pairs, mode='sum')
            pooled = pooled.reshape(*codes.shape[:-1], self.family.embedding_dim)
        else:
            variants = torch.div(codes, 4096, rounding_mode='floor')
            pooled = (self.family(families) * self.variant(variants)).sum(dim=-2)
        return self.semantic(pooled) if semantic else self.physical(pooled)


class RunningMeanStd(nn.Module):
    # 动态记录输入的均值和方差，用于 RND 归一化
    def __init__(self, shape=()):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape))
        self.register_buffer("var", torch.ones(shape))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        
        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        self.var = M2 / tot_count
        self.count = tot_count

class SwiGLU(nn.Module):
    """
    现代化 SwiGLU 门控前馈网络 (取代传统 Linear->GELU->Linear)
    采用无偏置设计与 Tensor Core 硬件对齐优化
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, multiple_of=64):
        super().__init__()
        out_features = out_features or in_features
        # 如果未指定，采用业界标准的 8/3 缩放比例
        hidden_features = hidden_features or int(8 * in_features / 3)
        
        # 硬件级优化：自动向上补齐至 multiple_of (默认64) 的倍数，榨干显卡算力
        hidden_features = multiple_of * ((hidden_features + multiple_of - 1) // multiple_of)

        self.gate_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x):
        # 核心逻辑：SiLU(Gate) * Up -> Down
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class LayeredFiLMGenerator(nn.Module):
    """为每层注意力和前馈子层生成彼此独立的 FiLM 参数"""

    def __init__(
        self,
        condition_dim,
        d_model,
        n_layers,
        *,
        hidden_dim=128,
        zero_output=False,
    ):
        """初始化低秩分层条件投影，避免直接生成巨型全连接矩阵"""
        super().__init__()
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.condition_proj = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim, bias=False),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.layer_scale = nn.Parameter(
            torch.ones(
                1,
                self.n_layers,
                FILM_SUBLAYER_COUNT,
                hidden_dim,
            )
            + torch.randn(
                1,
                self.n_layers,
                FILM_SUBLAYER_COUNT,
                hidden_dim,
            ) * 0.02
        )
        self.output_proj = nn.Linear(
            hidden_dim,
            FILM_PARAMETER_COUNT * self.d_model,
        )
        if zero_output:
            nn.init.zeros_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)

    def forward(self, condition):
        """返回 `[B, layer, attention/ffn, gamma/beta, d_model]` 原始参数"""
        shared = self.condition_proj(condition).unsqueeze(1).unsqueeze(1)
        layer_context = shared * self.layer_scale
        # 投影末维已按缩放、平移连续排列，直接拆出参数维，避免重新堆叠整批数据
        return self.output_proj(layer_context).reshape(
            condition.shape[0], self.n_layers, FILM_SUBLAYER_COUNT, FILM_PARAMETER_COUNT, self.d_model
        )

class GalateaTransformerBlock(nn.Module):
    """单层游戏王思考核心：融合 FiLM 宏观调控、SwiGLU 门控逻辑 与 极速 SDPA"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        
        # 将 Q, K, V 合并为一个线性层，提速
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(in_features=d_model, multiple_of=64)

    def forward(self, x, padding_mask, film):
        """使用本层独立的注意力/前馈 FiLM 参数更新场面 token"""
        attention_gamma = film[:, 0, 0, :].unsqueeze(1)
        attention_beta = film[:, 0, 1, :].unsqueeze(1)
        ffn_gamma = film[:, 1, 0, :].unsqueeze(1)
        ffn_beta = film[:, 1, 1, :].unsqueeze(1)
        # --- 1. 意图调制 + 极速 SDPA (FlashAttention) ---
        residual = x
        x = self.norm1(x)
        x = x * (1.0 + attention_gamma) + attention_beta
        
        B, L, D = x.shape
        # 生成 QKV 并拆分
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # PyTorch SDPA 需要的 mask 是 True 代表保留，False 代表屏蔽
        # 你的 padding_mask 是 True 代表填充物(需屏蔽)，所以要取反 `~`
        attn_mask = (~padding_mask).unsqueeze(1).unsqueeze(2) if padding_mask is not None else None
        
        # 底层级加速调用
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x.transpose(1, 2).reshape(B, L, D)
        x = self.proj(x)
        x = residual + x

        # --- 2. 意图调制 + 深度门控前馈 ---
        residual = x
        x = self.norm2(x)
        x = x * (1.0 + ffn_gamma) + ffn_beta
        x = self.ffn(x)
        x = residual + x
        return x

class GalateaTransformerStack(nn.Module):
    """全层 Transformer 堆叠容器：用于完美承接 PyTorch 的 checkpoint 机制"""
    def __init__(self, d_model, n_heads, n_layers):
        super().__init__()
        self.layers = nn.ModuleList([
            GalateaTransformerBlock(d_model, n_heads) 
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x, padding_mask, film):
        """按层分发独立 FiLM 参数并执行 Transformer 堆叠"""
        for layer_index, layer in enumerate(self.layers):
            x = layer(x, padding_mask, film[:, layer_index])
        return self.final_norm(x)


class OrderedContextPool(nn.Module):
    """用局部顺序混合和注意力池化保留短序列中的先后关系"""

    def __init__(self, d_model, max_length):
        super().__init__()
        score_hidden = max(8, d_model // 4)
        self.position_embed = nn.Parameter(
            torch.randn(1, max_length, d_model) * 0.02
        )
        self.input_norm = nn.LayerNorm(d_model)
        self.local_mixer = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=3,
            padding=1,
            groups=d_model,
            bias=False,
        )
        self.channel_mixer = nn.Linear(d_model, d_model, bias=False)
        self.output_norm = nn.LayerNorm(d_model)
        self.attention_score = nn.Sequential(
            nn.Linear(d_model, score_hidden),
            nn.Tanh(),
            nn.Linear(score_hidden, 1, bias=False),
        )

    def forward(self, tokens, valid_mask):
        """按固定槽位编码相邻关系，并只汇聚掩码标记的有效项"""
        sequence_length = tokens.shape[1]
        mask = valid_mask.bool()
        mask_values = mask.unsqueeze(-1).to(tokens.dtype)

        ordered = (
            tokens + self.position_embed[:, :sequence_length, :]
        ) * mask_values
        local_context = self.local_mixer(
            self.input_norm(ordered).transpose(1, 2)
        ).transpose(1, 2)
        local_context = self.channel_mixer(F.gelu(local_context))
        mixed = self.output_norm(ordered + local_context) * mask_values

        scores = self.attention_score(mixed).squeeze(-1).float()
        scores = scores.masked_fill(~mask, -1.0e9)
        weights = torch.softmax(scores, dim=-1) * mask.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1.0e-6)
        return (
            mixed * weights.unsqueeze(-1).to(mixed.dtype)
        ).sum(dim=1)

class RNDModule(nn.Module): # 内在奖励模块：随机网络蒸馏 (RND),暂时不使用了，先留着代码
    def __init__(self, input_dim=512, hidden_dim=256, out_dim=128): 
        super().__init__()
        # Target 网络保持普通 MLP 且冻结，作为固定的随机指纹
        self.target = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim)
        )
        # Predictor 网络升级为 SwiGLU，加速追赶 target
        self.predictor = SwiGLU(input_features=input_dim, hidden_features=hidden_dim, out_features=out_dim)
        for param in self.target.parameters():
            param.requires_grad = False

        # Predictor network (努力模仿 Target)
        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        # 归一化输入特征 (防除 0)
        x_norm = (x - self.obs_norm.mean) / torch.sqrt(self.obs_norm.var + 1e-8)
        x_norm = torch.clamp(x_norm, -5.0, 5.0) # 截断极端值

        # 计算预测误差 (MSE) 作为内在奖励
        target_feat = self.target(x_norm)
        pred_feat = self.predictor(x_norm)
        return ((target_feat - pred_feat) ** 2).mean(dim=-1)

class CandidateSetScorer(nn.Module):
    """学习合法候选集合对每项相对评分的有界修正"""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.scale = width ** -0.5

    def forward(self, options, mask):
        count = mask.sum(dim=1, keepdim=True)
        weights = mask.to(options.dtype) / count.clamp_min(1).to(options.dtype)
        summary = torch.bmm(weights.unsqueeze(1), options)
        direction = summary * self.weight.tanh().to(options.dtype)
        scores = torch.bmm(options, direction.transpose(1, 2)).squeeze(-1)
        return (scores * self.scale).tanh().masked_fill(~(mask & (count > 1)), 0)


def _gather_rows(table, indices):
    """单席推理按行读取，避免历史 ONNX 为每个特征维度展开相同的行号"""
    if table.shape[0] == 1:
        return table[0].index_select(0, indices[0]).unsqueeze(0)
    return table.gather(1, indices.unsqueeze(-1).expand(-1, -1, table.shape[-1]))


class OpeningCardCondition(nn.Module):
    """按可见卡号和原持有者把己方开局逐卡表示对齐到实体槽"""

    def __init__(self, width, *, extra_sources=False):
        super().__init__()
        self.extra_sources = extra_sources
        self.entity_gate = nn.Parameter(torch.zeros(width))
        self.action_gate = nn.Parameter(torch.zeros(width))

    @staticmethod
    def _profile_tokens(batch):
        section = batch['deck_profile_section']
        valid = (
            batch['deck_profile_mask'].bool()
            & batch['deck_profile_initial_count'].gt(0)
            & (section.eq(int(DeckSection.MAIN)) | section.eq(int(DeckSection.EXTRA)))
        )
        return batch['deck_profile_card_idx'].masked_fill(~valid, 0)

    @staticmethod
    def _match(tokens, ids):
        # 先在短牌表上处理有效性，再分别匹配实体与动作，避免动作输入进入历史局面缓存
        matches = ids.unsqueeze(-1).eq(tokens.unsqueeze(1))
        unique = matches.sum(dim=-1, dtype=torch.int32).eq(1) & ids.ge(FIRST_CARD_TOKEN_ID)
        return matches.float().argmax(dim=-1), unique

    def forward(self, batch, features, tokens=None):
        # 同名副本共享开局条目，未知归属或只有控制权都不能确认为己方牌
        if tokens is None:
            tokens = self._profile_tokens(batch)
        index, unique = self._match(tokens, batch['card_idx'])
        eligible = unique & batch['padding_mask'].bool() & batch['card_owner_role'].eq(1)
        aligned = _gather_rows(features, index)
        return aligned.masked_fill(~eligible.unsqueeze(-1), 0)

    def extra_source_indices(self, batch, tokens=None):
        """只关联本席额外区特殊召唤的开局卡类，保留所有原始实体指针和效果槽"""
        if tokens is None:
            tokens = self._profile_tokens(batch)
        index, unique = self._match(tokens, batch['act_code'])
        # 区域编码 7 对应额外卡组，指针的空槽值等于实体容量
        eligible = (
            unique & batch['act_mask'].bool() & batch['player_context'][:, :1].eq(1)
            & batch['act_type'].eq(1) & batch['act_operation'].eq(int(ActionOperation.SPECIAL_SUMMON))
            & batch['act_controller'].eq(1) & batch['act_location'].eq(7)
            & batch['act_card_idx'].eq(batch['card_idx'].shape[1]).all(dim=-1)
            & batch['deck_profile_section'].gather(1, index).eq(int(DeckSection.EXTRA))
        )
        return index.masked_fill(~eligible, -1)


class SelfOpeningStyle(nn.Module):
    """为开局构筑提供独立的分层调制、共享状态与规划投影"""

    def __init__(self, d_model, n_layers):
        super().__init__()
        # 新分支独立初始化，不消耗原策略的随机序列
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            torch.default_generator.manual_seed(0)
            self.film_gen = LayeredFiLMGenerator(d_model, d_model, n_layers)
            self.film_gate = nn.Parameter(torch.zeros(
                1, n_layers, FILM_SUBLAYER_COUNT, FILM_PARAMETER_COUNT, d_model,
            ))
            self.state_proj = nn.Linear(d_model, d_model, bias=False)
            self.plan_proj = nn.Linear(d_model, PLAN_LATENT_DIM, bias=False)
            # 调制只关闭门值，保留生成器的非零输出以便门值收到梯度
            nn.init.zeros_(self.state_proj.weight)
            nn.init.zeros_(self.plan_proj.weight)

    def forward(self, opening_style, backbone_scale):
        """规划监督只缩放传回编码器的梯度，规划投影自身始终可学习"""
        plan_input = scale_auxiliary_backbone_gradient(opening_style, backbone_scale)
        return self.state_proj(opening_style), self.plan_proj(plan_input)


class OpponentOpeningStyle(SelfOpeningStyle):
    """对手与己方开局画像使用独立参数，在相同位置汇合"""

    SCALE = 0.25

    @staticmethod
    def bounded_projection(projected):
        """训练时保留高精度激活用于反传，前向仍按原精度汇入共享状态和规划器"""
        # 低精度 tanh 提前舍入到正负一会使局部梯度归零，推理无需保存反传中间量
        if torch.is_grad_enabled() and projected.dtype in (torch.bfloat16, torch.float16):
            return torch.tanh(projected.float()).to(projected.dtype)
        return torch.tanh(projected)

    def __init__(self, width, n_layers, vocab_size):
        super().__init__(width, n_layers)
        self.predictor = OpponentStylePredictor(width, input_mode=OPPONENT_EVIDENCE_MODE).requires_grad_(False)
        self.evidence = OpponentEvidenceTable(vocab_size, width)
        self.register_buffer('enabled', torch.ones((), dtype=torch.float32))
        self.register_buffer('ready', torch.zeros((), dtype=torch.float32))
        # 仅训练器可开启真值对照，普通推理和导出不接受私有输入
        self.allow_training_override = False

    @torch.no_grad()
    def install_predictor(self, state_dict):
        """只在轮次边界原位更新，保持采集和 PPO 复算所用的预测器一致"""
        self.predictor.load_state_dict(state_dict, strict=True)
        self.ready.fill_(1)

    def inactive_projection_parameters(self):
        if self.enabled.item():
            return ()
        return tuple(p for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def estimate(self, batch):
        features = self.evidence(batch)
        predicted = self.predictor(features)
        available = features[:, -3:].gt(0).any(dim=-1, keepdim=True) & self.ready.gt(0)
        if self.allow_training_override and 'opponent_opening_override' in batch:
            override = batch['opponent_opening_override']
            oracle = override[:, :1].eq(1)
            predicted = torch.where(oracle, override[:, 1:].float(), predicted)
            available = available | oracle
        active = available & self.enabled.gt(0)
        return torch.where(active, predicted, torch.zeros_like(predicted)), active


class OpponentPolicyFiLM(nn.Module):
    """用可见局面预测的对手风格弱调制策略意图"""

    def __init__(self, width):
        super().__init__()
        self.predictor = OpponentStylePredictor(width).requires_grad_(False)
        # 新增投影使用独立初始化，旧策略迁移后首次出招保持一致
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            rank = min(64, width)
            self.condition = nn.Linear(width, rank, bias=False, device='cpu')
            self.output = nn.Linear(rank, 2 * width, bias=False, device='cpu')
            nn.init.zeros_(self.output.weight)
        self.register_buffer('strength', torch.zeros((), dtype=torch.float32))

    @torch.no_grad()
    def publish(self, predictor, strength):
        """在采集轮之间更新预测器和调制强度，保留图捕获的张量地址"""
        if predictor.input_mode != self.predictor.input_mode:
            raise ValueError('对手风格预测头与策略调制的输入不一致')
        strength = float(strength)
        if not 0.0 <= strength <= 1.0:
            raise ValueError('对手风格调制强度须在 0 到 1 之间')
        self.predictor.load_state_dict(predictor.state_dict())
        self.strength.fill_(strength)

    def inactive_projection_parameters(self):
        """在轮次边界列出关闭调制时应暂停 Adam 更新的投影参数"""
        if self.strength.item() == 0.0:
            return self.condition.weight, self.output.weight
        return ()

    def forward(self, policy_state, visible_state, deck_film_mask):
        # 监督预测只读未经对手调制的可见局面，策略损失仅学习后续调制投影
        with torch.no_grad():
            style = self.predictor(visible_state)
        raw = self.output(F.silu(self.condition(style)))
        gamma, beta = torch.tanh(raw).to(policy_state.dtype).chunk(2, dim=-1)
        # 监督时按完整己方画像编码，关闭己方调制的样本沿用原策略
        enabled = deck_film_mask.reshape(-1, 1).to(policy_state.dtype)
        amplitude = enabled * (OPPONENT_POLICY_FILM_MAX_AMPLITUDE * self.strength)
        return policy_state + amplitude * (policy_state * gamma + beta)


def initial_chain_fact_weights(d_model):
    """在 CPU 上确定性创建处理事实的投影，接续时仅出口清零并隔离随机流"""
    with torch.random.fork_rng(devices=[]), torch.device('cpu'):
        torch.default_generator.manual_seed(0)
        entry = nn.Linear(2 * d_model + PUBLIC_CHAIN_META_DIM, PUBLIC_CHAIN_HIDDEN, bias=False)
        output = nn.Linear(PUBLIC_CHAIN_HIDDEN, d_model, bias=False)
        nn.init.zeros_(output.weight)
        return entry, output


class GalateaNet(DeckCardFeatures, nn.Module):
    def __init__(self, config):
        super().__init__()
        config = apply_current_protocol_metadata(config)
        self.model_protocol_version = MODEL_PROTOCOL_VERSION
        self.protocol_schema_revision = config['protocol_schema_revision']
        self.protocol_schema_hash = config['protocol_schema_hash']
        self.card_vocab_hash = config['card_vocab_hash']
        self.card_vocab_size = config['card_vocab_size']
        self.card_vocab_card_count = config['card_vocab_card_count']
        self.semantic_lookup_format_version = config[
            'semantic_lookup_format_version'
        ]
        self.semantic_lookup_hash = config['semantic_lookup_hash']
        self.semantic_lookup_card_count = config[
            'semantic_lookup_card_count'
        ]
        self.register_buffer(
            '_model_protocol_version',
            torch.tensor(MODEL_PROTOCOL_VERSION, dtype=torch.int32),
            persistent=True,
        )
        self.d_model = config.get('d_model', 512)
        self.n_heads = config.get('n_heads', 8)
        self.n_layers = config.get('n_layers', 6)
        self.vocab_size = config['vocab_size']

        semantic_lookup = get_static_semantic_lookup()
        # 静态表已校验编号边界。加载时按 16 列对齐，整轮宽度固定，不逐批读取 GPU 数据。
        self.requirement_width = max(
            LEGACY_SEMANTIC_REQUIREMENT_CAPACITY,
            ((len(semantic_lookup.requirement_to_index) + 15) // 16) * 16,
        )
        self.register_buffer(
            'code_dict',
            torch.from_numpy(semantic_lookup.code_dictionary),
            persistent=False,
        )
        # 静态语义随模型驻留一次，逐步观测只需传递卡片与效果槽身份
        semantic_buffers = {
            'semantic_category_table': semantic_lookup.category,
            'semantic_requirement_table': semantic_lookup.requirement,
            'semantic_setcode_table': semantic_lookup.setcode,
            'semantic_number_table': semantic_lookup.number,
            'semantic_reference_table': semantic_lookup.reference,
            'semantic_race_table': semantic_lookup.race,
            'semantic_attribute_table': semantic_lookup.attribute,
            'semantic_code_index_table': semantic_lookup.code_index,
            'semantic_effect_mask_table': semantic_lookup.effect_mask,
        }
        for name, array in semantic_buffers.items():
            self.register_buffer(
                name,
                torch.from_numpy(array),
                persistent=False,
            )
        
        # --- 1. 基础物理感知层 (Physical Embeddings) ---
        self.card_embed = nn.Embedding(self.vocab_size, self.d_model, padding_idx=0)
        self.feat_proj = nn.Linear(CARD_NUMERIC_FEATURE_DIM, self.d_model)
        # 第零行留空，单项按位号从一开始排列，末行给 Lua 的 ALL 常量
        self.race_embed = nn.Embedding(28, self.d_model, padding_idx=0)
        self.attr_embed = nn.Embedding(9, self.d_model, padding_idx=0)
        self.register_buffer('_race_bits', 1 << torch.arange(26), persistent=False)
        self.register_buffer('_attr_bits', 1 << torch.arange(7), persistent=False)
        self.setcode_embed = nn.Embedding(4096, self.d_model, padding_idx=0) 
        
        self.global_proj = nn.Linear(GLOBAL_FEATURE_DIM, self.d_model)
        self.player_role_embeds = nn.ModuleList(
            [
                nn.Embedding(PLAYER_ROLE_COUNT, self.d_model, padding_idx=0)
                for _ in range(PLAYER_CONTEXT_SLOTS)
            ]
        )
        self.phase_context_embed = nn.Embedding(
            PHASE_CATEGORY_COUNT,
            16,
            padding_idx=0,
        )
        self.phase_token_proj = nn.Linear(16, self.d_model, bias=False)
        self.zone_embed = nn.Embedding(
            ZONE_CATEGORY_COUNT,
            self.d_model,
            padding_idx=0,
        )
        self.position_embed = nn.Embedding(
            POSITION_CATEGORY_COUNT,
            self.d_model,
            padding_idx=0,
        )
        # V4 公共卡片状态使用紧凑投影，避免为每类 bit 建立庞大词表
        self.card_reason_proj = nn.Linear(32, self.d_model, bias=False)
        self.card_status_proj = nn.Linear(
            CARD_STATUS_BITS, self.d_model, bias=False
        )
        self.card_owner_role_embed = nn.Embedding(
            PLAYER_ROLE_COUNT, self.d_model, padding_idx=0
        )
        self.card_relation_type_embed = nn.Embedding(
            CARD_RELATION_TYPE_COUNT, self.d_model, padding_idx=0
        )
        self.card_counter_proj = nn.Linear(17, self.d_model, bias=False)
        self.field_zone_mask_proj = nn.Linear(
            FIELD_ZONE_BITS, self.d_model, bias=False
        )
        self.register_buffer(
            '_bit_masks',
            torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.long),
            persistent=False,
        )

        # ==========================================================
        # 2. 语义解析皮层 (Semantic Knowledge Modules)
        # ==========================================================
        self.d_sem = 128 # 语义特征在融合前所在的子空间维度
        
        # A. 主动作与 Hash (词表 4000，足以容纳目前的特殊效果)
        self.sem_cat_embed = nn.Embedding(4000, self.d_sem, padding_idx=0)
        self.code_vec_proj = nn.Sequential(
            nn.Linear(384, self.d_sem),
            nn.GELU(),
            nn.LayerNorm(self.d_sem)
        )
        # B. 发动条件与限制，预留完整词表权重
        self.sem_req_proj = SemanticRequirementProjection(self.d_sem)
        # C. 关联字段 (与基础 setcode 隔离，专用于效果对象)
        self.sem_setcode_embed = nn.Embedding(4096, self.d_sem, padding_idx=0)
        # D. 魔法数字参数 (4个脱敏数字的提取)
        self.sem_num_proj = nn.Linear(4, self.d_sem)

        self.final_slot_norm = nn.LayerNorm(self.d_model)
        self.effect_slot_embed = nn.Embedding(8, self.d_model)

        self.slot_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,  # 你的特征融合后维度 (假设 d_sem 等拼接后是 512)
            num_heads=self.n_heads, 
            batch_first=True
        )
        self.query_proj = nn.Linear(self.d_model, self.d_model) # 用于生成 Slot Attention 的查询向量
        
        # E. 最终融合成 d_model 宽度的降维打击转换器
        self.sem_fusion_proj = nn.Sequential(
            nn.Linear(self.d_sem, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.ReLU()
        )
        # ==========================================================

        # --- 3. Transformer Encoder (逻辑推演引擎) ---
        # 全局时局与卡组风格使用独立分层调制器，避免语义互相覆盖
        self.global_film_gen = LayeredFiLMGenerator(
            condition_dim=GLOBAL_FEATURE_DIM + 16,
            d_model=self.d_model,
            n_layers=self.n_layers,
            zero_output=True,
        )
        self.deck_film_gen = LayeredFiLMGenerator(
            condition_dim=self.d_model,
            d_model=self.d_model,
            n_layers=self.n_layers,
        )
        self.deck_film_gate = nn.Parameter(torch.zeros(
            1,
            self.n_layers,
            FILM_SUBLAYER_COUNT,
            FILM_PARAMETER_COUNT,
            self.d_model,
        ))
        self.deck_encoder = DeckEncoder(
            d_model=self.d_model,
            n_heads=self.n_heads,
        )
        
        # 2. 实例化定制的堆叠主干 (利用 config 字典解包)
        self.transformer = GalateaTransformerStack(
            d_model=self.d_model,
            n_heads=config['n_heads'],
            n_layers=config['n_layers']
        )

        # --- 4. Action Head (动作评估中枢) ---
        self.act_type_embed = nn.Embedding(256, self.d_model)
        self.desc_embed = nn.Embedding(1024, self.d_model)
        self.place_embed = nn.Embedding(33, self.d_model, padding_idx=0)
        self.action_operation_embed = nn.Embedding(
            ACTION_OPERATION_COUNT, self.d_model, padding_idx=0
        )
        self.action_summon_method_embed = nn.Embedding(
            SUMMON_METHOD_COUNT, self.d_model, padding_idx=0
        )
        self.action_response_embed = nn.Embedding(
            ACTION_RESPONSE_BUCKETS, self.d_model, padding_idx=0
        )
        self.action_signature_embeds = nn.ModuleList(
            [nn.Embedding(256, self.d_model) for _ in range(ACTION_SIGNATURE_BYTES)]
        )
        self.action_context_proj = nn.Linear(
            ACTION_CONTEXT_DIM, self.d_model, bias=False
        )
        self.action_target_value_proj = nn.Linear(2, self.d_model, bias=False)
        self.action_controller_embed = nn.Embedding(3, self.d_model, padding_idx=0)
        self.action_location_embed = nn.Embedding(
            ZONE_CATEGORY_COUNT,
            self.d_model,
            padding_idx=0,
        )
        self.action_sequence_embed = nn.Embedding(33, self.d_model, padding_idx=0)
        
        # 使用 SwiGLU 将 15 维的全局状态精准升维
        self.intent_proj = SwiGLU(in_features=self.d_model, hidden_features=512, out_features=self.d_model)
        self.option_proj = nn.Linear(self.d_model, self.d_model)

        self.v_norm = nn.LayerNorm(self.d_model)
        self.fusion_norm = nn.LayerNorm(self.d_model * 2) # 双塔拼接后是 d_model * 2
        # 连锁与历史使用顺序敏感聚合，避免位置向量在普通均值中被数学抵消
        self.chain_context_pool = OrderedContextPool(self.d_model, 12)
        self.history_context_pool = OrderedContextPool(self.d_model, 8)
        self.event_history_encoder = EventHistoryEncoder(self.d_model)
        self.public_context_encoder = PublicContextEncoder(self.d_model)
        # 零门控保证新历史分支初始时不改变既有策略，并允许训练逐步启用
        self.event_history_gate = nn.Parameter(
            torch.zeros(1, self.d_model)
        )
        self.chain_metadata_proj = nn.Linear(
            CHAIN_CONTEXT_DIM,
            self.d_model,
            bias=False,
        )

        self.register_buffer(
            "place_weights",
            torch.linspace(1.0, 0.2, ACTION_TARGET_SLOTS).view(
                1, 1, ACTION_TARGET_SLOTS, 1
            ),
        )

        # 新代码：处理拼接后的两倍特征 (d_model * 2)，执行更深度的逻辑门控
        self.policy_head = nn.Sequential(
            SwiGLU(in_features=self.d_model * 2, hidden_features=512, out_features=256),
            nn.Linear(256, 1)
        )

        # 新代码：SwiGLU 过滤无效特征，再接一个 Linear 映射为单个估值标量
        self.value_head = nn.Sequential(
            SwiGLU(in_features=self.d_model, hidden_features=512, out_features=256),
            nn.Linear(256, 1)
        )

        #self.rnd = RNDModule(input_dim=self.d_model)
        self.overlay_embed = nn.Embedding(self.vocab_size, self.d_model, padding_idx=0)
        self.pos_embed = nn.Parameter(torch.randn(1, 120, self.d_model) * 0.02) # 最大卡片数(SeqLen)是120

        for m in self.policy_head.modules():
            if isinstance(m, nn.Linear) and m.out_features == 1:
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.constant_(m.bias, 0.0)
                
        for m in self.value_head.modules():
            if isinstance(m, nn.Linear) and m.out_features == 1:
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.constant_(m.bias, 0.0)

        # 训练专用预测头最后初始化，避免改变既有策略/价值参数的随机初始化顺序
        self.auxiliary_heads = StructuredAuxiliaryHeads(self.d_model)
        # 目标规划器通过零门控分别进入策略与价值，初始化时保持既有输出不变
        self.goal_planner = GoalPlanner(
            self.d_model,
            GLOBAL_FEATURE_DIM + self.phase_context_embed.embedding_dim,
        )
        self.plan_policy_proj = nn.Linear(
            PLAN_LATENT_DIM,
            self.d_model,
            bias=False,
        )
        self.plan_value_proj = nn.Linear(
            PLAN_LATENT_DIM,
            self.d_model,
            bias=False,
        )
        self.plan_policy_gate = nn.Parameter(torch.zeros(1, self.d_model))
        self.plan_value_gate = nn.Parameter(torch.zeros(1, self.d_model))
        # 追加模块使已有参数在 Adam 中的顺序稳定，零初始化保留接续时的策略
        self.candidate_set_scorer = (
            CandidateSetScorer(self.d_model) if candidate_context_version(config) else None
        )
        self.opponent_policy_film = (
            OpponentPolicyFiLM(self.d_model) if opponent_film_version(config) == 1 else None
        )
        self.subseries = SubseriesEncoder(self.d_model, self.d_sem)
        self.opening_style = (
            SelfOpeningStyle(self.d_model, self.n_layers) if self_style_version(config) else None
        )
        self.opponent_opening = (
            OpponentOpeningStyle(self.d_model, self.n_layers, self.vocab_size)
            if opponent_film_version(config) == 2 else None
        )
        # 逐卡出口放在已有模块之后，接续时保留旧优化器的参数顺序
        version = self_style_version(config)
        self.opening_cards = OpeningCardCondition(self.d_model, extra_sources=version >= 3) if version >= 2 else None

        # 两个新投影放在参数表末尾，旧模型接续时初始贡献为零，首步即可获得梯度
        # 隔离 Linear 构造时的随机初始化，保留接续后的采样与批次打乱顺序
        with torch.random.fork_rng(devices=[]), torch.device('cpu'):
            self.card_turn_proj = nn.Linear(CARD_TURN_FEATURE_DIM, self.d_model, bias=False)
            self.action_turn_proj = nn.Linear(ACTION_TURN_FEATURE_DIM, self.d_model, bias=False)
            nn.init.zeros_(self.card_turn_proj.weight)
            nn.init.zeros_(self.action_turn_proj.weight)
        # 固定查表直接展开字节，避免为每个多选目标构造八份长整数中间张量
        self.register_buffer('_turn_bits', (torch.arange(256)[:, None] & self._bit_masks).ne(0).float(),
                             persistent=False)

        # 同一份旧权重在不同进程内接续时使用一致的初始投影，不推进主采样器
        self.chain_fact_in, self.chain_fact_out = initial_chain_fact_weights(self.d_model)

    def _public_chain_context(self, facts):
        """先逐行绑定来源、移动卡和处理事实，再汇合到当前局面"""
        indices = facts.long()
        source = self.card_embed(indices[..., 0])
        moved = self.card_embed(indices[..., 5])
        fields = torch.cat((indices[..., 1:5], indices[..., 6:]), dim=-1)
        meta = self._turn_bits[fields].flatten(2)
        # 线性求和会抹平两条记录交换移动卡的差别，非线性必须放在合并之前
        rows = F.silu(self.chain_fact_in(torch.cat((source, moved, meta), dim=-1)))
        valid = indices[..., 10:11].ne(0).to(rows.dtype)
        pooled = (rows * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1).sqrt()
        return self.chain_fact_out(pooled)

    def _turn_name_features(self, packed):
        """按我方和对方依次展开三种发动标志与八个已知槽，未知槽单独保留"""
        bits = self._turn_bits[packed.long()]
        return torch.cat((bits[..., 0, :3], bits[..., 1, :],
                          bits[..., 2, :3], bits[..., 3, :]), dim=-1)

    def refresh_opponent_evidence(self):
        """装载权重或完成一轮更新后重建可见卡片缓存"""
        if self.opponent_opening is not None:
            self.opponent_opening.evidence.refresh(self)

    @staticmethod
    def _mask_features(masks, bits, embedding):
        """场面、卡组和宣言共享位含义，多位取均值，空掩码始终为零"""
        active = torch.bitwise_and(masks.long().unsqueeze(-1), bits).ne(0).to(embedding.weight.dtype)
        weights = active / active.sum(dim=-1, keepdim=True).clamp(min=1)
        return weights @ embedding.weight[1:-1]

    def _setcode_features(self, codes, *, semantic=False):
        """四个系列槽各自保留完整的十六位编号"""
        codes = codes.long()
        families = torch.bitwise_and(codes, 0xFFF)
        embedding = self.sem_setcode_embed if semantic else self.setcode_embed
        return (sum_embedding_vectors(embedding, families)
                + self.subseries(codes, families, semantic=semantic))

    def process_semantics(
        self,
        sem_cat,
        sem_req,
        sem_sc,
        sem_num,
        sem_ref,
        sem_race,
        sem_attr,
        sem_code_idx,
        sem_mask,
        feat_vecs=None,
        return_slots=False,
        requirement_weight=None,
    ):
        """聚合 Lua 代码语义；按需同时返回保留槽身份的效果向量"""
        cat_v = sum_embedding_vectors(self.sem_cat_embed, sem_cat.long())
        
        # 残差融合代码语义
        sem_code_vec = F.embedding(sem_code_idx.long(), self.code_dict)
        code_v = self.code_vec_proj(sem_code_vec)
        cat_v = cat_v + code_v
        
        if sem_req.dtype in (torch.int8, torch.int16) or sem_req.shape[-1] == SEMANTIC_REQUIREMENT_SLOTS:
            req_multi_hot = expand_semantic_requirements(sem_req, self.requirement_width)
        else:
            if sem_req.shape[-1] not in (LEGACY_SEMANTIC_REQUIREMENT_CAPACITY, SEMANTIC_REQUIREMENT_CAPACITY):
                raise ValueError('invalid dense semantic requirement width')
            if sem_req.shape[-1] != self.requirement_width:
                requirement_weight = None
            req_multi_hot = sem_req.to(torch.float32)
            
        req_v = self.sem_req_proj(req_multi_hot, requirement_weight)
        sc_v = self._setcode_features(sem_sc, semantic=True)
        num_v = self.sem_num_proj(sem_num.to(torch.float32))
        
        sem_base = cat_v + req_v + sc_v + num_v 
        sem_base_512 = self.sem_fusion_proj(sem_base) 
        
        safe_sem_ref = torch.clamp(sem_ref.long(), 0, self.vocab_size - 1)
        ref_v = sum_embedding_vectors(self.card_embed, safe_sem_ref)
        race_v = sum_embedding_vectors(self.race_embed, sem_race.long())
        attr_v = sum_embedding_vectors(self.attr_embed, sem_attr.long())
        
        slot_positions = torch.arange(
            sem_base_512.shape[2],
            device=sem_base_512.device,
        )
        slot_position_v = self.effect_slot_embed(slot_positions).view(
            1, 1, -1, self.d_model
        )
        # 效果槽身份使 used_effect_mask 的第 N 位能够对应到第 N 个语义效果
        slot_v = sem_base_512 + ref_v + race_v + attr_v + slot_position_v
        
        B, N, S, D = slot_v.shape
        valid_semantic_slots = sem_mask.view(B * N, S)
        empty_semantic_rows = ~valid_semantic_slots.any(dim=1)
        # 全掩码注意力在部分 ONNX 后端会产生 NaN；临时开放零值哨兵，聚合后再归零
        fallback_slot = torch.arange(S, device=sem_mask.device).eq(0).view(1, S)
        safe_semantic_slots = valid_semantic_slots | (
            empty_semantic_rows.unsqueeze(1) & fallback_slot
        )
        slot_v_flat = slot_v.view(B * N, S, D)
        slot_v_flat = slot_v_flat * valid_semantic_slots.unsqueeze(-1)
        
        # 【核心】：如果有物理特征传入，用物理特征去查；否则用默认意图查
        if feat_vecs is not None:
            query_raw = feat_vecs.view(B * N, self.d_model)
            query = self.query_proj(query_raw).view(B * N, 1, D)
        else:
            query = sem_base_512[:, :, 0, :].view(B * N, 1, D)
        
        # 【核心】：构建 Padding Mask，屏蔽全 0 的无效效果槽
        key_padding_mask = ~safe_semantic_slots # PyTorch中True代表忽略

        attn_out = self.slot_attention(
            query, slot_v_flat, slot_v_flat, 
            # 保留原注意力计算路径，省去无人使用的跨头权重平均
            key_padding_mask=key_padding_mask, average_attn_weights=False,
        )[0]
        
        card_sem_v = self.final_slot_norm(attn_out.view(B, N, D))
        card_sem_v = card_sem_v.masked_fill(
            empty_semantic_rows.view(B, N, 1),
            0.0,
        )
        if return_slots:
            return card_sem_v, slot_v
        return card_sem_v

    def lookup_static_semantics(self, card_ids, effect_slots=None):
        """按卡片 token 与可选效果槽身份还原完整静态语义张量"""
        safe_card_ids = card_ids.long().clamp(
            0,
            self.semantic_category_table.shape[0] - 1,
        )
        semantic_inputs = (
            self.semantic_category_table[safe_card_ids],
            self.semantic_requirement_table[safe_card_ids],
            self.semantic_setcode_table[safe_card_ids],
            self.semantic_number_table[safe_card_ids],
            self.semantic_reference_table[safe_card_ids],
            self.semantic_race_table[safe_card_ids],
            self.semantic_attribute_table[safe_card_ids],
            self.semantic_code_index_table[safe_card_ids],
        )
        semantic_mask = self.semantic_effect_mask_table[safe_card_ids]

        # 复刻旧编码器的空语义哨兵，保证隐藏卡与空槽数值完全一致
        empty_rows = ~semantic_mask.any(dim=-1)
        fallback_slot = torch.arange(
            semantic_mask.shape[-1],
            device=semantic_mask.device,
        ).eq(0)
        semantic_mask = semantic_mask | (
            empty_rows.unsqueeze(-1) & fallback_slot
        )

        if effect_slots is not None:
            slot_ids = effect_slots.long()
            safe_slot_ids = (slot_ids - 1).clamp(
                0,
                semantic_mask.shape[-1] - 1,
            )
            selected_valid = torch.gather(
                semantic_mask,
                -1,
                safe_slot_ids.unsqueeze(-1),
            ).squeeze(-1)
            known_slots = (
                (slot_ids > 0)
                & (slot_ids <= semantic_mask.shape[-1])
                & selected_valid
            )
            focused_mask = torch.nn.functional.one_hot(
                safe_slot_ids,
                num_classes=semantic_mask.shape[-1],
            ).to(torch.bool)
            focus_selector = known_slots.unsqueeze(-1)
            semantic_mask = (
                (focused_mask & focus_selector)
                | (semantic_mask & ~focus_selector)
            )
        return (*semantic_inputs, semantic_mask)

    def _unpack_bit_bytes(self, packed):
        """把轨迹中的紧凑字节无损展开为供线性层使用的逐位特征"""
        expanded = torch.bitwise_and(
            packed.long().unsqueeze(-1),
            self._bit_masks,
        ).ne(0)
        return expanded.flatten(start_dim=-2).to(torch.float32)

    def _deck_profile_inputs(self, batch_dict, *, opening=False):
        """开局以抽起手前的投入数为余量，完全不读取局内余量或场面"""
        card_features = self.deck_card_features(
            batch_dict['deck_profile_card_idx'].long(),
            batch_dict['deck_profile_race'].long(),
            batch_dict['deck_profile_attr'].long(),
            batch_dict['deck_profile_setcodes'].long(),
        )
        initial_count = batch_dict['deck_profile_initial_count']
        return (
            card_features,
            batch_dict['deck_profile_section'],
            initial_count,
            initial_count if opening else batch_dict['deck_profile_remaining_count'],
            batch_dict['deck_profile_mask'],
        )

    # 逐卡语义投影的低精度误差可能被构筑编码器放大，单路和双路都从投影开始使用 FP32
    @torch.autocast('cpu', enabled=False)
    @torch.autocast('cuda', enabled=False)
    def encode_deck_profile(self, batch_dict, *, return_per_card=True, opening=False):
        """默认按当前余量编码，开局模式只读静态牌表并可返回逐卡表示"""
        inputs = self._deck_profile_inputs(batch_dict, opening=opening)
        return self.deck_encoder(*inputs, return_per_card=return_per_card)

    def encode_self_opening_style(self, batch_dict):
        """只读取构筑静态字段，按本次调用的模型权重编码开局风格"""
        return self.encode_deck_profile(batch_dict, opening=True, return_per_card=False)[0]

    def encode_self_current_style(self, batch_dict):
        """按原始投入与当前余量编码，缺少余量时不以开局值代替"""
        return self.encode_deck_profile(batch_dict, return_per_card=False)[0]

    @torch.autocast('cpu', enabled=False)
    @torch.autocast('cuda', enabled=False)
    def encode_self_styles(
        self, batch_dict, *, return_opening_cards=False,
    ) -> SelfDeckStyles | tuple[SelfDeckStyles, torch.Tensor]:
        """开局、当前余量和可选的开局逐卡表示共享一次静态特征投影"""
        return self.deck_encoder.encode_styles(
            *self._deck_profile_inputs(batch_dict), return_opening_cards=return_opening_cards,
        )

    def encode_event_history(self, batch_dict, requirement_weight=None):
        """编码可见事件历史，并复用模型侧静态 Lua 语义资产"""
        source_card_ids = batch_dict['event_card_idx'].long()
        source_semantic = (
            self.card_embed(source_card_ids)
            + self.process_semantics(
                *self.lookup_static_semantics(
                    source_card_ids,
                    batch_dict['event_effect_slot'],
                ),
                None,
                requirement_weight=requirement_weight,
            )
        )
        target_card_ids = batch_dict['event_target_card_idx'].long()
        target_semantic = (
            self.card_embed(target_card_ids)
            + self.summarize_deck_code_semantics(target_card_ids)
        )
        if 'event_public_code' in batch_dict:
            notification_cards = F.embedding(
                batch_dict['event_public_code'].long(),
                self.card_embed.weight[:, :self.public_context_encoder.width],
            )
            source_semantic = source_semantic + self.public_context_encoder.encode_notifications(batch_dict, notification_cards)
        return self.event_history_encoder(
            batch_dict,
            source_semantic,
            target_semantic,
        )

    def encode_public_context(self, batch):
        """直接选择已知单槽代码行，避免为每条提示重复计算8槽注意力"""
        width = self.public_context_encoder.width
        cards = F.embedding(batch['hint_card_idx'].long(), self.card_embed.weight[:, :width])
        slots = batch['hint_semantic_slot'].long()
        card_ids = batch['hint_semantic_card_idx'].long()
        code_rows = self.semantic_code_index_table[card_ids, (slots - 1).clamp(min=0)]
        known = slots.gt(0) & self.semantic_effect_mask_table[card_ids, (slots - 1).clamp(min=0)]
        codes = self.code_vec_proj(F.embedding(code_rows.long(), self.code_dict))[..., :width]
        codes = codes * known.unsqueeze(-1)
        decks = F.embedding(batch['known_deck_idx'].long(), self.card_embed.weight[:, :width])
        return self.public_context_encoder(batch, cards, codes, decks)

    def encode_current_context(self, batch):
        """当前事实沿用公开通知的全部已学参数，旧观测缺省为空上下文"""
        if 'current_context_mask' not in batch:
            return None
        cards = F.embedding(
            batch['current_context_code'].long(),
            self.card_embed.weight[:, :self.public_context_encoder.width],
        )
        return self.public_context_encoder.encode_current_context(batch, cards)

    def build_layered_film(
        self,
        global_context,
        deck_style,
        deck_film_mask,
        opening_style=None,
        profile_valid=None,
        opponent_style=None,
        opponent_active=None,
    ):
        """全局、当前和开局分别生成调制量，合并后统一限制幅度"""
        global_film = self.global_film_gen(global_context)
        mask = deck_film_mask.to(deck_style.dtype).reshape(-1, 1)
        deck_film = self.deck_film_gen(deck_style * mask)
        deck_film = deck_film * mask.reshape(-1, 1, 1, 1, 1)
        deck_gate = torch.tanh(self.deck_film_gate)
        combined = global_film + deck_gate * deck_film
        if self.opening_style is not None:
            if opening_style is None or profile_valid is None:
                raise ValueError('双路构筑调制需要开局向量和画像有效标记')
            # 两路共用本局调制开关，空开局画像还需屏蔽生成器内部的偏置
            enabled = mask * profile_valid.reshape(-1, 1).to(mask.dtype)
            raw = self.opening_style.film_gen(opening_style * enabled)
            combined = combined + torch.tanh(self.opening_style.film_gate) * (
                raw * enabled.reshape(-1, 1, 1, 1, 1)
            )
        if self.opponent_opening is not None and opponent_style is not None:
            branch = self.opponent_opening
            # 无证据时连同生成器偏置一起关闭，对照局同时关闭双方的构筑调制
            active = (mask * opponent_active.to(mask.dtype)).reshape(-1, 1, 1, 1, 1)
            raw = branch.film_gen(opponent_style)
            combined = combined + branch.SCALE * torch.tanh(branch.film_gate) * torch.tanh(raw) * active
        return FILM_MAX_AMPLITUDE * torch.tanh(combined)

    def forward(
        self,
        batch_dict,
        auxiliary_actions=None,
        auxiliary_backbone_scale=0.0,
        return_evaluation=False,
        state_evaluation_only=False,
    ):
        # --- 全局状态调制器 ---
        phase_context = self.phase_context_embed(
            batch_dict['phase'][:, 0].long()
        )
        # 新模型共用逐卡投影，旧模型保持单路读取
        self_opening_style = profile_valid = opening_plan = opening_cards = None
        if self.opening_style is None:
            self_current_style = self.encode_self_current_style(batch_dict)
            style_state = self_current_style
        else:
            if self.opening_cards is None:
                self_opening_style, self_current_style = self.encode_self_styles(batch_dict)
            else:
                styles, features = self.encode_self_styles(batch_dict, return_opening_cards=True)
                self_opening_style, self_current_style = styles
                profile_tokens = self.opening_cards._profile_tokens(batch_dict)
                opening_cards = self.opening_cards(batch_dict, features, profile_tokens)
            profile_valid = batch_dict['deck_profile_mask'].bool().any(dim=1)
            opening_state, opening_plan = self.opening_style(self_opening_style, auxiliary_backbone_scale)
            style_state = self_current_style + opening_state
        opponent_style = opponent_active = None
        if self.opponent_opening is not None:
            branch = self.opponent_opening
            opponent_style, opponent_active = branch.estimate(batch_dict)
            state, plan = branch(opponent_style, auxiliary_backbone_scale)
            style_state = style_state + branch.SCALE * branch.bounded_projection(state)
            opening_plan = opening_plan + branch.SCALE * branch.bounded_projection(plan)
        film_context = torch.cat(
            [batch_dict['global'], phase_context],
            dim=-1,
        )
        layered_film = self.build_layered_film(
            film_context,
            self_current_style,
            batch_dict['deck_film_mask'],
            self_opening_style,
            profile_valid,
            opponent_style,
            opponent_active,
        )

        # 物理基础感知
        x_code = self.card_embed(batch_dict['card_idx'])
        x_alias = self.card_embed(batch_dict['card_alias_idx'].long())
        x_overlay = self.overlay_embed(batch_dict['card_overlay_idx'])
        overlay_rest_idx = batch_dict['card_overlay_rest_idx'].long()
        overlay_rest_mask = overlay_rest_idx.ne(0).unsqueeze(-1)
        x_overlay_rest = self.overlay_embed(overlay_rest_idx)
        x_overlay_rest = (x_overlay_rest * overlay_rest_mask).sum(dim=-2) / (
            overlay_rest_mask.sum(dim=-2).clamp(min=1).to(x_overlay_rest.dtype)
        )
        x_feat = self.feat_proj(batch_dict['card_feats'])
        x_race = self._mask_features(batch_dict['card_race'], self._race_bits, self.race_embed)
        x_attr = self._mask_features(batch_dict['card_attr'], self._attr_bits, self.attr_embed)
        x_setcode = self._setcode_features(batch_dict['card_setcodes'])
        x_reason = self.card_reason_proj(
            self._unpack_bit_bytes(batch_dict['card_reason_bytes'])
        )
        x_status = self.card_status_proj(
            batch_dict['card_status_bits'].to(torch.float32)
        )
        turn_facts = batch_dict['card_turn_facts']
        entry = self._turn_bits[turn_facts[..., 0].long()][..., :2]
        x_status = x_status + self.card_turn_proj(torch.cat((
            entry, self._turn_name_features(turn_facts[..., 1:]),
        ), dim=-1))
        x_owner = self.card_owner_role_embed(
            batch_dict['card_owner_role'].long()
        )
        counter_input = torch.cat(
            [
                self._unpack_bit_bytes(batch_dict['card_counter_type_bytes']),
                batch_dict['card_counter_value'].to(torch.float32).unsqueeze(-1),
            ],
            dim=-1,
        )
        counter_mask = batch_dict['card_counter_type_bytes'].ne(0).any(dim=-1).unsqueeze(-1)
        x_counter_slots = self.card_counter_proj(counter_input)
        x_counter = (x_counter_slots * counter_mask).sum(dim=-2) / (
            counter_mask.sum(dim=-2).clamp(min=1).to(x_counter_slots.dtype)
        )

        # 接入语义大脑；生产路径只携带 card_idx，旧展开路径仅保留给数值等价测试
        requirement_weight = self.sem_req_proj.active_weight(self.requirement_width)
        if 'sem_category' in batch_dict:
            x_sem, x_sem_slots = self.process_semantics(
                batch_dict['sem_category'], batch_dict['sem_req'],
                batch_dict['sem_setcode'], batch_dict['sem_number'],
                batch_dict['sem_ref'], batch_dict['sem_race'], batch_dict['sem_attr'],
                batch_dict['sem_code_idx'], batch_dict['sem_mask'], x_feat,
                return_slots=True, requirement_weight=requirement_weight,
            )
        else:
            x_sem, x_sem_slots = self.process_semantics(
                *self.lookup_static_semantics(batch_dict['card_idx']),
                x_feat,
                return_slots=True, requirement_weight=requirement_weight,
            )
        # 全息物理与语义的大一统！
        x_zone = self.zone_embed(batch_dict['card_zone'].long())
        x_position = self.position_embed(batch_dict['card_position'].long())
        x_base = (
            x_code + x_alias + x_overlay + x_overlay_rest + x_feat
            + x_race + x_attr + x_setcode + x_reason + x_status
            + x_owner + x_counter + x_sem + x_zone + x_position
        )
        if opening_cards is not None:
            x_base = x_base + opening_cards * self.opening_cards.entity_gate.tanh()
        public_context = 0
        if 'hint_mask' in batch_dict:
            host_context, public_state_context = self.encode_public_context(batch_dict)
            x_base = x_base + host_context
            public_context = public_state_context.unsqueeze(1)
        current_context = self.encode_current_context(batch_dict)
        if current_context is not None:
            public_context = public_context + current_context[:, :1]
        relation_idx = batch_dict['card_relation_idx'].long()
        relation_type = batch_dict['card_relation_type'].long()
        batch_size, card_count, relation_count = relation_idx.shape
        relation_padding = torch.zeros(
            batch_size, 1, self.d_model, device=x_base.device, dtype=x_base.dtype
        )
        relation_source = torch.cat([x_base, relation_padding], dim=1)
        flat_relation_idx = relation_idx.clamp(0, card_count).reshape(
            batch_size, card_count * relation_count
        )
        gathered_relations = _gather_rows(relation_source, flat_relation_idx)
        relation_mask = (
            relation_type.ne(0) & relation_idx.ge(0) & relation_idx.lt(card_count)
        ).unsqueeze(-1)
        # 在独立的行读取结果上完成加法和遮罩，再恢复关系维度，避免反向传播复制整个视图
        gathered_relations.add_(self.card_relation_type_embed(relation_type.flatten(1)))
        gathered_relations.mul_(relation_mask.flatten(1, 2))
        x_relation = gathered_relations.view(batch_size, card_count, relation_count, self.d_model).sum(dim=-2) / (
            relation_mask.sum(dim=-2).clamp(min=1).to(gathered_relations.dtype)
        )
        del gathered_relations
        x = x_base + x_relation
        seq_len = x.shape[1]
        x = x + self.pos_embed[:, :seq_len, :]
        
        # --- Transformer 局势推演 ---
        src_mask = ~batch_dict['padding_mask']
        # 空实体局面给注意力保留一个占位，避免静态图对全遮挡行求 softmax
        empty = src_mask.all(dim=1, keepdim=True)
        attention_mask = torch.cat((src_mask[:, :1] & ~empty, src_mask[:, 1:]), dim=1)
        
        if self.training:
            # 强行向 PyTorch 声明这是一个需要计算梯度的连续隐空间，同时带入控制信号
            memory = checkpoint(
                self.transformer,
                x,
                attention_mask,
                layered_film,
                use_reentrant=False,
            )
        else:
            memory = self.transformer(x, attention_mask, layered_film)
        
        # --- 全局局面掌控 ---
        player_context = batch_dict['player_context'].long()
        player_role_embed = sum(
            embedding(player_context[:, slot])
            for slot, embedding in enumerate(self.player_role_embeds)
        )
        g_embed = (
            self.global_proj(batch_dict['global'])
            + player_role_embed
            + self.phase_token_proj(phase_context)
            + self.field_zone_mask_proj(
                self._unpack_bit_bytes(batch_dict['field_zone_mask'])
            )
        ).unsqueeze(1)
        masked_memory = memory.masked_fill(src_mask.unsqueeze(-1), -65000.0)
        pooled = torch.max(masked_memory, dim=1)[0].unsqueeze(1)
        # 占位不代表真实卡片，空场不让填充值进入共享局面
        pooled = pooled.masked_fill(empty.unsqueeze(-1), 0.0)
        
        # --- 上帝视角的语义化 ---
        if 'deck_idx' in batch_dict:
            e_d_code = self.card_embed(batch_dict['deck_idx'])
            e_d_race = self._mask_features(batch_dict['deck_race'], self._race_bits, self.race_embed)
            e_d_attr = self._mask_features(batch_dict['deck_attr'], self._attr_bits, self.attr_embed)
            e_d_setcode = self._setcode_features(batch_dict['deck_setcodes'])
            
            if 'd_sem_category' in batch_dict:
                d_sem = self.process_semantics(
                    batch_dict['d_sem_category'], batch_dict['d_sem_req'],
                    batch_dict['d_sem_setcode'], batch_dict['d_sem_number'],
                    batch_dict['d_sem_ref'], batch_dict['d_sem_race'], batch_dict['d_sem_attr'],
                    batch_dict['d_sem_code_idx'], batch_dict['d_sem_mask'], None,
                    requirement_weight=requirement_weight,
                )
            else:
                d_sem = self.process_semantics(
                    *self.lookup_static_semantics(batch_dict['deck_idx']),
                    None,
                    requirement_weight=requirement_weight,
                )
            x_deck = e_d_code + e_d_race + e_d_attr + e_d_setcode + d_sem # 连卡组都知道自己有什么效果了！
            
            d_mask_f = batch_dict['deck_mask'].float().unsqueeze(-1)
            x_deck_sum = (x_deck * d_mask_f).sum(dim=1)
            d_count = d_mask_f.sum(dim=1).clamp(min=1e-5) 
            deck_pooled = (x_deck_sum / d_count).unsqueeze(1) 
        else:
            deck_pooled = 0

        # 构筑调制关闭时仍保留策略和价值的直接信息通道
        style_token = style_state.unsqueeze(1)
            
        # 连锁雷达：嗅探正在发动的效果！
        if 'c_card_idx' in batch_dict:
            if 'c_sem_category' in batch_dict:
                c_semantic_inputs = (
                    batch_dict['c_sem_category'], batch_dict['c_sem_req'],
                    batch_dict['c_sem_setcode'], batch_dict['c_sem_number'],
                    batch_dict['c_sem_ref'], batch_dict['c_sem_race'], batch_dict['c_sem_attr'],
                    batch_dict['c_sem_code_idx'], batch_dict['c_sem_mask'],
                )
            else:
                c_semantic_inputs = self.lookup_static_semantics(
                    batch_dict['c_card_idx'],
                    batch_dict['c_effect_slot'],
                )
            c_sem = self.process_semantics(
                *c_semantic_inputs,
                None,
                requirement_weight=requirement_weight,
            ) # [B, 12, 512]
            c_sem = (
                c_sem
                + self.card_embed(batch_dict['c_card_idx'].long())
                + self.desc_embed(batch_dict['c_desc'].long())
                + self.zone_embed(batch_dict['c_zone'].long()).sum(dim=2)
                + self.position_embed(batch_dict['c_position'].long())
                + self.chain_metadata_proj(
                    batch_dict['c_context'].to(torch.float32)
                )
            )
            if current_context is not None:
                # 按原始链号绑定状态与指示对象，不把不同链的目标混成同一全局集合
                chain_ids = (batch_dict['c_context'][..., 4].float() * 12.0).round().long().clamp(0, 12)
                chain_context = torch.gather(
                    current_context, 1,
                    chain_ids.unsqueeze(-1).expand(-1, -1, self.d_model),
                )
                c_sem = c_sem + chain_context * chain_ids.gt(0).unsqueeze(-1)
            
            chain_pooled = self.chain_context_pool(
                c_sem,
                batch_dict['c_mask'],
            ).unsqueeze(1)
        else:
            chain_pooled = 0
        
        # 历史动作雷达：回想过去 8 步的施法记录
        if 'h_card_idx' in batch_dict:
            if 'h_sem_category' in batch_dict:
                h_semantic_inputs = (
                    batch_dict['h_sem_category'], batch_dict['h_sem_req'],
                    batch_dict['h_sem_setcode'], batch_dict['h_sem_number'],
                    batch_dict['h_sem_ref'], batch_dict['h_sem_race'], batch_dict['h_sem_attr'],
                    batch_dict['h_sem_code_idx'], batch_dict['h_sem_mask'],
                )
            else:
                h_semantic_inputs = self.lookup_static_semantics(
                    batch_dict['h_card_idx'],
                    batch_dict['h_effect_slot'],
                )
            h_sem = self.process_semantics(
                *h_semantic_inputs,
                None,
                requirement_weight=requirement_weight,
            ) # [B, 8, 512]

            history_pooled = self.history_context_pool(
                h_sem,
                batch_dict['h_mask'],
            ).unsqueeze(1)
        else:
            history_pooled = 0

        if 'event_mask' in batch_dict:
            event_pooled = self.encode_event_history(batch_dict, requirement_weight)
            event_pooled = (
                torch.tanh(self.event_history_gate) * event_pooled
            ).unsqueeze(1)
        else:
            event_pooled = 0

        # 大一统评分底蕴：加入历史记忆
        v_input = (
            g_embed
            + pooled
            + deck_pooled
            + style_token
            + chain_pooled
            + history_pooled
            + event_pooled
            + public_context
            + self._public_chain_context(batch_dict['public_chain_facts'])
        )
        v_input = self.v_norm(v_input)
        state_repr = v_input.squeeze(1)
        plan_latent = self.goal_planner(
            state_repr,
            self_current_style,
            film_context,
            auxiliary_backbone_scale,
            opening_plan=opening_plan,
        )
        plan_policy_delta = PLAN_MAX_AMPLITUDE * torch.tanh(
            self.plan_policy_proj(plan_latent)
        )
        plan_value_delta = PLAN_MAX_AMPLITUDE * torch.tanh(
            self.plan_value_proj(plan_latent)
        )
        policy_state_repr = state_repr + (
            torch.tanh(self.plan_policy_gate) * plan_policy_delta
        )
        value_state_repr = state_repr + (
            torch.tanh(self.plan_value_gate) * plan_value_delta
        )
        value = self.value_head(value_state_repr)

        if state_evaluation_only:
            # 竞技场被动状态只读取原有主干/规划解码器，不计算动作塔或生成采样
            return value, state_repr, self.goal_planner.target_decoder.evaluate_terminal(plan_latent)

        # === Action Head (因果决策) ===
        act_card_idx = batch_dict['act_card_idx'] # 新形状: [B, 120, 5]
        act_mask = batch_dict['act_mask']         # 形状: [B, 120]
        
        B, A, M = act_card_idx.shape
        D = self.d_model
        
        # 动作塔复用已有实体表示，空槽始终指向全零行
        padding_vec = torch.zeros(B, 1, D, device=memory.device)
        pointers = act_card_idx
        if opening_cards is not None:
            action_gate = self.opening_cards.action_gate.tanh()
            memory = memory + opening_cards * action_gate
        if self.opening_cards is not None and self.opening_cards.extra_sources:
            # 在零行后附加开局条目，只有无指针特召的首槽可引用，效果绑定仍查原始指针
            memory_padded = torch.cat([memory, padding_vec, features * action_gate], dim=1)
            extra = self.opening_cards.extra_source_indices(batch_dict, profile_tokens)
            # 原始实体指针不能直接引用追加行，越界时只读零行
            original = act_card_idx.clamp_max(memory.shape[1])
            first = torch.where(extra.ge(0), extra + memory.shape[1] + 1, original[..., 0])
            pointers = torch.cat([first.unsqueeze(-1), original[..., 1:]], dim=-1)
        else:
            memory_padded = torch.cat([memory, padding_vec], dim=1)
        gathered_flat = _gather_rows(memory_padded, pointers.reshape(B, A * M))
        # =========================================================

        is_sort = (batch_dict['act_type'] == 25).unsqueeze(-1).unsqueeze(-1).float() # [B, 120, 1, 1]
        # 创建衰减权重阵：1.0, 0.8, 0.6, 0.4, 0.2
        weights = self.place_weights
        # 巧妙融合：如果是 25，应用权重；如果不是，全部按 1.0 (等价于 Sum Pooling)
        w = is_sort * weights + (1.0 - is_sort) * 1.0
        
        # 仅改写取出的候选副本，主干、逐卡表和排序权重仍可独立复用
        target_card_vecs = gathered_flat.mul_(w.flatten(1, 2)).view(B, A, M, D).sum(dim=2)
        del gathered_flat
        # 卡名询问可能没有实体指针，动作卡和显式目标分别投影，只有排序动作使用位置权重
        turn_names = self._turn_name_features(batch_dict['act_turn_facts'])
        target_names = (turn_names[:, :, 1:] * w).sum(dim=2)
        action_turn_vecs = self.action_turn_proj(torch.cat((turn_names[:, :, 0], target_names), dim=-1))

        type_vecs = self.act_type_embed(batch_dict['act_type']) 
        desc_vecs = self.desc_embed(batch_dict['act_desc'])     
        
        act_race_vecs = self._mask_features(batch_dict['act_race'], self._race_bits, self.race_embed)
        act_attr_vecs = self._mask_features(batch_dict['act_attr'], self._attr_bits, self.attr_embed)
        act_code_vecs = self.card_embed(batch_dict['act_code'])

        # 通过实体指针和精确 Lua 槽位取出本次动作对应的代码语义；未知绑定保持零向量
        if x_sem_slots is not None:
            effect_slot_ids = batch_dict['act_effect_slot'].long()
            source_entity_ids = act_card_idx[..., 0].long()
            safe_source_entity_ids = source_entity_ids.clamp(
                0, x_sem_slots.shape[1] - 1
            )
            source_card_ids = torch.gather(
                batch_dict['card_idx'].long(),
                1,
                safe_source_entity_ids,
            )
            known_effects = (
                (effect_slot_ids > 0)
                & (effect_slot_ids <= x_sem_slots.shape[2])
                & (source_entity_ids >= 0)
                & (source_entity_ids < x_sem_slots.shape[1])
                & (source_card_ids == batch_dict['act_code'].long())
            )
            flat_slots = x_sem_slots.reshape(
                B,
                x_sem_slots.shape[1] * x_sem_slots.shape[2],
                D,
            )
            safe_slot_ids = (effect_slot_ids - 1).clamp(
                0, x_sem_slots.shape[2] - 1
            )
            flat_effect_ids = (
                safe_source_entity_ids * x_sem_slots.shape[2]
                + safe_slot_ids
            )
            action_effect_vecs = _gather_rows(flat_slots, flat_effect_ids)
            action_effect_vecs = self.final_slot_norm(action_effect_vecs)
            action_effect_vecs = action_effect_vecs * known_effects.unsqueeze(-1)
        else:
            action_effect_vecs = torch.zeros_like(act_code_vecs)

        place_vecs = self.place_embed(batch_dict['act_place']).sum(dim=2)

        # 动作协议 V2：显式融合响应语义、约束、隐藏目标代码与素材数值
        operation_vecs = self.action_operation_embed(
            batch_dict['act_operation'].long()
        )
        summon_method_vecs = self.action_summon_method_embed(
            batch_dict['act_summon_method'].long()
        )
        response_vecs = self.action_response_embed(
            batch_dict['act_response'].long()
        )
        signature_bytes = batch_dict['act_signature'].long()
        signature_vecs = sum(
            embedding(signature_bytes[..., byte_index])
            for byte_index, embedding in enumerate(self.action_signature_embeds)
        )
        context_vecs = self.action_context_proj(
            batch_dict['act_context'].to(torch.float32)
        )
        location_vecs = (
            self.action_controller_embed(batch_dict['act_controller'].long())
            + self.action_location_embed(batch_dict['act_location'].long())
            + self.action_sequence_embed(batch_dict['act_sequence'].long())
            + self.position_embed(batch_dict['act_position'].long())
        )

        target_code_vecs = self.card_embed(batch_dict['act_target_code'].long())
        target_value_vecs = self.action_target_value_proj(
            batch_dict['act_target_value'].to(torch.float32) / 255.0
        )
        # 代码与数量必须保持槽位关联，避免不同指示物分配在求和后再次折叠
        # 五槽输入相加后即可释放局部引用，避免与加权结果同时占用显存
        target_sum = target_code_vecs + target_value_vecs
        del target_code_vecs, target_value_vecs
        target_semantic_vecs = (target_sum * self.place_weights).sum(dim=2)
        del target_sum

        # 终极双塔匹配机制 (Dual-Tower Matching)
        # 1. 意图塔 (Intent)：全局底蕴决定了ai想干什么
        if self.opponent_policy_film is not None:
            policy_state_repr = self.opponent_policy_film(
                policy_state_repr, state_repr, batch_dict['deck_film_mask']
            )
        intent_vec = self.intent_proj(policy_state_repr.unsqueeze(1))
        intent_vec = intent_vec.expand(-1, act_mask.shape[1], -1) 
        
        # 2. 选项塔 (Option)：把目标卡片、类型、隐藏语义全部融合
        raw_option = (
            target_card_vecs
            + type_vecs
            + desc_vecs
            + act_race_vecs
            + act_attr_vecs
            + act_code_vecs
            + action_effect_vecs
            + place_vecs
            + operation_vecs
            + summon_method_vecs
            + response_vecs
            + signature_vecs
            + context_vecs
            + location_vecs
            + target_semantic_vecs
            + action_turn_vecs
        )
        option_vec = self.option_proj(raw_option)
        
        # 3. 交汇：意图与选项碰撞
        combined_vecs = torch.cat([intent_vec, option_vec], dim=-1)

        combined_vecs = self.fusion_norm(combined_vecs) # 双塔融合后的 LayerNorm

        logits = self.policy_head(combined_vecs).squeeze(-1)
        if self.candidate_set_scorer is not None:
            logits = logits + self.candidate_set_scorer(combined_vecs[..., D:], act_mask)
        logits = logits.masked_fill(~act_mask, -65000.0)

        if auxiliary_actions is None:
            # 录像诊断只读取既有状态解码器，不改变策略、价值及常规返回契约
            if return_evaluation:
                return logits, value, state_repr, (
                    self.goal_planner.target_decoder.evaluate_terminal(plan_latent)
                )
            return logits, value, state_repr

        selected_option = torch.gather(
            option_vec,
            1,
            auxiliary_actions.long().reshape(B, 1, 1).expand(-1, 1, D),
        ).squeeze(1)
        auxiliary_predictions = self.auxiliary_heads(
            state_repr,
            selected_option,
            auxiliary_backbone_scale,
        )
        auxiliary_predictions["plan_latent"] = plan_latent
        auxiliary_predictions["goal_predictions"] = (
            self.goal_planner.target_decoder(plan_latent)
        )
        return logits, value, state_repr, auxiliary_predictions
    
    def evaluate_state(self, batch_dict):
        """复用既有权重评估玩家可见状态，不要求合法动作或改变标准推理输出"""
        return self.forward(batch_dict, state_evaluation_only=True)

    def update_rnd_stats(self, v_input):
        with torch.no_grad():
            self.rnd.obs_norm.update(v_input)
