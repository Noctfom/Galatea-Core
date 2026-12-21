# 本文件实现可复用、对卡片排列不敏感的卡组关系编码器
from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from deck_protocol import OPPONENT_EVIDENCE_MODE


DECK_LATENT_COUNT = 8
DECK_SECTION_COUNT = 4
DECK_COUNT_BINS = 256


class SelfDeckStyles(NamedTuple):
    """同一席位、同一组模型参数下的开局构筑与当前画像"""

    self_opening_style: torch.Tensor
    self_current_style: torch.Tensor


class DeckFeedForward(nn.Module):
    """为卡组 latent 提供紧凑的门控前馈变换"""

    def __init__(self, d_model: int) -> None:
        """初始化卡组 latent 使用的轻量 SwiGLU 前馈层"""
        super().__init__()
        hidden_dim = max(64, 2 * int(d_model))
        self.gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.value = nn.Linear(d_model, hidden_dim, bias=False)
        self.output = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """使用 SwiGLU 组合卡组关系特征"""
        return self.output(F.silu(self.gate(value)) * self.value(value))


class DeckEncoder(nn.Module):
    """用固定 latent 查询汇聚无序卡组条目，并保留逐卡等变表示"""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        latent_count: int = DECK_LATENT_COUNT,
    ) -> None:
        """初始化固定 latent、数量标签和双向交叉注意力"""
        super().__init__()
        if int(d_model) <= 0 or int(n_heads) <= 0:
            raise ValueError("deck encoder dimensions must be positive")
        if int(d_model) % int(n_heads) != 0:
            raise ValueError("deck encoder d_model must be divisible by n_heads")
        if int(latent_count) <= 0:
            raise ValueError("deck encoder latent_count must be positive")

        self.d_model = int(d_model)
        self.latent_count = int(latent_count)
        self.hidden_dim = min(
            self.d_model,
            max(int(n_heads), (256 // int(n_heads)) * int(n_heads)),
        )
        self.input_proj = (
            nn.Linear(self.d_model, self.hidden_dim, bias=False)
            if self.hidden_dim != self.d_model
            else nn.Identity()
        )
        self.output_proj = (
            nn.Linear(self.hidden_dim, self.d_model, bias=False)
            if self.hidden_dim != self.d_model
            else nn.Identity()
        )
        self.section_embed = nn.Embedding(
            DECK_SECTION_COUNT,
            self.hidden_dim,
            padding_idx=0,
        )
        self.initial_count_embed = nn.Embedding(
            DECK_COUNT_BINS,
            self.hidden_dim,
            padding_idx=0,
        )
        # 剩余数量为 0 是有效状态，不能把零号向量固定成 padding
        self.remaining_count_embed = nn.Embedding(
            DECK_COUNT_BINS,
            self.hidden_dim,
        )
        self.latent_queries = nn.Parameter(
            torch.randn(1, self.latent_count, self.hidden_dim) * 0.02
        )

        self.card_input_norm = nn.LayerNorm(self.hidden_dim)
        self.latent_cross_attention = nn.MultiheadAttention(
            self.hidden_dim,
            n_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.latent_cross_norm = nn.LayerNorm(self.hidden_dim)
        self.latent_self_attention = nn.MultiheadAttention(
            self.hidden_dim,
            n_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.latent_self_norm = nn.LayerNorm(self.hidden_dim)
        self.latent_ffn = DeckFeedForward(self.hidden_dim)
        self.latent_output_norm = nn.LayerNorm(self.hidden_dim)

        self.card_cross_attention = nn.MultiheadAttention(
            self.hidden_dim,
            n_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.card_output_norm = nn.LayerNorm(self.hidden_dim)
        self.style_norm = nn.LayerNorm(self.d_model)

    def _profile_entries(
        self,
        card_features: torch.Tensor,
        section: torch.Tensor,
        initial_count: torch.Tensor,
        remaining_count: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """仅投影静态条目，剩余数量在此处只做形状校验"""
        # 固定协议在正常推理时校验；导出不把 Python 形状判断写入追踪图
        if not torch.onnx.is_in_onnx_export():
            if card_features.ndim != 3 or card_features.shape[-1] != self.d_model:
                raise ValueError("deck card_features must have shape [B, N, d_model]")
            expected_shape = card_features.shape[:2]
            for name, value in (
                ("section", section),
                ("initial_count", initial_count),
                ("remaining_count", remaining_count),
                ("valid_mask", valid_mask),
            ):
                if tuple(value.shape) != tuple(expected_shape):
                    raise ValueError(
                        f"deck {name} has shape {tuple(value.shape)}, "
                        f"expected {tuple(expected_shape)}"
                    )
            if valid_mask.shape[1] <= 0:
                raise ValueError("deck encoder requires at least one padded entry")

        return (
            self.input_proj(card_features)
            + self.section_embed(section.long().clamp(0, DECK_SECTION_COUNT - 1))
            + self.initial_count_embed(
                initial_count.long().clamp(0, DECK_COUNT_BINS - 1)
            )
        )

    def forward(
        self,
        card_features: torch.Tensor,
        section: torch.Tensor,
        initial_count: torch.Tensor,
        remaining_count: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        return_per_card: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """返回指定余量下的风格、固定 latent 和与输入顺序等变的逐卡表示"""
        entries = self._profile_entries(card_features, section, initial_count, remaining_count, valid_mask)
        return self._read_entries(entries, remaining_count, valid_mask, return_per_card)

    def encode_styles(
        self, card_features, section, initial_count, remaining_count, valid_mask, *, return_opening_cards=False,
    ) -> SelfDeckStyles | tuple[SelfDeckStyles, torch.Tensor]:
        """共享静态投影，逐卡回写只读取开局数量和开局关系，不随抽牌或耗尽改变"""
        entries = self._profile_entries(card_features, section, initial_count, remaining_count, valid_mask)
        opening, _, cards = self._read_entries(entries, initial_count, valid_mask, return_per_card=return_opening_cards)
        current = self._read_entries(entries, remaining_count, valid_mask, return_per_card=False)[0]
        styles = SelfDeckStyles(opening, current)
        return (styles, cards) if return_opening_cards else styles

    def _read_entries(self, entries, remaining_count, valid_mask, return_per_card):
        """零余量保留耗尽信息，只有原本无效的条目会被遮蔽"""
        mask = valid_mask.bool()
        empty_profiles = ~mask.any(dim=1)
        fallback_entry = torch.arange(
            mask.shape[1],
            device=mask.device,
        ).eq(0).unsqueeze(0)
        safe_mask = mask | (
            empty_profiles.unsqueeze(1) & fallback_entry
        )

        card_tokens = self.card_input_norm(
            entries
            + self.remaining_count_embed(
                remaining_count.long().clamp(0, DECK_COUNT_BINS - 1)
            )
        )
        card_tokens = card_tokens * mask.unsqueeze(-1).to(card_tokens.dtype)

        latent_seed = self.latent_queries.expand(card_tokens.shape[0], -1, -1)
        cross_context, _ = self.latent_cross_attention(
            latent_seed,
            card_tokens,
            card_tokens,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        latents = self.latent_cross_norm(latent_seed + cross_context)
        self_context, _ = self.latent_self_attention(
            latents,
            latents,
            latents,
            need_weights=False,
        )
        latents = self.latent_self_norm(latents + self_context)
        latents = self.latent_output_norm(latents + self.latent_ffn(latents))

        per_card_features = None
        if return_per_card:
            # 由每个条目查询整副牌汇聚出的关系，单独读风格时跳过此步
            card_context, _ = self.card_cross_attention(
                card_tokens,
                latents,
                latents,
                need_weights=False,
            )
            per_card_features = self.output_proj(
                self.card_output_norm(card_tokens + card_context)
            )
            per_card_features = (
                per_card_features * mask.unsqueeze(-1).to(per_card_features.dtype)
            )
        latent_outputs = self.output_proj(latents)
        deck_style = self.style_norm(latent_outputs.mean(dim=1))

        empty_values = empty_profiles.unsqueeze(-1)
        deck_style = deck_style.masked_fill(empty_values, 0.0)
        latent_outputs = latent_outputs.masked_fill(
            empty_values.unsqueeze(-1),
            0.0,
        )
        return deck_style, latent_outputs, per_card_features


@torch.no_grad()
def opening_card_statistics(model, profiles, references):
    """同卡、同分区、同投入量跨开局构筑比较，每份构筑和每组卡各计一次"""
    from card_vocab import FIRST_CARD_TOKEN_ID
    from deck_protocol import DeckSection

    # 只选本轮采集样本引用的己方构筑，静态表已合并异画，按实际编码去重
    seen, rows, groups = set(), [], {}
    columns = ('deck_profile_card_idx', 'deck_profile_section', 'deck_profile_initial_count')
    candidates = references.unique(sorted=True)
    if len(candidates) > 64:
        candidates = candidates[torch.linspace(0, len(candidates) - 1, 64).round().long()]
    for row in candidates.tolist():
        valid = profiles['deck_profile_mask'][row].nonzero().flatten().tolist()
        entries = [(col, tuple(int(profiles[k][row, col]) for k in columns)) for col in valid]
        signature = tuple(sorted(key for _, key in entries))
        if not signature or signature in seen:
            continue
        seen.add(signature)
        for col, key in entries:
            token, section, copies = key
            if token >= FIRST_CARD_TOKEN_ID and section in (DeckSection.MAIN, DeckSection.EXTRA) and copies > 0:
                groups.setdefault(key, []).append((len(rows), col))
        rows.append(row)

    shared = [entries for entries in groups.values() if len(entries) > 1]
    gates = torch.stack([model.opening_cards.entity_gate, model.opening_cards.action_gate]).float().tanh()
    gate_rms = gates.square().mean(dim=1).sqrt().cpu().tolist()
    report = dict(Decks=len(rows), Comparable_Groups=len(shared),
                  Entity_Gate_RMS=gate_rms[0], Action_Gate_RMS=gate_rms[1])
    if not shared:
        return report

    cards = []
    for start in range(0, len(rows), 16):
        selected = rows[start:start + 16]
        batch = {k: v[selected].to(gates.device) for k, v in profiles.items()}
        features = model.deck_encoder(*model._deck_profile_inputs(batch, opening=True), return_per_card=True)[2]
        cards.append(features.float().cpu())

    # 先按同一卡类去均值，避免把不同卡名本身的距离当成构筑差异
    positions = torch.tensor([pair for group in shared for pair in group])
    values = torch.cat(cards)[positions[:, 0], positions[:, 1]]
    sizes = torch.tensor([len(group) for group in shared])
    index = torch.repeat_interleave(torch.arange(len(shared)), sizes)

    def means(x):
        return x.new_zeros((len(shared), x.shape[1])).index_add_(0, index, x) / sizes[:, None]

    variance = means((values - means(values)[index]).square())
    energy = means(values.square())
    # 两条门的平方取均值等价于拼接两个分支后计算均方，省去双份向量
    weights = gates.cpu().square().mean(dim=0)
    signal = (variance * weights).mean(dim=1).sqrt()
    total = (energy * weights).mean(dim=1).sqrt()
    positive = total > 0
    report.update(Raw_Context_RMS=variance.mean(dim=1).sqrt().quantile(0.5).item(),
                  Context_RMS=signal.quantile(0.5).item(), Total_RMS=total.quantile(0.5).item(),
                  Active_Groups=int(positive.sum()))
    if positive.any():
        report['Context_Ratio'] = (signal[positive] / total[positive]).quantile(0.5).item()
    return report


class DeckCardFeatures:
    """策略及其开局构筑标签共用的静态卡片特征"""

    def summarize_deck_code_semantics(self, card_ids):
        """汇聚卡片全部有效 Lua 代码向量，避免无物理查询时的重型槽注意力"""
        safe_card_ids = card_ids.long().clamp(
            0,
            self.semantic_code_index_table.shape[0] - 1,
        )
        code_indices = self.semantic_code_index_table[safe_card_ids].long()
        effect_mask = self.semantic_effect_mask_table[safe_card_ids]
        flat_indices = code_indices.reshape(-1, code_indices.shape[-1])
        flat_weights = effect_mask.reshape(
            -1,
            effect_mask.shape[-1],
        ).to(self.code_dict.dtype)
        code_summary = F.embedding_bag(
            flat_indices,
            self.code_dict,
            mode='sum',
            per_sample_weights=flat_weights,
        )
        code_summary = code_summary / flat_weights.sum(
            dim=-1,
            keepdim=True,
        ).clamp(min=1.0)
        semantic_summary = self.sem_fusion_proj(
            self.code_vec_proj(code_summary)
        ).reshape(*card_ids.shape, self.d_model)
        return semantic_summary.masked_fill(
            ~effect_mask.any(dim=-1).unsqueeze(-1),
            0.0,
        )

    def deck_card_features(self, card_idx, race, attribute, setcodes):
        """合成开局构筑及局内画像共用的逐卡静态特征"""
        return (
            self.card_embed(card_idx)
            + self._mask_features(race, self._race_bits, self.race_embed)
            + self._mask_features(attribute, self._attr_bits, self.attr_embed)
            + self._setcode_features(setcodes)
            + self.summarize_deck_code_semantics(card_idx)
        )


OPPONENT_EVIDENCE_KEYS = (
    'padding_mask', 'card_owner_role', 'card_idx',
    'known_deck_flags', 'known_deck_idx',
    'current_context_mask', 'current_context_kind', 'current_context_subtype', 'current_context_code',
)


def opponent_evidence_groups(batch):
    """只从本席已投影的观测取三组卡名，组内不保留位置、重复次数或揭示顺序"""
    from card_vocab import FIRST_CARD_TOKEN_ID
    from public_observation import HAND_MEMORY_KIND

    data = {key: batch[key].detach().cpu().numpy() for key in OPPONENT_EVIDENCE_KEYS}
    # 原所有者与当前控制者分离，所有者不明时不推断归属
    owned = data['padding_mask'].astype(bool) & (data['card_owner_role'] == 2)
    deck = (data['known_deck_flags'][:, 1] & 1) != 0
    memory = data['current_context_mask'].astype(bool) & (data['current_context_kind'] == HAND_MEMORY_KIND)
    confirmed = memory & (data['current_context_subtype'] == 1)
    possible = memory & (data['current_context_subtype'] == 2)

    def distinct(*groups):
        return tuple(sorted({idx for group in groups for idx in group.tolist() if idx >= FIRST_CARD_TOKEN_ID}))

    result = []
    for i, mask in enumerate(owned):
        codes = data['current_context_code'][i]
        result.append((
            distinct(data['card_idx'][i, mask]),
            distinct(data['known_deck_idx'][i, 1, deck[i]], codes[confirmed[i]]),
            distinct(codes[possible[i]]),
        ))
    return result


@lru_cache(maxsize=2)
def _evidence_card_codes(vocabulary):
    """精确词表按编号连续排列，仅缓存反查表，不缓存任何模型特征"""
    from card_vocab import FIRST_CARD_TOKEN_ID
    return (0,) * FIRST_CARD_TOKEN_ID + tuple(vocabulary.cards)


@lru_cache(maxsize=2)
def _evidence_card_metadata(vocabulary, catalog):
    """按词表和静态卡库快照缓存元数据，不跨模型缓存学习所得的向量"""
    from card_reader import model_card_metadata
    from game_constants import CardType

    rows = []
    # 复用单次批量读取的原始卡库字段，避免每次加载模型都逐张查询
    for card in catalog:
        token = vocabulary.cards.get(card.code)
        if token is None or not card.type or card.type & CardType.TOKEN:
            continue
        race, attribute, families = model_card_metadata(card.race, card.attribute, card.setcodes)
        rows.append((token, race, attribute, *families))
    return torch.tensor(rows, dtype=torch.long, device='cpu').reshape(-1, 7)


class OpponentEvidenceTable(nn.Module):
    """在轮次间刷新逐卡表示，固定形状的策略前向只读取本席证据"""

    def __init__(self, vocab_size: int, width: int):
        super().__init__()
        self.initialized = False
        self.register_buffer('valid_token', torch.zeros(vocab_size, dtype=torch.long), persistent=False)
        self.register_buffer('features', torch.zeros(vocab_size, width, dtype=torch.float32), persistent=False)

    @torch.no_grad()
    @torch.autocast('cpu', enabled=False)
    @torch.autocast('cuda', enabled=False)
    def refresh(self, model):
        """用本轮参数分批重算特征，保留 CUDA 图已捕获的缓冲区地址"""
        from card_reader import card_db
        from card_vocab import get_default_card_vocabulary

        vocabulary = get_default_card_vocabulary()
        if model.card_vocab_hash != vocabulary.vocabulary_hash or self.features.shape[0] != vocabulary.capacity:
            raise ValueError('当前模型与对手可见卡片的精确词表不匹配')
        cards = _evidence_card_metadata(vocabulary, card_db.get_announcement_catalog()).to(self.features.device)
        self.valid_token.zero_()
        self.features.zero_()
        self.initialized = True
        if not cards.numel():
            return
        for chunk in cards.split(1024):
            ids = chunk[:, 0]
            vectors = model.deck_card_features(ids, chunk[:, 1], chunk[:, 2], chunk[:, 3:])
            self.valid_token.index_copy_(0, ids, ids)
            self.features.index_copy_(0, ids, vectors.float())

    def _pool(self, codes, mask):
        # 先屏蔽本席不可见和越界的卡号，再将衍生物、缺卡与保留编号归零
        tokens = torch.where(mask & codes.gt(0) & codes.lt(self.valid_token.shape[0]), codes, 0)
        ordered = self.valid_token[tokens].sort(dim=1).values
        previous = torch.cat((torch.zeros_like(ordered[:, :1]), ordered[:, :-1]), dim=1)
        distinct = ordered.ne(previous)
        ids = torch.where(distinct, ordered, 0)
        count = distinct.sum(dim=1, keepdim=True).float()
        if torch.onnx.is_in_onnx_export():
            total = F.embedding(ids, self.features).sum(dim=1)
        else:
            # 直接按行累加，避免 PPO 构造整批卡片槽的三维特征张量
            total = F.embedding_bag(ids, self.features, mode='sum')
        return total / count.clamp_min(1), count

    @torch.no_grad()
    @torch.autocast('cpu', enabled=False)
    @torch.autocast('cuda', enabled=False)
    def encode_visible_groups(self, rows):
        """按当轮逐卡表重算历史可见卡名组，不保留旧模型的特征或手牌位置"""
        pooled, counts = [], []
        for group in zip(*rows):
            width = max(1, max(map(len, group)))
            codes = torch.tensor([ids + (0,) * (width - len(ids)) for ids in group],
                                 dtype=torch.long, device=self.features.device)
            vectors, count = self._pool(codes, codes.gt(0))
            pooled.append(vectors)
            counts.append(count)
        return torch.cat((*pooled, torch.cat(counts, dim=1).log1p()), dim=1)

    @torch.no_grad()
    @torch.autocast('cpu', enabled=False)
    @torch.autocast('cuda', enabled=False)
    def forward(self, batch):
        """同一组内只保留不同卡名，三组均值及种数与独立监督路径一致"""
        from public_observation import HAND_MEMORY_KIND

        owned = batch['padding_mask'].bool() & batch['card_owner_role'].eq(2)
        deck = (batch['known_deck_flags'][:, 1].long() & 1).ne(0)
        memory = batch['current_context_mask'].bool() & batch['current_context_kind'].eq(HAND_MEMORY_KIND)
        subtype = batch['current_context_subtype']
        codes = batch['current_context_code'].long()
        original, n_original = self._pool(batch['card_idx'].long(), owned)
        held, n_held = self._pool(
            torch.cat((batch['known_deck_idx'][:, 1].long(), codes), dim=1),
            torch.cat((deck, memory & subtype.eq(1)), dim=1),
        )
        possible, n_possible = self._pool(codes, memory & subtype.eq(2))
        counts = torch.cat((n_original, n_held, n_possible), dim=1)
        return torch.cat((original, held, possible, counts.log1p()), dim=1)


@torch.no_grad()
@torch.autocast('cpu', enabled=False)
@torch.autocast('cuda', enabled=False)
def encode_opponent_evidence(model, batch):
    """按来源汇聚当前模型的逐卡静态特征，空组输出零向量与零种数"""
    from card_reader import card_db, read_deck_card_metadata
    from card_vocab import get_default_card_vocabulary
    from game_constants import CardType

    model = getattr(model, '_orig_mod', model)
    vocabulary = get_default_card_vocabulary()
    if model.card_vocab_hash != vocabulary.vocabulary_hash:
        raise ValueError('当前模型与对手可见卡片的精确词表不匹配')
    opening = getattr(model, 'opponent_opening', None)
    if opening is not None and opening.evidence.initialized:
        # 局后拟合和竞技评分与策略查同一份表，旧检查点仍可按需计算逐卡特征
        device = opening.evidence.features.device
        return opening.evidence({key: batch[key].to(device) for key in OPPONENT_EVIDENCE_KEYS})
    codes = _evidence_card_codes(vocabulary)
    rows = opponent_evidence_groups(batch)
    device = model.card_embed.weight.device
    # 同一批的同种卡只编码一次，排除衍生物与缺失的静态条目
    groups = [group for row in rows for group in row]
    tokens = sorted({idx for group in groups for idx in group if idx < len(codes)})
    records = []
    indices = {}
    for idx in tokens:
        code = codes[idx]
        card_type = card_db.get_full_stats(code)[0]
        if not card_type or card_type & CardType.TOKEN:
            continue
        race, attr, families = read_deck_card_metadata(code)
        indices[idx] = len(records)
        records.append((idx, race, attr, *families))
    if not records:
        return torch.zeros((len(rows), 3 * model.d_model + 3), dtype=torch.float32, device=device)

    cards = torch.tensor(records, dtype=torch.long, device=device)
    features = model.deck_card_features(cards[:, 0], cards[:, 1], cards[:, 2], cards[:, 3:]).float()
    offsets, flat = [0], []
    for group in groups:
        flat.extend(indices[idx] for idx in group if idx in indices)
        offsets.append(len(flat))
    offsets = torch.tensor(offsets, dtype=torch.long, device=device)
    pooled = F.embedding_bag(
        torch.tensor(flat, dtype=torch.long, device=device), features, offsets,
        mode='mean', include_last_offset=True,
    )
    counts = offsets.diff().view(len(rows), 3).float().log1p()
    return torch.cat((pooled.view(len(rows), -1), counts), dim=1)


class OpponentStylePredictor(nn.Module):
    """独立预测对手开局风格，保留旧策略快照所用的场面输入形状"""

    def __init__(self, width: int, *, input_mode=None) -> None:
        super().__init__()
        if input_mode not in (None, OPPONENT_EVIDENCE_MODE):
            raise ValueError('未知的对手构筑预测输入')
        self.input_mode = input_mode
        input_width = 3 * width + 3 if input_mode == OPPONENT_EVIDENCE_MODE else width
        hidden = min(width, 128)
        # 固定独立的 CPU 初始化，接续旧检查点时不改变策略和采样器的随机序列
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(0)
            self.layers = nn.Sequential(
                nn.Linear(input_width, hidden, device='cpu', dtype=torch.float32),
                nn.SiLU(),
                nn.Linear(hidden, width, device='cpu', dtype=torch.float32),
            )

    @torch.autocast('cpu', enabled=False)
    @torch.autocast('cuda', enabled=False)
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """预测头的梯度始终止于输入"""
        return self.layers(features.detach().float())


@torch.no_grad()
@torch.autocast('cpu', enabled=False)
@torch.autocast('cuda', enabled=False)
def encode_current_opening_styles(model, profiles, *, batch_size=16):
    """用当前模型按开局完整牌表生成监督目标，仅在这次调用内去重"""
    from card_reader import card_db
    from card_vocab import get_default_card_vocabulary
    from deck_protocol import MAX_DECK_PROFILE_ENTRIES
    from deck_trajectory import DECK_PROFILE_STATIC_OBSERVATION_KEYS, DeckProfileRegistry

    if batch_size < 1:
        raise ValueError('开局构筑编码的批次大小必须为正数')
    model = getattr(model, '_orig_mod', model)
    vocabulary = get_default_card_vocabulary()
    if model.card_vocab_hash != vocabulary.vocabulary_hash:
        raise ValueError('当前模型与开局牌表的精确词表不匹配')
    unique = {profile.profile_id: profile for profile in profiles}
    valid = []
    for key, profile in unique.items():
        entries = profile.entries()
        if (0 < len(entries) <= MAX_DECK_PROFILE_ENTRIES and
                all(vocabulary.contains(entry.code) and card_db.get_full_stats(entry.code)[0]
                    for entry in entries)):
            valid.append((key, profile))

    targets = {}
    device = model.card_embed.weight.device
    for offset in range(0, len(valid), batch_size):
        group = valid[offset:offset + batch_size]
        registry = DeckProfileRegistry()
        for _, profile in group:
            registry.register_profile(profile, vocabulary)
        static = registry.export()
        batch = {key: static[key.removeprefix('deck_')].to(device)
                 for key in DECK_PROFILE_STATIC_OBSERVATION_KEYS}
        # 监督、回放对照与训练真值组都用己方开局编码入口，常规策略不接收完整对手牌表
        styles = model.encode_self_opening_style(batch)
        styles = styles.to(device='cpu', dtype=torch.float32)
        if not torch.isfinite(styles).all():
            raise ValueError('当前模型的开局构筑风格含非有限值')
        targets.update((key, row) for (key, _), row in zip(group, styles.unbind()))
    return targets
