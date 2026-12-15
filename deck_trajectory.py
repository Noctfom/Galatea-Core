# 本文件实现卡组画像登记、轨迹静态字段去重与 PPO 批次无损重建
from __future__ import annotations

from typing import Dict, Mapping

import torch

from card_reader import ATTRIBUTE_MASK, RACE_MASK, SETCODE_MASK, read_deck_card_metadata
from deck_protocol import DECK_PROTOCOL_FORMAT_VERSION, MAX_DECK_PROFILE_ENTRIES, DeckProfile


DECK_TRAJECTORY_FORMAT_VERSION = 3
LEGACY_DECK_STATIC_OBSERVATION_KEYS = frozenset({
    "deck_race",
    "deck_attr",
    "deck_setcodes",
})
DECK_PROFILE_STATIC_OBSERVATION_KEYS = frozenset({
    "deck_profile_card_idx",
    "deck_profile_race",
    "deck_profile_attr",
    "deck_profile_setcodes",
    "deck_profile_section",
    "deck_profile_initial_count",
    "deck_profile_mask",
})
DECK_STATIC_OBSERVATION_KEYS = (
    LEGACY_DECK_STATIC_OBSERVATION_KEYS
    | DECK_PROFILE_STATIC_OBSERVATION_KEYS
)

_PROFILE_TENSOR_KEYS = (
    "profile_hash",
    "profile_card_idx",
    "profile_race",
    "profile_attr",
    "profile_setcodes",
    "profile_section",
    "profile_initial_count",
    "profile_mask",
)
_METADATA_TENSOR_KEYS = (
    "metadata_card_idx",
    "metadata_race",
    "metadata_attr",
    "metadata_setcodes",
)


def is_deck_static_observation(key: str) -> bool:
    """判断观测字段是否能由当前轮次的卡组画像目录无损重建"""
    return key in DECK_STATIC_OBSERVATION_KEYS


def _profile_hash_tensor(profile_id: str) -> torch.Tensor:
    """把十六进制画像身份保存成 weights_only 可安全加载的定长字节"""
    try:
        raw = bytes.fromhex(str(profile_id))
    except ValueError as error:
        raise ValueError("deck profile id must be hexadecimal") from error
    if len(raw) != 32:
        raise ValueError("deck profile id must contain 32 SHA-256 bytes")
    return torch.tensor(list(raw), dtype=torch.uint8)


def _profile_hash_key(value: torch.Tensor) -> bytes:
    """把画像哈希张量还原为可用于目录去重的不可变键"""
    row = value.detach().cpu().to(torch.uint8).reshape(-1)
    if row.numel() != 32:
        raise ValueError("deck profile hash tensor must have shape [32]")
    return bytes(row.tolist())


class DeckProfileRegistry:
    """Worker 侧目录：每种稳定画像只登记一次，每步仅记录其索引"""

    def __init__(self) -> None:
        self._profile_indices: Dict[str, int] = {}
        self._profiles = []
        self._metadata: Dict[int, tuple] = {}
        self._last_observation = None

    def register_profile(self, profile: DeckProfile, card_vocabulary) -> int:
        """登记不含 Side 的稳定卡组画像，并返回 Worker 局部索引"""
        if not isinstance(profile, DeckProfile):
            raise TypeError("profile must be a DeckProfile")
        profile_id = profile.profile_id
        existing = self._profile_indices.get(profile_id)
        if existing is not None:
            return existing

        from card_reader import card_db

        # 画像身份保留真实牌表，模型输入与逐步余量使用同一份异画归并规则
        entries = profile.entries(artwork_sources=card_db.model_artwork_sources(card_vocabulary))
        if len(entries) > MAX_DECK_PROFILE_ENTRIES:
            raise ValueError(
                f"deck profile has {len(entries)} unique entries; "
                f"maximum is {MAX_DECK_PROFILE_ENTRIES}"
            )
        card_idx = torch.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=torch.long)
        race = torch.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=torch.long)
        attribute = torch.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=torch.long)
        setcodes = torch.zeros(
            (MAX_DECK_PROFILE_ENTRIES, 4),
            dtype=torch.long,
        )
        section = torch.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=torch.uint8)
        initial_count = torch.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=torch.uint8)
        mask = torch.zeros(MAX_DECK_PROFILE_ENTRIES, dtype=torch.bool)
        for index, entry in enumerate(entries):
            token = int(card_vocabulary.encode(entry.code))
            card_idx[index] = token
            race[index], attribute[index], fields = read_deck_card_metadata(entry.code)
            setcodes[index] = torch.tensor(fields, dtype=torch.long)
            section[index] = int(entry.section)
            initial_count[index] = min(int(entry.copies), 255)
            mask[index] = True

        local_index = len(self._profiles)
        self._profile_indices[profile_id] = local_index
        self._profiles.append(
            {
                "profile_hash": _profile_hash_tensor(profile_id),
                "profile_card_idx": card_idx,
                "profile_race": race,
                "profile_attr": attribute,
                "profile_setcodes": setcodes,
                "profile_section": section,
                "profile_initial_count": initial_count,
                "profile_mask": mask,
            }
        )
        return local_index

    def register_observation(self, observation: Mapping[str, torch.Tensor]) -> None:
        """登记本轮实际出现的 token 静态元数据，覆盖罕见的动态入卡情况"""
        missing = {
            "deck_idx",
            "deck_race",
            "deck_attr",
            "deck_setcodes",
            "deck_mask",
        }.difference(observation)
        if missing:
            raise ValueError(f"deck observation is missing fields: {sorted(missing)}")

        tokens = observation["deck_idx"].detach().cpu().reshape(-1)
        races = observation["deck_race"].detach().cpu().reshape(-1)
        attrs = observation["deck_attr"].detach().cpu().reshape(-1)
        setcodes = observation["deck_setcodes"].detach().cpu().reshape(-1, 4)
        mask = observation["deck_mask"].detach().cpu().reshape(-1).bool()
        if not (
            tokens.numel() == races.numel() == attrs.numel() == mask.numel()
            and setcodes.shape[0] == tokens.numel()
        ):
            raise ValueError("deck observation fields have inconsistent shapes")

        current_observation = (tokens, races, attrs, setcodes, mask)
        if self._last_observation is not None and all(
            torch.equal(current, previous)
            for current, previous in zip(
                current_observation,
                self._last_observation,
            )
        ):
            return

        for position in torch.nonzero(mask, as_tuple=False).reshape(-1).tolist():
            token = int(tokens[position])
            if token <= 0:
                continue
            metadata = (
                int(races[position]),
                int(attrs[position]),
                tuple(int(value) for value in setcodes[position].tolist()),
            )
            previous = self._metadata.get(token)
            if previous is not None and previous != metadata:
                raise ValueError(
                    f"deck token {token} has conflicting static metadata"
                )
            self._metadata[token] = metadata
        # 连续决策常共享同一卡组状态；保存小快照以跳过重复 Python 遍历
        self._last_observation = tuple(
            value.clone()
            for value in current_observation
        )

    def export(self) -> dict:
        """导出仅含张量的安全目录，供临时轨迹文件跨进程传递"""
        if not self._profiles:
            raise ValueError("cannot export an empty deck profile registry")
        payload = {
            "format_version": torch.tensor(
                [DECK_TRAJECTORY_FORMAT_VERSION],
                dtype=torch.int16,
            )
        }
        for key in _PROFILE_TENSOR_KEYS:
            payload[key] = torch.stack([row[key] for row in self._profiles], dim=0)

        metadata_tokens = sorted(self._metadata)
        payload["metadata_card_idx"] = torch.tensor(
            metadata_tokens,
            dtype=torch.long,
        )
        payload["metadata_race"] = torch.tensor(
            [self._metadata[token][0] for token in metadata_tokens],
            dtype=torch.long,
        )
        payload["metadata_attr"] = torch.tensor(
            [self._metadata[token][1] for token in metadata_tokens],
            dtype=torch.long,
        )
        payload["metadata_setcodes"] = torch.tensor(
            [self._metadata[token][2] for token in metadata_tokens],
            dtype=torch.long,
        ).reshape(-1, 4)
        return payload


class OpponentDeckRegistry:
    """按已提交的对局登记观察席及对手开局牌表，只供训练端监督使用"""

    def __init__(self):
        self.profiles: list[DeckProfile] = []
        self.episodes: list[tuple[int, int, int, int]] = []
        self._indices: dict[DeckProfile, int] = {}

    def _register(self, profile: DeckProfile) -> int:
        index = self._indices.get(profile)
        if index is None:
            index = len(self.profiles)
            self._indices[profile] = index
            self.profiles.append(profile)
        return index

    def commit_episode(self, start: int, end: int, player: int, opponent_profile: DeckProfile):
        """半开区间使用本块游标，空局不登记，不保留开局洗牌顺序"""
        previous_end = self.episodes[-1][1] if self.episodes else 0
        if start != previous_end or end < start or player not in (0, 1):
            raise ValueError("对手构筑标签与本块提交区间或物理席不符")
        if start == end:
            return
        profile = DeckProfile(tuple(sorted(opponent_profile.main)), tuple(sorted(opponent_profile.extra)))
        self.episodes.append((start, end, player, self._register(profile)))

    def export(self) -> dict:
        """按构筑传递真实卡密，供 Trainer 在本轮权重下编码开局目标"""
        return {
            "format_version": 1,
            "profiles": [profile.to_payload() for profile in self.profiles],
            "episodes": list(self.episodes),
        }


class OpponentDeckCatalog(OpponentDeckRegistry):
    """合并各块的构筑和决策行范围，索引独立于策略的己方画像目录"""

    STYLE_REFERENCE_COHORT = 256
    STYLE_STATE_BUDGET = 3072

    def merge_bundle(self, bundle, *, row_offset: int, accepted_steps: int, source_steps: int) -> None:
        """先核对整块标签，再将有效前缀中的局部区间平移到 PPO 合并池"""
        if bundle is None:
            return
        if not isinstance(bundle, Mapping) or bundle.get("format_version") != 1:
            raise ValueError("无法识别对手构筑标签格式")
        rows = bundle.get("episodes")
        payloads = bundle.get("profiles")
        if not isinstance(rows, list) or not isinstance(payloads, list):
            raise ValueError("对手构筑标签缺少对局区间或牌表目录")
        previous_end = self.episodes[-1][1] if self.episodes else 0
        if row_offset < previous_end or not 0 <= accepted_steps <= source_steps:
            raise ValueError("对手构筑标签与实际合并范围不符")

        local_end = 0
        accepted = []
        for row in rows:
            if not isinstance(row, (tuple, list)) or len(row) != 4 or any(type(n) is not int for n in row):
                raise ValueError("对手构筑标签的对局区间格式错误")
            start, end, player, index = row
            if start != local_end or not start < end <= source_steps:
                raise ValueError("对手构筑标签未连续覆盖已提交轨迹")
            if player not in (0, 1) or not 0 <= index < len(payloads):
                raise ValueError("对手构筑标签的物理席或牌表引用无效")
            if start < accepted_steps:
                accepted.append((row_offset + start, row_offset + min(end, accepted_steps), player, index))
            local_end = end
        if local_end != source_steps:
            raise ValueError("对手构筑标签与源轨迹行数不符")

        # 仅解码实际接纳的牌表；所有校验成功后再修改全局目录
        profiles = {}
        for _, _, _, index in accepted:
            if index in profiles:
                continue
            payload = payloads[index]
            if not isinstance(payload, Mapping) or payload.get("format_version") != DECK_PROTOCOL_FORMAT_VERSION:
                raise ValueError("无法识别对手开局牌表格式")
            main, extra = payload.get("main"), payload.get("extra")
            if any(not isinstance(zone, list) or any(type(code) is not int or code <= 0 for code in zone)
                   for zone in (main, extra)):
                raise ValueError("对手开局牌表卡密无效")
            profile = DeckProfile(tuple(sorted(main)), tuple(sorted(extra)))
            if profile.profile_id != payload.get("profile_id"):
                raise ValueError("对手构筑身份与开局牌表不符")
            profiles[index] = profile

        remap = {index: self._register(profile) for index, profile in profiles.items()}
        self.episodes.extend((start, end, player, remap[index]) for start, end, player, index in accepted)

    def _style_episode_groups(self, eligible, iteration, limit, evaluate):
        """保留原有代表性队列供留出和盲均值使用，额外的拟合局优先补未覆盖构筑"""
        count = len(eligible)
        natural = eligible
        cohort_size = min(self.STYLE_REFERENCE_COHORT, limit)
        if count > cohort_size:
            natural = sorted(eligible[(iteration + i * count // cohort_size) % count]
                             for i in range(cohort_size))
        heldout = set()
        if evaluate and len(natural) > 1:
            heldout_size = max(1, len(natural) // 5)
            heldout = {natural[(i * len(natural) // heldout_size + iteration // 10) % len(natural)]
                       for i in range(heldout_size)}
        reference_games = [i for i in natural if i not in heldout]
        if count <= limit:
            return eligible, heldout, reference_games
        selected = set(natural)
        candidates = [i for i in eligible if i not in selected]
        represented = {self.episodes[i][3] for i in reference_games}
        offset = iteration % len(candidates)
        for i in candidates[offset:] + candidates[:offset]:
            if len(selected) == limit:
                break
            profile = self.episodes[i][3]
            if profile not in represented:
                selected.add(i)
                represented.add(profile)
        # 构筑补齐后的剩余名额按对局区间均匀补发牌
        free = limit - len(selected)
        if free:
            rest = [i for i in candidates if i not in selected]
            for k in range(free):
                selected.add(rest[(iteration + k * len(rest) // free) % len(rest)])
        return sorted(selected), heldout, reference_games

    def _style_phase_counts(self, selected, heldout, iteration):
        """先让每局覆盖可用阶段，再轮换分配额外时点，保持状态重算的轮次预算"""
        counts = {}
        wanted = {}
        used = len(selected)
        for i in selected:
            start, end, _, _ = self.episodes[i]
            length = end - start
            middle = min(4, (min(length - 1, 63) + 15) // 16)
            late = min(4, (max(0, length - 64) + 31) // 32)
            counts[i] = [int(middle > 0), int(late > 0)]
            used += sum(counts[i])
            if i not in heldout and middle + late > sum(counts[i]):
                wanted[i] = (middle, late)
        remaining = self.STYLE_STATE_BUDGET - used
        if wanted:
            order = list(wanted)
            offset = iteration % len(order)
            order = order[offset:] + order[:offset]
            while order and remaining > 0:
                pending = []
                for i in order:
                    if remaining == 0:
                        break
                    # 优先填充欠缺时点较多的阶段，同一轮分配每局只取一个
                    middle_gap = wanted[i][0] - counts[i][0]
                    late_gap = wanted[i][1] - counts[i][1]
                    counts[i][int(late_gap > middle_gap)] += 1
                    remaining -= 1
                    if middle_gap + late_gap > 1:
                        pending.append(i)
                order = pending
        return counts

    def style_samples(self, targets_by_profile, own_catalog=None, own_references=None,
                      *, iteration=0, max_episodes=512, evaluate=False):
        """按真实决策深度分段取样，留出局沿用原三个时点及其轮换顺序"""
        if max_episodes < 1:
            raise ValueError("对手风格抽样的局数上限必须大于零")
        profile_ids = [profile.profile_id for profile in self.profiles]
        labeled = {index for index, key in enumerate(profile_ids) if key in targets_by_profile}
        eligible = [i for i, episode in enumerate(self.episodes) if episode[3] in labeled]
        selected, heldout, reference_games = self._style_episode_groups(
            eligible, iteration, min(max_episodes, self.STYLE_STATE_BUDGET // 3), evaluate)
        phase_counts = self._style_phase_counts(selected, heldout, iteration)

        own_ids = own_catalog.profile_ids if own_catalog is not None else ()
        if own_references is not None:
            own_references = own_references.detach().cpu().reshape(-1)
        columns = {key: [] for key in ("rows", "episode", "phase", "mirror", "target_indices")}
        target_table = []
        table_indices = {}
        for episode_index in selected:
            start, end, _, profile_index = self.episodes[episode_index]
            profile_id = profile_ids[profile_index]
            if profile_index not in table_indices:
                table_indices[profile_index] = len(target_table)
                target_table.append(targets_by_profile[profile_id])
            mirror = -1
            if own_ids and own_references is not None and start < own_references.numel():
                own_index = int(own_references[start])
                if 0 <= own_index < len(own_ids):
                    mirror = int(own_ids[own_index] == profile_id)

            rotation = iteration + episode_index * 2654435761
            rows = [(0, start)]
            # 独立等距区间保证不重复，不跨越真实终局或可信截断
            ranges = ((start + 1, min(end, start + 64)), (start + 64, end))
            for phase, (lo, hi) in enumerate(ranges, start=1):
                bins = phase_counts[episode_index][phase - 1]
                for j in range(bins):
                    left = lo + j * (hi - lo) // bins
                    right = lo + (j + 1) * (hi - lo) // bins
                    rows.append((phase, left + (rotation + j) % (right - left)))
            for phase, row in rows:
                columns["rows"].append(row)
                columns["episode"].append(episode_index)
                columns["phase"].append(phase)
                columns["mirror"].append(mirror)
                columns["target_indices"].append(table_indices[profile_index])

        result = {key: torch.tensor(values, dtype=torch.long) for key, values in columns.items()}
        result["targets"] = torch.stack(target_table) if target_table else torch.empty((0, 0), dtype=torch.float32)
        result["heldout"] = torch.isin(result["episode"], torch.tensor(sorted(heldout), dtype=torch.long))
        result["reference_episodes"] = torch.tensor(reference_games, dtype=torch.long)
        return result


def validate_deck_profile_bundle(bundle: Mapping[str, torch.Tensor]) -> None:
    """严格校验 Worker 卡组目录，拒绝损坏索引进入 PPO 合并池"""
    if not isinstance(bundle, Mapping):
        raise ValueError("deck profile bundle must be a mapping")
    required = {"format_version", *_PROFILE_TENSOR_KEYS, *_METADATA_TENSOR_KEYS}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"deck profile bundle is missing fields: {sorted(missing)}")
    version = bundle["format_version"].detach().cpu().reshape(-1)
    if version.numel() != 1 or int(version[0]) != DECK_TRAJECTORY_FORMAT_VERSION:
        raise ValueError("deck profile bundle format version does not match")

    profile_count = int(bundle["profile_hash"].shape[0])
    if profile_count <= 0 or tuple(bundle["profile_hash"].shape[1:]) != (32,):
        raise ValueError("deck profile hash table has an invalid shape")
    expected_profile_shapes = {
        "profile_card_idx": (profile_count, MAX_DECK_PROFILE_ENTRIES),
        "profile_race": (profile_count, MAX_DECK_PROFILE_ENTRIES),
        "profile_attr": (profile_count, MAX_DECK_PROFILE_ENTRIES),
        "profile_setcodes": (profile_count, MAX_DECK_PROFILE_ENTRIES, 4),
        "profile_section": (profile_count, MAX_DECK_PROFILE_ENTRIES),
        "profile_initial_count": (profile_count, MAX_DECK_PROFILE_ENTRIES),
        "profile_mask": (profile_count, MAX_DECK_PROFILE_ENTRIES),
    }
    for key, expected_shape in expected_profile_shapes.items():
        if tuple(bundle[key].shape) != expected_shape:
            raise ValueError(f"{key} has shape {tuple(bundle[key].shape)}, expected {expected_shape}")

    metadata_count = int(bundle["metadata_card_idx"].numel())
    if tuple(bundle["metadata_race"].shape) != (metadata_count,):
        raise ValueError("metadata_race shape does not match metadata_card_idx")
    if tuple(bundle["metadata_attr"].shape) != (metadata_count,):
        raise ValueError("metadata_attr shape does not match metadata_card_idx")
    if tuple(bundle["metadata_setcodes"].shape) != (metadata_count, 4):
        raise ValueError("metadata_setcodes shape does not match metadata_card_idx")

    # 每份目录只校验一次，避免逐步扫描重复的静态数据
    for prefix in ("profile", "metadata"):
        for field, maximum in (("race", RACE_MASK), ("attr", ATTRIBUTE_MASK), ("setcodes", SETCODE_MASK)):
            key = f"{prefix}_{field}"
            values = bundle[key]
            if values.dtype != torch.long or ((values < 0) | (values > maximum)).any():
                raise ValueError(f"{key} must be int64 in range 0..{maximum}")


class DeckProfileCatalog:
    """Trainer 侧目录：合并各 Worker 的画像并构造按 token 查找的静态表"""

    def __init__(self) -> None:
        self._profile_indices: Dict[bytes, int] = {}
        self._profiles = []
        self._metadata: Dict[int, tuple] = {}

    @property
    def profile_count(self) -> int:
        """返回当前轮次已登记的全局画像数量"""
        return len(self._profiles)

    @property
    def profile_ids(self) -> tuple[str, ...]:
        """按全局画像索引返回开局主卡组和额外卡组的内容身份"""
        return tuple(key.hex() for key in self._profile_indices)

    def merge_bundle(self, bundle: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """合并一个 Worker 目录并返回局部索引到全局索引的映射"""
        validate_deck_profile_bundle(bundle)
        local_count = int(bundle["profile_hash"].shape[0])
        remap = torch.empty(local_count, dtype=torch.long)
        for local_index in range(local_count):
            profile_key = _profile_hash_key(bundle["profile_hash"][local_index])
            existing = self._profile_indices.get(profile_key)
            row = {
                key: bundle[key][local_index].detach().cpu().clone()
                for key in _PROFILE_TENSOR_KEYS[1:]
            }
            if existing is None:
                existing = len(self._profiles)
                self._profile_indices[profile_key] = existing
                self._profiles.append(row)
            else:
                for key, value in row.items():
                    if not torch.equal(self._profiles[existing][key], value):
                        raise ValueError("identical deck profile ids contain different data")
            remap[local_index] = existing

        tokens = bundle["metadata_card_idx"].detach().cpu().long().reshape(-1)
        races = bundle["metadata_race"].detach().cpu().long().reshape(-1)
        attrs = bundle["metadata_attr"].detach().cpu().long().reshape(-1)
        setcodes = bundle["metadata_setcodes"].detach().cpu().long().reshape(-1, 4)
        for index, raw_token in enumerate(tokens.tolist()):
            token = int(raw_token)
            if token <= 0:
                raise ValueError("deck metadata token must be positive")
            metadata = (
                int(races[index]),
                int(attrs[index]),
                tuple(int(value) for value in setcodes[index].tolist()),
            )
            previous = self._metadata.get(token)
            if previous is not None and previous != metadata:
                raise ValueError(
                    f"deck token {token} differs between Worker metadata tables"
                )
            self._metadata[token] = metadata
        return remap

    def validate_references(self, references: torch.Tensor) -> None:
        """确认每个样本都引用当前轮次实际登记的画像"""
        values = references.detach().cpu().long().reshape(-1)
        if values.numel() == 0:
            return
        if self.profile_count <= 0:
            raise ValueError("deck profile references exist without a catalog")
        if int(values.min()) < 0 or int(values.max()) >= self.profile_count:
            raise ValueError("deck_profile_index is outside the merged catalog")

    def build_metadata_lookup(self, vocab_size: int) -> dict:
        """构造一次性小型查找表，供每个 PPO mini-batch 在设备侧重建旧输入"""
        size = int(vocab_size)
        if size <= 0:
            raise ValueError("vocab_size must be positive")
        lookup = {
            "deck_race": torch.zeros(size, dtype=torch.long),
            "deck_attr": torch.zeros(size, dtype=torch.long),
            "deck_setcodes": torch.zeros((size, 4), dtype=torch.long),
            "known": torch.zeros(size, dtype=torch.bool),
        }
        for token, metadata in self._metadata.items():
            if token >= size:
                raise ValueError(
                    f"deck metadata token {token} exceeds vocabulary size {size}"
                )
            lookup["deck_race"][token] = metadata[0]
            lookup["deck_attr"][token] = metadata[1]
            lookup["deck_setcodes"][token] = torch.tensor(
                metadata[2],
                dtype=torch.long,
            )
            lookup["known"][token] = True
        return lookup

    def build_profile_lookup(self) -> dict:
        """构造按 Trainer 全局画像索引排列的稳定卡组字段表"""
        if not self._profiles:
            raise ValueError("cannot build an empty deck profile lookup")
        key_mapping = {
            "profile_card_idx": "deck_profile_card_idx",
            "profile_race": "deck_profile_race",
            "profile_attr": "deck_profile_attr",
            "profile_setcodes": "deck_profile_setcodes",
            "profile_section": "deck_profile_section",
            "profile_initial_count": "deck_profile_initial_count",
            "profile_mask": "deck_profile_mask",
        }
        return {
            output_key: torch.stack(
                [row[source_key] for row in self._profiles],
                dim=0,
            )
            for source_key, output_key in key_mapping.items()
        }


def reconstruct_deck_static_observations(
    deck_idx: torch.Tensor,
    metadata_lookup: Mapping[str, torch.Tensor],
) -> dict:
    """按原 token 顺序逐元素重建旧网络需要的卡组静态字段"""
    indices = deck_idx.long()
    return {
        key: metadata_lookup[key][indices]
        for key in LEGACY_DECK_STATIC_OBSERVATION_KEYS
    }


def reconstruct_deck_profile_observations(
    deck_profile_index: torch.Tensor,
    profile_lookup: Mapping[str, torch.Tensor],
) -> dict:
    """按样本画像索引重建一局内不变的主卡组/额外卡组字段"""
    indices = deck_profile_index.long()
    return {
        key: profile_lookup[key][indices]
        for key in DECK_PROFILE_STATIC_OBSERVATION_KEYS
    }
