# 🧬 Framework Special Handling Logic

This guide covers Core prompts, effect-slot binding, public hand memory, and deck sampling during training.

---

## 📋 Table of Contents

- [Chain and confirmation prompts](#chain-and-confirmation-prompts)
- [Semantic Module (Semantic KB)](#semantic-module-semantic-kb)
- [142 Announce Pool Wrapper Logic](#142-announce-pool-wrapper-logic)
- [Multi-Select and Sequential Selection Logic](#multi-select-and-sequential-selection-logic)
- [Simple Hand Tracker Logic](#simple-hand-tracker-logic)
- [Deck Weight Adjustment (Global Weights)](#deck-weight-adjustment-global-weights)
- [Virtual Disguise Pool Module (Virtual Mix Pools)](#virtual-disguise-pool-module-virtual-mix-pools)

---

<a id="fixed-core-chainconfirmation-protocol-3132"></a>

## Chain and confirmation prompts

Type 16 forced flags belong to individual candidates, not the header; cancellation is legal only
when none are forced. Type 31's `skip_panel` controls display, not card disclosure or optional bytes.
Model and RuleBot share strict decoding; malformed packets fail explicitly and training uses its
existing invalid-episode rollback. Empty chain prompts automatically send `-1` without RNG, inference,
PPO samples, decision steps or transition events. Trajectory schema 2 records these automatic responses separately from actual decisions used for behavior cloning. Type 21 sorting prompts also reach state-update dispatch. See the [message layouts](core_message_audit_en.md) and [public observations](public_observations_en.md).

## Semantic Module (Semantic KB)

### Why It's Needed

Yu-Gi-Oh! has over 10,000 cards, each with unique effects. If AI only identifies cards by their ID, it cannot understand that "two different cards have similar effects."

For example, "Ash Blossom & Joyous Spring" and "Effect Veiler" both negate monster effects, but their card codes are completely different. Without semantic understanding, AI must learn to deal with each card independently, unable to transfer knowledge.

### How It Works

The semantic module parses each card's Lua script to extract standardized semantic feature vectors:

```
Lua Script → Lua Parser → Effect Category (CATEGORY_XXX)
                        → Activation Conditions (RACE/ATTR/SETCODE)
                        → Special Hash (code block clustering)
                                 ↓
                        knowledge_base.json + hash_mapping_report.json
                        code_embeddings.npy + code_embeddings_idx.json
```

Each card extracts up to **8 effect slots**, each containing:

| Field | Meaning | Example |
|-------|---------|---------|
| `category` | Effect type | Destroy, negate, search, special summon... |
| `requirements` | Activation conditions | Requires specific race on field, specific phase... |
| `setcode` | Associated archetype | Shaddoll, HERO, Branded... |
| `numbers` | Magic numbers | ATK change amount, level change amount... |
| `ref_codes` | Associated cards | Search target card codes... |
| `race` | Associated race | Dragon, Spellcaster... |
| `attr` | Associated attribute | LIGHT, DARK, WATER... |

### Hash Clustering Algorithm

For effects that can't be classified with standard CATEGORY, code block hashing is used for clustering:

```python
def _hash_code_block(self, code_block):
    # 1. Lexical normalization: replace concrete values with placeholders
    clean_code = re.sub(r'\b1\s*-\s*tp\b', '<OPPO>', code_block)
    clean_code = re.sub(r'\b(tp|ep|rp)\b', '<PLAYER>', code_block)
    clean_code = re.sub(r'\b\d+\b', '<NUM>', code_block)
    
    # 2. Compute MD5 Hash
    hash_val = hashlib.md5(clean_code.encode()).hexdigest()[:8]
    
    return f"CUSTOM_HASH_{hash_val.upper()}"
```

This means: if two cards have structurally similar effect code (only differing in parameters), they are grouped under the same Hash tag, allowing AI to directly reuse experience.

### WebUI Operation

In **🧠 Semantic Knowledge Engine**:
1. **🌐 Sync Remote Semantic Assets Only** downloads the complete semantic source bundle, including modern provenance, without parsing local Lua
2. **🧬 Extract/Continue Local Semantics** scans local scripts and incrementally maintains both structured semantics and code vectors
3. Select both to sync first and then continue; clear without sync makes local update rebuild from scratch
4. Click **Start Extracting Card Semantics** and wait for the selected operations

Hash labels are determined by the MD5 of normalized code. If the remote Hash map is missing, the updater reconstructs continuation records from the existing `CUSTOM_HASH_*` tags in the knowledge base.

`code_embeddings_meta.json` identifies the source code, dependencies and encoder. Local extraction reuses unchanged slots and regenerates vectors for changed slots. Effects in the same coarse category may still have distinct code vectors. See [code semantics and deployment](code_semantics_en.md).

<a id="v3-observation-and-effect-slot-audit"></a>

### Effect-slot binding and public observation audit

The semantic generator traces a static `SetDescription(aux.Stringid(...))` on the same `Effect.CreateEffect(c)` object and binds its full `desc` to the corresponding Lua slot. Dynamic descriptions, ambiguous bindings and passive effects without descriptions fall back to whole-card semantics. Unresolved bindings leave the slot-specific usage bit unset and appear as `binding_missing` in the WebUI.

The model looks up values by exact card token and effect-slot ID. Workers only need the JSON catalog for slot binding. The content identity covers structured fields and logical vectors, so reordering physical `.npy` rows preserves it. Appending cards preserves the older prefix. For edits to existing cards, PTH weights can use the updated semantics when IDs and the vector encoder remain compatible. Exact replay and ONNX check the content identity. See [semantic update compatibility](code_semantics_en.md#existing-models-and-semantic-updates).

Use `--protocol-audit` to enable auditing in training or the Arena. RuleBot self-check collects it by default. The per-process files under `system_logs/protocol_v3_audit/` report Core messages and public chain fields for checking binding coverage.

---

## 142 Announce Pool Wrapper Logic

### Problem Background

OCGCore sends `MSG_ANNOUNCE_CARD` (type=142) for effects like "Prohibition" or "Crossout Designator", requiring the player to announce one card from tens of thousands. Feeding tens of thousands of legal options directly to the neural network would cause instant action space explosion, VRAM overflow, and training failure.

### Solution

Galatea-Core implements a **three-layer filtering mechanism** to compress tens of thousands of candidates to a few dozen AI-understandable options:

#### Layer 1: RPN Reverse Polish Expression Filtering

The 142 message carries RPN conditions on identity, setcode, type, race or attribute. The bundled public Core has no separate Level/Link opcode; undefined numbers must not acquire invented semantics.

The framework implements a complete RPN virtual machine:

```python
# Supported RPN opcodes
OP_ISCODE     = 0x40000100  # Whether matches specific card code
OP_ISSETCARD  = 0x40000101  # Whether matches archetype
OP_ISTYPE     = 0x40000102  # Whether matches card type
OP_ISRACE     = 0x40000103  # Whether matches race
OP_ISATTRIBUTE= 0x40000104  # Whether matches attribute
OP_ADD        = 0x40000000  # Addition
OP_SUB        = 0x40000001  # Subtraction
OP_MUL        = 0x40000002  # Multiplication
OP_DIV        = 0x40000003  # Integer division toward zero; zero divisor returns0
OP_AND        = 0x40000004  # Logical AND
OP_OR         = 0x40000005  # Logical OR
OP_NEG        = 0x40000006  # Negation
OP_NOT        = 0x40000007  # Logical NOT
```

`card_announcement.py` evaluates Core RPN expressions. A single `[1]` is always true. Predicates such as `ISCODE` restrict card codes. Type, race and attribute operators return the bit intersection, so any matching bit qualifies. Evaluation must finish with exactly one nonzero stack value. Cards need an actual database entry. Alternate artwork with `alias` and Tokens are filtered, and evaluation preserves the full card code.

#### Layer 2: Common-Sense Candidate Pool Collection

The framework collects potential legal card candidates from:

1. **Own Deck/Extra Deck**: Cards in your own deck are most likely to be announced
2. **Known Hand**: Opponent hand cards tracked by hand tracker
3. **Public Information**: Face-up cards on field, in graveyard, and banished zone
4. **Announcement Add-on Pool** (meta_staples.json): Adds currently unknown cards worth announcing, including environment staples such as Ash Blossom and Maxx "C"; combined with the sources above rather than used only on errors

#### Layer 3: Priority Sorting

Collected candidate cards are sorted by importance:

```python
def get_priority_score(c):
    score = 0
    if c in my_cards: score += 100     # Own deck highest priority
    if c in known_hand_codes: score += 50  # Known opponent hand
    if c in public_zones: score += 50      # Public zones
    if c in meta_staples: score += 10      # Environment staples
    return score
```

### Crash Prevention Fallback

When the seat-visible pool has matching entries, the system samples from those candidates by priority. An empty result triggers a database search with **the same RPN condition**, lazily caching announcement metadata. A malformed expression or a database with no legal match rolls the game back. Other messages do not trigger this search.

### WebUI Operation

In **🗃️ Assets & Deck Management → 🃏 142 Announcement Add-on Pool**:

- Add/remove environment staples or cards from a custom database; already-known cards need not be added again
- Addition does not guarantee selection: Core's predicate, candidate priorities and existing caps still apply; this differs from constrained database expansion on an empty pool
- Running processes cache `meta_staples.json`; restart affected training/duel processes after edits
- Default template includes: Ash Blossom, Maxx "C", Called by the Grave, Infinite Impermanence, etc.

---

## Multi-Select and Sequential Selection Logic

### Problem Background

OCGCore exposes two easily confused protocols. Types 15/20/22/23 require the client to **return a complete combination in one response**. Type 26 (`MSG_SELECT_UNSELECT_CARD`) is the protocol where Core recomputes candidates and sends another message after each Select/Unselect. They must not share one static wrapper.

<a id="additional-optimization"></a>

### Static Combinations: Macro Actions

For messages that expect one complete response, the legality enumerator builds Core-ready packages and the policy chooses among them:

```
Core request: choose 2 from {A, B, C}
Legal enumerator: {A,B} / {A,C} / {B,C}
Policy: choose one complete package
Response: count + original candidate indices
```

Macros retain the exact Core response while exposing codes, order, locations, and rule values to the model:

```python
action.macro_targets = [...]        # Visible entity indices
action.macro_target_codes = [...]   # Hidden-zone/deck option codes
action.macro_target_values = [...]  # Tribute, dual-level, counter values
action.macro_places = [...]         # Zone combination
action.decision_bytes = b'...'      # Complete raw Core response
```

Type 20 follows Core's summed `release_param` rule instead of approximating tribute value by card count. Multi-race/attribute Types 140/141 likewise return an integer mask with exactly `count` bits.

Types 20/23 expose each candidate’s tribute or dual value to Pass 1. Types 15/20/23 validate the complete response against Core limits. For Type 23, combinations are enumerated by optional material count. Each distinct group occurs once and mandatory placeholders receive no preference score. Exact sums enforce both count and dual-value rules. At-least sums use the value bound. This message has no cancel flag.

Equivalence folding preserves the Core indices and applies only to interchangeable copies with known identity on the acting side and identical prompt values and state. Same-code cards on the field, in the Graveyard or in banishment can have different status or relations. Opposing candidates, unknown identities and overlay materials remain distinct.

The generator retains up to 5,000 distinct legal material combinations plus a legal cancel. Each feasible cardinality gets a representative before the remaining generation budget follows Pass 1 preferences. The 120 model slots retain cancel and a representative per cardinality before weighted sampling without replacement. If even the number of cardinalities exceeds the available slots, distinct cardinalities are sampled using their best candidate weights. This covers **counts when capacity permits**, not every individual combination. Choosing zero cards is not cancellation; Type 26 does not use this procedure

### Type 26: Native Sequential Decisions

Type 26 is not converted into static terminal packages. Arbitrary Lua `special_check` logic exists only inside Core, so one packet cannot reliably enumerate every terminal set; using RuleBot search would change the learning actor and may miss legal paths.

The framework preserves the native flow:

```
Snapshot N: selected {A}; Select B/C, Unselect A, or Finish
Model action: Select B
Core validates and runs Lua constraints
Snapshot N+1: selected {A,B}; candidates and finishable are recomputed
Model action: Finish
```

Every action encodes Select/Unselect/Finish/Cancel semantics, the resulting selected set, candidate code/location, min/max, and finishable/cancelable. Each step becomes its own PPO trajectory row. The network has no recurrent state, but the observation now contains the current selection state, and terminal reward propagates through GAE across the sequence, so MCTS is not required to complete it.

For Type 26, `response_value` is learned metadata only: a physical selection always uses `count=1 + index`, while Finish/Cancel alone uses `int32(-1)`. The terminal action is placed first so an oversized candidate list cannot push it beyond the 120 network slots. Every byte response is finally held in a 512-byte lifetime buffer matching Core's `SIZE_RETURN_VALUE`.

Training retains compact episode-wide visit counts derived from the complete state key, so an A→B→A round-trip such as “enter selection → Cancel/Unselect → return to the original state” is not lost when the intermediate state changes. The first four legal retreats in an identical full state receive no extra penalty; from the fifth Cancel/Unselect, a `-0.005` step reward applies, while ordinary actions retain the tenth-repeat threshold. The action remains legal and PPO continues stochastic sampling—there is no training-time hard mask.

#### Applicable Scenarios

| Message Type | Scenario | Handling |
|--------------|----------|----------|
| `MSG_SELECT_CARD/TRIBUTE` (15/20) | General multi-select effects | Wrap legal options/tribute combinations |
| `MSG_SELECT_PLACE/DISFIELD` (18/24) | Position selection/lock | Wrap legal position combinations |
| `MSG_SELECT_COUNTER` (22) | Counter selection | Wrap complete quantity allocations |
| `MSG_SELECT_SUM` (23) | Synchro/Ritual value selection | Wrap combinations passing Core-equivalent sum rules |
| `MSG_SORT_CHAIN/SORT_CARD` (21/25) | Simultaneous-chain/card sorting | Wrap legal orders |
| `MSG_ANNOUNCE_RACE/ATTRIB` (140/141) | Multi-value announcement | Wrap complete bitmasks |
| `MSG_SELECT_UNSELECT_CARD` (26) | Dynamic select/deselect | Model decides sequentially per Core message |

---

<a id="in-pool-record-when-cards-visibly-enter-opponents-hand"></a>
<a id="out-pool-forget-when-cards-leave-hidden-zones-or-are-revealed"></a>
<a id="hand-tracker-uses"></a>

## Simple Hand Tracker Logic

### Why It's Needed

A public search, reveal or return from a public zone gives information about the opposing hand. For each holder, Core keeps an unordered table of up to 64 distinct card identities. Each entry records a lower bound on the number of copies still provably in hand. The model reads the acting seat’s view.

### How It Works

| Public event | Memory update |
|---|---|
| Two copies of a card revealed together | Raise the lower bound to at least two. Showing the same set again does not add copies |
| An identified card enters or leaves the hand | Increment its count on entry. On a known exit, reduce its count or remove the entry |
| One card leaves with no publicly known identity | Reduce each possible identity’s lower bound by one, down to zero. A zero entry means previously seen, current presence uncertain |
| Public hand size reaches zero | Clear the memory for this holder |

For example, an opponent publicly searches Ash Blossom, then sets an unidentified card from hand. Ash Blossom becomes previously seen with uncertain presence. Memory assigns it neither a hand index nor the identity of the set card.

Snapshots supply the public context encoder and the Type 142 announcement pool with these entries. `public_observation.py` maintains the memory and `feature_encoder.py` encodes the fields visible to the acting player. See [public observations](public_observations_en.md).

---

## Deck Weight Adjustment (Global Weights)

### Problem Background

During training, different decks/environment pools have different importance. If you want AI to train more in "competitive" environments and less in "casual" environments, you need to adjust the sampling weights of each environment pool.

### How It Works

The `global_weights.json` file in `decks/` controls sampling probabilities for each environment pool:

```json
{
    "tier1_meta": 3.0,     // Competitive weight 3x
    "tier2_rogue": 2.0,    // Tier 2 weight 2x
    "fun_decks": 0.5,      // Casual weight 0.5x
    "ygopd_MetaDecks_Latest": 1.5  // Online pool weight 1.5x
}
```

Workers sample games using `random.choices(env_choices, weights=weights)`.

### WebUI Operation

In **🗃️ Assets & Deck Management → ⚖️ Dynamic Pool Weights**:
- Set weight sliders for each pool (0.0 ~ 10.0)
- Bulk apply to all pools in a category at once
- Weights are written to `global_weights.json` in real-time, effective next game

### Dynamic Adjustment Strategy

| Training Phase | Weight Strategy |
|----------------|-----------------|
| Early (~500 iters) | Spread weights, expose AI to diverse decks |
| Mid (~2000 iters) | Increase mainstream deck weights, strengthen core ability |
| Late (2000+ iters) | Dynamic balance, auto-adjust based on win rates |

---

## Virtual Disguise Pool Module (Virtual Mix Pools)

### Problem Background

During training, you sometimes want AI to encounter cross-pool matchups like "competitive vs casual" without physically moving deck files. Traditional subfolder structure only supports "same-pool civil war."

### How It Works

Virtual disguise pools let you create a "recipe" mixing decks from multiple physical environment pools:

```json
// decks/virtual_pools.json
{
    "Meta_VS_Fun": {
        "tier1_meta": 0.7,   // 70% chance from competitive pool
        "fun_decks": 0.3     // 30% chance from casual pool
    },
    "Online_VS_Local": {
        "ygopd_MetaDecks_Latest": 0.6,
        "tier1_meta": 0.4
    }
}
```

When a Worker draws a virtual pool:
1. First, randomly select two physical pools by weight within the recipe
2. Then randomly select one deck from each physical pool
3. The two decks from different pools battle each other in a cross-environment match

### Advantages

- **No physical file movement**: Reduces disk operations
- **Flexible experimental design**: Create mixing recipes at any ratio
- **Expanded opponent diversity**: Prevents AI from only learning "civil war"

### WebUI Operation

In **🗃️ Assets & Deck Management → 🧠 Virtual Mix Pool Builder**:
- Create new virtual mix pool
- Set mixing weights for each physical pool
- After creation, virtual pools appear in the global weights panel

---

## Next Steps

- 🔧 Read [Architecture](architecture.md) for framework internals
- 📚 Read [Feature Guide](features.md) for WebUI usage
- 🚀 Return to [Quick Start](quickstart.md) to begin training
