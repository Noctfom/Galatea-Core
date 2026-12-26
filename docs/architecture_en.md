# 🔧 Architecture Design

> In-depth introduction to Galatea-Core's technical architecture and core algorithms. Suitable for users who want to understand internals or contribute to development.

The model uses protocol V4, checkpoint format 3 and observation revision 28 with 119 inputs. Independent imitation learning uses expert actions as labels. Main training against WindBot optimizes the model seat’s actions with PPO. The single-player online receiver provides diagnostic projections.

Eight of these inputs describe the current prompt and chain. They reuse notification parameters to inform chain and global representations, then policy, value and planning. Compatible PTH checkpoints from revisions 14–27 can resume training. Older ONNX graphs require re-export. See [public observations and compatibility](public_observations_en.md).

Two more inputs describe [visible turn facts](public_observations_en.md#turn-facts). A 24-component projection joins each entity before relation aggregation, so the policy, value and planner can use it. The action tower projects 22 components for the source and 22 for the targets. Ordinary selections sum the target rows. Type 25 applies the ordering weights. Both projections start at zero and receive gradients directly. With width 512 they add 34,816 weights and the two packed inputs add 3,480 bytes per observation.

The [public chain records](public_observations_en.md#chain-facts) share the existing card embeddings. Each row combines the source and moved card with 112 metadata bits through a 32-unit linear layer and SiLU. This preserves which source went with which card when two branches move the same set of cards. Sum valid rows, divide by the square root of their count and project into the shared state before normalization. Empty lists contribute zero. Only the output projection starts at zero. The first gradient can update it, then gradients reach the input projection. At width 512 this adds 52,736 parameters and 640 bytes per observation.

> 💡 **Framework's unique handling logic** (Semantic Module, 142 Announce Pool, Multi-Select Chunk Wrapper, Hand Tracker, Deck Weights, Disguise Pools) — see [Special Handling Logic Document](special_handling_en.md).

---

## 📋 Table of Contents

- [System Architecture Overview](#system-architecture-overview)
- [Neural Network Architecture](#neural-network-architecture)
- [Feature Encoding System](#feature-encoding-system)
- [Semantic Knowledge Base](#semantic-knowledge-base)
- [PPO Training Framework](#ppo-training-framework)
- [OCGCore Environment Wrapper](#ocgcore-environment-wrapper)
- [Performance Optimization Techniques](#performance-optimization-techniques)

---

## System Architecture Overview

Galatea-Core adopts a modular design consisting of the following core subsystems:

```text
WebUI / CLI
    ├─ Trainer → CPU Workers → public Core (DLL / SO)
    │                │ parsing / player-view snapshots / V4 Encoder
    │                └─ shared observation slots + ZMQ → CPU/CUDA central inference
    │                   current/self share one model; hist runs locally on CPU
    ├─ Arena → same parser / Encoder / response wrapper → model decisions
    └─ replay tools → raw Core/Link/YRP → diagnostic replay / quality gates

V4 observations + exact vocabulary + compiled semantic tables
    ├─ card backbone + Deck Encoder → global/deck layered FiLM → Transformer
    └─ chain / recent activations / 16 events / public hints → shared state
                         ↓
                  goal-planning latent
                         ↓
                  policy + value heads
                         └─ PPO: auxiliary/planning posterior targets + KL guard
```

### Core File Descriptions

| File | Layer | Function |
|------|-------|----------|
| `galatea_net.py` | Cognition | Transformer neural network definition |
| `feature_encoder.py` | Perception | Game state feature encoding |
| `semantic_kb.py` | Perception | Semantic knowledge base queries |
| `semantic_lookup.py` | Assets | Compile/load exact-token static semantics and validate their identity |
| `protocol_schema.py` | Protocol | Unified V4 fields, Model Protocol and schema revision |
| `galatea_env.py` | Environment | OCGCore environment wrapper |
| `gamestate.py` | Environment | Game state parsing (core!) |
| `deck_protocol.py` | Protocol | Full construction, single-duel deck image, and BO3 upper-layer boundary |
| `deck_trajectory.py` | Trajectory | Worker deck-profile catalogs, index remapping and lossless static-field reconstruction |
| `deck_encoder.py` | Cognition | Opening and current profiles, plus an independent opponent opening style estimate from visible cards |
| `goal_planner.py` | Cognition | Per-decision planning latent, policy/value gates and target decoder |
| `auxiliary_heads.py` / `auxiliary_targets.py` | Learning | Training-only prediction heads and actual-outcome posterior labels |
| `ppo_control.py` | Learning | GAE/PPO defaults, KL protection and actual-update auditing |
| `core_trajectory.py` | Trajectory | Single Core interpreter, canonical recording and replay verification |
| `trajectory_ingest.py` / `trajectory_dataset.py` | Data | External capture ingestion, quality gates and grouped isolation |
| `trainer.py` | Application | PPO trainer |
| `worker.py` | Application | Multi-process data collection |
| `model_versus.py` | Application | Normal Arena, logical/physical seat mapping, and greedy/training/deployment policies |
| `arena_benchmark.py` | Application | Fixed schedules, deck/model hashes, and benchmark statistics; never participates in training or network forward passes |

---

## Neural Network Architecture

### GalateaNet Structure

GalateaNet uses a Transformer encoder, FiLM feature modulation and SwiGLU feed-forward sublayers.

```text
Inputs: 120 card slots / up to 120 actions; 17 global values + phase/player categories
        stable Main/Extra profiles + dynamic remaining decks; no Side in duel observations
Semantics: exact tokens → static Lua slots/384D code vectors → trainable projection/Slot Attention
Backbone: numeric/categorical/public relations → Transformer (layered FiLM + SwiGLU)
Context: 12 chain entries, 8 recent activations, 16 transitions, public hints/known deck positions
Deck: 8 shared queries → self_opening_style and self_current_style → FiLM / shared state / planner
Opponent opening estimate: cards visible to the observer → three groups of card features → supervised predictor → calibrated policy snapshot → policy / replay
Opponent conditioning: predicted opening style → independent projections → layered FiLM / shared state / planner
Outputs: action-matching policy + value; 128D plan_latent through independent bounded gates
Training-only: action-conditioned auxiliary heads + goal decoder (not standard ONNX outputs)
```

This is a data-flow overview, not executable constructor code. `protocol_schema.py`
maintains fields and versions; `galatea_net.py` implements the tensor paths.

### Layered FiLM: global context and deck style

FiLM applies `x * (1 + γ) + β` after LayerNorm. A dual-profile model uses separate low-rank generators for global context, the player's opening list and the player's current profile. The global branch reads 17 state values and a 16D phase embedding, including turn order, active player, turn progress and LP. Each generator produces separate γ and β for attention and the feed-forward sublayer in each Transformer layer.

`0.5 * tanh(global_raw + tanh(deck_gate) * current_raw + tanh(opening_gate) * opening_raw + opponent_term)`

With [opponent opening conditioning](#predicting-opponent-deck-style-during-play), a fourth generator supplies `opponent_term`. The term is zero when disabled or missing an eligible estimate. The 10% layered control keeps only `global_raw`.

Each deck gate learns independent values for every layer, sublayer, scale or shift, and feature channel. Total modulation stays within ±0.5. The opening gate starts at zero with a nonzero generator output so it can receive gradients immediately. The current gate retains its existing parameters. An empty profile disables opening modulation.

<a id="swiglu-gated-feed-forward-network-new-in-v320"></a>

### SwiGLU gated feed-forward network

Transformer feed-forward sublayers replace the traditional MLP (Linear→ReLU→Linear) with SwiGLU gated linear units:

```python
class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, multiple_of=64):
        # Auto-pad to multiples of 64, aligned to Tensor Core hardware
        hidden_features = multiple_of * ((hidden_features + multiple_of - 1) // multiple_of)
        self.gate_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.up_proj = nn.Linear(in_features, hidden_features, bias=False)
        self.down_proj = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x):
        # SiLU(Gate) × Up → Down
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

**Key Advantages**:

- **Gating Mechanism**: SiLU-activated Gate branch performs element-wise filtering on the Up branch, letting the network decide which features pass through
- **Bias-Free Design**: The three Linear layers in this SwiGLU module omit bias, reducing their parameter count; this does not mean every Linear layer in the network is bias-free
- **Tensor Core 64 Alignment**: `hidden_features` auto-pads to multiples of 64 for full GPU hardware utilization

### Dual-Tower Matching Mechanism

The policy head uses a Dual-Tower architecture for action evaluation:

```
Intent Tower                        Option Tower
      ↓                                   ↓
┌─────────────┐                   ┌─────────────┐
│ Global state│                   │ Target card │
│ feat vector │                   │ Action type │
│ (v_input)   │                   │Response/limit│
└──────┬──────┘                   └──────┬──────┘
       │                                 │
       └────────────┬────────────────────┘
                    ↓
              ┌───────────┐
              │   Concat  │
              │   Fusion  │
              └─────┬─────┘
                    ↓
              ┌───────────┐
              │ Policy MLP│
              └─────┬─────┘
                    ↓
          Action probability distribution
```

**Comparing legal actions within a prompt.** Training pools the normalized option features over legal choices. A learned per-feature weight compares each option with that mean. The resulting correction lies between −1 and +1 and is added to the original action score before masking and softmax. A single legal choice receives zero correction. For example, offering a second activation B can change the odds of activating A relative to passing. PPO learns the weights from sampled actions and estimated advantages. BC learns them from demonstration choices.

The scorer adds one parameter per model dimension. When training resumes from an older PTH, the new weights start at zero, preserving the initial policy output and the existing Adam moments. Inference follows the architecture stored in the file. Deploy newly trained weights with an ONNX graph exported from that checkpoint.

### Curiosity-Driven Exploration

GalateaCore uses **entropy regularization** and **historical model leagues** to encourage exploration
and opponent diversity, reducing premature convergence and forgetting risks. These mechanisms
do not guarantee avoidance of local optima or improved playing strength.

## Feature Encoding System

### Encoding Dimensions

| Feature Type | Dimensions | Description |
|--------------|------------|-------------|
| Continuous Global Features | 17 | Turn count, relative initiative/turn identity, per-player turns, LP, and zone counts |
| Categorical Global Features | 1 + 3 | Phase; relative decision/turn/starting-player roles |
| Card Features | 66 + 2 categories + compact public state | Numeric/effect/type/link features plus zone, position, relation, and status categories |
| Semantic Features | 128×8 | Up to 8 effect slots per card |

### Card Feature Details

```python
feat_numeric = [
    owner,              # Controller (1.0/-1.0)
    sequence / 10.0,    # Sequence
    current_atk / 4000, # Current ATK
    current_def / 4000, # Current DEF
    base_atk / 4000,    # Base ATK
    base_def / 4000,    # Base DEF
    pos_x, pos_y,       # Field coordinates
    level / 12.0,       # Level
    lscale / 13.0,      # Left Pendulum Scale
    rscale / 13.0,      # Right Pendulum Scale
    is_public,          # Whether face-up
    overlay_count / 5,  # Xyz material count
    counter_count / 10, # Counter count
    is_equipped,        # Whether equipped
    used_effect_mask[0:8], # Effect slots already activated this turn
    rank / 13.0,        # Rank
    link_rating / 8.0,  # Link Rating
]
# + separate card_zone / card_position categorical embeddings
# + 32-dim type mask (Monster/Spell/Trap/Effect/Fusion/Synchro/Xyz/Pendulum/Link...)
# + 9-dim link arrows
```

Standard public `query_card/query_field_count` data also supplies dynamic identity, reason bits, original owner, `DISABLED/PROC_COMPLETE/FORBIDDEN`, equip/effect-target/reason-card relations, up to 16 overlay identities, eight typed-counter slots, and the 32-bit disabled-zone mask. Reason, counter types, and zone masks are stored losslessly as little-endian bytes in trajectories and expanded only during the network forward pass, avoiding redundant bit matrices in PPO rollout storage. Player-relative visibility masking is applied before these fields enter the network, so facedown opponent cards do not leak identity or state.

Although CDB reuses one raw integer for Level, Rank, and Link Rating, Core queries expose independent `level/rank/link_rating` values. Xyz and Link monsters ordinarily have `level=0`; the model treats zero as “not applicable,” not missing, and never backfills Level from static Rank or Link Rating.

Core internally retains exact summon method, source, and player, but the current public query API does not export them. Galatea maintains no private Core fork and does not infer them from card category or movement order. Only public `STATUS_PROC_COMPLETE` currently represents “properly summoned”; the remaining fields are an upstream API item.

### Action Encoding

```python
act_dict = {
    'act_card_idx': [...],   # Visible target entity indices [120, 5]
    'act_type': [...],       # Action types
    'act_desc': [...],       # Effect description Hash
    'act_mask': [...],       # Valid action mask
    'act_race': [...],       # Announced race
    'act_attr': [...],       # Announced attribute
    'act_code': [...],       # Candidate/announced card code
    'act_place': [...],      # Placement positions [120, 5]
    'act_operation': [...],  # Yes/No/Select/Unselect/Finish/Cancel semantics
    'act_summon_method': [...], # Summon category; unknown special summons are explicit
    'act_response': [...],   # Semantic response value
    'act_signature': [...],  # Four-byte stable full-action signature
    'act_context': [...],    # min/max/result count/finish/cancel [120, 6]
    'act_target_code': [...],# Hidden-zone or macro target codes [120, 5]
    'act_target_value': [...],# Tribute/dual-level/counter values [120, 5, 2]
    'act_controller': [...], # Actor-relative controller
    'act_location': [...],   # Engine zone
    'act_sequence': [...],   # Sequence within the zone
    'act_position': [...],   # Target position category
}
```

<a id="ordered-context-aggregation-model-protocol-v3"></a>

### Ordered context aggregation

Chains and recent activation history cannot be represented by adding positions and then taking a mean: `Σ(semanticᵢ + positionᵢ) = Σsemanticᵢ + Σpositionᵢ`, so swapping two events leaves the result unchanged. `OrderedContextPool` uses this path instead:

```text
semantic token + fixed-slot vector
              ↓
depthwise 1D local convolution (distinct previous/current/next weights)
              ↓
channel mixing + residual normalization
              ↓
valid-item-masked attention pooling
              ↓
one order-sensitive context vector
```

Chain slots 1–12 retain Core insertion order. Each link also encodes card ID, effect description, chain index, handler location, triggering location, and relative controllers. History slot 0 remains the most recent activation. Bidirectional local mixing only sees already-observed events and does not expose future information. Empty contexts return zero and padding cannot enter either convolution input or final attention weights.

Each card's eight effects also carry explicit slot embeddings. Bit N in `used_effect_mask` can therefore learn a direct relationship with semantic effect N instead of collapsing the Slot Attention input into an unordered effect set.

Action Protocol V2 does not treat `GameAction.index` as learned semantics. `index` and `decision_bytes` only translate the final choice back to Core; the policy sees operation, card code, location, constraints, and resulting selection set. Type 26 retains Core's native sequential Select/Unselect flow, producing a new snapshot and trajectory row at each step. Static combinatorial messages such as Types 15/20/21/22/23/25 first enumerate complete legal responses and then let the policy choose one. Type 21 simultaneous-trigger sorting shares the sort response with Type 25; Type 22 exposes candidate cards, counter type, requested total, and per-card availability to Pass 1.

V4 maps the six fixed `MSG_SELECT_IDLECMD` lists to normal summon, special summon, reposition, monster set, spell/trap set, and activate. `act_operation` and `act_summon_method` are `[120] uint8` fields scoped to the current legal-action snapshot and consumed by the action signature, policy network, ONNX, and replay. Standard Core list ordinals prove only the broad normal/special family; they do not prove Ritual, Fusion, Synchro, Xyz, Pendulum, or Link. Special-summon candidates therefore use `SPECIAL_UNKNOWN` unless a future Core message or verified runtime context supplies direct evidence. Source zone and monster card category may be displayed separately but never become summon-method labels. The normal-summon list likewise does not prove a Tribute subtype; `TRIBUTE` remains reserved for direct evidence.

The selection state machines follow `playerop.cpp`. Type 15 enforces its count range; Type 20 enforces both maximum card count and summed `release_param`; Type 23 carries mandatory placeholders and dual values through Core's Exact/SumGreater boundary and never invents cancellation; Type 26 returns exactly one Select/Unselect index or `int32(-1)` for Finish/Cancel. Types 20/23 expose Pass-1 material candidates so model preference participates in macro reduction. Type 26 pins its terminal action at the front so the legal exit survives the 120-action fixed shape. The `set_responseb` buffer matches Core's 512-byte read.

`MODEL_PROTOCOL_VERSION` is maintained independently from both the framework release and checkpoint-container version. It is embedded in PTH top-level metadata, `net_config`, model state, ONNX metadata, and artifact manifests. A mismatch means the input tensors or action-head weights are incompatible and is rejected.

### Exact Card Identity (Model Protocol V4)

The root `card_vocab.json` assigns each real card code a unique, contiguous, append-only token. Token `0` means padding, `1` means unknown, and `2/3` represent hidden opponent hand and Spell/Trap occupancy. Real cards begin at `10`. The embedding table has 20,000 rows. The number of registered cards depends on the synchronized vocabulary.

Deck identity, cards entering a duel and raw records retain the codes from the `.ydk` file. After applying each seat’s visibility mask, the encoder maps confirmed alternate artwork to the original card’s token. Board observations, actions and effect slots share its semantics. The deck profile sums initial and remaining copies across artworks separately for Main and Extra. Distinct cards treated as having the same name by the rules retain their own codes and effects.

Scene cards, top overlays, initial decks, chain cards, candidate/announcement cards,
macro-action targets, and Lua-semantic references all share this vocabulary. The structural
`protocol_schema_hash` remains stable across valid appends; PTH, `net_config`, ONNX,
artifact manifests, and `.gkg` separately store the exact training-time vocabulary hash and
count. A model loads only when its mapping is an exact prefix of the current lineage authority,
which keeps older V4 models usable while rejecting reordered or independently forked mappings.
Ordinary resource updates synchronize Galatea's authority by default and may target a custom
source. Custom cards can be appended through WebUI or `python main.py vocab`, but every machine
in one model lineage must receive the same file. A locally newer CDB only excludes affected decks.
`semantic_lookup.py` compiles the eight Lua slots per card into rows indexed by exact card token. Scene and deck observations carry tokens, while chain and history rows also carry slot IDs. The network reconstructs static features on device, so shared memory and trajectories need only the indices.

`semantic_lookup_v1.npz` contains the numeric model table. Workers use `semantic_lookup_v1.json` for slot resolution and integrity information. ONNX export embeds the table into the graph or `.onnx.data`. Appending cards preserves older prefixes. PTH weights can keep using current semantics after compatible edits to existing cards. Exact replay and ONNX check the semantic content identity. Both compiled assets are rebuildable and included in one-click and `.gkg` packages. See [semantic update compatibility](code_semantics_en.md#existing-models-and-semantic-updates).
`protocol_schema.py` is the single owner of V4's `MODEL_PROTOCOL_VERSION=4`, while
`checkpoint_utils.py` owns `CHECKPOINT_FORMAT_VERSION=3`. V3 checkpoints are
intentionally not migrated.

<a id="phase-4-deck-protocol-boundary"></a>

### Opening decks and deck encoding

The deck protocol defines `DeckSpec`, `DeckProfile`, `MatchContext` and `DuelSummary`. `DeckSpec` retains the complete Main/Extra/Side construction and
derives content identity from section, exact card code, and copy count rather than filename
or `.ydk` ordering. `DeckProfile` is derived from Main and Extra only; its serialized form has
no Side field and is the only stable deck boundary available to the current BO1 policy.

The resource layer now parses and separately validates `.ydk` `!side` sections. A Side-only
unknown-card warning does not exclude an otherwise valid deck from current BO1 training or
Arena sampling, while Main/Extra failures still do. `DuelState` retains both an immutable
initial Main/Extra image and Core-driven remaining lists, preventing later encoders from
mistaking drawn cards for cards absent from the construction. `MatchContext` and `DuelSummary`
are external extension points for future BO3 siding and deck building; they currently emit no
policy inputs and never enter single-duel observations, the network, or PPO trajectories.

A Worker registers the learner seat’s per-duel opening list by `profile_id`. Each sample stores an `int32 deck_profile_index` along with dynamic `deck_idx/deck_mask`. The Worker registers `deck_race/deck_attr/deck_setcodes` once per token. The Trainer checks these static attributes for conflicts, remaps local indices to the merged catalog, and reconstructs attributes in token order before each PPO mini-batch. The catalog contains tensors and supports `weights_only=True`. The numeric profile index is used only for lookup.

The model accepts up to 128 opening-list entries. Each distinct entry carries an exact card token,
Main/Extra section, initial and current remaining copy counts, plus the existing race, attribute,
and set-code labels. The same code in different sections is counted independently. PPO still
reconstructs stable fields from the per-duel catalog; only `deck_profile_remaining_count` is
stored per decision. The BO1 Encoder emits Main/Extra only. `DeckSection.SIDE` is reserved for a
future deck-building/BO3 caller outside `DuelState`.

### Opening construction and current deck profile

`DeckEncoder` uses shared weights to represent both the starting list and its current inventory in the Main and Extra Decks. Each representation has `d_model` components per deck.

| Call | Copy counts | Use |
|---|---|---|
| `encode_self_opening_style(batch)` | Both channels use initial counts. Static profile fields suffice. | Encodes the opening list. Training labels and arena replay comparisons use this same method on the opponent’s known starting list outside policy inference. |
| `encode_self_current_style(batch)` | Initial and remaining counts, including zero for depleted entries | Feeds the shared policy and value state, layered FiLM and planner |
| `encode_self_styles(batch)` | Both count conditions for the same batch | Returns `self_opening_style` and `self_current_style` with shared per-card features and input projection |

A card included three times and drawn once in the opening hand contributes counts of `(3, 3)` to the opening representation and `(3, 2)` to the current one. When all copies have left the deck, the current pair is `(3, 0)`. With fixed weights the opening representation remains independent of draws, current counts and board changes. Updating the model can change the representation of the same list.

The current profile tracks identities and sections present at the start. The dynamic `deck_idx/deck_mask` sequence separately represents additions and moves into new sections. The profile alone cannot identify cards in hand, set cards or their destinations. Both representations describe the observing player's own deck. Regular decisions estimate the opposing opening style from visible cards.

For each observation, the encoder visits the remaining Main and Extra cards in order. It reuses the token, race, attribute and set codes only when the model card ID and section match an opening entry. Other cards use the regular card database lookup. Counts are rebuilt separately for each section. Field entities still use current attributes.

Each entry combines its card token, race, attribute, set codes and a masked mean of valid Lua code vectors. Eight learned queries read the unordered entries. The aggregate style is permutation invariant. For per-card features, `encode_deck_profile(batch)` returns the current style, a fixed set of relation vectors and features aligned with the input order. Requests for style alone skip per-card writeback.

The model configuration field `self_style_version` selects the forward path. A missing field or zero selects current-only inference. Versions 1, 2 and 3 compute both representations together on each forward pass. For example, when all three copies of a card have left the deck, the model sees the opening count and the depleted current count. The mean of dynamic remaining-card features stays available separately.

| Destination | Current profile | Opening construction |
|---|---|---|
| Layered FiLM | Existing generator and gate | Independent generator and gate with a shared limit on the combined output |
| Shared policy and value state | Added directly | Added through a separate linear projection before joint state normalization |
| Goal planner | Existing deck projection | Independent 128D projection added to the current projection before planner fusion |

The opening state and planning projections start with zero weights and have no bias. All three added paths initially contribute zero when upgrading an existing model. Training learns their influence. The opening planning projection shares the planner's gradient clipping. The existing schedule scales planning gradients on their way back to the encoder.

**Opening card representations** (`self_style_version=2` or `3`). Each opening entry queries the eight opening relation vectors. The encoder adds that context to the entry, normalizes it and projects it to model width. The same card can have different representations in different decks. For a fixed model and opening list, drawing the last copy leaves this representation unchanged. The current profile still tracks depletion.

An entity receives a representation only if its identity is visible, the observing player originally owned it and its token matches exactly one opening Main or Extra Deck entry. Copies share the same entry. Changing control preserves original ownership. Ambiguous entries, unknown ownership and unmatched entities receive zero.

- The entity gate adds the card representation before board relations are encoded. This can affect the shared state, value and policy
- The action gate adds a separate contribution before the action head gathers entities. Multiple `act_card_idx` slots retain their original aggregation and sort weights. An empty pointer never identifies a physical copy
- Version 3 can read an opening entry directly for a legal Special Summon from the acting player’s Extra Deck. All pointers must be empty and the visible token must match exactly one opening entry across both sections, in the Extra Deck. This uses the existing action gate once. It leaves original pointers, effect slots and cached state untouched

Each gate learns one `tanh` coefficient per model dimension. Both start at zero when resuming versions 0 or 1. The first backward pass trains the gates. Once open, they pass task gradients to the card attention layer. There is no individual card score label. The vectors alone cannot estimate the win rate change from a substitution. Both paths stay active when layered FiLM is disabled. Resuming version 2 keeps learned gates, so a newly eligible candidate may immediately change the relative scores of its entire action set. Direct inference respects the saved version.

Workers disable deck FiLM for 10% of training duels. Both branches use one `deck_film_mask` per duel. Central inference and PPO replay the same mask. Direct paths to the shared state and planner remain active when modulation is disabled. Arena and deployment enable deck FiLM by default.

The event protocol uses `TRANSITION_EVENT_FORMAT_VERSION=2`. An event starts after an
action is successfully submitted to Core and ends at the next decision, Retry, or terminal boundary.
Each event carries actor, turn/phase, action
semantics, source/targets/effect slot/summon method, public Core message labels, and LP, eight-zone-per-
player, and chain-depth deltas. Cancel, decline, selection finish, Retry, chain negation, and disable
have deterministic result bits. [Each seat](public_observations_en.md#visible-history) filters completed events by visibility
before retaining the latest 16. Intent, source and targets have separate masks, so a public
outcome can remain visible even when the selection is private.
In a Type 26 unselect event, the source identifies the removed card. The targets describe the expected remaining selection, which may be empty.

The encoder converts seat-visible events to fixed-shape compact tensors.
Sources recover exact Lua effect-slot semantics, while targets use card identity and all-code semantic
summaries. Up to five targets are pooled within an event; fixed temporal positions, a depthwise local
convolution, and attention pooling retain order across events. Empty history is exactly zero. The final
vector enters shared policy/value `v_input` through a per-channel zero-initialized gate, preserving
initial behavior while allowing the first backward pass to open the path. The same contract now spans
central inference, Worker/PPO trajectories, and ONNX without changing rewards, legal actions, or GAE.

#### Posterior labels and auxiliary heads

A single transition may include the end of a chain, a turn change, a draw and damage. The Worker records public LP and zone counts at the first `MSG_CHAIN_END` and immediately before processing the first `MSG_NEW_TURN` in that transition. Chain-end and turn-end supervision use their respective snapshots. A monster returning to hand in the End Phase counts toward turn end. The next turn’s draw is excluded. Next-decision and terminal labels use complete events. These snapshots add no decisions and leave reward timing and GAE unchanged.

Training labels follow `AUXILIARY_TARGET_FORMAT_VERSION=3`. The network reads the latest 16 visible events. A training Worker retains references to the completed events in the duel and aligns them to decisions using the increasing sequence ID returned on action submission. At trajectory commit it builds four horizons covering the next decision, chain end, turn end and genuine Core terminal.
Targets contain validity masks, accumulated LP and both players' eight-zone deltas, event counts, plus
immediate result bits, public message groups, boundary, summon method, chain depths, player-relative
outcome, terminal reason, and remaining event count. Aborted duels still roll back atomically. A
truncation or unfinished final action remains missing instead of receiving a fabricated zero label.
Full-event references and temporary prefix sums are released at duel end. Only fixed-shape posterior targets reach the Trainer. `Auxiliary_Targets/*` records coverage at each horizon and the observed frequencies of retry, cancellation, state change and chain negation. The ground truth is used for supervision and reporting after collection.

Each row also records the actor seat. The training-only `StructuredAuxiliaryHeads` consume the
shared state representation plus the option representation that was actually executed, then use an
independent 256-wide MLP to predict immediate result bits/public messages/boundary, immediate
resource and chain changes, chain-end/turn-end/terminal resource changes, terminal outcome, and
remaining-event length. Classification uses BCE or cross entropy and continuous targets use Smooth
L1. Every horizon is normalized through its validity mask, so missing futures contribute no loss.

The normalized auxiliary objective enters PPO with coefficient `0.1`, but predictions never feed
policy logits or value. For the first 100 mini-batch updates the shared representations are fully
detached and only the heads train as probes. During the next 900 updates, the gradient returned to
the shared backbone ramps linearly from zero to a 0.2 multiplier. This is gradient scaling, not a
guarantee that auxiliary gradient norms stay below 20% of PPO norms. Base/head clipping is separate
at 0.5/1.0, but PPO and auxiliary gradients still add on shared parameters and may agree or conflict. The schedule resumes from
checkpointed `train_step` rather than restarting.

The ordinary three-output forward does not execute the auxiliary MLP. Central inference, Arena,
Link, and historical ONNX opponents use that path. The standard ONNX wrapper still returns only
`action_logits` and `values`, so export prunes unused head weights; PTH training checkpoints retain
them for training resumption. Their training curves appear under `Auxiliary_Train/*`.

#### Planning latents and consistency training

Each step also carries a planning-consistency pair role. Only adjacent decisions by the same actor in the same
turn and phase form non-overlapping pairs. PPO shuffles even mini-batches as two-sample units, keeping
real pairs intact without duplicating samples; incomplete random tails are omitted. Consistency constrains only the direction
of the two 128-dimensional planning vectors. Its weight is `0.1` inside the planning objective, which
itself enters PPO at `0.05`; it neither requires the same action nor introduces hand-authored tactics.

`GoalPlanner` projects the shared `state_repr`, the player's deck representations, and global/phase `film_context`
separately and fuses them into `plan_latent` on every forward pass. A training-only target decoder
uses the existing missing-safe posteriors to predict chain-end, turn-end, and terminal resource
summaries, genuine terminal outcome, and remaining length. The first 100 updates still isolate the
old shared backbone through the gradient bridge, followed by the same 900-update ramp to 0.2, while
the planner itself remains trainable throughout. Planner and training-decoder parameters have
separate clipping from the original PPO base.

Policy and value use independent projections, zero-initialized per-channel `tanh` gates, and a ±0.5
residual bound. Zero gates preserve initial outputs bit for bit; PPO first trains the gates and then
gradually exposes decision making to the planning projections. There is no cross-decision discrete
option, action script, or tree search: any state change triggers replanning. Standard ONNX therefore
retains the planner and both bounded inference paths while still exposing only logits/value and
pruning the target decoder plus structured auxiliary heads. `Planning/*` and
`Planning_Histograms/*` diagnose losses, gate opening, pair coverage, and latent collapse only; no
latent dimension has a predefined “attack/defense/deck line” meaning.

#### Opponent opening-deck targets

Accepted trajectories record the acting seat, decision interval, and the opponent’s opening Main and Extra Deck, including sections and copy counts. Completed games and trusted truncations are eligible. The trainer uses complete opposing lists for targets and for the learner’s oracle vector. Replays with known decks use them for scoring.

After PPO updates the policy for the iteration, the trainer encodes each distinct opening deck with the current card features and `DeckEncoder`. Remaining counts equal starting counts. The next iteration re-encodes the decks with its own weights. A deck outside current vocabulary or card database coverage has no target. A new run can train the head after the first effective PPO update with eligible samples.

#### Predicting opponent deck style during play

Each observer estimates the opponent’s opening style from three groups of cards.

| Source | Inclusion rule |
|---|---|
| Visible cards originally owned by the opponent | The observer can identify the card and its original owner. Changes of control preserve attribution. An unknown owner requires confirmation. |
| Cards the opponent is known to hold | Known cards in the opponent’s deck and hand memory with a positive lower bound |
| Cards the opponent might still hold | Public hand memory with no confirmed copy remaining |

Possession gives no exact opening count. For example, a public search followed by a concealed set can leave a card in the third group. Each group uses distinct model card IDs and excludes reserved IDs, generated tokens and missing static entries. The same card can appear in different groups. After a move the original owner may be unavailable until the next query. Chain and prompt entries can fill the context before hand memory fits. Only the current observation supplies evidence.

The predictor reuses the current model’s card ID, race, attribute, set codes and Lua features. It concatenates three group means (zero for empty groups) and three log-transformed counts of distinct IDs, using `log(1 + count)`. At model width 512 the resulting 1,539 features pass through a 128-unit hidden layer with SiLU and a 512-unit output layer. Empty input leaves only the learned prior. The predictor excludes the decision maker, prompts, the observer’s decklist, candidates, play history and shared state. [Extraction and encoding](../deck_encoder.py#L364)

After PPO, the trainer uses the same weights to encode card features and opening targets. The independent predictor receives at most one optimizer step per iteration, with both features and targets detached. The predictor still learns from visible cards during oracle games.

The trainer selects up to 256 games at evenly spaced positions among the accepted game segments with a usable opening deck target. Every tenth iteration, it sets aside about a fifth of this group as whole-game holdouts. It uses additional fitting slots first for opponent decklists missing from the fit, then for other evenly spaced games. Fitting and evaluation together use at most 512 games and 3,072 decision states per iteration. Only fitting games from the original evenly spaced group supply decklists for the next blind reference. [Game selection and budget](../deck_trajectory.py#L314)

Each fitting game contributes the seat’s first committed decision, up to four from decisions 2–64 and up to four from decision 65 onward. The trainer divides each available range into intervals and rotates the sampled position within each interval. Short and truncated games contribute only decisions that occurred. The budget covers every available phase in each selected game before distributing extra points across games in turn. Each game has equal weight in the overall and per-phase errors. Holdout games retain the first decision and one rotating point in each available later phase. [Sampling](../deck_trajectory.py#L383) · [Error weighting](../trainer.py#L371)

**How a prediction reaches the policy**

At the end of iteration 100, PPO has finished and the independent predictor has taken its supervised step. To [fit the correction](../trainer.py#L175), the trainer re-encodes both visible evidence and complete opening targets from iterations 98 and 99 with the current model. It keeps up to 128 known nonmirror games per iteration from the evenly spaced fitting group, with up to three points per game that contain evidence. Each game has equal weight. Iteration 100 supplies samples for later corrections only. The rolling window stores three groups of visible card IDs and separate supervision lists in process memory.

For a raw row vector `p`, the estimate is `mean_target + (p − mean_prediction) W`. The ridge penalty equals 0.1 times the total weighted prediction variance. The trainer folds this transformation into a copy of the final linear layer and publishes the predictor in the policy. The supervised head and its Adam state keep learning independently. Collection and PPO in iteration 101 share the same snapshot. The policy needs no additional input or per-decision layer.

One prior iteration can suffice if it supplies at least two distinct opponent lists across eligible games. Missing targets, degenerate fits or insufficient history leave the previous predictor weights in place. Resuming restores the deployed predictor from the policy weights and rebuilds the window in memory. A fresh model starts with the predicted contribution inactive until its first successful publication. Training only on mirrors can leave the snapshot unchanged indefinitely.

Every tenth iteration, [paired gains](tensorboard_metrics_en.md#12-predicting-opponent-deck-style) compare the new snapshot, the supervised head and the fitted target mean on nonmirror holdouts with evidence. The holdout applies to the prediction task. PPO can use the same games. Scores never decide whether to publish or adjust conditioning strength.

The PTH entry `opponent_style_predictor` stores `target_mode=current_opening_public_v2`, `input_mode=visible_cards_v1`, predictor weights, the separate optimizer and up to 64 recent reference decklists. Matching records resume training. The old shared-state predictor used different inputs, so migration starts this predictor afresh. Policy and PPO optimizer restoration follow their existing rules. BC carries the predictor forward. Initializing PPO from weights resets optimizer state.

**Interaction with policy conditioning**

On each decision the policy uses the observer’s evidence, a fixed table of card features and the predictor snapshot for the current rollout. After PPO the trainer refreshes the table. A successful calibration updates the policy predictor in place. PPO trains the projections without sending gradients to the predictor. With no trained snapshot or no evidence, the predicted contribution is zero. Replays can still score the empty-input estimate.

The [opponent opening branch](../galatea_net.py) has its own weights and contributes at the same three points as the observer’s opening style. A new or migrated branch starts with zero contribution.

- Layered FiLM adds `0.25 × tanh(gate) × tanh(generator output)` to the scale and shift inputs for attention and feed-forward sublayers before the common amplitude limit
- Shared state adds `0.25 × tanh(opponent state projection)` to the deck representation used by policy and value
- The planner adds `0.25 × tanh(opponent planning projection)` to the opening input for goals and decisions

The coefficient bounds individual contributions at the point of addition. Changes in action probabilities depend on learned weights. Holdout errors never adjust the coefficient. This branch estimates the opening deck only.

During mixed-precision training, the opponent state and planning projections compute `tanh` in FP32 and cast the result back before addition. Backpropagation uses the saved FP32 activation so early rounding to ±1 in BF16 or FP16 causes fewer zero gradients. The derivative still becomes small near saturation. Inference precision, the coefficient and predictor training are unchanged.

**Training groups**

The WebUI inherits the checkpoint setting and enables conditioning by default for new models. With conditioning enabled, the trainer draws one group per game and keeps it through termination or truncation. All groups supply learner samples to PPO.

| Group | Probability | Information used by the learning seat |
|---|---:|---|
| Predicted | 85% | Estimates based on cards visible to that seat |
| NoDeckFiLM | 10% | Layered deck FiLM disabled for both decks at this seat. Global FiLM, shared state and planning remain active |
| Oracle | 5% | An opening style vector computed once from the opposing Main and Extra Deck by the current model, using the same projections and coefficient |

Oracle games use the vector from the start. The encoder ignores deck order. Candidate selection, combination scoring, truncation values and PPO reuse the same vector. The other self-play seat observes only its own evidence. Arena, Link and standard ONNX have no oracle input. With `train --no-opponent-style-film` the opponent branch and oracle games are off. Predictor training and the original 10% layered deck FiLM dropout remain active.

Legacy inference keeps the original network. Resuming training removes the shared-state branch and its optimizer slots, then reuses a trained card predictor if available. Removing a nonzero legacy contribution can change the first decisions. Models with the new branch resume with their own saved projections.

**Arena replay**

With prediction recording enabled and the opposing opening Main and Extra lists available, a PTH with the card predictor evaluates every recorded event and decision from its own seat. Recordings use the deployed predictor whenever it is ready, including when conditioning is disabled. Older models and models awaiting publication can use a trained independent head for scoring. Each observer encodes the actual opposing opening list once for scoring. The replay plots mean squared error across vector coordinates. The estimate can remain unchanged through a decision handoff if the evidence stays the same. Shared-state predictors record errors only on their own decisions. Different models may have different representation spaces, so comparisons across seats cannot establish playing strength. [Metrics and baselines](tensorboard_metrics_en.md#12-predicting-opponent-deck-style)

### V4 Player and Categorical Global State

Core `MSG_NEW_TURN` independently maintains `turn_player`, the first `starting_player`, and
per-player turn counts; interaction messages alone update `decision_player`. The encoder maps
each role into unknown/self/opponent from the acting perspective, so a response during the
opponent's turn is not mislabeled as one's own turn. Phase uses an 11-class embedding that
conditions both the global token and FiLM. Card, chain, and action zones/positions use bounded
categorical embeddings instead of treating bit masks divided by constants as distances.

---

## Semantic Knowledge Base

The model registers the `[card_token, effect_slot]` table as non-parameter buffers. A card token and effect-slot ID select the static features. Missing bindings use whole-card semantics. A verified compiled pair is sufficient to construct the model. The source group is used to generate or refresh it. Checks cover slot and vector indices and semantic identity.

### Construction Flow

```
Lua Script (c12345678.lua)
         ↓
    ┌─────────────┐
    │ Lua Parser  │  ← Lexical/block-stack and static-reference extraction
    └──────┬──────┘
           ↓
    ┌─────────────┐
    │ Category    │  ← CATEGORY_XXX
    │ Conditions  │  ← RACE/ATTR/SETCODE
    │ Special Hash│  ← Code block clustering
    └──────┬──────┘
           ↓
    knowledge_base.json + hash_mapping_report.json
    code_embeddings.npy + code_embeddings_idx.json
           ↓ one-time compilation
semantic_lookup_v1.npz + semantic_lookup_v1.json
```

### Semantic Feature Structure

Each card has up to 8 effect slots, each containing:

| Field | Dim | Description |
|-------|-----|-------------|
| category | 8 | Effect type ID |
| requirements | 16 IDs per slot | A multi-hot vector over the registered conditions, with up to 256 IDs across the library |
| setcode | 4 | Associated archetype |
| numbers | 4 | Magic number parameters |
| ref_codes | 4 | Associated card IDs |
| race | 4 | Associated races |
| attr | 4 | Associated attributes |

Each effect carries an explicit slot identity from 0 to 7. The source group contains the KB, Hash continuation map, code matrix/index and `code_embeddings_meta.json`. Source, dependency, encoder and chunking identities decide which slots need regeneration. Existing vectors without provenance are rebuilt on their first local update.

At initialization, the encoder cross-checks modeled slots against code-vector rows and index keys. The semantic generator follows a single `Effect.CreateEffect(c)` object to its `SetDescription(aux.Stringid(...))` and binds the full runtime `desc` to its Lua slot. GameState, candidate actions, chains, history and `used_effect_mask` use this mapping. Unresolved dynamic descriptions fall back to whole-card semantics. See [semantic assets](code_semantics_en.md).

### Hash Clustering Algorithm

For effects that can't be classified with standard CATEGORY, code block hashing is used:

```python
def _hash_code_block(self, code_block):
    # 1. Lexical normalization
    clean_code = code_block
    clean_code = re.sub(r'\b1\s*-\s*tp\b', '<OPPO>', clean_code)
    clean_code = re.sub(r'\b(tp|ep|rp)\b', '<PLAYER>', clean_code)
    clean_code = re.sub(r'\b\d+\b', '<NUM>', clean_code)
    # ...
    
    # 2. Compute MD5 Hash
    hash_val = hashlib.md5(clean_code.encode()).hexdigest()[:8]
    
    return f"CUSTOM_HASH_{hash_val.upper()}"
```

---

## PPO Training Framework

The [TensorBoard Metric Reference](tensorboard_metrics_en.md) documents exact training/auxiliary/planning aggregation and source locations, separating training fit, actual updates and independent playing-strength evaluation.

Mixed-precision training and inference run deck semantic projection and the deck encoder in FP32 for opening, remaining and per-card outputs. Other layers retain their existing precision settings. Small batch-dependent differences can remain.

`ppo_control.py` centralizes GAE lambda=0.99, at most four epochs, and target KL=0.02.
With γ = 0.998 the direct effect of the final reward on the unnormalized advantage halves every 57.5 decisions by the learning seat. Larger λ also carries more variation from later actions.
CLI/WebUI support explicit 0.98/0.995 comparisons or target KL=0 to disable the finite-shift threshold.
By default, before each backward pass, sampled old/new action log-probabilities estimate
`mean(expm1(log_ratio)-log_ratio)`. Above 1.5×target, all remaining policy, value, auxiliary, and
planning updates stop for that rollout. Nonfinite shifts always stop. No extra network pass is
required; this is not a strict trust region or rollback. Full mini-batches and random-tail omission
remain unchanged to avoid dynamic-shape recompilation.

Per-iteration `PPO_Update/*` reports actual updates, completed/started epochs, effective sample
reuse, tail size, quantiles of mini-batch mean KL/clip fraction, and stop flags—not quantiles of
individual actions. `Configuration/PPO` records launch controls, requested learning rate, and
effective optimizer rates. Resume uses current launch controls rather than treating checkpoint
audit values as command-line overrides. `train_step` counts actual optimizer updates; FP16
GradScaler skips do not advance the auxiliary ramp.

Collection distinguishes a genuine terminal from a decision limit, Worker budget or failed duel. At a limit, the Worker advances messages and opponent responses to the learner’s next decision or a genuine terminal, with a 15-second grace period. Missing a trustworthy boundary rolls the duel back. Terminal GAE bootstraps with zero. A trusted truncation evaluates the successor state from the learner’s perspective using that duel’s deck FiLM mask. A value-only ZMQ request produces no action, log probability or training row. Each truncation is counted once with its reason and actual decision count.

### Interpreting KL early stopping

KL measures drift from the rollout-collection policy, not win rate, percentage loss or knowledge learned.
Clipping cannot guarantee small distribution drift, so an additional guard is useful; see
[OpenAI's PPO explanation](https://spinningup.openai.com/en/latest/algorithms/ppo.html).

Current mini-batch **sampled-action** log-probs estimate
`mean(expm1(new_log_prob-old_log_prob)-(new_log_prob-old_log_prob))`.
This nonnegative estimate is not exact full-rollout KL or another network call.
Default `target_kl=0.02` gives an actual `1.5×0.02=0.03` threshold.
Checks run between forward and backward. By default, sampled KL above the threshold or any nonfinite KL ends the remaining updates for this rollout.

**Optional first-pass check** (`--kl-first-pass`, off by default). With a positive target T, Workers save the learning seat’s final candidate scores. PPO compares old and current policies on the same candidate set for each row and averages KL(old ‖ new) over the mini-batch. Call this F and the sampled estimate S.

- Stop if F > 1.5 T. If S > 1.5 T, continue only when both F and its trailing mean are at most T. The mean includes the current mini-batch and up to two preceding mini-batches from the shuffled first pass.
- A missing score column or an absolute selected log-probability mismatch above 0.0001 falls back to sampled KL for the remaining updates. Nonfinite KL always stops. Later passes use the default rule.
- Reusing scores requires no extra forward pass. At 120 FP32 slots per row the extra raw data amounts to 30 MiB per 65,536 rows in each copy. These scores stay out of checkpoints.

Completed optimizer steps remain: **no rollback, training termination or rejection of the whole rollout**.
Policy/value/auxiliary/planning share the network, so remaining joint updates stop together.
The next iteration collects with the updated policy. Reduced reuse trades optimization on stale data
for smaller drift/fresher sampling: not impact-free, but not disabled learning or proof of convergence.
The guard does not guarantee that regression is impossible.

For `KL=0.03670 >0.03000,165 completed updates`, protection fired normally.
With31,648 samples,512-sized batches and4 requested epochs, each pass contains61 full batches,
for244 maximum steps.165 means two passes plus43 batches of the third, or
`165×512/31648≈2.67` effective sample reuses. The416-sample tail keeps fixed-batch handling;
reshuffling means it is not necessarily the same games omitted each time.
The triggering batch is not backpropagated; its KL is not a post-update re-evaluation.

A stop on iteration3 or earlier is not inherently abnormal: the guard constrains each rollout's drift,
not elapsed training age. Open **Training Manifold → TensorBoard → Scalars** alongside fixed benchmarks:

| Metric | Interpretation |
| --- | --- |
| `PPO_Update/Effective_Epochs`, `Optimizer_Updates` | Actual sample reuse and optimizer steps |
| `PPO_Update/KL_Early_Stop`, `Approx_KL_P95`, `Approx_KL_Max` | Stop frequency and mini-batch mean drift, not playing strength |
| `PPO_Update/Clip_Fraction_P95` | Fraction of sampled ratios outside clipping bounds |
| `PPO_Update/Nonfinite_Batches` | Should remain0; distinguish numerical failures from finite-KL stopping |

Persistent first/few-batch stops, low effective epochs, nonfinite values or benchmark regression warrant
checking old log-probs, collection/update conditions and learning rates; one stop is not grounds
to relax protection. `Configuration/PPO` retains current settings. Reserved CUDA cache and reuse of
the CPU merge pool do not themselves prove leaks: compare identical stages across warmed-up iterations.
Low memory after worker cleanup cannot establish the peak during PPO backward.

### Training Loop

```
┌─────────────────────────────────────────────────────────────┐
│                      PPO Training Loop                       │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Multi-Process Rollout Collection                        │
│     ┌─────────┐  ┌─────────┐  ┌─────────┐                  │
│     │Worker 1 │  │Worker 2 │  │Worker N │                  │
│     │Self 60% │  │Hist 25%│  │Rule 15% │                  │
│     └────┬────┘  └────┬────┘  └────┬────┘                  │
│          │            │            │                        │
│          └────────────┼────────────┘                        │
│                       ↓                                     │
│  2. Memory Aggregation                                     │
│     ┌─────────────────────────────────────┐                │
│     │ obs, actions, rewards, log_probs    │                │
│     │ + GAE advantage estimation          │                │
│     └──────────────────┬──────────────────┘                │
│                        ↓                                    │
│  3. Policy Update                                           │
│     for epoch in range(4):                                  │
│         for mini_batch in shuffle(memory):                  │
│             ┌─────────────────────────────┐                │
│             │ PPO Clip Loss               │                │
│             │ Value Loss                  │                │
│             │ Entropy Regularization      │                │
│             └─────────────────────────────┘                │
│                        ↓                                    │
│  4. Model Save (every 10 iters)                             │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### League Training Mechanism

To prevent strategy degradation, mixed opponent training is used:

| Opponent Type | Ratio | Purpose |
|---------------|-------|---------|
| Self-play | 60% | Pursue current optimal strategy |
| Historical Models | 25% | Prevent forgetting old strategies |
| RuleBot | 15% | Baseline anchor, ensure basic ability |

With WindBot disabled, the default weights in RuleBot/WindBot/history/self-play order are `0.15/0/0.25/0.60`. With WindBot enabled the defaults are `0/0.15/0.25/0.60`. The WebUI and `--league-weights` accept four weights summing to 1. The legacy `--windbot-rate` scales the remaining shares and cannot be combined with `--league-weights`.

In worker-probability mode each Worker draws one opponent type. Mixed training rotates an extra opening RuleBot game, preferring an ordinary AI Worker when no RuleBot was drawn. Pure WindBot batches omit that extra game. In step-quota mode the weights apply to accepted decision targets and the scheduler assigns Workers. An empty history pool redirects its share to self-play. WindBot responses advance the environment. PPO trains the model seat’s actions. See [WindBot training opponents](../integrations/windbot/README.md#主训练对手).

Quota scheduling assigns a new source between games. It excludes sources whose targets are covered by committed rows and outstanding reservations. For each remaining source, divide remaining steps by the estimated rate and then by concurrency including the new worker. Once valid samples are available, add one estimated game duration, calculated from mean game length and rate. This gives longer games a head start. A worker keeps its previous source when the score reaches 85% of the highest score. The same rule applies to all sources and only affects the next assignment.

The scheduler reserves the full step limit for each game in progress. The upper bound is the target plus `max(2, worker count) × game step limit`. For 36 workers, 65,536 target steps and a 1,500-step limit, this allows up to 119,536 rows. The CPU merge buffer keeps its regular capacity of 101,536 rows. After all workers exit, the trainer counts rows in completed files for this collection. Only an overflow triggers release and resizing of the previous pool. Actual action counts are checked during the merge. A mismatch stops the update. Quotas and truncation rules stay unchanged.

### Central Batched Inference Service

```
Worker 1 ──┐
Worker 2 ──┼──> ZMQ Request ──> CPU/CUDA Central Inference ──> Shared Result ─┬──> Worker 1
Worker 3 ──┘                                                                ├──> Worker 2
                                                                             └──> Worker 3
```

**Advantages**:

- Workers always stay on CPU; the current policy and self opponents do not create duplicate local networks or CUDA contexts
- Multiple workers always share one central inference service
- `device=auto/cpu/cuda` only selects the central inference and PPO update device
- `auto` prefers available CUDA and otherwise falls back to CPU; explicit `cuda` fails early when unavailable
- ZMQ carries only worker/request identifiers; observations and results use shared-memory slots protected by 64-bit completion IDs
- Windows validates system commit headroom before worker startup and stops early instead of allowing a native communication-library crash

---

## OCGCore Environment Wrapper

### Message Parsing

`gamestate.py` is the most critical file in the project, responsible for parsing binary messages sent by OCGCore:

```python
class MessageParser:
    def parse_message(self, msg_type, data):
        if msg_type == MSG_SELECT_IDLECMD:
            return self._parse_idle_cmd(data)
        elif msg_type == MSG_SELECT_CHAIN:
            return self._parse_chain(data)
        elif msg_type == MSG_SELECT_CARD:
            return self._parse_select_card(data)
        # ... 100+ message types
```

### State Synchronization

Snapshots reconcile the field, Hand, Graveyard, and banished zones through the bundled Core's public legacy query API, while the message stream maintains turns, LP, chains, and disabled zones. Upstream Core versions using the newer API expose structured `OCG_DuelQuery`; a future upgrade must adapt the complete public ABI rather than append private fields to a local binary.

`galatea_env.py` currently binds the legacy `create_duel/process/get_message/set_response*/query_card` exports, so a modern binary exposing `OCG_DuelProcess/OCG_DuelGetMessage/OCG_DuelSetResponse/OCG_DuelQuery` cannot be dropped in directly. Modern Core also introduces 64-bit races, TLV query fields, and messages such as Types 121/122/123/180/190. Migration requires a public dual-backend adapter plus Windows/Linux regression; use the bundled public legacy Core until that work is complete.

```python
class DuelState:
    def __init__(self):
        self.turn_count = 0
        self.phase = 0
        self.current_player = 0
        self.lp = [8000, 8000]
        self.entities = []           # All field card entities
        self.chain_stack = []        # Chain stack
        self.history_stack = []      # Action history
        self.known_hand_codes = [[], []]  # Hand tracker
```

---

## Performance Optimization Techniques

### Central inference timing diagnostics

To distinguish queueing, transfers and forward-pass time, enable Central Inference Timing in the WebUI or run with `--inference-profile-batches 200`. Timing is off by default. This example measures the first 200 valid microbatches per iteration. Valid counts range from 1 to 10,000, and 0 disables timing.
CUDA events stop at the limit; Workers continue carrying lightweight phase timestamps. Diagnostics
add cost and may alter concurrent arrival order, so multi-Worker trajectories are not guaranteed
to repeat action-for-action. The profiler consumes no model RNG and changes no sampling algorithm.

After collection, reports go to `system_logs/inference_profiles/inference_<run_id>_iter_<iteration>.json`.
View, export or delete them in **Storage & Logs → Runtime Diagnostics → Central Inference Stage Timings**.
Reports contain no observations, actions, probabilities or weights, add no TensorBoard metrics and
do not train the model.

| JSON field | Unit and definition |
|---|---|
| `measured_batches` / `measured_requests` | Fully timed microbatches/requests; a decision may include Pass1 and Pass2, so these are not training-sample counts |
| `incomplete_batches` / `cuda_timing_failures` | Incomplete measurements and CUDA timer creation failures, not failed learning samples |
| `batch_size_histogram` | Microbatch counts per valid request count, showing whether batches stay small |
| `batch_ms.cpu_gather` | CPU gathering into staging buffers: per dtype block in packed mode, per field in fields mode |
| `cpu_h2d_submit` / `cpu_forward_submit` / `cpu_sample_submit` | CPU wall time submitting transfers, forward and distribution construction/sampling/log-probability; may include internal synchronization |
| `cpu_result_copy` / `cpu_publish` | Batched results/logits returned to CPU; shared-result/completion writes and reply sends |
| `batch_ms.cuda_h2d` / `cuda_forward` / `cuda_sample` / `cuda_d2h` | CUDA-only intervals on one stream; includes host launch gaps, not pure kernel time |
| `requests.Pass1` / `Pass2` / `unlabelled` | Request counts and millisecond distributions for lookup, action and unlabelled requests |
| `input_fill` | Worker writes encoded inputs into shared slots; excludes Encoder computation |
| `submit_to_receive` | Before Worker send to server receive, including queueing while previous batches run, transport and scheduling |
| `server_wait` | Receive to gathering dispatch, including the batching wait, assembly and scheduling delays |
| `submit_to_reply` | Before send to all replies in the batch being sent; excludes input filling, client resumption and result clone, not an exact per-request reply timestamp |
| `collection_seconds` / `accepted_rollout_steps` | Whole-iteration collection seconds and accepted training steps for context, not the diagnostic-window denominator |

Each `batch_ms` and request `ms` entry has `count/mean/p50/p95/max` in milliseconds; missing values
are null, not zero. CPU and CUDA measurements overlap and **must not be summed**. CUDA events are
read after collection without forced synchronization between operators. The window includes cold
starts, is not an unbiased whole-iteration sample, and excludes Core/Encoder/PPO. Same-host
`perf_counter_ns` differences are used across processes; out-of-order clocks produce no cross-process latency.

The Worker central-round-trip ledger already includes input filling, queueing, gathering, transfers,
forward, sampling and result delivery. Both self players use the server; historical CPU opponents
are accounted separately. A high percentage does not attribute all time to ZMQ. `poll(100)` wakes
when messages arrive and does not impose a fixed 100ms delay per request. Transfer improvements
are described below. Local collection backends remain unimplemented; current/self policies still use the central model.

### Dtype-packed transfers

Select Central Inference Data Transfer in the training WebUI or use the CLI:

| Option | CLI value | When to use it |
|---|---|---|
| Batched Transfer (recommended) | `--inference-transport packed`, default | Normal CPU/CUDA training; reduces overhead from many small copies |
| Per-field Transfer (original) | `--inference-transport fields` | Compare performance with the original method or investigate problems with batched transfer |

The model protocol defines 119 input fields. When opponent opening FiLM is enabled, main training adds
an internal `opponent_opening_override` field for oracle games. It stays outside the ONNX interface.
The `fields` path gathers and transfers each field separately. The default `packed` path groups fields
by data type into eight contiguous blocks, preserving field names, shapes and precision.

Central inference builds, validates and samples a `Categorical` distribution. It reads the selected
action's log probability from the same normalized distribution. Bootstrap rows do not draw actions.
Once the batch reaches the CPU, the server writes each worker's action, log probability, value and
requested scores before publishing its completion ID and reply. Oracle replies use separate storage.

High `cpu_sample_submit` can include time waiting for the GPU forward pass during distribution
validation. Compare `cuda_forward`, `cuda_sample`, `cpu_result_copy` and accepted samples per
second across the round to see whether waiting time has shifted to a different stage.

Workers reuse field views within a rollout chunk. Each new prompt starts with a full observation.
After central inference scores preliminary candidates for the same seat and prompt, the board and
opening condition remain unchanged. The worker refreshes all 21 action fields before final scoring,
preserving all 120 action slots. Retries, skipped or failed preliminary scoring, and bootstrap requests
always write a complete observation. Oracle replies have a separate output region. The server only
reads observation slots. Once a learner decision receives its matching reply, the worker copies
dynamic inputs into a separate rollout row before writing another observation.

The server fills each batch in request order. With `packed`, it gathers the requested rows in
each block, using a direct row copy for a single request. With `fields`, it reuses CPU views of each
worker's input fields. CPU inference uses ordinary memory. CUDA uses pinned host memory and fixed device buffers.

For CUDA Graphs, the server can reuse field views for the same batch size while the device buffers
stay fixed. Each view specifies where to read a field and how to interpret its shape. Every batch
overwrites the active rows with the current observations, even when a different set of workers
submits the same number of requests. The network computes fresh predictions for every batch.

Both methods provide the same observation information; model size does not determine the choice.
Batching reduces shared-storage objects and copy scheduling, while observation and rollout data
sizes stay the same. Device buffers scale with Worker count and are reused across iterations.
The benefit depends on how much total time is spent transferring data: this option cannot remove
the cost of network forward computation.

Use the stage timings above to compare methods. Reports record `inference_transport`; keep network,
Workers, device and decks consistent when comparing gather/transfer time and whole-rollout speed.

### CUDA Graph acceleration for central inference

**Accelerate Central Inference with CUDA Graphs** is checked by default in the WebUI
and can be unchecked. CLI still requires `--inference-cuda-graph`. It targets NVIDIA
GPU collection dominated by small-batch forward scheduling. CPU uses normal inference. It does
not require `torch.compile`: graphs accelerate collection; the existing compile setting still controls PPO.

The server automatically captures forward passes for exact batch sizes without adding dummy rows.
Shared slots, request order and completion IDs retain their behavior. Sampling, log-prob calculation
and result delivery stay outside graphs. Packed transfers reuse device storage and make float fields
contiguous inside the graph; per-field transfers use fixed device buffers. At most 16 batch sizes are
cached at once. Uncached sizes can still run immediately through regular inference.

When the previous iteration used more than 16 distinct action batch sizes, the trainer reserves up to 12 slots for the most frequent sizes seen at least twice. Smaller sizes win ties. Other slots go to new sizes in arrival order. A batch that would take a reserved slot runs immediately without a graph. When the same size appears again, it can take the lowest-priority unused reservation. The first iteration, changed sampling settings and replaced model storage start without reservations.

Once all 16 slots are occupied, the trainer compares counts for this iteration. If an uncached size has occurred at least 64 more times than the least frequent cached size, it can take that slot. Larger cached sizes lose ties. The trainer releases the old graph first and makes at most four replacement attempts per iteration. A late switch can cost more time than it saves.

Before admitting a larger size, the trainer estimates headroom for warm-up and capture using twice the new size times current PyTorch reserved bytes divided by the sum of cached sizes. If device free memory falls below that estimate or the query fails, further size increases through replacement are blocked for that iteration. This estimate cannot guarantee a fixed memory peak. The initial 16 slots and normal capture failure handling are unchanged.

Only batch sizes carry over for this optimization. Workers and graphs are rebuilt each iteration. Mixed action and bootstrap batches use a regular forward pass because their temporary input addresses change. Reservation works with diagnostics off.

Each new capture includes warm-up and an output check.
Each batch size has a separate private pool; total GPU cost depends on the model, cached sizes and
intermediate tensors. `memory_allocated()` alone does not measure that cost. Warm-up and capture share
one persistent CUDA stream to avoid creating separate library workspaces for each capture. Before PPO,
the trainer synchronizes with inference, releases all graphs and output references, and returns unused
GPU cache. The next collection captures the updated weights again, paying setup cost each iteration.

AMP weight caching is disabled inside capture. Replacing parameter/buffer objects or storage invalidates
graphs; capture failure logs one reason and uses normal forward thereafter. Actions, log-probs, values
and optional logits share one CPU transfer; the server does not retain the previous GPU outputs.
After draining queued requests, the server allows 1 ms for the whole batch to fill. New arrivals share
the same deadline. Dispatch starts as soon as all active workers are represented. Linux polls in
milliseconds. Windows uses nonblocking checks and yields. Scheduling and request handling can extend
the observed time. Different batch sizes can change the sampling sequence with the same seed. These caches require
no distributed or manually maintained assets. Observations, precision, network parameters, sampling,
learning objectives and checkpoint format retain their meaning.

Use the existing stage-timing switch and JSON reports:

| Field | Meaning |
|---|---|
| `inference_execution` | Requested/enabled status, cached batches, cumulative captures/replays and pre-PPO releases, setup time and fallback reason |
| `forward_execution_counts` | Forward execution counts by mode within the diagnostic window |
| `setup_batches` | Batches containing first-time setup, including setup followed by fallback |
| `steady_batch_ms` | Stage timings excluding setup batches; original `batch_ms` still includes the full window |
| `collection_phase_seconds` | Full-iteration setup, Worker startup, wait, reaping and merge seconds from a monotonic clock, separate from the bounded inference window |

The detailed timing limit applies to the first batches. Once enabled, the report also covers the entire collection.

| Field | How to read it |
|---|---|
| `round_inference.by_batch_size` | Counts by real batch size and execution mode after results reach the CPU. Mixed and value-only bootstrap calls count separately. Opening deck encoding is excluded |
| `round_inference.phases` | Startup, middle and tail cover the first 10%, middle 80% and last 10% by batch index. Sampling starts every 32 batches and doubles its stride to keep at most 256 points. Check sample counts before comparing percentiles |
| `collect_ms` / `service_ms` | Host time from socket readiness to gathering inputs, then from gathering to receiving results on CPU. The first interval may include opening encoding. Excludes reply publication. No additional CUDA timing events |
| `inference_execution` | Compare preferred and cached sizes, deferred batches and capture time for this iteration. Deferred batches run immediately. Size sums do not measure memory usage |
| `collection_cuda_memory` | PyTorch peak allocated and reserved bytes from the start of collection to worker cleanup. Resets these peak counters at collection start. Excludes merge and PPO |
| `worker_backends.workers` | Initial controller, first history load, ONNX and PyTorch setup, fallbacks, task waits and writes. The last wait is included in total wait. A missing or partial record does not imply zero cost |
| `source_last_commit_seconds` / `last_worker_commit_gap_seconds` | Last local positive-step commit by source since collection started and the gap between the final two workers with commits. Includes valid truncations. With incomplete profiles, these are the latest reported times. Check `complete_profiles` and merged step counts separately |

Reports are generated after collection and before PPO, so cumulative releases cover previous updates.
The current release is printed before PPO and included in the next report.

The Trainer checks CPU affinity and the tightest readable Linux CPU bandwidth limit at startup. It walks visible parent groups for [cgroup v2](https://docs.kernel.org/admin-guide/cgroup-v2.html) and [v1](https://docs.kernel.org/scheduler/sched-bwc.html). The integer budget uses the lowest visible limit, rounded down with a minimum of one. A missing quota means no limit was detected. Hidden parent limits and other tenants can still reduce actual throughput.

During collection, divide this budget by the worker count plus one, with at least one thread and at most the initial PyTorch thread count. CPU training also caps the budget at physical cores. CUDA workers retain the previous logical-to-physical thread ratio as an additional ceiling. The parent and inference thread each set their own parallelism. Merge and PPO use the larger update budget. These limits apply to compute pools. Worker count stays as configured, and external opponents can use additional CPU.

The diagnostic JSON includes `cpu_budget` and, when available, `cpu_quota_periods`. Compare `throttled` with `periods` for the limiting group during collection. These counts cover all tasks in that group. They do not measure time lost. Compare accepted steps per second and truncations with fewer workers if throttling is frequent.

`worker_startup_seconds` lists each worker’s milestones in seconds from the parent launch call. `start_call` measures the return of that call, `entry` the start of the worker function, `environment_ready` the initial controller and Core setup, and `first_request` the first central inference request. Missing milestones are null. Worker startup overlaps, so these durations cannot be summed.

Both schedulers use a monotonic clock. The server confirms binding and model readiness before worker launch. Workers can collect immediately and the parent handles new game requests between launches. The shared `worker_timeout` starts after the final process launch returns. Workers stop taking games with 30 seconds left and can use up to 15 of those seconds to reach a reliable truncation point before saving. Launch, reaping and merging take additional time. Quota estimates use task durations excluding initial environment load. Worker-seconds on the dashboard include that load.

Each automatic training game draws a 32-bit engine seed from an independent source. Shuffling, seat selection and action sampling retain their existing random streams. Explicit replay seeds preserve the recorded deck order.

Keep hardware, network, Workers and opponents consistent when comparing, and include accepted rollout
steps per second. Graphs accelerate forward only; environment, CPU historical opponents, WindBot and
sampling still contribute to collection time. See the
[PyTorch CUDA Graph documentation](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs).

### 1. CUDA Mixed Precision Training

```python
# Auto-detect hardware capability
if torch.cuda.is_bf16_supported():
    self.amp_dtype = torch.bfloat16  # Ampere+ architecture
else:
    self.amp_dtype = torch.float16   # Older GPUs

# Use AMP context
with torch.amp.autocast('cuda', dtype=self.amp_dtype):
    logits, values, v_input = self.agent.net(batch)
```

CPU mode stays in FP32 and does not enable CUDA autocast, GradScaler, or pinned memory.

<a id="direct-cuda-semantic-aggregation-2026-10-10"></a>

#### Direct CUDA semantic aggregation

`GalateaNet.process_semantics()` still sums categories, setcodes, card references, races and
attributes separately for each effect slot. CUDA uses `embedding_bag(mode='sum')` with the
same Embedding weights instead of expanding every reference vector first. This is not a mean,
deduplication, truncation or static cache: repeated references retain their multiplicity; all
eight slots, code vectors, queries and masks remain unchanged; trainable weights are not frozen.
Nonzero padding contributions are restored with a detached padding row while its gradient
remains zero. CPU Workers/training, ONNX export and nondefault Embedding options retain the
original operator.

AMP retains the original FP32 embedding reduction. For shape512/75/8/4/512, measured forward
peak increment drops from2.9297 to0.6123 GiB, removing one2.34375 GiB reference expansion.
This is not the whole-network peak reduction. Mathematical objectives and gradient paths are
unchanged; floating-point reduction order can differ across operators/devices, so bitwise
reproduction of every training trajectory is not promised. Direct summation uses the same embedding weights and semantic assets.

Local RTX5070Ti16GiB/Torch2.9.1+cu130 tests use512/8/6, BF16, no compilation and synthetic
observations/labels containing actual semantic cards. They exercise the existing complete
PPO forward/backward/Adam path three times per case. After optimizer-state initialization:

| mini-batch | Original peak allocated | Direct-sum peak allocated | Reserved after update: original → new |
|---|---:|---:|---:|
| 128 | 7.2790 GiB | 7.3387 GiB | 8.3594 → 7.4570 GiB |
| 256 | 13.8014 GiB | 13.9213 GiB | 15.1895 → 14.2051 GiB |

Direct aggregation retains grouping/index metadata for backward. Whole-network allocated
peaks are about0.9% higher in this test, not materially lower; the benefit is avoiding large
temporary semantic allocations and reducing reserved-cache pressure. Allocated memory after
gradient release stays near0.67GiB without accumulation. Reserved memory is not live tensors
or proof of a leak. Measure a complete PPO update on the target device when choosing a mini-batch size.

### 2. Static Memory Pool

The first trajectory merge allocates a fixed-capacity CPU pool. Later iterations overwrite the
valid prefix from index zero, avoiding repeated multi-GiB allocation/release cycles that can make
Windows commit usage grow in steps. PPO only reads the current `total_steps` range, so stale tail
data is never trained. Under memory pressure, preflight may release the already-consumed old pool
and retry once; `close()` performs the final release:

```python
class PPOTrainer:
    def merge_rollouts(self, first_block):
        # Allocate lazily once, then reuse and overwrite the valid region
        self.merged_memory = {
            'action': torch.empty(self.max_buffer_steps, ...),
            'log_prob': torch.empty(self.max_buffer_steps, ...),
            # ...
        }
```

The trainer records commit, RSS, merged-pool, and CUDA snapshots before worker startup, after worker
reaping, after trajectory merge, and after PPO. Each worker also records one process-memory sample
after opponent initialization, separating hist/ONNX peak cost from trainer-lifetime retention.

### 3. Shared-Memory Slots and Central Weights

The current policy and self opponents do not load PyTorch weights inside workers. They request the
central model over ZMQ, while observations, action results, full logits, and completion IDs use
fixed `share_memory_()` slots:

```python
# Worker: send only request identity; observations are already in its shared slot
socket.send(encode_inference_request(worker_id, request_id))

# High-frequency observations and results use preallocated shared-memory slots
shared_tensor.share_memory_()
```

Self opponents use the central model. Hist opponents select only artifacts from the same `model_id`,
preferring a complete same-iteration ONNX artifact and lazily loading the `.pth` fallback only when
ONNX is absent or fails.

### 4. TF32 Acceleration

Enable TF32 on Ampere+ architecture GPUs:

```python
if torch.cuda.get_device_capability()[0] >= 8:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
```

### 5. ZMQ Request Routing and Shared-Memory IPC

ZeroMQ ROUTER carries request routing while large tensors remain in shared memory, reducing serialization and copy overhead:

```python
context = zmq.Context()
socket = context.socket(zmq.ROUTER)  # ROUTER mode enables routed micro-batching
socket.setsockopt(zmq.ROUTER_HANDOVER, 1)  # Auto load balancing
```

**Key Advantages**:
- **Micro-Batching**: Multiple worker requests are aggregated into one batch on the selected training device
- **Device-Aware Staging**: CUDA uses pinned memory and `non_blocking=True`; CPU uses ordinary memory and synchronous copies
- **Timeout Isolation**: Requests include the iteration and a local sequence; a timeout or mismatched response rebuilds the worker socket without reading stale results

<a id="6-onnx-inference-acceleration-new-in-v320"></a>

### 6. ONNX inference acceleration

With `--use_onnx`, ONNX is exported synchronously at each 10-iteration checkpoint. Workers use
ONNX Runtime only for historical opponents; the current policy and self opponents continue through
central inference:

```python
# Main process exports ONNX synchronously
class ONNXWrapper(torch.nn.Module):
    def __init__(self, net, keys):
        super().__init__()
        self.net = net
        self.keys = keys

    def forward(self, *args):
        # Reassemble flattened inputs into dictionary, pass to original network
        batch_dict = {k: v for k, v in zip(self.keys, args)}
        logits, values, _ = self.net(batch_dict)
        return logits, values

# Worker validates graph, external data, UUID, and iteration before loading historical ONNX
```

**Key Advantages**:
- **Complete Artifact Bundle**: `.onnx`, referenced `.onnx.data`, and `.artifacts.json` are saved and authenticated together
- **Input-Type Adaptation**: FP16/FP32 and other inputs are converted from ONNX Runtime session declarations
- **Lazy Safe Fallback**: A historical PTH network is loaded for CPU inference only when ONNX is incomplete, mismatched, or fails at runtime; the normal ONNX path does not keep both history engines resident

---

<a id="historical-opponent-state-reuse-3172"></a>

#### Historical-opponent state reuse

For Type 18 and 24, a six-byte prompt requesting zero or one zone yields at most 32 choices and one cancel option. All fit the 120 action slots in their original order. Central and historical seats both skip the preliminary pass for these prompts. Workers still build legal actions, encode the visible state and mask choices rejected on earlier attempts. The learner and its self-play opponent still request final scoring from the central model.

When a prompt expands into combinations, the Worker maps each candidate to the entities in the already calibrated snapshot and reapplies seat visibility. A retry or a new prompt starts with a fresh snapshot.

Each encoder retains one window per seat. It filters the most recent 16 visible events and masks private fields before comparing the overlap. Reuse requires the same duel context and equal projected events. New rows are rotated to the observer's perspective and clipped before the encoder copies the matched rows. A field reload, a new duel or a snapshot without a context marker requires a fresh encoding.

Field calibration still queries each slot. The environment caches up to 128 decoded card replies per duel, keyed by the complete response bytes. Each call returns an independent dictionary and lists. Empty slots and parse errors bypass reuse. Closing the duel drops the cache.

Historical opponents can skip the preliminary pass in two more cases.

- Types 15, 20 and 23 have at most one optional material. Mandatory Type 23 materials are counted separately. With two or more optional materials, scores can still affect response order or which copy represents a group even when all combinations fit.
- Sorting, counter distribution, multi-zone selection and race or attribute declarations generate candidates independently of scores. Workers skip the pass only when an upper bound on the candidate count fits the action slots.

After retry masking, a historical opponent with one legal slot samples once on the CPU from a point distribution of the original length and clears any unused ONNX state cache. Response handling, events and step counting continue. Multiple legal slots require scoring with the current mask. An empty mask still triggers the existing failure path. Historical actions do not contribute PPO rows, so the worker omits log probability and entropy calculations after sampling. Arena and replay behavior is unchanged.

When both passes are required, material and multi-selection prompts use Pass1 for individual-card priorities and Pass2 to score macro-action candidates. Loading a historical opponent analyzes the existing graph, exposes the state tensors needed by the action head in memory, and derives an action subgraph. Pass1 computes the state; Pass2 reuses computation independent of `act_*` and recomputes all action-dependent nodes. Policy, value, planning, deck FiLM and semantic formulas and weights are unchanged.

Reuse requires exact dtype, shape and content equality for every non-action input, including the current prompt, chain, events, deck and visible state. Any change requires a full forward. Independent input copies protect against encoder array reuse. Only the current Pass1/Pass2 pair is cached; consumption or a new episode clears it. The cache is capped at 64 MiB. Final scoring without a cached preliminary pass runs the full graph.

Each historical runtime holds one full ONNX session and one smaller action session. This adds CPU memory and graph-analysis time at loading, with no CUDA allocation. Thread counts retain the Trainer's per-worker budget and graph execution is sequential; no automatic thread increase is introduced. Unsupported graphs, unknown boundaries, random operators or reuse failures retain full ONNX inference. Only a full ONNX failure invokes the existing PTH fallback.

The existing `--use_onnx` historical-opponent path enables reuse automatically. Reuse works with current 119-input graphs and requires no additional files. Re-export older revisions before enabling ONNX. `model_artifacts.py` derives graphs; `worker.py` manages sessions and the temporary cache. Episode audit lines add full-forward, state-reuse, changed-state and disabled-reuse counts; timing stays in the historical CPU and Pass1 columns.

Benefits depend on history's share, material/multi-selection frequency, successful reuse and load cost. Pair-forward speedups are not whole-collection speedups. This does not accelerate current-policy/self-play central inference, ordinary single-pass historical inference or WindBot execution.

The implementation follows [ONNX control-flow extraction boundaries](https://onnx.ai/onnx/api/utils.html): If/Loop nodes stay intact, including their implicit outer-scope dependencies. See [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html) for thread-budget and sequential-execution semantics.

Local Windows/9950X, ORT 1.29.0, 512/8/6 weights and real Core inputs: single-thread medians over 20 measurements were 115.34→61.17 ms per pair and 57.85→57.45 ms for ordinary single forwards. With two threads, pairs were 87.07→45.81 ms and ordinary singles 41.45→44.19 ms; not every call necessarily accelerates. The temporary cache was about 2.23 MiB, but total memory costs are larger: independent-process loaded RSS was about 808→1200 MiB, including in-memory graph bytes and both ORT sessions. Graph analysis took about 1.19 seconds. Cloud whole-iteration gains are unmeasured; concurrency and rollout targets are not automatically increased.

Maximum logit absolute error against the original graph was about `1.17e-6`, with identical values, within the existing `1e-4` tolerance. Graph boundaries may change floating-point fusion order, so bitwise-identical stochastic trajectories are not promised. `tests/benchmark_historical_onnx.py` repeats the probe with retained weights and real paired inputs, writing diagnostics only to its specified output directory.

<a id="windbot-message-wakeup-and-startup-assets-3173"></a>

#### WindBot message wakeup and startup assets

`BinaryClient` checks and waits under the same packet-queue lock. Connection, a complete packet, or disconnection wakes the loop. The assembler handles partial frames. All decision callbacks execute serially. An idle wait lasts at most one second.

The Python bridge sends all visible query updates and the prompt as the same ordered, separately framed messages
in one `sendall`. Queries, masking and response checks remain intact. On first use, each training worker prepares
an executor catalog and read-only resources, including the Linux executable copy/SQLite mapping. Subsequent games
reuse those files but still create fresh processes, writable subdirectories, connections, Duel and Executor state.
Worker exit releases resources; the parent removes leftovers derived from its own process-registry path. Each new
collection iteration prepares fresh resources.

Controlled games and imitation workflows also use message wakeup and batched writes. Cross-game asset reuse applies to main training. Each game still initializes a Bot process and its database. Startup audit lines separate preparation, process and handshake time. These stages count toward worker-seconds and collection time, outside the interaction total.

A local Windows/9950X probe used Type19 with one legal position, four processes and 400 identical expected responses
per version: round-trip median 31.06→0.051 ms, P95 31.67→0.154 ms; startup/handshake median 0.358→0.211 seconds,
plus about 0.067 seconds of initial preparation with message wakeup. This measures polling latency for a single legal position.

The bundled `runtime/WindBot.exe` includes the message-driven loop. `UPSTREAM.json` identifies the upstream revision and C# changes. `runtime/manifest.json` identifies the executable digest and build environment. See [WindBot source and license](../integrations/windbot/README.md#上游来源与许可证).

## Next Steps

- 📝 View [Changelog](changelog_en.md) for version history
- 📚 Read [Feature Guide](features_en.md) for usage
- 🚀 Return to [Quick Start](quickstart_en.md) to begin training
