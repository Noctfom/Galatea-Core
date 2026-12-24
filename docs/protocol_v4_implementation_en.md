# Galatea V4 Protocol Implementation Specification

> Status: v3.14.0 enters full V4 main-framework deployment and training validation. Main-framework/data-ingress Phases1–7 have landed; Phase8's staged long-run acceptance still requires measurement. Deck-building/BO3 and MCTS remain future work. V3 uses its independent archived runtime.

3.15.3 adds a separate [imitation workflow](core_trajectories_en.md#3153-independent-imitation-workflow)
alongside the frozen V4 specification, without changing its network or inputs. Deck-building/BO3,
MCTS and complete single-player Link wiring remain future work.
3.15.4 additionally offers optional WindBot opponents through existing PPO, learning only model actions;
independent imitation still requires separate startup.

## 1. Version boundaries

| Item | Current stable | V4 target | Switch point |
| --- | ---: | ---: | --- |
| Framework | 3.21.16 | 3.x, then 4.0.0 after the deck-building/BO3 layer | Per release stage |
| Observation revision | 27 (119 inputs) | Independent of the model protocol | Input fields, shapes or encoding semantics change |
| Model Protocol | 4 | 4 | Switched when exact card identity landed |
| Checkpoint Format | 3 | 3 | Required V4 metadata has landed |
| Trajectory Schema | 2 (core_trajectory.py) | Independent of model/checkpoint versions | Raw trajectory format changes |
| GKG container | 4 (no attachments) / 5 (with attachments) | Independent of model protocol | Container changes; see [specification](deployment_packages_en.md) |

These versions are independent. Once Model Protocol 4 is enabled, it remains fixed throughout V4 development. Field inventories, tensor shapes, and `protocol_schema_hash` prevent intermediate artifacts from being mixed.

Compatible PTH checkpoints with a known revision 14–26 contract can resume training. Re-export older ONNX graphs from their matching PTH files. Exact replay and caches still require the original observation identity. See [continuation and replay](public_observations_en.md#continuation-and-replay).

V4 trains from scratch. V3 weights, optimizer/scaler state, and historical opponent pools are not migrated. V3 models and Link remain supported by the archived V3 runtime.

## 2. Non-negotiable invariants

- Never expose opponent hidden information.
- Every model action must deterministically map to a legal Core response.
- Training, Arena, ONNX, and Link share observation/action builders.
- Public state remains symmetric under player-view swapping.
- Lua semantics are indexed by card code and effect slot, never printed effect numbering.
- Initial V4 stays at `512 / 8 heads / 6 layers` until protocol benefits are measured.
- Initial V4 excludes MCTS, unreliable lingering-effect tracking, and subjective behavior rewards.
- Equivalent performance optimizations require numerical parity tests.

## 3. Target data protocol

### 3.1 Exact card identity

Use an append-only `card_vocab.json` instead of modulo hashing. Token `0` is padding, `1` is unknown, and `2/3` represent hidden opponent Hand/Spell-Trap occupancy. Real cards begin at `10`, and new cards append without reordering. `protocol_schema_hash` describes the fixed structure and therefore remains stable across valid appends. Artifacts record their exact vocabulary hash/count and are accepted only when that mapping is a prefix of the model lineage's authority. The Galatea repository is the default source; custom-card users may use a private source or append from a local CDB, but every machine in that lineage must receive the same file. A locally newer CDB only isolates affected decks.

The `.ydk` file, duel entities and raw responses retain their original codes. The model follows `alias` once only when both codes exist in the database and vocabulary, the absolute difference is 1–19 and the source code is not `5405695`. It stops before any further rule-name alias. Initial and remaining counts are summed by model code separately for Main and Extra. The projection rule is part of `protocol_schema_hash`.

### 3.2 Global and player state

Explicitly distinguish `decision_player`, `turn_player`, `starting_player`, relative `went_first` and `is_my_turn`, absolute/self/opponent turn counts, and categorical phase/zone/position values. Categories are not represented by arbitrary numeric division.

### 3.3 Action semantics

Candidates include prompt type, operation family, source/target roles, exact card identity, effect slot, summon method, target phase, response semantics, selection bounds, finish/cancel conditions, and Core response bytes.

Operation families cover normal/tribute/special summon, reposition, monster set, spell/trap set, activate, chain, attack/direct attack, phase, select/unselect, finish, cancel, place, counter, sort, announce, and Yes/No. Ritual, Fusion, Synchro, Xyz, Link, and Pendulum are distinct summon methods.

Type 26 retains iterative Core-native Select/Unselect behavior. Static combination prompts return a complete legal combination. Their state machines remain separate.

Phase 2 batch 1 implements this field contract:

| Field | Visibility and source | Lifetime/default | dtype / shape | Consumers |
| --- | --- | --- | --- | --- |
| `act_operation` | Current public prompt; Core candidate family such as a fixed `MSG_SELECT_IDLECMD` list ordinal | Current legal-action snapshot; `DEFAULT=0` | `uint8 [120]` | Action signature, policy network, ONNX, replay |
| `act_summon_method` | Current public prompt; direct evidence from a Core message or verified runtime context | Current legal-action snapshot; `NONE=0` when not a summon and `SPECIAL_UNKNOWN=3` for generic special summons | `uint8 [120]` | Action signature, policy network, ONNX, replay |

The six standard-Core `MSG_SELECT_IDLECMD` lists prove normal summon, special summon, reposition, monster set, spell/trap set, and activate respectively. They do not carry an exact special-summon method and do not prove whether a normal summon requires tributes. Ritual, Fusion, Synchro, Xyz, Pendulum, Link, and Tribute values are reserved for future direct evidence; neither source zone nor monster card category may stand in for a summon method. The original `(candidate index << 16) | list type` response remains deterministic, so learned fields do not alter the Core reply.

Phase 2 batch 2 freezes the selection boundary: Type 26 is the only per-item Select/Unselect state machine in this batch, while Types 15, 20, and 23 return one complete combination. Type 20's `min` is a minimum release value rather than a card count, and Type 23 has no cancel response. Types 20/23 expose Pass-1 material candidates before the shared legality generator builds packages; every response is checked against Core-equivalent rules before pooling and transmission. `set_responseb` now owns the complete 512-byte lifetime buffer instead of truncating it to 64 bytes.

### 3.4 Public relations and static semantics

For `REASON_CARD`, check both endpoints against the viewer's current visibility before applying the 16-relation limit. Omit references to the opponent's hand even during a reveal. Remap retained indices after ordering the Extra Deck. A client without `QUERY_REASON_CARD` leaves the relation absent. See [reason cards](public_observations_en.md#reason-card).

Public observations cover equip targets, overlays, target/material relations, control, disabled zones, and typed counters. Only facts deterministically available from Core are represented.

Version 3.8.2 consumes dynamic identity, Level/Rank, current/base ATK/DEF, reason/reason card, equip and effect-target relations, every overlay identity, typed counters, original owner, dynamic scales/link values, and `STATUS_DISABLED | STATUS_FORBIDDEN | STATUS_PROC_COMPLETE` through the bundled Core's public legacy `query_card/query_field_count` API. Graveyard and banished zones are reconciled before each decision snapshot, and opponent-hidden Core dynamic state and relations are masked before encoding. The lightweight memory may retain a previously revealed identity and its static CDB/semantic facts, but cannot use that identity to read hidden dynamic ATK/DEF, type, counters, materials, or status. Reasons, counter types, and disabled zones use lossless packed bytes in trajectories and expand only during forward execution.

Although CDB packs Level, Rank, and Link Rating into one raw `level` integer, Core exposes them as three independent runtime query fields. Normal/Fusion/Ritual/Synchro monsters ordinarily have only `level`; Xyz monsters ordinarily report `level=0, rank>0`; Link monsters ordinarily report `level=0, link_rating>0`. Zero means “not applicable,” not missing. Any effect-driven exception follows Core's query output and is never backfilled from card category.

`STATUS_PROC_COMPLETE` is Core's authoritative “proper procedure completed” flag for revive-limit rules. It is set after a successful proper summon, persists in Graveyard and banishment, and is cleared by Core when the card returns to Hand/Main Deck/Extra Deck or its summon is negated. It must become persistent state on every currently visible monster entity rather than an event-derived guess.

Core internally retains exact summon type, source, and player, and its public Lua API exposes these values to rules scripts. As of upstream v11.0, however, standard client query fields still do not export them. Galatea neither patches a local Core nor maintains a private binary, and it never infers these values from card category, source zone, or message order. The model currently receives only public `STATUS_PROC_COMPLETE`; exact summon provenance remains an upstream API/possible PR item. Current upstream uses structured `OCG_DuelQuery`, so a future upgrade must adapt its complete public ABI and TLV query format rather than replace one parser field.

The macro selector now preserves physical instances on the field, in the Graveyard, and in banishment. Hidden/reset-zone copies are folded only when card identity, prompt values, and known public state are identical. The 5,000-option cap and existing weighted reduction still bound combinatorial growth without changing legal responses.

Static Lua semantics move to model-side lookup tables indexed by exact card identity and effect slot. Per-step trajectories carry identities, slots, and required dynamic overrides instead of duplicating large vectors.

Version 3.9.0 establishes the unified compiler, logical prefix identity, and artifact validation. Version 3.9.1 registers the table on the model: Encoder/shared-memory/PPO trajectories carry existing card tokens plus compact chain/history effect-slot IDs, and the model reconstructs semantics elementwise-identically to expanded inputs on device. Unknown slots retain whole-card fallback, with no change to visibility or action logic.

Version 3.9.2 materializes the compiled result as two independent runtime assets: a pickle-free NPZ of numeric arrays and a JSON catalog carrying vocabulary/logical identity, array integrity, and lightweight effect-slot bindings. PTH/training restores the NPZ directly, spawn Workers register only the JSON catalog, and ONNX freezes the same constants into `.onnx.data`. GKG4/5 require the runtime pair while keeping the source KB/vector trio optional for continued semantic generation.

### 3.5 Deck protocol

- Initial Main, Extra, and Side sections have distinct section and copy-count labels.
- Duel policy receives only the controller's knowable deck information.
- Stable initial deck identity is separated from remaining-deck counts/masks.
- Workers register one profile per duel; samples reference `deck_profile_index`.
- Side Deck is reserved but does not condition BO1 duel actions.

Version 3.10.0 establishes the boundary: `DeckSpec` stores full Main, Extra, and Side sections
with construction identity independent of filename and ordering, while `DeckProfile` contains
Main/Extra only and is the sole stable image visible to the current single-duel policy. `.ydk`
Side sections now participate in resource parsing and separate compatibility checks but never
enter `DuelState` model inputs. `DuelState` separately retains the stable initial image and the
dynamic remaining cards. `MatchContext` and `DuelSummary` live outside single-duel state as
future BO3/deck-building extension points and currently produce no policy inputs.

Version 3.10.1 implements the private training-trajectory registration path. Workers deduplicate
each stable per-duel image by `profile_id` and store an `int32 deck_profile_index` per sample.
Dynamic remaining-card `deck_idx/deck_mask` fields stay per-step; three exact-token static fields
move into a compact metadata catalog that the Trainer merges, remaps, and reconstructs element
for element before each PPO mini-batch. Existing network, ONNX, and policy numerics therefore stay
unchanged. Private catalog format version 1 applies only to temporary Worker transport and does
not claim that Phase 7's public canonical-trajectory format has landed.

Version 3.10.2 connects a 128-entry stable profile to the model. Every entry carries an exact
token, Main/Extra section, initial and per-step remaining counts, and token-static attributes.
Stable fields are reconstructed from the catalog; only remaining counts enter each sample. An
eight-latent `DeckEncoder` cross-attends to the unordered set and emits an invariant style, fixed
latents, and equivariant per-card representations. Card semantics use a masked mean of all valid
Lua code vectors rather than printed text. `deck_style` enters the shared policy/value intent;
Side remains excluded from BO1 and layered FiLM remains Phase 5. The legacy dynamic deck sequence
stays as a fallback for cards inserted during play. Private catalog format advances to version 2.

## 4. Target network

### 4.1 Reusable Deck Encoder

BO1 uses unordered Main and Extra Deck entries. Eight learned queries aggregate per-card features into a permutation-invariant style, a fixed set of relation vectors and per-card features in input order.

One encoder supports two count conditions. `self_opening_style` uses the starting list alone. `self_current_style` also reads the remaining counts of opening entries. They share the existing profile inputs. See [opening construction and current deck profile](architecture_en.md#opening-construction-and-current-deck-profile).

### 4.2 Layered FiLM

Dual-profile models use three low-rank generators for global context, `self_current_style` and `self_opening_style`. Each layer receives separate scale and shift values for attention and the feed-forward sublayer. The two deck gates learn independently, with one bound on the combined output.

`0.5 * tanh(global_raw + tanh(deck_gate) * current_raw + tanh(opening_gate) * opening_raw)`

Versions 1, 2 and 3 of `net_config.self_style_version` enable both deck paths. A zero or missing field omits the opening term. Versions 2 and 3 also add opening card features to entities and actions through independent zero-initialized gates outside layered FiLM. Version 3 also uses the action gate for eligible Special Summon candidates from the player’s Extra Deck without entity pointers. All four versions use the same 119 inputs and observation revision 27. Workers disable deck modulation for 10% of training duels. Central inference and PPO share a single `deck_film_mask` per duel. Both direct paths to the shared state and planner remain active.

With `opponent_film_version=2` a separate opponent opening generator adds `0.25 * tanh(opponent_gate) * tanh(opponent_raw)` inside the outer `tanh` above. It shares `deck_film_mask` and excludes predictions without evidence or a trained head. The opponent state and planning projections are independent of this mask. Oracle training games replace the estimate with a private vector of the same width on the learning seat. Public inputs stay unchanged. See [opponent opening conditioning](architecture_en.md#predicting-opponent-deck-style-during-play).

### 4.3 Compact event history

[Each seat](public_observations_en.md#visible-history) keeps the latest 16 completed transitions visible to it. Events include actor, turn/phase, prompt/operation, source/target/effect slot/summon method/chain, LP and zone deltas, and cancellation/retry/invalid/resolution outcomes. A small event encoder preserves board-token capacity.

### 4.4 Auxiliary heads and planning

State-, action-, and deck-level auxiliary heads require verifiable labels and missing-label masks.
The current implementation uses 0.1 auxiliary loss, 0.05 planning loss, and at most a 0.2 shared
gradient multiplier. This does not bound auxiliary norms to 20% of PPO norms; shared gradients
can conflict. Fixed Arena benchmarks and module gradients must validate the choice; unreliable
targets remain detached probes.

Future summaries cover next decision, chain end, turn end, and terminal state. A Goal Planner emits `plan_latent` for `policy(action | state, self_current_style, self_opening_style, plan_latent)`. The first implementation recomputes it at each decision and applies within-turn/phase consistency loss before considering persistent Options or search.

## 5. Training and data

- Keep current terminal rewards and confirmed extreme-deadlock safeguards.
- Default to `gamma=0.998` and `lambda=0.99`. Compare λ values of 0.98, 0.99 and 0.995 at equal collection budgets.
- Use at most four PPO epochs with target-KL early stopping and detailed optimizer metrics.
- Core owns one canonical trajectory interpreter; Link and YRP provide raw messages, responses, and source metadata.
- YRP enters behavior cloning only after deterministic replay and unique legal-candidate mapping.
- Split data by whole duel, deck, and player.

Canonical trajectories record decks/Side Deck, seed, messages, responses, roles, result, Core/script/CDB/semantic/vocabulary hashes, source, and quality.

Later canonical work reserves optional `evaluation` records outside policy inputs and labels.
Each decision can carry perspective, model identity, state-only versus chosen-action prediction
kind, three-class terminal probabilities, remaining-event estimate, policy mode/temperature, and
calibration version. Predictions use only pre-action visible observations; actual terminal and
length are recorded separately after completion. Full tensors, graphs, and per-step 128-D latents
are not stored by default. Standard ONNX stays logits/value; diagnostics require full PTH or a
separate diagnostic export, not a change to the normal deployment contract.

Outcome curves should use the planner's state-only terminal prediction. `P(win)+0.5×P(draw)` is
separately labeled expected score, not pure win probability. PPO value predicts discounted/shaped
return and cannot be converted directly into win probability. Calibration uses whole-duel held-out
validation with NLL/Brier/ECE; limited replay snapshots cannot guarantee exact old V4 reconstruction.

## 6. Deck-building and BO3 interfaces

V4 Core exposes independent `DeckSpec`, `MatchContext`, `DuelSummary`, Deck Encoder, and fast-evaluation interfaces. A later layer handles legal deck edits, BO3 siding/turn order, opponent-deck posterior, counterfactual evaluation, and context-aware Type 142 generation. Match control remains outside single-duel `DuelState`.

## 7. Implementation phases

- [x] **Phase 0: specification freeze**—boundaries, non-goals, contracts, and gates.
- [x] **Phase 1: identity/global state**—exact vocabulary; decision/turn/starting player; categorical state.
  - [x] Review batch 1: append-only exact vocabulary, V4 schema hash, and PTH/ONNX/artifact/package identity closure.
  - [x] Review batch 2: `decision_player`, `turn_player`, `starting_player`, and relative perspective.
  - [x] Review batch 3: categorical phase, zone, and position representations.
- [x] **Phase 2: actions/public relations**—operations, summon methods, selections, relations, audit.
  - [x] Review batch 1 (3.8.0 / schema revision 4): correct the six `MSG_SELECT_IDLECMD` operation families and add evidence-backed summon categories. When standard Core does not expose an exact method, encode unknown instead of guessing from card type.
    - Acceptance evidence: of 188 default tests, 187 pass and one gated real-Core case is skipped; the gated case passes when enabled separately, PyTorch/ONNX agree within `1e-3`, and empty semantic rows remain finite.
  - [x] Review batch 2 (3.8.1 / schema revision 5): retain Core-native iterative Type 26 and complete-combination Types 15/20/23; add Type 20/23 Pass-1 material semantics, Core-equivalent response validation, retained finish/cancel exits, and a 512-byte response buffer.
  - [x] Review batch 3 (3.8.2 / schema revision 6): use the public legacy Core query API for equip source-target, effect target, reason card, all overlay identities, typed counters, original owner, dynamic Level/Rank/Scale/Link values, disabled zones, and `STATUS_DISABLED | STATUS_FORBIDDEN | STATUS_PROC_COMPLETE`; preserve Graveyard/banished physical copies, classify audited messages as explicitly applied, query-reconciled, or known observation gaps, and connect Type 21 sorting plus Type 22 Pass-1 semantics. Exact summon provenance remains an explicit upstream item because public Core does not export it; this batch has no private-Core dependency.
- [x] **Phase 3: static semantic lookup**—deduplication, asset hashes, ONNX parity.
  - [x] Review batch 1 (3.9.0 / schema revision 7): compile one table aligned to exact tokens and Lua effect slots, share it across Encoder/network consumers, and carry a prefix-compatible semantic hash through PTH, ONNX, artifacts, and deployment packages. Legacy network inputs remain as a lossless bridge.
  - [x] Review batch 2 (3.9.1 / schema revision 8): perform model-side lookup from card/effect-slot identities and remove repeated structured-semantic matrices from Encoder/shared memory/PPO trajectories. Compact and legacy-expanded full forwards match with zero elementwise error; net storage drops by 152,996 bytes per step, or about 4.67 GiB for one 32,768-step trajectory pool.
  - [x] Review batch 3 (3.9.2 / schema revision 8): materialize and validate independent static-semantic runtime assets; restore effect-slot catalog registration in spawn Workers; keep compact ONNX inputs while freezing static tables into external data; bump GKG to format 4 and require the vocabulary plus compiled runtime pair cross-machine while source semantics remain optional maintenance assets. The default suite passes 207 of 208 tests with one gated skip; explicit real-Core and external ONNX Runtime smoke gates pass.
- [x] **Phase 4: deck protocol/encoder**—profile deduplication, labels, reusable encoder.
  - [x] Review batch 1 (3.10.0 / schema revision 8): add full `DeckSpec` and Side-free `DeckProfile`; parse and independently validate `.ydk` Side sections; separate stable initial images from dynamic remaining cards; reserve `MatchContext`/`DuelSummary` outside `DuelState` without exposing them to the current policy. The default suite passes 211 of 212 tests with one real-Core gate skipped; the explicit real-Core duel passes with zero query parse errors.
  - [x] Review batch 2 (3.10.1 / schema revision 8): Workers register stable Side-free profiles once per duel and store an `int32 deck_profile_index` per sample; dynamic `deck_idx/deck_mask` remain exact while three token-static fields are reconstructed losslessly before each PPO mini-batch. Net storage falls by 3,596 bytes per step, about 112.4 MiB for each 32,768-step trajectory. The default suite passes 217 of 218 tests with one gated skip; the explicit real-Core gate passes.
  - [x] Review batch 3 (3.10.2 / schema revision 9): the 128-entry image explicitly carries Main/Extra and initial/remaining counts; an eight-latent Deck Encoder exposes an invariant style plus reusable per-card representations, and style conditions the shared policy/value intent. Side stays isolated and the dynamic sequence remains as an in-duel insertion fallback. 512/8/6 microbenchmarks measured about +2.42% for single-sample CPU and +14.03% for batch-6 CUDA BF16; BF16 forward/backward passed and 1,582,592 parameters were added. Of 225 default tests, 224 pass with one gated skip, while ONNX Runtime and the explicit real-Core loop pass.
- [x] **Phase 5: layered FiLM/history**—separate modulation and 16 compact events.
  - [x] Review batch 1 (3.11.0 / schema revision 10): low-rank global/deck branches generate separate γ/β for every layer's attention and FFN. A zero deck gate, ±0.5 bound, and persisted 10% per-duel mask provide gradual integration with PPO-consistent conditions. Net cost is 315,008 parameters and one byte per step; isolated overhead is about +0.42% on CPU and +2.91% for batch-6 CUDA BF16, with forward/backward, ONNX Runtime, and the explicit real-Core loop passing. Of 229 default tests, 228 pass and one gate is skipped.
  - [x] Review batch 2 (3.11.1 / schema revision 10): add independent `TRANSITION_EVENT_FORMAT_VERSION=1` and aggregate the latest 16 events from a successfully submitted action to the next decision, Retry, or terminal boundary. Events carry actor, turn/phase, prompt/action semantics, source/targets/effect slot/summon method, public Core message labels, LP/zone/chain changes, and cancel/decline/finish/Retry/negation outcomes. Raw fields carry per-player visibility masks: fully private internal selections disappear from the opponent view while public consequences remain. Network inputs, shared memory, PPO, ONNX, rewards, and schema revision are unchanged. The default suite passes 234 tests with one gated skip, and the explicit real-Core loop passes.
  - [x] Review batch 3 (3.11.2 / schema revision 11): encode the latest 16 events into 19 fixed-shape compact fields after player visibility masking. Sources use exact card-by-Lua-effect-slot semantics; up to five targets use card identity and all-code summaries before within-event pooling and chronological position/depthwise-convolution/attention mixing. A per-channel zero-initialized gate preserves bitwise initial policy/value output while learning from the first update; shared memory, Worker/PPO trajectories, and ONNX are fully connected. Cost is 1,440 bytes/step (about 45.0 MiB at 32,768 steps) and 589,056 parameters for 512/8/6. Isolated overhead is about +2.72% on CPU and +10.65% for batch-6 CUDA BF16; BF16 forward/backward, ONNX Runtime, and the explicit real-Core loop pass. Of 239 default tests, 238 pass and one gate is skipped.
- [x] **Phase 6: auxiliary heads/planning**—verifiable tasks, future summaries, `plan_latent`.
  - [x] Review batch 1 (3.12.0 / schema revision 11): add independent `AUXILIARY_TARGET_FORMAT_VERSION=1` and, at duel commit, align training steps with the complete finalized-event stream by action sequence ID. It generates posterior targets for next decision, chain end, turn end, and genuine Core terminal. Aborted duels still roll back atomically; truncations and unfinished final actions stay missing. Player-relative targets carry validity masks, LP/both-player eight-zone deltas, event counts, immediate result/message/boundary/summon/chain data, and terminal information. Storage is fixed at 187 bytes/step (about 5.84 MiB for 32,768 steps). Targets currently feed only `Auxiliary_Targets/*` audits—not observations, the network, PPO loss, rewards, or ONNX—so Model Protocol 4, Checkpoint Format 3, and schema revision 11 remain unchanged. The project suite passes 244 tests with one gated skip, and the explicit real-Core loop passes.
  - [x] Review batch 2 (3.12.1 / schema revision 12): `AUXILIARY_TARGET_FORMAT_VERSION=2` adds the actor seat and sends the shared state plus actually selected option into an independent 256-wide auxiliary MLP. It supervises immediate result/message/boundary/resource outcomes, chain-end/turn-end/terminal resources, terminal outcome, and remaining length. Seven masked tasks enter PPO with coefficient 0.1. The first 100 updates train heads only, then 900 updates linearly open shared gradients to at most 0.2; PPO-base and head gradients are clipped separately at 0.5/1.0. Predictions never feed policy/value, while central inference and standard ONNX neither execute nor carry the heads. Targets use 188 bytes/step (about 5.875 MiB for 32,768 steps), and 512/8/6 adds 356,709 parameters. Local batch-128 CUDA BF16 eager forward/backward measured about +1.09% time and +2.86 MiB peak allocated memory. The project suite passes 250 tests with one gated skip, and the explicit real-Core loop passes.
  - [x] Review batch 3 (3.12.2 / schema revision 13): add a 128-dimensional `plan_latent` recomputed at every decision from shared state, stable deck style, and global/phase context. Chain-end/turn-end/terminal public resources, genuine terminal outcome, remaining length, and low-weight adjacent same-turn/same-phase consistency self-supervise it. Planning enters at 0.05; separate zero-initialized per-channel policy/value gates and ±0.5 bounded residuals integrate the latent gradually. There are no persistent options, hand-authored tactics, action scripts, MCTS, reward shaping, or legality changes. Standard ONNX retains the inference planner while pruning its target decoder and old auxiliary heads; outputs remain logits/value. Targets use 189 bytes/step (about 5.90625 MiB at 32,768 steps). A 512/8/6 model adds 426,620 parameters for 52,995,987 total. Local batch-128 CUDA BF16 eager forward/backward measured about +1.1%–1.3% and +3.79 MiB peak allocated memory; bitwise zero-gate equivalence, gate gradients, pair sampling, and ONNX pruning pass.
- [x] **Phase 7: PPO/canonical trajectories**—GAE/KL controls, Core replay and Core-side Link/YRP ingress. Independent imitation arrived as a separate extension in 3.15.3, distinct from this phase's data ingress.
  - [x] Review batch 1 (3.13.0 / schema revision 13 unchanged): unify default GAE lambda=0.98, configurable 1–4 PPO epochs, and target KL=0.02. Before backward, 1.5×target stops all remaining joint updates for the rollout; nonfinite shifts always stop, while 0 disables the finite threshold. CLI/WebUI share validation, audits retain only mini-batch scalars, and fixed batches/tails remain unchanged. `PPO_Update/*` and `Configuration/PPO` distinguish actual updates, complete traversals, and current launch controls without changing rewards, network, observations, or ONNX.
    - Evidence: 265 regression tests pass with one real-Core gate skipped; explicitly enabling three Core loops passes with zero query parse errors and response fallbacks. Real CUDA GradScaler skips do not advance counters; first-batch KL stops freeze all auxiliary/planning parameters; ONNX parity/pruning remain passing. Isolated check cost stays at the small-batch-scalar level; long-training strength comparisons for this batch are still pending.
  - [x] Review batch 2 (3.13.1): `core_trajectory.py` reuses the existing MessageParser/DuelState, preserving actual injection order, raw chunks/consumed messages/responses, query timing, raw macro pools, observation digests, and asset identities. Bounded gzip streaming and read-only deterministic replay are available. Logged Arena games optionally decode existing state heads and display independent perspective curves; actual terminal references remain separate. Schema revision 13 / Model Protocol 4 / Checkpoint Format 3 remain unchanged. Unconsumed bytes, Retry, ambiguous mappings, and truncation cannot automatically enter behavior cloning; Link/YRP/dataset splits remain the next batch. See [Trajectories and evaluation replay](core_trajectories_en.md).
  - [x] Parsing stability batch (3.13.2): fix bundled public Core Type 16 per-candidate forced flags/empty chains, Type 31 skip_panel and Type 21 dispatch; remove the ghost-byte switch. Independent raw Trajectory Schema 2; network/model/checkpoint versions unchanged. UI labels say “AI predictions”. Other cognition additions await review; see the [fixed message audit](core_message_audit_en.md).
  - [x] Review batch3 (3.13.5): Core-side Link contract, strict YRP1/YRP2/YRP3D reading and canonical conversion with complete seeds, actual injection/response order and independent replay. Partial Link, YRP without historical evidence and ambiguous mappings remain ineligible. Whole-duel/exact Main/Extra/Side/stable-player transitive groups produce quality manifests without imitation training. External Link wiring still needs live acceptance. Network/protocol/checkpoint/revision14 unchanged; see [ingress and gates](core_trajectories_en.md#3135-external-ingestion-and-isolated-quality-gates).
  - [x] Semantic-asset stability batch (3.13.4): registration/callback provenance, source/dependency/encoder/policy-aware reuse, missing-source rejection and complete chunking with384-dimensional output. Provenance participates in sync/GKG/compiled validation; coarse normalization, network/inputs, Model Protocol4/Checkpoint3/revision14 remain unchanged. New assets are isolated and require fresh training. See [code semantic guide](code_semantics_en.md).
- [ ] **Phase 8: V4 scratch-training validation**—short, medium, and long gates.
  - [x] Deployment batch (3.14.0): direct CUDA semantic sums remove large reference expansions without objective/input/weight/protocol identity changes. CPU/ONNX keep original operators; output/gradient and CUDA PPO comparisons pass. User-reported short-run cloud stability does not establish long-run or full capacity acceptance.
  - [x] Public cognition completion (3.13.3 / revision14):120 ordered notifications without rewards,160/165 reference lifetimes and exact/parent code semantics,37/38 legal position memory,162 fixed7/8-slot rebuilding. Shared training/ONNX/GKG/replay inputs, no120-card backbone expansion; unproven old sources remain unknown and Type35 is deferred. See [Public observations](public_observations_en.md).
- [ ] **Phase 9: deck-building/BO3 layer**—framework becomes 4.0.0 after completion.

Each phase requires static audit, unit tests, real-Core smoke, numerical/performance checks, and bilingual docs.

## 8. Acceptance gates

Every incompatible change needs field/dtype/shape/mask/enum tests, Core-response round trips, hidden-information checks, player symmetry, applicable permutation/replay checks, PyTorch/ONNX parity, and early rejection of old checkpoints.

Before short training: 1,000 RuleBot self-check games, V4 self/Rule and same-version fixed Arena baselines, 50-iteration memory/handle stability, Windows/Linux real-Core smoke, and no unexplained inference regression above15%. V3 comparisons use the independent old runtime and matching external schedules, never V3 weights in the V4 network.

Before long training: 5–10 iterations at 4K/8K steps, 50 iterations at 32,768 steps, then 100–200 iterations with healthy optimizer, auxiliary, and fixed-Arena metrics.

## 9. Change control

- Core defines and accepts shared project interfaces. Link reuses stable contracts later and is not a prerequisite for new Core development.
- WindBot is an optional Core-owned component under `integrations/windbot/`; default paths do not depend on its source or runtime. Record upstream provenance, licenses, pinned commits and local patches; see the [development sequence](roadmap_en.md#optional-external-opponents-and-demonstration-learning).
- Keep small UI/chart changes in existing source files; create files for independent responsibilities, not each patch. Retain existing modules.
- “Complete” requires code, tests, and runtime evidence.
- New fields document visibility, source, lifecycle, missing value, dtype, shape, and consumers.
- Auxiliary heads document label generation, masking, weight, and trunk-gradient behavior.
- Optimizations document mathematical-equivalence boundaries and comparison results.
- Preserve an audit fixture before changing the specification for unexpected Core behavior.

## 10. Parameters requiring measurement

Macro target capacity, rare-message/relation capacity, 4 versus 8 deck latents, target KL, auxiliary weights, GAE at `0.98`, `0.99` and `0.995`, and whether `plan_latent` should become persistent remain measurement-driven decisions.
