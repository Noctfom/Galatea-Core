# Public observations, prompts and chain context

> The current contract uses Model Protocol V4, checkpoint format 3 and observation revision 28 with 119 inputs. Historical sections describe each feature at its introduction.

## Card codes in a duel and in the model

Cards enter the duel with their original `.ydk` codes. Preflight checks each code against the database and vocabulary and checks for the script the engine needs. The encoder applies seat visibility before resolving alternate artwork. Hidden identities stay unknown.

| Decklist | In the duel | Model representation |
| --- | --- | --- |
| One copy each of `14558127` and its alternate art `14558128` | Both original codes are retained | The opening profile counts two copies of `14558127` in the same section. Drawing either leaves one. Visible actions and effect slots use the original printing’s identity. |
| `73819701` | Enters as `73819701` | The rules treat this card as `68468459` by name. Its own effects still use `73819701`. |

### Races, attributes and set codes

Deck profiles, remaining decks, visible cards and declaration actions use the same race and attribute identifiers. Supply the original low 26 race bits and low 7 attribute bits. Zero carries no information. The network averages the vectors for active bits. For example, WATER is `0x02`, DARK is `0x20`, and selecting both gives `0x22`. Declaration responses follow the engine protocol.

Each card has up to four 16-bit set codes. The low 12 bits identify the family and the upper four identify its subseries. The network pairs the two within each slot before pooling across slots. Lua effect conditions follow the same convention. Individual Lua race and attribute constants share vectors with board observations. Each of `RACE_ALL` and `ATTRIBUTE_ALL` has its own row.

### Extra Deck and selection order

The engine uses slot numbers to address cards. Compare actions by card, operation, visible state and targets. The same card may require a different reply after reordering.

- For Extra Deck Special Summons (Type 11), material selection (Types 15, 20 and 23) and selection or deselection (Type 26), Extra Deck sequence features in actions and history are zero. Keep field slots, known Main Deck positions, controllers, battle positions and multiplicity. After an insertion or removal, shift tracked Extra Deck entities. A shuffle clears face-down positions and retains face-up cards
- Sort multi-card sets for Types 15, 20 and 23 before keeping five explicit targets. Keep mandatory Type 23 cards first, sorting each group separately by controller, zone, non-Extra sequence, position and visible card code. Use visible instance state and material value to resolve ties. Move references, codes and values together. Record the first target as the source. Preserve the full set in the action signature without the wire permutation
- Keep the sequence of Type 26 operations. For a result set containing Extra Deck cards, use the same ordering within that set. Track the selected or deselected card separately. Distinguish finishing from cancelling. For Extra Deck copies, retain visible differences such as used effects in the action signature even beyond the fifth target
- Order tied Type 15 Extra Deck candidates by visible information. Candidate budgets and random sampling still apply. Hidden identities cannot participate in ordering. Remap relations, hint hosts and action references to the new entity slots
- Type 25 is ordered. For original cards A, B, C and a desired order B, C, A, reply with `[2, 0, 1]`, the new rank of each original card. Type 21 keeps its separate ordering convention

### Extra Deck hint removals

When a chain ends (Type 74), Core may remove several copies of a hint in different orders. The model orders the first uninterrupted group of Extra Deck description removals (Type 160, subtype 7) by slot number. The controller, position byte and description must match. A different public event or decision ends the group. Private notices do not split it.

For example, slots `6, 3, 11, 2` and `2, 11, 6, 3` both become `2, 3, 6, 11`. Repeated removals keep their multiplicity. Slot timestamps stay in place. Only the first eight notices fit in each transition after ordering. Further notices set `MESSAGE_OVERFLOW`. The actual hint references and raw captures still follow the original packets. A different packet order can still fail exact replay.

<a id="turn-facts"></a>
### Zone entry and activations this turn

A card can enter the Graveyard without activating. Another copy can activate while an older copy remains in the Graveyard. The model receives these two facts separately.

| Input | Layout per observation |
| --- | --- |
| `card_turn_facts` | `uint8[120,5]` aligned with `card_idx`. The first byte records entry into the current seat and zone. 0 means unknown, 1 this turn, 2 earlier. The other four bytes describe activations |
| `act_turn_facts` | `uint8[120,6,4]`. Row 0 follows `act_code`. Rows 1–5 follow the ordered, visible `act_target_code` slots. Each row describes activations. Entity pointers can also supply the target’s entry time |

The four bytes give the viewer’s flags and slot mask, then the opponent’s flags and slot mask. Flag bits 0, 1 and 2 indicate an observed activation, a repeated activation, and at least one unbound effect. Slots 0–7 map to bits 0–7. An opponent’s Ash Blossom entering the Graveyard after one activation with description zero yields `[1,0,0,5,0]`. Negation leaves this record intact. Zero flags mean no activation was observed. They say nothing about legality.

- Use the trigger controller and card code from public Type 70. Share identity only for confirmed artwork variants in the vocabulary. Keep distinct printed effects separate, even for names shared by rule. Temporary name changes never rewrite history. Clear on Type 40, reset or Type 162
- A flip or reposition within one seat and zone preserves entry time. Moving to another zone or seat starts a new interval. Initial draws belong to turn 0. A query alone cannot date entry. Lose the timestamp when shuffling breaks the match. Never expose an opposing hand card’s entry time, even on temporary reveal
- A tracked copy keeps its used effect slots when it changes position within the same seat and zone and its known card code matches. A shuffle that breaks this link clears the individual record. Public activations for that card identity remain available for the turn
- Unidentified, hidden and padding rows carry zeros. Only visible cards and candidates receive these facts. Persistent negation, resolution and usage restrictions require separate evidence

<a id="chain-facts"></a>
### Public records after a chain ends

Called by the Grave and D.D. Crow can both select the same Ash Blossom in the Graveyard. Both links can finish processing while the banishment occurs during only one of them. That distinction may matter on the next turn even when the board looks identical.

Each seat reads its own visible messages. Records become available at Type 74. Type 70 supplies the trigger controller, source and description. Type 72 opens a processing window. Only the matching Type 73 confirms movements in that window. A new Type 72 or the end of the chain discards unconfirmed movements. Types 75 and 76 identify the affected link by its own number. A negated activation can lack Type 73.

Two kinds of records qualify.

- A Type 50 movement during processing carries the effect reason bit `0x40`, an explicit visible card code and a public destination. Destinations include the Graveyard and face-up cards in the Monster Zone, Spell & Trap Zone, banishment or Extra Deck. While a seat cannot inspect the Graveyard, omit movements involving it for that seat. Lifting the restriction does not backfill them. A Type 83 selection alone supplies no movement
- A link explicitly receives activation negation or effect disabling. Record the affected link with zero movement columns. A Type 73 without a qualifying movement or explicit negation adds no row

Each observation carries one `public_chain_facts` tensor of shape `int16[20,16]`. Keep the most recently confirmed distinct rows first and merge matching records by model identity within each turn. The model receives no row position features. Retain the current and previous turns. A reset or Type 162 reload clears the records.

| Zero-based columns | Contents |
| --- | --- |
| 0–3 | Source token, effect slot plus one (unknown 0), trigger seat, current turn 1 or previous turn 2 |
| 4 | Bit values 1 for Type 73, 2 for Type 75 and 4 for Type 76, combined when applicable |
| 5–9 | Moved token, old seat, old zone mask, new seat, new zone mask. All seat fields encode unknown 0, self 1 and opponent 2 |
| 10–11 | Count up to 255 (padding 0) and overflow flag. If there are more than 20 distinct rows, keep the latest 20 and set column 11 of the first row to 1 |
| 12–15 | Four little-endian bytes of the Type 70 description ID |

Replacement effects may also move cards during processing. These observations alone cannot establish causality, success or the duration of a restriction. A record expiring does not imply an effect has expired.

<a id="reason-card"></a>

### Reason cards and current locations

A `REASON_CARD` link points from a card to the instance that caused its change of state. The encoder and loop detection check both endpoints from the same seat. Both must be visible now. A reveal can identify a card in the opponent’s hand without establishing a stable hand slot, so that hand cannot supply either endpoint. A viewer who cannot inspect the Graveyard also loses links to and from it.

For example, a player Tributes Cyber Dragon for Summoned Skull. While Summoned Skull is face-up, both players can see the link from Cyber Dragon in the Graveyard. If Summoned Skull returns to its owner's hand and the hand is shuffled, the other player still sees the public move. That player cannot follow the pointer to the new hand slot. The owner retains the link while both cards are visible to them.

The same rule applies when a reason card moves to a face-down field position, banishment or the Extra Deck. The encoder retains public move and chain announcements, equip links, targeting links and the reason flags on visible cards. It does not reconstruct a hidden pointer from an earlier announcement.

### Current negation and past events

At a decision, Core queries the field again. For a visible entity, `card_status_bits` records disabled status, completion of the summon procedure and forbidden status in that order. Candidates point to entities via `act_card_idx`. Both inference passes for the same prompt use that query. Replay frames built from messages alone may still show the last queried values.

For example, Volcanic Slicer can activate under Skill Drain. Its effect deals no damage if it remains face up and disabled at resolution. Chaining Mystical Space Typhoon to destroy Skill Drain can let the effect resolve normally. A previous turn’s negation can remain in the record after the current status clears. A status bit alone cannot identify the cause, duration or restrictions on other copies, or predict how a chain will resolve.

<a id="visible-history"></a>

### Visible history per seat

For each seat, filter completed transitions by `event_visibility_mask & (1 << player_id)` **before** taking the latest 16. Encode those events in chronological order from slot 0. Leave `event_mask` false for unused slots. Apply separate masks for intent, source and targets even when the event is visible.

If P1 has 16 visible events and P0 makes five completely private Type 26 selections, P1 keeps all 16. A subsequent public result displaces only the oldest one. This window controls model input. Training still counts each decision and uses the same rewards, GAE and remaining-length labels.

#### Type 26 unselect events

When a player removes a card, the event records `UNSELECT` and retains the card’s visible identity and location as the source. Targets describe the expected remaining selection. With A and B selected, removing B records B as the source and A as the target. Removing A next keeps A as the source, sets `event_counts[..., 0]` to zero and leaves all five `event_target_mask` slots false. A remaining card with a visible location and an unknown identity still counts as one card with code 0.

This event describes the submitted response. A script can repeat the prompt, reorder candidates or start a new selection. Read the second group of the next Type 26 prompt to determine which cards the player can actually remove. The other seat sees only public results.

<a id="action-exits"></a>
### Legal exits in long menus

The model reads up to 120 actions. Reserve slots for legal transitions to Battle and End in Type11, and Main Phase 2 and End in Type10. Keep the pass option for optional Type16 chains. Forced chains have no pass option.

With 119 ordinary actions plus both Battle and End, the model sees the first 118 ordinary actions followed by Battle and End. Move the excess action after both exits. Shuffle remains last. Keep every original response in the complete menu. Demonstration matching, scoring and replay use the same order. Always send the original response associated with the selected slot.

### Continuation and replay

- Compatible revision 27 PTH files retain all weights and Adam moments. Choices can change in long menus. Link encoders must match observation revision 28 and candidate generation revision 4
- Compatible revision 26 PTH files also receive the removal history correction. Scores and choices can change while a removal that emptied the selection remains in the player’s history
- Compatible revision 24 and 25 PTH files also retain all weights and Adam moments and use the per-seat history window. Revision 24 checkpoints also pick up the reason-card visibility rule
- Compatible PTH files from revisions 19–23 can resume with fresh observations. Existing parameters keep their Adam moments and the missing chain branch starts with zero output. Revisions before 23 also need two zeroed turn projections. Instance tracking can change which effects appear as already used
- An observation with no entities now contributes zero to entity pooling. This can occur even with cards in the Extra Deck or deck profile. Old weights may produce different outputs in this case
- After vocabulary, semantic and observation checks, PTH checkpoints from revisions 14–18 initialize each new row from the old card feature table. Formerly shared rows start with identical values and can learn independently. Existing Adam moments follow the same mapping. Subseries contributions start at zero. Full masks and corrected declarations can change a model’s choices.
- Re-export older ONNX graphs from the matching PTH under **Update Manager → ONNX Engine Update**. Older compiled tables lack subseries data. Core rebuilds them automatically when the complete knowledge base, code vectors and index are available. Deployments with compiled assets alone need a matching table and catalog.
- Encoded trajectories and imitation caches require their original observation contract. A complete raw capture can be encoded again only if the engine, database, loaded card data, Lua scripts, vocabulary and semantic assets match and replay verifies messages, seats, responses and the terminal result. The recorded card codes remain intact.
- If a fixed-deal plan’s card codes or deck hashes differ from the current decklists, regenerate the plan and use it for all checkpoints in the comparison.

## 3.17.7 Selection prompts from the receiver's perspective

One seat receives and answers Type 15 card selection, Type 20 tribute and Type 26 select/unselect. That seat can use its own card identities supplied by the prompt. For opposing candidates, the encoder uses a separately visible board entry, an accessible graveyard, a still-tracked revealed deck position or a known material layer on a visible Xyz monster. Hidden hands and sets retain their physical response indices with unknown identity. Hand memory continues to describe the hand as a whole

Atomic scoring, combination scoring and action signatures use the same visible identities. Tribute values still determine legality. The same projection covers previously selected cards, unselect and finish. The other seat observes subsequent public moves, chains and target announcements. A face-up card alone does not reveal whether the acting seat selected it

Revision 17 retains the 116 model inputs. Compatible PTH checkpoints from revisions 14, 15 and 16 can resume, including the optimizer and counters on ordinary PPO continuation. Use **Resource Sync → ONNX check/update** with the matching PTH to re-export static ONNX models. Encoded trajectories and imitation caches retain their original observation contract

A complete raw `.link.jsonl.gz` capture can generate a revision 17 trajectory when the Core binary, card database, loaded card data and Lua scripts, exact vocabulary and semantic identities match the recording. The importer checks the original messages, seats, submitted responses and terminal result, and encodes each decision afresh. The new trace records both observation revisions and keeps the physical duel and opening identities of the original. Single-view, truncated and evaluation-only captures retain their original scope

## 3.17.5 Position-free opponent hand memory

Memory answers “how many copies must still be in the opponent’s hand?”, never “which hidden slot contains one?”. If two identical cards were shown together and an unknown card was then set, at least one copy remains, but the set card is not identified. A zero lower bound means previously seen, not confirmed present; it is neither a probability nor proof of absence. Repeat reveals do not add copies. Shuffling the hand preserves counts; an empty hand, field reload or new game clears old clues. Private confirmations are not shared. A publicly indicated target entering a hand keeps its original announcement, not its new hidden slot

The existing global `current_context_*` group carries internal kind `201`, indexed card identity, `subtype=1/2` for guaranteed/previously seen, and the four-byte little-endian lower bound in `value`. No location, chain or entity index is attached. Each viewer retains at most 64 names, guaranteed first and then ordered by card code. Prompt and chain facts have priority in the existing 256 slots. Holographic logs use `opponent_hand_memory_by_viewer.P0/P1` to identify the **viewer**; older logs are not backfilled

Revision 15 to 16 adds no input tensors, parameters or training targets. Known revision 14/15 PTH files can resume with learned weights; ordinary PPO resume retains optimizer and counters. Restart the trainer and workers and collect fresh samples. Use **Resource Sync → ONNX check/update** with matching PTH files to re-export static graphs. No vocabulary or semantic-vector rebuild is necessary. Old observation digests do not certify current observations; rebuild imitation data from complete raw captures

## 3.16.9 Current prompt and chain context

The observation grows from **108 to 116 fields, schema revision 14 to 15**. Model Protocol 4, Checkpoint Format 3, backbone configurations such as 512/8/6, and every learned parameter name and shape remain unchanged. Current facts are separate from the 16 completed transition events. No synthetic actions, rewards, supervision or PPO rows are added.

| Source | Added facts | Lifetime and uncertainty |
| --- | --- | --- |
| Type 2 / SELECTMSG(3) | Exact 32-bit selection parameter, prompt kind and recipient | Available before the choice; 15/18/20/23/24 consume it on completion; 26 retains it through repeated select/unselect; finish or leaving the flow consumes it; Retry preserves it; a new hint replaces it |
| Other known Type 2 subtypes | Received event text, selected options, declarations, card/zone hints | Recipient-specific; chain notices last until chain end, unlinked notices retain the latest 16 per viewer; raw values are not automatically effect-slot IDs |
| 70/71 | Original chain index and building/confirmed status | Nodes retain their indices until 74 |
| 72/73 | Which chain began resolution and which has resolved | 73 retains the last resolving index with an explicit resolved flag; next 72 replaces it; 74 clears it |
| 75/76 | Activation negation and effect disabling of the specified chain | Stored separately, not inferred from aggregate event bits |
| 83 | Announced objects, announcement locations, known identities and tracked current locations | Follow provable moves/swaps; shuffle or uncertain identity invalidates tracking without rebinding a new occupant of the old slot |
| 162 | Reloaded chain sources | Omitted statuses, targets and selection purposes remain unknown rather than inheriting old caches |

SELECTMSG can contain a card code for a placement prompt, not just a cost/target purpose ID. MSG83 can also be emitted by `Duel.HintSelection`, so these are **announced objects**, not guaranteed rules-level targeting relationships. They remain separate from persistent `QUERY_TARGET_CARD` relations.

Without an active chain, Core may announce each card in a group with a separate MSG83. The receiver accumulates these objects until the next decision rather than keeping only the final card. Retry retains that window; a subsequent decision or game, turn or phase boundary clears it. Repeated-state signatures include prompt and chain context so a changed selection purpose is not mistaken for the same loop.

Type 2's player byte is a wire-routing field, not a universal actor: 1/2/3/5 go to that player; 4/6/7/8/9 to the other player; 10/11 to both. The controlled WindBot bridge fixes subtype 4 routing and subtype 11 broadcast to match the [upstream client delivery logic](https://github.com/Fluorohydride/ygopro/blob/master/gframe/single_duel.cpp#L593). Unknown UI hint subtypes neither invent observations nor alone abort a valid game.

### Inputs and forward path

`public_observation.CURRENT_CONTEXT_INPUT_SPECS` defines eight `current_context_*` fields with 256 fact slots: `mask`, `kind`, `code`, `location`, `chain`, `offset`, `subtype`, `value`. Exact identities use four bytes, players use relative roles, and card codes respect viewer knowledge. Capacity overflow fails explicitly rather than silently dropping objects or evicting transition history.

`PublicContextEncoder.encode_current_context` reuses existing notification embeddings, pooling, projections and gates. Per-chain summaries enter their matching chain representations; prompts and unlinked facts enter global public context, then the shared state, policy, value and planner. The existing chain radar still has 12 slots; additional facts beyond chain 12 retain their raw index in the global group. No main 120-card tokens or learned parameters are added.

Empty context matches the previous network bit for bit. Real added facts change outputs; existing notification gates are retained, and newly used types may require learning. Continued training updates shared notification parameters. Preserving weights does not promise unchanged decisions or already-correct use of the new evidence.

Additional storage is 5,120 bytes/sample, about 160 MiB for 32,768 samples; worker and merged pools count separately. On a 5070 Ti at width 512/FP16, the new branch alone measured approximately 0.132 ms for batch 12 CUDA Graph forward and 7.65 MiB extra peak; batch 512 forward/backward measured 12.91 ms and 332.88 MiB extra peak. These are branch measurements, not whole-training overhead or long-run memory guarantees.

### Continuation, exports and replay

- PTH artifacts matching the complete known revision 14 schema can migrate to 15 with all weights retained. Normal PPO resume preserves Adam, AMP, counters and model identity; BC-to-new-PPO initialization keeps its existing separate-optimizer rules
- Ordinary loading leaves the source file untouched. The next save uses the current schema and records `observation_protocol_updates`. Vocabulary IDs, semantic encoder compatibility and unknown schema differences remain checked
- Restart trainer and workers together and collect a fresh round. Do not combine old encoded PPO rows/old log-probabilities with newly constructed observations
- Old ONNX graphs lack the added path. Use the existing Resource Sync ONNX check/update entry with matching PTH files to re-export; no semantic vectors, vocabulary or hash categories need rebuilding. Relabeling ONNX metadata cannot add the computation
- Old normalized trajectories/BC caches retain strict schema checks. Rebuilding current observations requires complete raw messages, queries and responses; replacing digests is insufficient. This release does not automatically migrate old normalized trajectories. Old holographic JSON remains viewable without invented missing facts
- New holographic states store `prompt_context`, per-chain status/objects, `resolving_chain_index` and unlinked announced objects. Core training, Arena, controlled sessions and offline reconstruction share state logic. Link model readers must adopt the eight fields and revision 15; real-server readiness gates are not automatically enabled

Rewards, temperature, GAE, KL limits, DeckFiLM strength and auxiliary targets are unchanged. Strategic decisions remain learned; the added facts reduce aliasing between genuinely different visible situations.

## 3.13.3 Historical implementation

This batch connects Types120,160/165,37/38 and162 to the shared state/observation path. It does not modify public Core, rewards, decision-request counts, MCTS or a universal active-effect tracker.

## Versions and usage

Framework3.13.3; Model Protocol4 and Checkpoint Format3 remain unchanged; schema revision14 rejects revision13 and older development models without partial loading/migration. Public-observation format1, event format2 and hint-catalog extension1 are independent. Raw Trajectory Schema2 and holographic JSON3 remain unchanged. Standard ONNX still returns logits/value, but adds public inputs. No new CLI/WebUI switch is needed; external Link adapters must update fields and schema identity.

## State and lifetime

| Message | Information | Lifetime/boundary |
| --- | --- | --- |
| 120 | Missed-timing code/location, result flag, notification order and last processing chain | Separate from the original action source; no desc/target/cause IDs and no extra penalty |
| 160 subtype0 | Clear the latest scalar hint | Independent description references remain; the clear notification uses existing event/replay fields |
| 160 subtypes1–5 | Latest typed32-bit value | Does not overwrite identity/stats/counters; ordinary moves clear the scalar, same-coordinate position changes do not |
| 160 subtypes6/7 | Instance+desc reference counts | ADD increments, REMOVE decrements; follows known movement/reindexing/swaps/material layers |
| 165 | Affected player+desc reference counts | No field-slot assumption or invented expiry; persists beyond16-step history until Core REMOVE |
| 37/38 | Reversal and legally known deck identities/positions/face-up flag | Both decks remap;38 uses logical size when consumed, including before DRAW; shuffle invalidates order |
| 162 | Fixed7/8 slots, positions/overlay counts, LP, zone counts and chains | Strict whole-packet validation before atomic rebuild; public query completes available identities, never invents unknown ones |

Hand shuffle clears mappings before Core re-emits description ADD, avoiding doubled references. Hidden set-card shuffles cannot use internal identity queries to secretly follow instances. Unrecoverable hints are cleared with an incomplete-state flag; unmatched REMOVE never produces negative counts. Player hints survive source-card departure.

### 3.14.1 hint-boundary hotfix

Type160 retains its exact nine-byte layout and accepts Core subtypes0–7. Public Core may emit CLIENT_HINT during script initialization before inserting a card into a zone: `controller=PLAYER_NONE(2), location=0`. This was reproduced with20989253. Empty zones for controller0/1 also have no visible host. Following public-client behavior, these notifications are ignored without creating P2 cards, occupying hint/history slots, marking observations incomplete or creating holographic events. Raw trajectories still retain the actual packets.

A valid-zone hint does not require its host to have reached the Python query mirror, avoiding information loss from update ordering. Subtype0 clears only the scalar;6/7 reference lifetimes remain unchanged. Unknown subtypes, invalid controllers, PLAYER_NONE with a nonempty zone and truncated/trailing bytes still fail, with location/subtype/value diagnostics. Validation is not disabled, and no guessed active-effect tracking is introduced.

Model Protocol4/Checkpoint3/revision14, all23 public input fields and semantic asset identities remain unchanged. Compatible checkpoints resume after restarting training/arena processes; updating source does not patch already-running Workers.

Hint presence does not guarantee the corresponding rule is active. Age is elapsed time since notification, not remaining duration. Effects without CLIENT_HINT, including relevant bundled Maxx “C”/Droll effects, are not magically covered. CARD_QUESTION blocks graveyard query identities/dynamic state only for the player receiving that viewing restriction; legitimate prior event memory is not erased.

## Reusing Lua semantics

No additional language model or code-vector asset is introduced. A small catalog is compiled from existing knowledge_base runtime bindings and raw_code. Unique proven initial bindings are `exact`; callback-created hints use an explicitly labeled `parent context` vector already containing their callback code. Comments/strings, dynamic expressions and ambiguous sources cannot become precise bindings. Unknown hints retain their full raw32-bit desc, encoded as four bytes; no modulo identity or desc-low-bit slot guessing is used.

Host, affected player, declared card, semantic source and parameter remain separate. Only the selected code row is projected, not all8 effect slots. Catalog records live in existing `semantic_lookup_v1.json`, participate in the semantic hash and travel through existing semantic synchronization/GKG paths. Missing extensions rebuild automatically from complete local source assets; old compiled-only deployments must be regenerated/repackaged. Existing code embeddings need not be regenerated merely for this catalog addition.

## Model and cost

Lua parsing preserves `public_hint_parent_desc_ids` while source is available; cleaned bundles may retain those IDs with matched vectors. The3.13.3 audit's legacy library retained source in only613 effects, so unproven hints remained unknown.3.13.4 implemented trusted provenance extraction/vector rebuilding, and continuation maintains hint origins. Actual bindings follow the installed assets: legacy counts are not the current asset state, and effect names cannot justify attaching current scripts to old vectors.

The legacy vector collapse was confirmed in3.13.4 as missing/empty-source generation plus key-only reuse, not coarse hashes. The trusted rebuild produced26,092 distinct vectors for27,647 slots, with27 explicitly incomplete static origins. These are dated rebuild evidence, not fixed quality requirements; inspect current assets through Code Semantic Quality or `semantic-check`. See [provenance repairs and activation](code_semantics_en.md).

The common23-field specification stores IDs/categories/parameters, not expanded vectors:128 current hints,256 positions per deck, and8 ordered notifications per event across16 events. Public coordinates retain full8-bit sequence/material indices. Hint overflow rejects incomplete observations; event-notification overflow keeps the first eight after ordering and sets MESSAGE_OVERFLOW.

A maximum128-dimensional lightweight branch pools hints/known positions. Host residuals enter the existing120-card backbone; dynamic global context joins policy/value/shared planning, without changing stable DeckProfile/style or exposing Side. Ordered notifications use the existing event encoder. Zero-initialized bounded gates preserve initial outputs for identical shared weights, but learning these new facts can subsequently change strategy. Empty pools are safe; identity IDs are not numeric magnitudes and elapsed age uses log scaling.

Local512/8/6 eager measurements compare the same network with/without the branch, not production training:

- 8,710 extra bytes/step, or272.19MiB for32,768 observations; allocation headroom/main merge pools also matter and preflight includes new fields.
- Branch665,472 parameters; including auxiliary output expansion,665,986 additional parameters (~1.26%),53,661,973 total.
- CPU batch1 forward81.99→83.81ms (+2.2%); CUDA BF16 batch6 forward15.23→16.37ms (+7.5%); batch128 forward/backward267.92→279.11ms (+4.2%), about250.69MiB additional peak allocated memory.
- Empty current-hint encoding ~0.028ms/observation. Hardware/scenes/batch/threading affect results; these are not guaranteed whole-run percentages or zero cost.

## Replay and validation

Holographic replay saves hints, known deck positions and their recorded semantic bindings. The public-state expander shows references, parameters, source/slot/quality and top offsets; new messages have event labels. Older JSON remains readable without fabricating missing facts.

Tests cover packet truncation/joining, reference lifetimes, movement/shuffle/reversal/draw order, hidden information and relative views, semantic catalogs/hash integrity, finite gradients/zero-gate equivalence, ONNX inputs/numerical agreement, public-DLL snapshots/player hints, real-duel capture/replay and a CPU centralized-inference/PPO smoke run. Final counts are in the changelog; production-scale long training remains unvalidated.

Type35 bulk Grave/Deck exchange remains deferred; Type161 Tag mode is not added. Type162 cannot restore hints/hidden order/history absent from its payload. Such observations are not claimed complete and raw trajectories retain quality gates.
