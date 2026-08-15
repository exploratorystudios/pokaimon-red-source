; Learned move-choice policy: int8 MLP, 52 -> 40 -> 6.
;
; Fixed point
; -----------
; Inputs are Q6 (1.0 == 64) clamped to AI_POLICY_IN_CLAMP. The clamp is not
; cosmetic: it is what makes the accumulator bound below provable.
;
; Multiplication uses halved quarter squares, q8[n] = n*n/8, so a product is
; q8[x+w] - q8[x-w] and comes out already divided by two. Two properties are
; doing the work:
;
;   - q8 is symmetric, so both terms sit at base +- 2w from a single base
;     pointer, and a multiply needs no arithmetic on the indices at all
;   - the table is 256-byte aligned with n = 0 on the page boundary, so the
;     base pointer for input x is just HIGH(centre) : 2*x, with no 16-bit add
;
; Accumulator
; -----------
; The full layer-1 sum needs 24 bits (52 inputs at 96 x 127 halved is ~317k),
; and a 24-bit accumulator cannot live in registers - through memory it would
; cost more than the multiply. So a 16-bit partial is kept in bc and drained
; into a 24-bit total every AI_POLICY_DRAIN terms. That bounds the partial at
; DRAIN * 96 * 127 / 2 = 24,384, provably inside a signed 16-bit register,
; while the total stays exact. Draining every 4 terms costs about 16 cycles per
; term, far less than accumulating 24 bits every term.
;
; Biases are baked in pre-scaled by tools/nn_export.py, so each accumulator
; simply starts at the bias rather than at zero and the bias costs nothing.
;
; Buffers live in the SRAM sprite-decompression area, which is genuine scratch
; (it is rewritten whenever a pic is decompressed) and is not save data. WRAM0
; has only 30 bytes free, which is why they cannot simply live there. SRAM is
; re-locked on the way out so a stray write cannot reach the save file.

; input buffer, raw Q6 features written by AIPolicyExtractFeatures
DEF AI_POLICY_INBUF  EQU 0
; interleaved (2*x, weight) pairs - one walker pointer feeds both streams,
; which is what frees enough registers to keep the partial sum in bc
DEF AI_POLICY_WORK   EQU 64
; hidden activations, one byte each
; tracks AI_POLICY_NFEAT from the weights file, so a feature-count
; change does not silently overlap the hidden activations
DEF AI_POLICY_HIDDEN EQU 64 + 2 * AI_POLICY_NFEAT

; One multiply-accumulate. Consumes a (2*x, w) pair from the walker on the
; stack and folds x*w/2 into the 16-bit partial in bc.
MACRO ai_policy_mac
	pop hl
	ld a, [hli]                        ; 2 * x
	ld e, a
	ld d, HIGH(QuarterSquaresCenter)   ; de = &q8[x], no add needed
	ld a, [hli]                        ; signed weight
	push hl                            ; walker back on the stack
	ld l, a
	add a                              ; bit 7 into carry
	sbc a                              ; $FF if negative, else $00
	ld h, a
	add hl, hl                         ; hl = 2w, sign extended
	push hl
	add hl, de                         ; &q8[x + w]
	ld a, [hli]
	ld h, [hl]
	ld l, a
	add hl, bc
	ld b, h
	ld c, l                            ; partial += q8[x + w]
	pop hl                             ; hl = 2w
	xor a
	sub l
	ld l, a
	ld a, 0                            ; does not disturb the borrow
	sbc h
	ld h, a                            ; hl = -2w
	add hl, de                         ; &q8[x - w]
	ld a, [hli]
	ld h, [hl]
	ld l, a
	ld a, c
	sub l
	ld c, a
	ld a, b
	sbc h
	ld b, a                            ; partial -= q8[x - w]
ENDM

; Dot product over the interleaved work buffer.
; in:  wAIPolicyAcc = 24-bit starting value (the pre-scaled bias)
;      wAIPolicyEnd = low byte of the address one past the last pair
; out: wAIPolicyAcc = bias + sum of x*w/2
; CLOBBERS bc, de and hl - de holds the table base inside the macro, so a
; caller keeping a destination pointer there must push it across the call.
; The buffer is under 256 bytes, so low bytes are unique within it and
; comparing l alone is a sound terminator regardless of alignment.
AIPolicyDot:
	ld hl, sSpriteBuffer0 + AI_POLICY_WORK
	push hl
	ld bc, 0
.group
	ai_policy_mac
	ai_policy_mac
	ai_policy_mac
	ai_policy_mac
	call AIPolicyDrain                 ; bc -> 24-bit total, bc = 0
	pop hl
	ld a, l
	push hl
	ld l, a
	ld a, [wAIPolicyEnd]
	cp l
	jp nz, .group                      ; four unrolled MACs put this out of jr range
	pop hl                             ; drop the walker
	ret

; Sign-extend the 16-bit partial in bc into the 24-bit total, then clear it.
AIPolicyDrain:
	ld a, b
	rlca
	sbc a
	ld d, a                            ; sign byte, computed before the adds
	ld a, [wAIPolicyAcc]               ; so the carry chain is not disturbed
	add c
	ld [wAIPolicyAcc], a
	ld a, [wAIPolicyAcc + 1]
	adc b
	ld [wAIPolicyAcc + 1], a
	ld a, [wAIPolicyAcc + 2]
	adc d
	ld [wAIPolicyAcc + 2], a
	ld bc, 0
	ret

; Runs the network over the input buffer, leaving 6 signed 24-bit scores at
; wAIPolicyOutput. The caller masks illegal actions before taking the argmax;
; an illegal action is never given a fabricated score.
AIPolicyForward:
	call AIPolicyEnableSRAM

; ---- fill the even slots of the work buffer with 2*x, once for all 40 units
	ld hl, sSpriteBuffer0 + AI_POLICY_INBUF
	ld de, sSpriteBuffer0 + AI_POLICY_WORK
	ld c, AI_POLICY_NFEAT
.double
	ld a, [hli]
	cp AI_POLICY_IN_CLAMP + 1
	jr c, .inRange
	ld a, AI_POLICY_IN_CLAMP           ; the clamp the overflow bound relies on
.inRange
	add a                              ; 2 * x, at most 192
	ld [de], a
	inc de
	inc de
	dec c
	jr nz, .double

; ---- layer 1: 40 hidden units over 52 inputs
	ld hl, AIPolicyWeights1
	ld a, LOW(sSpriteBuffer0 + AI_POLICY_WORK + 2 * AI_POLICY_NFEAT)
	ld [wAIPolicyEnd], a
	ld a, AI_POLICY_NHIDDEN
	ld [wAIPolicyUnit], a
	ld de, sSpriteBuffer0 + AI_POLICY_HIDDEN
.nextHidden
	; splice this unit's weight row into the odd slots
	push de
	ld de, sSpriteBuffer0 + AI_POLICY_WORK + 1
	ld c, AI_POLICY_NFEAT
.splice
	ld a, [hli]
	ld [de], a
	inc de
	inc de
	dec c
	jr nz, .splice
	pop de
	push hl                            ; next weight row
	push de                            ; AIPolicyDot clobbers de
	; start the accumulator at the pre-scaled bias
	call AIPolicySeedBias1
	call AIPolicyDot
	call AIPolicyReluShift             ; ReLU, >> HSHIFT, clamp to a byte
	pop de
	ld [de], a
	inc de
	pop hl
	ld a, [wAIPolicyUnit]
	dec a
	ld [wAIPolicyUnit], a
	jr nz, .nextHidden

; ---- layer 2: 6 outputs over the 40 hidden values
	ld hl, sSpriteBuffer0 + AI_POLICY_HIDDEN
	ld de, sSpriteBuffer0 + AI_POLICY_WORK
	ld c, AI_POLICY_NHIDDEN
.copyHidden
	ld a, [hli]
	add a                              ; table entries are 16-bit: store 2 * hidden
	ld [de], a
	inc de
	inc de
	dec c
	jr nz, .copyHidden

	ld hl, AIPolicyWeights2
	ld a, LOW(sSpriteBuffer0 + AI_POLICY_WORK + 2 * AI_POLICY_NHIDDEN)
	ld [wAIPolicyEnd], a
	ld a, AI_POLICY_NOUT
	ld [wAIPolicyUnit], a
	ld de, wAIPolicyOutput
.nextOut
	push de
	ld de, sSpriteBuffer0 + AI_POLICY_WORK + 1
	ld c, AI_POLICY_NHIDDEN
.spliceOut
	ld a, [hli]
	ld [de], a
	inc de
	inc de
	dec c
	jr nz, .spliceOut
	pop de
	push hl
	push de                            ; AIPolicyDot clobbers de
	call AIPolicySeedBias2
	call AIPolicyDot
	pop de
	; store all three bytes; layer-2 scores are compared at full width
	ld a, [wAIPolicyAcc]
	ld [de], a
	inc de
	ld a, [wAIPolicyAcc + 1]
	ld [de], a
	inc de
	ld a, [wAIPolicyAcc + 2]
	ld [de], a
	inc de
	pop hl
	ld a, [wAIPolicyUnit]
	dec a
	ld [wAIPolicyUnit], a
	jr nz, .nextOut

; ---- exact layer-2 correction for hidden activations 128..255
; The table handles h & 127 above.  For every high activation, run two extra
; x=64 products: 2 * (64*w/2) is the missing 64*w, exactly.
	ld hl, sSpriteBuffer0 + AI_POLICY_HIDDEN
	ld de, sSpriteBuffer0 + AI_POLICY_WORK
	ld c, AI_POLICY_NHIDDEN
.copyHighCorrection
	ld a, [hli]
	and $80
	jr z, .noHighCorrection
	ld a, 128                         ; 2 * 64 for the table walker
	jr .storeHighCorrection
.noHighCorrection
	xor a
.storeHighCorrection
	ld [de], a
	inc de
	inc de
	dec c
	jr nz, .copyHighCorrection

	ld hl, AIPolicyWeights2
	ld a, LOW(sSpriteBuffer0 + AI_POLICY_WORK + 2 * AI_POLICY_NHIDDEN)
	ld [wAIPolicyEnd], a
	ld a, AI_POLICY_NOUT
	ld [wAIPolicyUnit], a
	ld de, wAIPolicyOutput
.nextCorrectionOut
	push de
	ld de, sSpriteBuffer0 + AI_POLICY_WORK + 1
	ld c, AI_POLICY_NHIDDEN
.spliceCorrectionWeight
	ld a, [hli]
	ld [de], a
	inc de
	inc de
	dec c
	jr nz, .spliceCorrectionWeight
	pop de
	push hl                            ; next weight row
	push de
	pop hl                             ; read the existing full-width score
	ld a, [hli]
	ld [wAIPolicyAcc], a
	ld a, [hli]
	ld [wAIPolicyAcc + 1], a
	ld a, [hl]
	ld [wAIPolicyAcc + 2], a
	push de                            ; AIPolicyDot clobbers de
	call AIPolicyDot
	call AIPolicyDot                   ; two 64*w/2 terms = 64*w
	pop de
	ld a, [wAIPolicyAcc]
	ld [de], a
	inc de
	ld a, [wAIPolicyAcc + 1]
	ld [de], a
	inc de
	ld a, [wAIPolicyAcc + 2]
	ld [de], a
	inc de
	pop hl
	ld a, [wAIPolicyUnit]
	dec a
	ld [wAIPolicyUnit], a
	jr nz, .nextCorrectionOut

	call AIPolicyDisableSRAM
	ret

; Set bit n of wAIPolicyEnd for each move that can still accomplish something,
; reading the feature block the trainer AI already built. Nothing is recomputed:
; a move is live when it deals damage (feature 0), heals (5), can land a status
; (6), or moves a stat stage (7, 8, 9) - which is `gen1_battle.dead_move` stated
; in the columns rather than the state, and `tools/nn_policy_difftest.py` holds
; the two together.
;
; The mask is built once, before the selection loop, because AIPolicyForward
; locks SRAM again on the way out and the feature buffer lives there. Opening
; SRAM per candidate would put a bank switch inside the hot loop for no gain.
;
; wAIPolicyEnd is the move-slot cursor during feature extraction and is dead by
; the time selection runs, so it is reused here rather than spending another
; WRAM byte - §"Budget reality check" is that WRAM, not ROM, is the constraint.
; A mask of zero means every move is dead, and the guard turns itself off: the
; position is real and the policy still has to choose something.
AIPolicyGuardArm:
	call AIPolicyEnableSRAM
	xor a
	ld [wAIPolicyEnd], a
	ld hl, sSpriteBuffer0
	ld b, 1                            ; bit for the current slot
	ld c, NUM_MOVES
.nextMove
	ld a, [hl]                         ; 0: expected damage / foe current HP
	and a
	jr nz, .live
	push hl
	ld de, 5
	add hl, de
	ld a, [hli]                        ; 5: healing move
	or [hl]                            ; 6: status landing chance
	inc hl
	or [hl]                            ; 7: self offensive boost
	inc hl
	or [hl]                            ; 8: other self boost
	inc hl
	or [hl]                            ; 9: target stat drop
	pop hl
	and a
	jr z, .advance
.live
	ld a, [wAIPolicyEnd]
	or b
	ld [wAIPolicyEnd], a
.advance
	sla b
	ld de, 10
	add hl, de
	dec c
	jr nz, .nextMove
	call AIPolicyDisableSRAM
	ret

; Z when move slot c is dead. Preserves hl, de and c for the selection loop.
AIPolicyMoveIsDead:
	push bc
	ld a, 1
	ld b, c
	inc b
.shift
	dec b
	jr z, .haveBit
	add a
	jr .shift
.haveBit
	ld b, a
	ld a, [wAIPolicyEnd]
	and b
	pop bc
	ret

; Run the policy over a feature vector prepared by the trainer AI and reduce its
; first four output slots to one legal move.  Carry set and A = slot on success;
; carry clear asks the original trainer selector to take over.
AIPolicyChooseTrainerMove:
	call AIPolicyForward
	call AIPolicyGuardArm              ; wAIPolicyEnd = 1 when the guard applies
	ld a, $ff
	ld [wAIPolicyUnit], a              ; best slot, $ff means none yet
	ld de, wEnemyMonMoves
	ld hl, wAIPolicyOutput
	ld c, 0
.nextMove
	ld a, [de]
	and a
	jr z, .skipMove
	push hl
	ld a, [wEnemyDisabledMove]
	swap a
	and $f
	jr z, .notDisabled
	dec a
	cp c
	jr z, .discardCandidate
.notDisabled
	; Refuse a move that provably cannot do anything. The policy ranks all four
	; slots and nothing downstream ever asked whether the winner was capable of
	; an effect, so the shipped model spent 59% of its turns on dead moves -
	; Tackle into a Gastly, 298 times in one measured 300-turn battle. This is a
	; fact about the state, not an opinion about which real move is better: the
	; distinction §"the sleep window" draws between the mask that is worth
	; points and the preference that is worth negative points.
	ld a, [wAIPolicyEnd]
	and a
	jr z, .notDead                     ; every move is dead; rank them normally
	call AIPolicyMoveIsDead
	jr z, .discardCandidate
.notDead
	ld a, [wAIPolicyUnit]
	cp $ff
	jr z, .takeCandidate
	; signed 24-bit candidate > current best?
	inc hl
	inc hl
	ld a, [hl]
	xor $80
	ld b, a
	ld a, [wAIPolicyAcc + 2]
	xor $80
	cp b
	jr c, .takeCandidate
	jr nz, .discardCandidate
	dec hl
	ld a, [hl]
	ld b, a
	ld a, [wAIPolicyAcc + 1]
	cp b
	jr c, .takeCandidate
	jr nz, .discardCandidate
	dec hl
	ld a, [hl]
	ld b, a
	ld a, [wAIPolicyAcc]
	cp b
	jr nc, .discardCandidate
.takeCandidate
	pop hl
	ld a, [hli]
	ld [wAIPolicyAcc], a
	ld a, [hli]
	ld [wAIPolicyAcc + 1], a
	ld a, [hli]
	ld [wAIPolicyAcc + 2], a
	ld a, c
	ld [wAIPolicyUnit], a
	jr .advance
.discardCandidate
	pop hl
.skipMove
	inc hl
	inc hl
	inc hl
.advance
	inc de
	inc c
	ld a, c
	cp NUM_MOVES
	jr nz, .nextMove
	ld a, [wAIPolicyUnit]
	cp $ff
	jr z, .noMove
	call AIPolicyPickSwitch          ; may set wAIPolicySwitchTarget
	ld a, [wAIPolicyUnit]
	ld c, a
	ld hl, wBuffer
	xor a
	ld [hli], a
	ld [hli], a
	ld [hli], a
	ld [hl], a
	ld b, 0
	ld hl, wEnemyMonMoves
	add hl, bc
	ld a, [hl]
	ld d, a                            ; actual move ID, not a Boolean marker
	ld hl, wBuffer
	add hl, bc
	ld [hl], d
	ld a, c
	scf
	ret
.noMove
	and a
	ret

; ---------------------------------------------------------------------------
; Switch slots.  Output slots 4 and 5 address the first and second *living*
; benched Pokemon in party order - the same rolling window as
; nn_features_lean.live_bench, so as team-mates faint the survivors slide
; forward and every party member becomes reachable over a battle.  The window is
; why this cannot simply index the party: slot 4 is "first living bench mon",
; not "party slot 1".
;
; The score to beat is the winning move's, left in wAIPolicyAcc by the caller.
; Losing to it is the common case: the teacher picks a switch in well under half
; of positions, and the policy in fewer still.
;
; Records a request only.  Switching here would be wrong - move selection runs
; before the turn resolves, and the enemy may faint before it ever acts.
AIPolicyPickSwitch:
	xor a
	ld [wAIPolicySwitchTarget], a
	ld a, [wEnemyPartyCount]
	cp 2
	ret c                              ; nothing to switch to
	ld hl, wAIPolicyOutput + 3 * NUM_MOVES
	ld c, 0                            ; window position, 0 or 1
.nextSlot
	push hl
	call AIPolicyBenchSlot             ; b = party index, carry set if it exists
	jr nc, .skipSlot
	pop hl
	push hl
	push bc
	call AIPolicyScoreBeatsBest        ; carry set when [hl] > wAIPolicyAcc
	pop bc
	jr nc, .skipSlot2
	ld a, b
	inc a                              ; stored plus one; 0 means no switch
	ld [wAIPolicySwitchTarget], a
	; adopt this score as the new best, so slot 5 must beat slot 4 as well
	pop hl
	push hl
	ld a, [hli]
	ld [wAIPolicyAcc], a
	ld a, [hli]
	ld [wAIPolicyAcc + 1], a
	ld a, [hl]
	ld [wAIPolicyAcc + 2], a
.skipSlot2
	pop hl
	jr .advanceSlot
.skipSlot
	pop hl
.advanceSlot
	inc hl
	inc hl
	inc hl
	inc c
	ld a, c
	cp AI_POLICY_NOUT - NUM_MOVES
	jr nz, .nextSlot
	ret

; In: c = window position.  Out: carry set and b = party index of the c'th
; living non-active enemy Pokemon.
AIPolicyBenchSlot:
	push hl
	ld a, [wEnemyPartyCount]
	ld b, a
	ld hl, wEnemyMon1HP
	ld d, 0                            ; party index
	ld e, 0                            ; living bench seen so far
.loop
	ld a, [wEnemyMonPartyPos]
	cp d
	jr z, .next                        ; the active one is not on the bench
	ld a, [hli]
	or [hl]
	dec hl
	jr z, .next                        ; fainted
	ld a, e
	cp c
	jr z, .found
	inc e
.next
	push bc
	ld bc, PARTYMON_STRUCT_LENGTH
	add hl, bc
	pop bc
	inc d
	ld a, d
	cp b
	jr nz, .loop
	pop hl
	and a                              ; no such bench slot
	ret
.found
	ld b, d
	pop hl
	scf
	ret

; Carry set when the three-byte signed score at hl exceeds wAIPolicyAcc.
AIPolicyScoreBeatsBest:
	inc hl
	inc hl
	ld a, [hl]
	xor $80                            ; bias to unsigned for the comparison
	ld b, a
	ld a, [wAIPolicyAcc + 2]
	xor $80
	cp b
	jr c, .yes
	jr nz, .no
	dec hl
	ld a, [hl]
	ld b, a
	ld a, [wAIPolicyAcc + 1]
	cp b
	jr c, .yes
	jr nz, .no
	dec hl
	ld a, [hl]
	ld b, a
	ld a, [wAIPolicyAcc]
	cp b
	jr c, .yes
.no
	and a
	ret
.yes
	scf
	ret

; Action-time half.  Called from the battle loop before TrainerAI; returns carry
; set when it switched, which the caller treats exactly like any other AI action
; - the enemy forfeits its move this turn, same as vanilla AISwitchIfEnoughMons.
AIPolicyTrySwitch:
	ld a, [wAIPolicySwitchTarget]
	and a
	ret z
	; leave the request in place: EnemySendOutFirstMon consumes and clears it,
	; and re-validates, so a stale request cannot send out a fainted Pokemon
	ld a, [wIsInBattle]
	dec a
	jr z, .cancel                      ; wild battle, nothing to switch
	ld a, [wLinkState]
	cp LINK_STATE_BATTLING
	jr z, .cancel
	callfar SwitchEnemyMon
	scf
	ret
.cancel
	xor a
	ld [wAIPolicySwitchTarget], a
	and a
	ret

; Seed the 24-bit accumulator with the pre-scaled 16-bit bias for the current
; unit, sign extended. AI_POLICY_NHIDDEN minus the remaining count gives the
; index, which is why the counter is kept rather than just tested.
AIPolicySeedBias1:
	push hl
	ld hl, AIPolicyBias1
	ld a, AI_POLICY_NHIDDEN
	jr AIPolicySeedBias

AIPolicySeedBias2:
	push hl
	ld hl, AIPolicyBias2
	ld a, AI_POLICY_NOUT

AIPolicySeedBias:
	push de
	ld d, a
	ld a, [wAIPolicyUnit]
	ld e, a
	ld a, d
	sub e                              ; index of the unit being computed
	add a                              ; two bytes per entry
	ld e, a
	ld d, 0
	add hl, de
	ld a, [hli]
	ld [wAIPolicyAcc], a
	ld a, [hl]
	ld [wAIPolicyAcc + 1], a
	rlca                               ; sign extend into the top byte
	sbc a
	ld [wAIPolicyAcc + 2], a
	pop de
	pop hl
	ret

; ReLU on the 24-bit accumulator, shift right AI_POLICY_HSHIFT, clamp to a byte.
AIPolicyReluShift:
	ld a, [wAIPolicyAcc + 2]
	bit 7, a
	jr nz, .negative                   ; ReLU: below zero becomes zero
	ld b, AI_POLICY_HSHIFT
.shift
	ld a, [wAIPolicyAcc + 2]
	srl a
	ld [wAIPolicyAcc + 2], a
	ld a, [wAIPolicyAcc + 1]
	rra
	ld [wAIPolicyAcc + 1], a
	ld a, [wAIPolicyAcc]
	rra
	ld [wAIPolicyAcc], a
	dec b
	jr nz, .shift
	ld a, [wAIPolicyAcc + 2]           ; anything above 255 saturates
	and a
	jr nz, .saturate
	ld a, [wAIPolicyAcc + 1]
	and a
	jr nz, .saturate
	ld a, [wAIPolicyAcc]
	ret
.saturate
	ld a, $ff
	ret
.negative
	xor a
	ret

; hl points at feature 6. Emit status chance, self offence-up,
; self-other-up and foe-stat-down in Q6.
AIPolicyEffectFeatures:
	call AIPolicyFeaturePtrForEffect
	ld a, [wBattleMonStatus]
	and a
	jr nz, .noStatus
	ld a, [wEnemyMoveEffect]
	cp EFFECT_01
	jr z, .primaryStatus
	cp SLEEP_EFFECT
	jr z, .primaryStatus
	cp POISON_EFFECT
	jr z, .primaryStatus
	cp PARALYZE_EFFECT
	jr z, .primaryStatus
	cp POISON_SIDE_EFFECT1
	jr z, .side10
	cp BURN_SIDE_EFFECT1
	jr z, .side10
	cp FREEZE_SIDE_EFFECT1
	jr z, .side10
	cp PARALYZE_SIDE_EFFECT1
	jr z, .side10
	cp POISON_SIDE_EFFECT2
	jr z, .side30
	cp BURN_SIDE_EFFECT2
	jr z, .side30
	cp FREEZE_SIDE_EFFECT2
	jr z, .side30
	cp PARALYZE_SIDE_EFFECT2
	jr nz, .noStatus
.side30
	ld a, 19                         ; floor(77/256 * 64)
	jr .storeStatus
.side10
	ld a, 6                          ; floor(26/256 * 64)
	jr .storeStatus
.primaryStatus
	ld a, [wEnemyMoveAccuracy]
	srl a
	srl a
	jr .storeStatus
.noStatus
	xor a
.storeStatus
	ld [hli], a

	; self offence boosts: Attack or Special, +1 => .5 and +2 => 1.0
	xor a
	ld b, a
	ld a, [wEnemyMoveEffect]
	cp ATTACK_UP1_EFFECT
	jr z, .offOne
	cp SPECIAL_UP1_EFFECT
	jr z, .offOne
	cp ATTACK_UP2_EFFECT
	jr z, .offTwo
	cp SPECIAL_UP2_EFFECT
	jr nz, .storeOff
.offTwo
	ld b, 64
	jr .storeOff
.offOne
	ld b, 32
.storeOff
	call AIPolicyEffectPinned
	jr nc, .offLive
	ld b, 0                          ; pinned: it does nothing
.offLive
	ld a, b
	ld [hli], a

	; all other self boosts (defence/speed/accuracy/evasion).
	xor a
	ld b, a
	ld a, [wEnemyMoveEffect]
	cp DEFENSE_UP1_EFFECT
	jr z, .otherOne
	cp SPEED_UP1_EFFECT
	jr z, .otherOne
	cp ACCURACY_UP1_EFFECT
	jr z, .otherOne
	cp EVASION_UP1_EFFECT
	jr z, .otherOne
	cp DEFENSE_UP2_EFFECT
	jr z, .otherTwo
	cp SPEED_UP2_EFFECT
	jr z, .otherTwo
	cp ACCURACY_UP2_EFFECT
	jr z, .otherTwo
	cp EVASION_UP2_EFFECT
	jr nz, .storeOther
.otherTwo
	ld b, 64
	jr .storeOther
.otherOne
	ld b, 32
.storeOther
	call AIPolicyEffectPinned
	jr nc, .otherLive
	ld b, 0                          ; pinned: it does nothing
.otherLive
	ld a, b
	ld [hli], a

	; target stat drops: primary -1/-2 and 1/3-chance side effects.
	xor a
	ld b, a
	ld a, [wEnemyMoveEffect]
	cp ATTACK_DOWN1_EFFECT
	jr c, .checkDownTwo
	cp EVASION_DOWN1_EFFECT + 1
	jr c, .downOne
.checkDownTwo
	cp ATTACK_DOWN2_EFFECT
	jr c, .checkDownSide
	cp EVASION_DOWN2_EFFECT + 1
	jr c, .downTwo
.checkDownSide
	cp ATTACK_DOWN_SIDE_EFFECT
	jr c, .storeDown
	cp SPECIAL_DOWN_SIDE_EFFECT + 1
	jr nc, .storeDown
	ld b, 13                         ; .5 stage * .4 side-effect weight
	jr .storeDown
.downTwo
	ld b, 64
	jr .storeDown
.downOne
	ld b, 32
.storeDown
	call AIPolicyEffectPinned
	jr nc, .downLive
	ld b, 0                          ; pinned: it does nothing
.downLive
	ld a, b
	ld [hl], a
	ret

; Carry set when the stat stage this move would move is already pinned, so the
; move provably cannot change anything.
;
; Without this the stat-effect columns report a move's *effect* rather than what
; it would accomplish, and the two are different exactly when it matters: a
; Defense Curl at +6 produced byte-identical features to one at +0, so
; AIPolicyGuardArm read it as live forever and the policy locked on it. Measured
; as a Geodude that curled 300 turns at defence +6 while holding a usable Rock
; Throw, and on a cartridge there is no turn cap.
;
; The effect constants run attack, defence, speed, special, accuracy, evasion,
; which is exactly the order of the stat-mod bytes, so the stat index is just
; the effect minus the base of its range. Mods are 1..13 with 7 neutral.
;
; Side effects (the 1/3-chance drops riding on damaging moves) are deliberately
; not checked: those moves stay live on their damage column regardless, so a
; pinned side effect can never drive a lock, and nn_features_lean skips them
; too. Preserves hl, bc and de.
AIPolicyEffectPinned:
	push hl
	push de
	push bc
	ld a, [wEnemyMoveEffect]
	ld hl, wEnemyMonStatMods           ; self boosts pin at the top
	ld d, MAX_STAT_LEVEL
	ld e, ATTACK_UP1_EFFECT
	cp ATTACK_UP1_EFFECT
	jr c, .notUpOne
	cp EVASION_UP1_EFFECT + 1
	jr c, .haveStat
.notUpOne
	ld e, ATTACK_UP2_EFFECT
	cp ATTACK_UP2_EFFECT
	jr c, .notUpTwo
	cp EVASION_UP2_EFFECT + 1
	jr c, .haveStat
.notUpTwo
	ld hl, wPlayerMonStatMods          ; drops pin at the bottom, on the target
	ld d, 1
	ld e, ATTACK_DOWN1_EFFECT
	cp ATTACK_DOWN1_EFFECT
	jr c, .notPinned
	cp EVASION_DOWN1_EFFECT + 1
	jr c, .haveStat
	ld e, ATTACK_DOWN2_EFFECT
	cp ATTACK_DOWN2_EFFECT
	jr c, .notPinned
	cp EVASION_DOWN2_EFFECT + 1
	jr nc, .notPinned
.haveStat
	sub e                              ; stat index 0..5
	ld c, a
	ld b, 0
	add hl, bc
	ld a, [hl]
	cp d
	jr z, .pinned
.notPinned
	pop bc
	pop de
	pop hl
	and a                              ; clear carry
	ret
.pinned
	pop bc
	pop de
	pop hl
	scf
	ret

AIPolicyFeaturePtrForEffect:
	ld a, [wAIPolicyEnd]
	ld hl, sSpriteBuffer0 + 6
	ld bc, 10
	call AddNTimes
	ret

AIPolicyEnableSRAM:
	ld a, RAMG_SRAM_ENABLE
	ld [rRAMG], a
	ld a, BANK(sSpriteBuffer0)
	ld [rRAMB], a
	ret

AIPolicyDisableSRAM:
	ld a, RAMG_SRAM_DISABLE
	ld [rRAMG], a                      ; leave SRAM locked; a stray write must
	ret                                ; not be able to reach the save data


; Stat stages into features 52..59: trainer's four, then the player's, each as
; (stage + 6) / 12 in Q6.
;
; Two traps. The ROM stores the mods as attack, defence, **speed, special**
; while the feature order is attack, defence, **special, speed** - swapped, and
; nothing would announce getting it wrong. And the Q6 input domain is unsigned:
; encoding the stage as stage/6 put every *drop* at or below zero, so Screech
; and Leer were invisible to the shipped model while the float model trained on
; them. Shifting to [0, 1] keeps the whole range, and measured +13% wipes.
;
; Takes no arguments: `callfar` clobbers hl and b on the way in.
AIPolicyStageFeatures:
	ld hl, wEnemyMonStatMods
	ld de, sSpriteBuffer0 + AI_POLICY_INBUF + 52
	call .fourStages
	ld hl, wPlayerMonStatMods
	ld de, sSpriteBuffer0 + AI_POLICY_INBUF + 56
.fourStages
	ld a, [hl]                         ; attack
	call .stageQ6
	ld [de], a
	inc de
	inc hl
	ld a, [hl]                         ; defence
	call .stageQ6
	ld [de], a
	inc de
	inc hl
	inc hl
	ld a, [hl]                         ; special, two along from defence
	call .stageQ6
	ld [de], a
	inc de
	dec hl
	ld a, [hl]                         ; speed, one back
	call .stageQ6
	ld [de], a
	ret

; A stat mod is 1..13 with 7 neutral, so the table is indexed by the mod itself
; and encodes round((mod - 1) * 64 / 12).
.stageQ6
	and a
	jr z, .neutral                     ; 0 should not occur; treat as neutral
	push hl
	ld c, a
	ld b, 0
	ld hl, .stageTable - 1             ; mods start at 1
	add hl, bc
	ld a, [hl]
	pop hl
	ret
.neutral
	ld a, 32
	ret

.stageTable
	db 0, 5, 11, 16, 21, 27, 32, 37, 43, 48, 53, 59, 64
