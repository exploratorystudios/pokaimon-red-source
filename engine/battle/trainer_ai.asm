; creates a set of moves that may be used and returns its address in hl
; unused slots are filled with 0, all used slots may be chosen with equal probability
AIEnemyTrainerChooseMoves:
	ld a, $a
	ld hl, wBuffer ; init temporary move selection array. Only the moves with the lowest numbers are chosen in the end
	ld [hli], a   ; move 1
	ld [hli], a   ; move 2
	ld [hli], a   ; move 3
	ld [hl], a    ; move 4
	ld a, [wEnemyDisabledMove] ; forbid disabled move (if any)
	swap a
	and $f
	jr z, .noMoveDisabled
	ld hl, wBuffer
	dec a
	ld c, a
	ld b, $0
	add hl, bc    ; advance pointer to forbidden move
	ld [hl], $50  ; forbid (highly discourage) disabled move
.noMoveDisabled
	call AIPolicyExtractFeatures
	callfar AIPolicyChooseTrainerMove
	ld a, [wAIPolicyUnit]
	cp $ff
	jr z, .useOriginalPolicy
	ld hl, wBuffer
	ret
.useOriginalPolicy
	ld hl, TrainerClassMoveChoiceModifications
	ld a, [wTrainerClass]
	ld b, a
.loopTrainerClasses
	dec b
	jr z, .readTrainerClassData
.loopTrainerClassData
	ld a, [hli]
	and a
	jr nz, .loopTrainerClassData
	jr .loopTrainerClasses
.readTrainerClassData
	ld a, [hl]
	and a
	jp z, .useOriginalMoveSet
	push hl
.nextMoveChoiceModification
	pop hl
	ld a, [hli]
	and a
	jr z, .loopFindMinimumEntries
	push hl
	ld hl, AIMoveChoiceModificationFunctionPointers
	dec a
	add a
	ld c, a
	ld b, 0
	add hl, bc    ; skip to pointer
	ld a, [hli]   ; read pointer into hl
	ld h, [hl]
	ld l, a
	ld de, .nextMoveChoiceModification  ; set return address
	push de
	jp hl         ; execute modification function
.loopFindMinimumEntries ; all entries will be decremented sequentially until one of them is zero
	ld hl, wBuffer  ; temp move selection array
	ld de, wEnemyMonMoves  ; enemy moves
	ld c, NUM_MOVES
.loopDecrementEntries
	ld a, [de]
	inc de
	and a
	jr z, .loopFindMinimumEntries
	dec [hl]
	jr z, .minimumEntriesFound
	inc hl
	dec c
	jr z, .loopFindMinimumEntries
	jr .loopDecrementEntries
.minimumEntriesFound
	ld a, c
.loopUndoPartialIteration ; undo last (partial) loop iteration
	inc [hl]
	dec hl
	inc a
	cp NUM_MOVES + 1
	jr nz, .loopUndoPartialIteration
	ld hl, wBuffer  ; temp move selection array
	ld de, wEnemyMonMoves  ; enemy moves
	ld c, NUM_MOVES
.filterMinimalEntries ; all minimal entries now have value 1. All other slots will be disabled (move set to 0)
	ld a, [de]
	and a
	jr nz, .moveExisting
	ld [hl], a
.moveExisting
	ld a, [hl]
	dec a
	jr z, .slotWithMinimalValue
	xor a
	ld [hli], a     ; disable move slot
	jr .next
.slotWithMinimalValue
	ld a, [de]
	ld [hli], a     ; enable move slot
.next
	inc de
	dec c
	jr nz, .filterMinimalEntries
	ld hl, wBuffer    ; use created temporary array as move set
	ret
.useOriginalMoveSet
	ld hl, wEnemyMonMoves    ; use original move set
	ret


; Encode the trainer's current battle state in the same 60-slot layout used by
; tools/nn_features_lean.py. Values are Q6 and clamped by AIPolicyForward.
AIPolicyExtractFeatures:
	ld a, RAMG_SRAM_ENABLE
	ld [rRAMG], a
	xor a
	ld [rRAMB], a                    ; MBC3 SRAM bank 0
	ld hl, sSpriteBuffer0
	ld c, AI_POLICY_NFEAT
.clear
	xor a
	ld [hli], a
	dec c
	jr nz, .clear
	xor a
	ld [wAIPolicyEnd], a             ; move-slot index
.nextMove
	ld c, a
	ld b, 0
	ld hl, wEnemyMonMoves
	add hl, bc
	ld a, [hl]
	and a
	jr z, .advanceMove
	call ReadMove
	callfar AIPredictMoveDamage       ; de = accuracy-weighted expected damage
	ld a, e
	ld [wAIPolicyOutput + 4], a       ; preserve prediction, little-endian temp
	ld a, d
	ld [wAIPolicyOutput + 5], a

	; feature 0: expected damage / foe current HP
	call AIPolicyReloadPrediction
	ld hl, wBattleMonHP
	call AIPolicyRatioQ6
	push af
	call AIPolicyMoveFeaturePtr
	pop af
	ld [hli], a
	; feature 1: expected damage / foe maximum HP
	call AIPolicyReloadPrediction
	ld hl, wBattleMonMaxHP
	call AIPolicyRatioQ6
	push af
	call AIPolicyMoveFeaturePtr
	inc hl
	pop af
	ld [hl], a

	; feature 2: certain KO from the predictor's accuracy-gated minimum roll
	call AIPolicyMoveFeaturePtr
	inc hl
	inc hl
	ld a, [wBuffer + AI_MIN_ROLL_DAMAGE]
	ld d, a
	ld a, [wBuffer + AI_MIN_ROLL_DAMAGE + 1]
	ld e, a
	call AIPolicyDamageKOs
	ld [hli], a
	; feature 3: expected KO
	call AIPolicyReloadPrediction
	call AIPolicyDamageKOs
	ld [hli], a
	; feature 4: accuracy / 255, represented as floor(accuracy / 4)
	ld a, [wEnemyMoveAccuracy]
	srl a
	srl a
	ld [hli], a
	; feature 5: healing move
	ld a, [wEnemyMoveEffect]
	cp HEAL_EFFECT
	ld a, 0
	jr nz, .notHeal
	ld a, 64
.notHeal
	ld [hli], a
	; features 6..9: status landing chance and the three stat-effect classes.
	; This mirrors gen1_status.py/gen1_stages.py instead of treating every move
	; effect as status (which made recoil, multi-hit, etc. false positives).
	callfar AIPolicyEffectFeatures
.advanceMove
	ld a, [wAIPolicyEnd]
	inc a
	ld [wAIPolicyEnd], a
	cp NUM_MOVES
	jr nz, .nextMove

	; global 40,41: own and foe HP fractions
	ld a, [wEnemyMonHP]
	ld d, a
	ld a, [wEnemyMonHP + 1]
	ld e, a
	ld hl, wEnemyMonMaxHP
	call AIPolicyRatioQ6
	ld [sSpriteBuffer0 + 40], a
	ld a, [wBattleMonHP]
	ld d, a
	ld a, [wBattleMonHP + 1]
	ld e, a
	ld hl, wBattleMonMaxHP
	call AIPolicyRatioQ6
	ld [sSpriteBuffer0 + 41], a

	; global 42..47: own then foe sleep, paralysis, other status
	ld a, [wEnemyMonStatus]
	ld hl, sSpriteBuffer0 + 42
	call AIPolicyStatusBits
	ld a, [wBattleMonStatus]
	ld hl, sSpriteBuffer0 + 45
	call AIPolicyStatusBits

	; global 48: trainer moves first (raw battle speeds; status speed changes are
	; already reflected in the battle structs when this selection runs).
	ld a, [wEnemyMonSpeed]
	ld b, a
	ld a, [wBattleMonSpeed]
	cp b
	jr c, .trainerFaster
	jr nz, .trainerSlower
	ld a, [wEnemyMonSpeed + 1]
	ld b, a
	ld a, [wBattleMonSpeed + 1]
	cp b
	jr c, .trainerFaster
	jr nz, .trainerSlower
	; Equal effective Speed satisfies the model's >= comparison.
.trainerFaster
	ld a, 64
	jr .storeSpeed
.trainerSlower
	xor a
.storeSpeed
	ld [sSpriteBuffer0 + 48], a

	; global 49,50: unfainted Pokemon, Q6 thirds. The trained feature uses
	; side.alive(), so raw party count is wrong as soon as anything has fainted.
	ld a, [wEnemyPartyCount]
	ld hl, wEnemyMon1HP
	call AIPolicyCountAlive
	call AIPolicyThirdsQ6
	ld [sSpriteBuffer0 + 49], a
	ld a, [wPartyCount]
	ld hl, wPartyMon1HP
	call AIPolicyCountAlive
	call AIPolicyThirdsQ6
	ld [sSpriteBuffer0 + 50], a
	ld a, 21                           ; neutral bench/current matchup = 1/3
	ld [sSpriteBuffer0 + 51], a

	; global 52..59: stat stages, trainer then player. Lives in the policy
	; bank - this one is full, and `callfar` clobbers hl and b, so the routine
	; takes no arguments rather than being handed pointers.
	callfar AIPolicyStageFeatures

	ld a, RAMG_SRAM_DISABLE
	ld [rRAMG], a
	ret

; Count nonzero two-byte HP entries among A party members starting at HL.
AIPolicyCountAlive:
	ld b, a
	ld c, 0
	and a
	jr z, .aliveDone
.aliveLoop
	ld a, [hli]
	or [hl]
	jr z, .fainted
	inc c
.fainted
	ld de, PARTYMON_STRUCT_LENGTH - 1
	add hl, de
	dec b
	jr nz, .aliveLoop
.aliveDone
	ld a, c
	ret

AIPolicyMoveFeaturePtr:
	ld a, [wAIPolicyEnd]
	ld hl, sSpriteBuffer0
	ld bc, 10
	call AddNTimes
	ret

AIPolicyReloadPrediction:
	ld a, [wAIPolicyOutput + 5]
	ld d, a
	ld a, [wAIPolicyOutput + 4]
	ld e, a
	ret

; de damage >= player HP returns Q6 one, otherwise zero.
AIPolicyDamageKOs:
	ld a, d
	and a
	jr nz, .compareHigh
	ld a, e
	and a
	jr z, .no
.compareHigh
	ld a, [wBattleMonHP]
	cp d
	jr c, .yes
	jr nz, .no
	ld a, [wBattleMonHP + 1]
	cp e
	jr c, .yes
	jr z, .yes
.no
	xor a
	ret
.yes
	ld a, 64
	ret

; Return min(96, floor(de * 64 / big-endian word at hl)).
AIPolicyRatioQ6:
	ld a, e
	ld [wAIPolicyAcc], a
	ld a, d
	ld [wAIPolicyAcc + 1], a
	ld a, [hli]
	ld [wAIPolicyOutput], a
	ld a, [hl]
	ld [wAIPolicyOutput + 1], a
.scale
	ld a, [wAIPolicyOutput]
	and a
	jr z, .scaled
	srl a
	ld [wAIPolicyOutput], a
	ld a, [wAIPolicyOutput + 1]
	rr a
	ld [wAIPolicyOutput + 1], a
	ld a, [wAIPolicyAcc + 1]
	srl a
	ld [wAIPolicyAcc + 1], a
	ld a, [wAIPolicyAcc]
	rr a
	ld [wAIPolicyAcc], a
	jr .scale
.scaled
	xor a
	ldh [hMultiplicand], a
	ld a, [wAIPolicyAcc + 1]
	ldh [hMultiplicand + 1], a
	ld a, [wAIPolicyAcc]
	ldh [hMultiplicand + 2], a
	ld a, 64
	ldh [hMultiplier], a
	call Multiply
	ld a, [wAIPolicyOutput + 1]
	and a
	jr nz, .haveDivisor
	inc a
.haveDivisor
	ldh [hDivisor], a
	ld b, 4
	call Divide
	ldh a, [hQuotient + 3]
	cp AI_POLICY_IN_CLAMP + 1
	ret c
	ld a, AI_POLICY_IN_CLAMP
	ret

AIPolicyStatusBits:
	ld b, a
	; Sleep is graded: the low three bits of the status byte are the turns the
	; target still cannot act, and the previous `ld a, 64` threw them away. A
	; window worth spending and a window that ends this turn looked identical
	; to the policy, so it could not learn to condition on either.
	and SLP_MASK
	push bc
	ld c, a
	ld b, 0
	push hl
	ld hl, AIPolicySleepQ6
	add hl, bc
	ld a, [hl]
	pop hl
	pop bc
	ld [hli], a
	bit PAR, b
	ld a, 0
	jr z, .notParalyzed
	ld a, 64
.notParalyzed
	ld [hli], a
	ld a, b
	and (1 << PSN) | (1 << BRN) | (1 << FRZ)
	ld a, 0
	jr z, .notOther
	ld a, 64
.notOther
	ld [hl], a
	ret

; Q6 of turns/7, indexed by the remaining sleep counter. Matches
; round(turns * 64 / 7) so the ROM and nn_features_lean.py agree exactly.
AIPolicySleepQ6:
	db 0, 9, 18, 27, 37, 46, 55, 64
AIPolicyThirdsQ6:
	cp 4
	jr c, .inRange
	ld a, 3
.inRange
	ld b, a
	add a                              ; *2
	add a                              ; *4
	add b                              ; *5
	add a                              ; *10
	add a                              ; *20
	add b                              ; *21
	ret


AIMoveChoiceModificationFunctionPointers:
	dw AIMoveChoiceModification1
	dw AIMoveChoiceModification2
	dw AIMoveChoiceModification3
	dw AIMoveChoiceModification4 ; unused, does nothing

; discourages moves that accomplish nothing in the current situation:
; - moves that cause no damage but only a status ailment if player's mon already has one
; - healing moves while the enemy's mon is still near full health
AIMoveChoiceModification1:
	ld hl, wBuffer - 1 ; temp move selection array (-1 byte offset)
	ld de, wEnemyMonMoves ; enemy moves
	ld b, NUM_MOVES + 1
.nextMove
	dec b
	ret z ; processed all 4 moves
	inc hl
	ld a, [de]
	and a
	ret z ; no more moves in move set
	inc de
	call ReadMove
	ld a, [wEnemyMovePower]
	and a
	jr nz, .nextMove
	ld a, [wEnemyMoveEffect]
	cp HEAL_EFFECT
	jr z, .healingMove
	ld c, a ; save the move effect
	push hl
	push de
	push bc
	call AICheckIfEffectRedundant
	pop bc
	pop de
	pop hl
	jr c, .discourageMove ; the move's effect is already active
	ld a, [wBattleMonStatus]
	and a
	jr z, .nextMove ; player's mon has no status ailment to be redundant with
	ld a, c
	push hl
	push de
	push bc
	ld hl, StatusAilmentMoveEffects
	ld de, 1
	call IsInArray
	pop bc
	pop de
	pop hl
	jr nc, .nextMove
	jr .discourageMove
.healingMove
	ld a, [wEnemyMoveNum]
	cp REST
	jr nz, .checkHealthLost
	ld a, [wEnemyMonStatus]
	and a
	jr nz, .nextMove ; Rest also cures status, so it is worth using regardless
.checkHealthLost
	push hl
	push de
	push bc
	ld a, 2
	call AICheckIfHPBelowFraction
	pop bc
	pop de
	pop hl
	jr c, .nextMove ; below half health, so there is something to heal
.discourageMove
	ld a, [hl]
	add $5 ; heavily discourage move
	ld [hl], a
	jr .nextMove

StatusAilmentMoveEffects:
	db EFFECT_01 ; unused sleep effect
	db SLEEP_EFFECT
	db POISON_EFFECT
	db PARALYZE_EFFECT
	db -1 ; end

; returns carry if the move effect in a only sets a flag that is already set,
; which means using the move again would accomplish nothing
AICheckIfEffectRedundant:
	ld c, a
	ld hl, RedundantMoveEffects
.nextEntry
	ld a, [hli]
	and a
	ret z ; reached the end of the table without a match
	cp c
	jr z, .checkFlag
	inc hl ; skip the bit number
	inc hl ; skip the flag address
	inc hl
	jr .nextEntry
.checkFlag
	ld a, [hli]
	ld c, a ; c = bit number of the flag
	ld a, [hli]
	ld h, [hl]
	ld l, a ; hl = address of the battle status byte
	ld a, [hl]
	inc c
.shiftFlag
	dec c
	jr z, .testFlag
	rrca
	jr .shiftFlag
.testFlag
	rra ; shift the flag into carry
	ret

; move effects that do nothing when their flag is already set,
; paired with that flag's bit number and the byte holding it
RedundantMoveEffects:
	db REFLECT_EFFECT,      HAS_REFLECT_UP
	dw wEnemyBattleStatus3
	db LIGHT_SCREEN_EFFECT, HAS_LIGHT_SCREEN_UP
	dw wEnemyBattleStatus3
	db MIST_EFFECT,         PROTECTED_BY_MIST
	dw wEnemyBattleStatus2
	db FOCUS_ENERGY_EFFECT, GETTING_PUMPED
	dw wEnemyBattleStatus2
	db LEECH_SEED_EFFECT,   SEEDED
	dw wPlayerBattleStatus2
	db 0 ; end

; slightly encourage moves with specific effects.
; in particular, stat-modifying moves and other move effects
; that fall in-between
AIMoveChoiceModification2:
	ld a, [wAILayer2Encouragement]
	cp $1
	ret nz
	ld hl, wBuffer - 1 ; temp move selection array (-1 byte offset)
	ld de, wEnemyMonMoves ; enemy moves
	ld b, NUM_MOVES + 1
.nextMove
	dec b
	ret z ; processed all 4 moves
	inc hl
	ld a, [de]
	and a
	ret z ; no more moves in move set
	inc de
	call ReadMove
	ld a, [wEnemyMoveEffect]
	cp ATTACK_UP1_EFFECT
	jr c, .nextMove
	cp BIDE_EFFECT
	jr c, .preferMove
	cp ATTACK_UP2_EFFECT
	jr c, .nextMove
	cp POISON_EFFECT
	jr c, .preferMove
	jr .nextMove
.preferMove
	dec [hl] ; slightly encourage this move
	jr .nextMove

; encourages damaging moves that are effective against the player's mon.
; discourage damaging moves that are ineffective or not very effective against the player's mon,
; unless there's no damaging move that deals at least neutral damage.
; moves the player's mon is outright immune to are always heavily discouraged
AIMoveChoiceModification3:
	ld hl, wBuffer - 1 ; temp move selection array (-1 byte offset)
	ld de, wEnemyMonMoves ; enemy moves
	ld b, NUM_MOVES + 1
.nextMove
	dec b
	ret z ; processed all 4 moves
	inc hl
	ld a, [de]
	and a
	ret z ; no more moves in move set
	inc de
	call ReadMove
	ld a, [wEnemyMovePower]
	and a
	jr nz, .damagingMove
	ld a, [wEnemyMoveEffect]
	cp SPECIAL_DAMAGE_EFFECT
	jr nz, .nextMove ; type matchups are meaningless for moves that deal no damage
.damagingMove
	push hl
	push bc
	push de
	callfar AIGetTypeEffectiveness
	pop de
	pop bc
	pop hl
	ld a, [wTypeEffectiveness]
	and a
	jr z, .uselessMove
	cp EFFECTIVE
	jr z, .nextMove
	jr c, .notEffectiveMove
	dec [hl] ; slightly encourage this move
	jr .nextMove
.uselessMove ; the player's mon is immune, so this move can never do anything
	ld a, [hl]
	add $5 ; heavily discourage move
	ld [hl], a
	jr .nextMove
.notEffectiveMove ; discourages non-effective moves if better moves are available
	push hl
	push de
	push bc
	ld a, [wEnemyMoveType]
	ld d, a
	ld a, [wEnemyMoveNum]
	ld e, a ; remember which move is being evaluated
	ld hl, wEnemyMonMoves  ; enemy moves
	ld b, NUM_MOVES + 1
	ld c, $0
.loopMoves
	dec b
	jr z, .done
	ld a, [hli]
	and a
	jr z, .done
	cp e
	jr z, .loopMoves ; a move is never a better alternative to itself
	call ReadMove
	ld a, [wEnemyMoveEffect]
	cp SUPER_FANG_EFFECT
	jr z, .betterMoveFound ; Super Fang is considered to be a better move
	cp SPECIAL_DAMAGE_EFFECT
	jr z, .betterMoveFound ; any special damage moves are considered to be better moves
	cp FLY_EFFECT
	jr z, .betterMoveFound ; Fly is considered to be a better move
	ld a, [wEnemyMoveType]
	cp d
	jr z, .loopMoves
	ld a, [wEnemyMovePower]
	and a
	jr nz, .betterMoveFound ; damaging moves of a different type are considered to be better moves
	jr .loopMoves
.betterMoveFound
	ld c, a
.done
	ld a, c
	pop bc
	pop de
	pop hl
	and a
	jr z, .nextMove
	inc [hl] ; slightly discourage this move
	jp .nextMove
; hard mode. works out how much damage every move would actually deal and commits to the
; strongest one, strongly preferring anything that knocks the player's mon out this turn.
; layer 3 only knows whether a move is super effective; this knows the difference between
; Thunderbolt and Thundershock, and between a 2x hit that KOes and one that doesn't.
; the predictions are kept in wBuffer past the move scores, which is 30 bytes long
AIMoveChoiceModification4:
; predict the damage of each move in turn
	ld hl, wBuffer + NUM_MOVES ; two bytes of predicted damage per move
	ld de, wEnemyMonMoves
	ld b, NUM_MOVES
.predictNextMove
	xor a
	ld [hli], a
	ld [hld], a ; predict no damage by default
	ld a, [de]
	and a
	jr z, .nextPrediction ; empty move slot
	push de
	push bc
	push hl ; pushed last so it can be recovered without disturbing the prediction in de
	call ReadMove
	callfar AIPredictMoveDamage
	pop hl
	ld [hl], d
	inc hl
	ld [hl], e
	dec hl
	push hl
	ld bc, NUM_MOVES * 2
	add hl, bc ; skip to this move's slot in the minimum-roll array
	ld a, [wBuffer + AI_MIN_ROLL_DAMAGE]
	ld [hli], a
	ld a, [wBuffer + AI_MIN_ROLL_DAMAGE + 1]
	ld [hl], a
	pop hl
	pop bc
	pop de
.nextPrediction
	inc hl
	inc hl
	inc de
	dec b
	jr nz, .predictNextMove

; find the move with the highest prediction
	ld hl, wBuffer + NUM_MOVES
	ld b, NUM_MOVES
	ld d, 0
	ld e, 0 ; de = the best prediction so far
	ld c, 0 ; c = which move it belongs to
.findBestMove
	ld a, [hli]
	cp d
	jr c, .notBetter ; this move's prediction is lower than the best so far
	jr nz, .newBestMove
	ld a, [hl]
	cp e
	jr c, .notBetter
.newBestMove
	dec hl
	ld a, [hli]
	ld d, a
	ld a, [hl]
	ld e, a
	ld a, NUM_MOVES
	sub b
	ld c, a ; b counts down, so this is the current move's slot
.notBetter
	inc hl
	dec b
	jr nz, .findBestMove

	ld a, d
	or e
	ret z ; no move does any damage, so leave the choice to the other layers

; a move that kills even on its worst damage roll beats one that only kills on
; average, so look for a certain knockout before settling for the biggest hit
	push de
	ld hl, wBuffer + NUM_MOVES * 3 ; minimum-roll damage, two bytes per move
	ld b, NUM_MOVES
	ld d, 0 ; d = 1 once a certain knockout has been found
.findCertainKO
	ld a, [hli]
	ld e, a
	ld a, [hld]
	push hl
	push bc
	ld hl, wBattleMonHP
	ld b, [hl]
	inc hl
	sub [hl]
	ld a, e
	sbc b ; carry means this move's worst roll is below the player's HP
	pop bc
	pop hl
	jr c, .notCertain
	ld a, NUM_MOVES
	sub b
	ld c, a ; commit to this move instead
	ld d, 1
.notCertain
	inc hl
	inc hl
	dec b
	jr nz, .findCertainKO
	ld a, d
	pop de
	and a
	ld b, $6
	jr nz, .encourageBestMove ; a certain knockout is worth the largest bonus

; nothing is guaranteed to kill. if the strongest move would kill on an average
; roll, still commit to it; otherwise a healing move may be worth more than a
; hit that leaves the player alive to answer it
	ld hl, wBattleMonHP
	ld a, [hli]
	ld b, a ; b = high byte of the player's current HP
	ld a, e
	sub [hl]
	ld a, d
	sbc b
	jr nc, .likelyKO
; nothing kills this turn, so a turn spent disabling the player is worth more
; than a hit they survive. Sleep and paralysis are the strongest things in the
; generation and layer 4 could not see them at all: every non-damaging move
; scores as zero damage, so they were never chosen except by accident
	call AIFindWorthwhileStatus
	jr nc, .noStatus
	ld c, a
	ld b, $4
	jr .encourageBestMove
.noStatus
	call AIFindWorthwhileHeal
	jr nc, .noHeal
	ld c, a ; heal instead of attacking into a survivable hit
	ld b, $4
	jr .encourageBestMove
.noHeal
	ld b, $2 ; encourage the strongest move
	jr .encourageBestMove
.likelyKO
	ld b, $5
.encourageBestMove
	ld hl, wBuffer
	ld e, c
	ld d, 0
	add hl, de ; skip to the chosen move's slot
	ld a, [hl]
	sub b
	ld [hl], a
	ret

; returns carry and the move's slot in a if a sleep or paralysis move is worth
; spending this turn on. Measured at 37% -> 73% enemy win rate in 3v3, the
; largest single improvement available to this AI.
;
; The conditions matter as much as the idea:
;   - nothing lands on a target that already has a status
;   - only primary status moves; the side-effect variants are 10-30% and are
;     not worth a turn on their own
;   - at least ~50% accuracy, or the turn is usually wasted
;   - the target must still be healthy enough for it to pay off; below about
;     45% HP it is better to just finish them
;   - Thunder Wave does nothing to Ground-types, and a move the player is
;     immune to cannot carry a status either
AIFindWorthwhileStatus:
	ld a, [wBattleMonStatus]
	and a
	jr nz, .noStatus ; already statused, so nothing can land
	call AICheckIfPlayerHealthy
	jr nc, .noStatus
	push bc
	ld hl, wEnemyMonMoves
	ld b, NUM_MOVES
	ld c, 0
.nextMove
	ld a, [hli]
	and a
	jr z, .none
	push bc
	push hl
	call ReadMove
	pop hl
	pop bc
	ld a, [wEnemyMoveEffect]
	cp SLEEP_EFFECT
	jr z, .candidate
	cp PARALYZE_EFFECT
	jr nz, .keepLooking
.candidate
	ld a, [wEnemyMoveAccuracy]
	cp 128
	jr c, .keepLooking ; a coin flip is not worth the turn
	call AIStatusCanLand
	jr c, .found
.keepLooking
	inc c
	dec b
	jr nz, .nextMove
.none
	pop bc
.noStatus
	and a ; clear carry
	ret
.found
	ld a, c
	pop bc
	scf
	ret

; carry if the loaded move's status can actually reach the player
AIStatusCanLand:
	push bc
	push hl
	ld a, [wEnemyMoveType]
	cp ELECTRIC
	jr nz, .checkEffectiveness
; Thunder Wave is the one primary status move with a hard type immunity
	ld a, [wBattleMonType1]
	cp GROUND
	jr z, .cannot
	ld a, [wBattleMonType2]
	cp GROUND
	jr z, .cannot
.checkEffectiveness
	push de
	callfar AIGetTypeEffectiveness
	pop de
	ld a, [wTypeEffectiveness]
	and a
	jr z, .cannot ; the player is immune to the type outright
	pop hl
	pop bc
	scf
	ret
.cannot
	pop hl
	pop bc
	and a
	ret

; carry if the player's mon is above roughly 45% of its maximum HP, which is
; where spending a turn on status stops paying and finishing them starts
AICheckIfPlayerHealthy:
	push bc
	push de
	push hl
	ld hl, wBattleMonMaxHP
	ld a, [hli]
	ld b, a
	ld c, [hl]
	; halve max HP into bc
	srl b
	rr c
	ld hl, wBattleMonHP
	ld a, [hli]
	ld d, a
	ld e, [hl]
	; carry if current HP > half of max
	ld a, c
	sub e
	ld a, b
	sbc d
	pop hl
	pop de
	pop bc
	ret

; returns carry and the move's slot in a if the enemy is hurt enough that
; healing is worth a turn. the solver plays this way: at full health it attacks,
; and once it is low it heals rather than trade into a hit that will not kill
AIFindWorthwhileHeal:
	push bc
	push de
	push hl
	ld a, 2
	call AICheckIfHPBelowFraction
	pop hl
	pop de
	pop bc
	jr nc, .noHeal ; still healthy, so keep attacking
	push bc
	ld hl, wEnemyMonMoves
	ld b, NUM_MOVES
	ld c, 0
.nextMove
	ld a, [hli]
	and a
	jr z, .noHealFound
	push bc
	push hl
	call ReadMove
	pop hl
	pop bc
	ld a, [wEnemyMoveEffect]
	cp HEAL_EFFECT
	jr nz, .keepLooking
; Rest does not qualify. it heals fully but surrenders the next two turns, so
; the player gets three free hits for it - only worth it when the enemy can
; out-sustain the incoming damage, which it usually cannot. Recover and
; Softboiled cost nothing but the turn, and are the heals the solver actually
; uses when it is behind
	ld a, [wEnemyMoveNum]
	cp REST
	jr nz, .found
.keepLooking
	inc c
	dec b
	jr nz, .nextMove
.noHealFound
	pop bc
.noHeal
	and a ; clear carry
	ret
.found
	ld a, c
	pop bc
	scf
	ret

ReadMove:
	push hl
	push de
	push bc
	dec a
	ld hl, Moves
	ld bc, MOVE_LENGTH
	call AddNTimes
	ld de, wEnemyMoveNum
	call CopyData
	pop bc
	pop de
	pop hl
	ret

INCLUDE "data/trainers/move_choices.asm"

INCLUDE "data/trainers/pic_pointers_money.asm"

INCLUDE "data/trainers/names.asm"

INCLUDE "engine/battle/misc.asm"

INCLUDE "engine/battle/read_trainer_party.asm"

INCLUDE "data/trainers/special_moves.asm"

INCLUDE "data/trainers/parties.asm"

TrainerAI:
	and a
	ld a, [wIsInBattle]
	dec a
	ret z ; if not a trainer, we're done here
	ld a, [wLinkState]
	cp LINK_STATE_BATTLING
	ret z ; if in a link battle, we're done as well
	ld a, [wTrainerClass] ; what trainer class is this?
	dec a
	ld c, a
	ld b, 0
	ld hl, TrainerAIPointers
	add hl, bc
	add hl, bc
	add hl, bc
	ld a, [wAICount]
	and a
	ret z ; if no AI uses left, we're done here
	inc hl
	inc a
	jr nz, .getpointer
	dec hl
	ld a, [hli]
	ld [wAICount], a
.getpointer
	ld a, [hli]
	ld h, [hl]
	ld l, a
	call Random
	jp hl

INCLUDE "data/trainers/ai_pointers.asm"

JugglerAI:
	cp 25 percent + 1
	ret nc
	jp AISwitchIfEnoughMons

BlackbeltAI:
	cp 13 percent - 1
	ret nc
	jp AIUseXAttack

GiovanniAI:
	cp 25 percent + 1
	ret nc
	jp AIUseGuardSpec

CooltrainerMAI:
	cp 25 percent + 1
	ret nc
	jp AIUseXAttack

CooltrainerFAI:
	; The intended 25% chance to consider switching will not apply.
	; Uncomment the line below to fix this.
	cp 25 percent + 1
	; ret nc
	ld a, 10
	call AICheckIfHPBelowFraction
	jp c, AIUseHyperPotion
	ld a, 5
	call AICheckIfHPBelowFraction
	ret nc
	jp AISwitchIfEnoughMons

BrockAI:
; if his active monster has a status condition, use a full heal
	ld a, [wEnemyMonStatus]
	and a
	ret z
	jp AIUseFullHeal

MistyAI:
	cp 25 percent + 1
	ret nc
	jp AIUseXDefend

LtSurgeAI:
	cp 25 percent + 1
	ret nc
	jp AIUseXSpeed

ErikaAI:
	cp 50 percent + 1
	ret nc
	ld a, 10
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUseSuperPotion

KogaAI:
	cp 25 percent + 1
	ret nc
	jp AIUseXAttack

BlaineAI:
	cp 25 percent + 1
	ret nc
	jp AIUseSuperPotion

SabrinaAI:
	cp 25 percent + 1
	ret nc
	ld a, 10
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUseHyperPotion

Rival2AI:
	cp 13 percent - 1
	ret nc
	ld a, 5
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUsePotion

Rival3AI:
	cp 13 percent - 1
	ret nc
	ld a, 5
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUseFullRestore

LoreleiAI:
	cp 50 percent + 1
	ret nc
	ld a, 5
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUseSuperPotion

BrunoAI:
	cp 25 percent + 1
	ret nc
	jp AIUseXDefend

AgathaAI:
	cp 8 percent
	jp c, AISwitchIfEnoughMons
	cp 50 percent + 1
	ret nc
	ld a, 4
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUseSuperPotion

LanceAI:
	cp 50 percent + 1
	ret nc
	ld a, 5
	call AICheckIfHPBelowFraction
	ret nc
	jp AIUseHyperPotion

GenericAI:
	and a ; clear carry
	ret

; end of individual trainer AI routines

DecrementAICount:
	ld hl, wAICount
	dec [hl]
	scf
	ret

AIPlayRestoringSFX:
	ld a, SFX_HEAL_AILMENT
	jp PlaySoundWaitForCurrent

AIUseFullRestore:
	call AICureStatus
	ld a, FULL_RESTORE
	ld [wAIItem], a
	ld de, wHPBarOldHP
	ld hl, wEnemyMonHP + 1
	ld a, [hld]
	ld [de], a
	inc de
	ld a, [hl]
	ld [de], a
	inc de
	ld hl, wEnemyMonMaxHP + 1
	ld a, [hld]
	ld [de], a
	inc de
	ld [wHPBarMaxHP], a
	ld [wEnemyMonHP + 1], a
	ld a, [hl]
	ld [de], a
	ld [wHPBarMaxHP+1], a
	ld [wEnemyMonHP], a
	jr AIPrintItemUseAndUpdateHPBar

AIUsePotion:
; enemy trainer heals his monster with a potion
	ld a, POTION
	ld b, 20
	jr AIRecoverHP

AIUseSuperPotion:
; enemy trainer heals his monster with a super potion
	ld a, SUPER_POTION
	ld b, 50
	jr AIRecoverHP

AIUseHyperPotion:
; enemy trainer heals his monster with a hyper potion
	ld a, HYPER_POTION
	ld b, 200
	; fallthrough

AIRecoverHP:
; heal b HP and print "trainer used $(a) on pokemon!"
	ld [wAIItem], a
	ld hl, wEnemyMonHP + 1
	ld a, [hl]
	ld [wHPBarOldHP], a
	add b
	ld [hld], a
	ld [wHPBarNewHP], a
	ld a, [hl]
	ld [wHPBarOldHP+1], a
	ld [wHPBarNewHP+1], a
	jr nc, .next
	inc a
	ld [hl], a
	ld [wHPBarNewHP+1], a
.next
	inc hl
	ld a, [hld]
	ld b, a
	ld de, wEnemyMonMaxHP + 1
	ld a, [de]
	dec de
	ld [wHPBarMaxHP], a
	sub b
	ld a, [hli]
	ld b, a
	ld a, [de]
	ld [wHPBarMaxHP+1], a
	sbc b
	jr nc, AIPrintItemUseAndUpdateHPBar
	inc de
	ld a, [de]
	dec de
	ld [hld], a
	ld [wHPBarNewHP], a
	ld a, [de]
	ld [hl], a
	ld [wHPBarNewHP+1], a
	; fallthrough

AIPrintItemUseAndUpdateHPBar:
	call AIPrintItemUse_
	hlcoord 2, 2
	xor a
	ld [wHPBarType], a
	predef UpdateHPBar2
	jp DecrementAICount

AISwitchIfEnoughMons:
; enemy trainer switches if there are 2 or more unfainted mons in party
	ld a, [wEnemyPartyCount]
	ld c, a
	ld hl, wEnemyMon1HP

	ld d, 0 ; keep count of unfainted monsters

	; count how many monsters haven't fainted yet
.loop
	ld a, [hli]
	ld b, a
	ld a, [hld]
	or b
	jr z, .Fainted ; has monster fainted?
	inc d
.Fainted
	push bc
	ld bc, PARTYMON_STRUCT_LENGTH
	add hl, bc
	pop bc
	dec c
	jr nz, .loop

	ld a, d ; how many available monsters are there?
	cp 2    ; don't bother if only 1
	jp nc, SwitchEnemyMon
	and a
	ret

SwitchEnemyMon:

; prepare to withdraw the active monster: copy HP, party pos, and status to roster

	ld a, [wEnemyMonPartyPos]
	ld hl, wEnemyMon1HP
	ld bc, PARTYMON_STRUCT_LENGTH
	call AddNTimes
	ld d, h
	ld e, l
	ld hl, wEnemyMonHP
	ld bc, MON_STATUS + 1 - MON_HP ; also copies party pos in-between HP and status
	call CopyData

	ld hl, AIBattleWithdrawText
	call PrintText

	; This wFirstMonsNotOutYet variable is abused to prevent the player from
	; switching in a new mon in response to this switch.
	ld a, 1
	ld [wFirstMonsNotOutYet], a
	callfar EnemySendOut
	xor a
	ld [wFirstMonsNotOutYet], a

	ld a, [wLinkState]
	cp LINK_STATE_BATTLING
	ret z
	scf
	ret

AIBattleWithdrawText:
	text_far _AIBattleWithdrawText
	text_end

AIUseFullHeal:
	call AIPlayRestoringSFX
	call AICureStatus
	ld a, FULL_HEAL
	jp AIPrintItemUse

AICureStatus:
; cures the status of enemy's active pokemon
	ld a, [wEnemyMonPartyPos]
	ld hl, wEnemyMon1Status
	ld bc, PARTYMON_STRUCT_LENGTH
	call AddNTimes
	xor a
	ld [hl], a ; clear status in enemy team roster
	ld [wEnemyMonStatus], a ; clear status of active enemy
	ld hl, wEnemyBattleStatus3
	res BADLY_POISONED, [hl]
	ret

AIUseXAccuracy: ; unreferenced
	call AIPlayRestoringSFX
	ld hl, wEnemyBattleStatus2
	set USING_X_ACCURACY, [hl]
	ld a, X_ACCURACY
	jp AIPrintItemUse

AIUseGuardSpec:
	call AIPlayRestoringSFX
	ld hl, wEnemyBattleStatus2
	set PROTECTED_BY_MIST, [hl]
	ld a, GUARD_SPEC
	jp AIPrintItemUse

AIUseDireHit: ; unreferenced
	call AIPlayRestoringSFX
	ld hl, wEnemyBattleStatus2
	set GETTING_PUMPED, [hl]
	ld a, DIRE_HIT
	jp AIPrintItemUse

AICheckIfHPBelowFraction:
; return carry if enemy trainer's current HP is below 1 / a of the maximum
	ldh [hDivisor], a
	ld hl, wEnemyMonMaxHP
	ld a, [hli]
	ldh [hDividend], a
	ld a, [hl]
	ldh [hDividend + 1], a
	ld b, 2
	call Divide
	ldh a, [hQuotient + 3]
	ld c, a
	ldh a, [hQuotient + 2]
	ld b, a
	ld hl, wEnemyMonHP + 1
	ld a, [hld]
	ld e, a
	ld a, [hl]
	ld d, a
	ld a, d
	sub b
	ret nz
	ld a, e
	sub c
	ret

AIUseXAttack:
	ld b, ATTACK_UP1_EFFECT
	ld a, X_ATTACK
	jr AIIncreaseStat

AIUseXDefend:
	ld b, DEFENSE_UP1_EFFECT
	ld a, X_DEFEND
	jr AIIncreaseStat

AIUseXSpeed:
	ld b, SPEED_UP1_EFFECT
	ld a, X_SPEED
	jr AIIncreaseStat

AIUseXSpecial:
	ld b, SPECIAL_UP1_EFFECT
	ld a, X_SPECIAL
	; fallthrough

AIIncreaseStat:
	ld [wAIItem], a
	push bc
	call AIPrintItemUse_
	pop bc
	ld hl, wEnemyMoveEffect
	ld a, [hld]
	push af
	ld a, [hl]
	push af
	push hl
	ld a, XSTATITEM_DUPLICATE_ANIM
	ld [hli], a
	ld [hl], b
	callfar StatModifierUpEffect
	pop hl
	pop af
	ld [hli], a
	pop af
	ld [hl], a
	jp DecrementAICount

AIPrintItemUse:
	ld [wAIItem], a
	call AIPrintItemUse_
	jp DecrementAICount

AIPrintItemUse_:
; print "x used [wAIItem] on z!"
	ld a, [wAIItem]
	ld [wNamedObjectIndex], a
	call GetItemName
	ld hl, AIBattleUseItemText
	jp PrintText

AIBattleUseItemText:
	text_far _AIBattleUseItemText
	text_end
