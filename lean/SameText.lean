/-
  SameText.lean -- machine-checked: speculative decoding with a position-only sampler emits exactly the token
  stream of plain autoregressive (M = 1) decoding, for EVERY draft oracle and any number of rounds.

  * Lean 4 v4.36.0, core library only (`Init`), no Mathlib, no Lake package, no import.
  * Check with:  `lean SameText.lean`
  * Model (part 1): an arbitrary deterministic decoder state `σ` with
      - `step`   (M = 1): `fwd s x` = logits after feeding token `x` at position `pos s`, `push s x` writes its KV row;
      - `verifyBatch`: one batched forward pass over a verify block. Batch-verify property `verify_cons`: row `t`
        equals the sequential M = 1 logits of the accepted prefix (the 0-ULP batch invariance that the GPU
        experiment MEASURES; here it is an assumption);
      - `rollback s k` rewinds `k` positions. Ring-buffer invariant `rollback_commit`: rolling back the last
        `|ys| <= maxRollback` committed tokens gives a state that NO forward pass can tell apart from the state
        before them (equality of the observable view `obs`: position + live window). A real ring keeps stale
        slots, so plain state equality would be false; observational equality is the honest statement;
      - a sampler `sample seed pos logits` that sees only the seed, the ABSOLUTE position and the logits
        (Gumbel-max with Philox noise keyed by `(seed, pos, v)`; its internals are irrelevant here).
  * Main theorems:
      - `spec_step_eq_autoreg`: one speculative round with ANY `gamma <= maxRollback` drafts and the first
        rejection at ANY `j <= gamma` emits exactly the tokens, the pending token and (observationally) the
        state of `j + 1` sequential M = 1 steps.
      - `spec_loop_eq_autoreg`: by induction over `n` rounds, for EVERY draft oracle (it may look at the round,
        the full state and the pending token), the emitted stream is the autoregressive stream of length
        `m >= n`; `spec_loop_take_eq_autoreg` / `spec_drafter_invariant` give the fixed-length form that the
        experiment checks (SHA-256 of the first 64 tokens).
  * Part 2 instantiates the model with a CONCRETE ring buffer (`pos` + slot function, slot = `pos % R`,
    rollback changes only `pos`, stale slots stay) and PROVES both decoder obligations about the ring from
    modular arithmetic: the live window survives a push for `W <= R` (`ringObs_push`) and a rollback of
    `k <= R - W` positions restores the observable window (`ring_rollback_commit`). With R = 4096, W = 2048
    that allows any gamma <= 2048 (we use 16). This also shows the hypotheses of part 1 are satisfiable.
  * Scope: an algorithmic statement. It is no proof about MLX, the Metal compiler or the GPU; the batch
    invariance of the verify pass and the bit identity of the GPU sampler are measured, not proven.
-/
set_option autoImplicit false

namespace SameText

/-! ## Part 1 -- abstract decoder, speculative round, induction over the stream -/

/-- Commit tokens one after another (M = 1 writes). -/
def commit {σ τ : Type} (push : σ → τ → σ) : σ → List τ → σ
  | s, [] => s
  | s, x :: xs => commit push (push s x) xs

theorem commit_append {σ τ : Type} (push : σ → τ → σ) (xs ys : List τ) :
    ∀ s : σ, commit push s (xs ++ ys) = commit push (commit push s xs) ys := by
  induction xs with
  | nil => intro s; rfl
  | cons x xs ih => intro s; exact ih (push s x)

/-- A deterministic decoder with batch verify and O(1) rollback (all properties are fields). -/
structure Decoder (σ τ ρ Ω : Type) where
  pos : σ → Nat
  obs : σ → Ω
  fwd : σ → τ → ρ
  push : σ → τ → σ
  verifyBatch : σ → List τ → List ρ
  rollback : σ → Nat → σ
  maxRollback : Nat
  fwd_obs : ∀ s s' x, obs s = obs s' → fwd s x = fwd s' x
  push_obs : ∀ s s' x, obs s = obs s' → obs (push s x) = obs (push s' x)
  pos_obs : ∀ s s', obs s = obs s' → pos s = pos s'
  pos_push : ∀ s x, pos (push s x) = pos s + 1
  verify_nil : ∀ s, verifyBatch s [] = []
  verify_cons : ∀ s x xs, verifyBatch s (x :: xs) = fwd s x :: verifyBatch (push s x) xs
  rollback_commit : ∀ s xs ys, ys.length ≤ maxRollback →
    obs (rollback (commit push s (xs ++ ys)) ys.length) = obs (commit push s xs)

section Spec
variable {σ τ ρ Ω : Type} (D : Decoder σ τ ρ Ω) (sample : Nat → Nat → ρ → τ) (seed : Nat)

/-- Plain decoding, M = 1: `n` steps from state `s` with pending token `x`.
    Result: (emitted tokens, final state, new pending token). -/
def autoreg : Nat → σ → τ → List τ × σ × τ
  | 0, s, x => ([], s, x)
  | n + 1, s, x =>
    (sample seed (D.pos s + 1) (D.fwd s x) :: (autoreg n (D.push s x) (sample seed (D.pos s + 1) (D.fwd s x))).1,
     (autoreg n (D.push s x) (sample seed (D.pos s + 1) (D.fwd s x))).2)

theorem autoreg_succ (n : Nat) (s : σ) (x : τ) :
    autoreg D sample seed (n + 1) s x =
      (sample seed (D.pos s + 1) (D.fwd s x) ::
         (autoreg D sample seed n (D.push s x) (sample seed (D.pos s + 1) (D.fwd s x))).1,
       (autoreg D sample seed n (D.push s x) (sample seed (D.pos s + 1) (D.fwd s x))).2) := rfl

/-- The literal ring invariant `rollback (commit s ys) |ys| ~ s`. -/
theorem rollback_commit_self (s : σ) (ys : List τ) (h : ys.length ≤ D.maxRollback) :
    D.obs (D.rollback (commit D.push s ys) ys.length) = D.obs s := by
  have := D.rollback_commit s [] ys h
  simpa [commit] using this

theorem autoreg_length (n : Nat) : ∀ (s : σ) (x : τ), (autoreg D sample seed n s x).1.length = n := by
  induction n with
  | zero => intro s x; rfl
  | succ n ih => intro s x; simp [autoreg, ih]

/-- Observationally equal states decode identically and stay observationally equal. -/
theorem autoreg_congr (n : Nat) : ∀ (s s' : σ) (x : τ), D.obs s = D.obs s' →
    (autoreg D sample seed n s x).1 = (autoreg D sample seed n s' x).1 ∧
    D.obs (autoreg D sample seed n s x).2.1 = D.obs (autoreg D sample seed n s' x).2.1 ∧
    (autoreg D sample seed n s x).2.2 = (autoreg D sample seed n s' x).2.2 := by
  induction n with
  | zero => intro s s' x h; exact ⟨rfl, h, rfl⟩
  | succ n ih =>
    intro s s' x h
    have hp := D.pos_obs s s' h
    have hf := D.fwd_obs s s' x h
    have ⟨h1, h2, h3⟩ := ih (D.push s x) (D.push s' x) (sample seed (D.pos s + 1) (D.fwd s x)) (D.push_obs s s' x h)
    simp only [autoreg, hp, hf] at h1 h2 h3 ⊢
    exact ⟨by rw [h1], h2, h3⟩

theorem autoreg_add (a b : Nat) : ∀ (s : σ) (x : τ),
    autoreg D sample seed (a + b) s x =
      ((autoreg D sample seed a s x).1 ++
         (autoreg D sample seed b (autoreg D sample seed a s x).2.1 (autoreg D sample seed a s x).2.2).1,
       (autoreg D sample seed b (autoreg D sample seed a s x).2.1 (autoreg D sample seed a s x).2.2).2) := by
  induction a with
  | zero => intro s x; simp [autoreg]
  | succ a ih =>
    intro s x
    rw [Nat.add_right_comm]
    simp only [autoreg]
    rw [ih]
    simp

/-- Prefix property of autoregressive decoding. -/
theorem autoreg_take (k m : Nat) (h : k ≤ m) (s : σ) (x : τ) :
    (autoreg D sample seed m s x).1.take k = (autoreg D sample seed k s x).1 := by
  have hm : m = k + (m - k) := by omega
  rw [hm, autoreg_add]
  exact List.take_left' (autoreg_length D sample seed k s x)

variable [DecidableEq τ]

/-- Walk the verify rows. Row `t` is sampled at absolute position `p + t + 1`; a draft is accepted iff it equals
    the sampled token. Result: (emitted tokens, number `j` of accepted drafts, last emitted token). -/
def acceptRun : Nat → τ → List ρ → List τ → List τ × Nat × τ
  | _, x, [], _ => ([], 0, x)
  | p, _, l :: _, [] => ([sample seed (p + 1) l], 0, sample seed (p + 1) l)
  | p, _, l :: ls, d :: ds =>
    if sample seed (p + 1) l = d then
      (d :: (acceptRun (p + 1) d ls ds).1, (acceptRun (p + 1) d ls ds).2.1 + 1, (acceptRun (p + 1) d ls ds).2.2)
    else ([sample seed (p + 1) l], 0, sample seed (p + 1) l)

/-- Number of accepted drafts of one round. -/
def acceptCount (s : σ) (x : τ) (ds : List τ) : Nat :=
  (acceptRun sample seed (D.pos s) x (D.verifyBatch s (x :: ds)) ds).2.1

/-- One speculative round: ONE batched verify pass over `x :: ds`, commit all rows, roll back the rejected ones. -/
def specRound (s : σ) (x : τ) (ds : List τ) : List τ × σ × τ :=
  ((acceptRun sample seed (D.pos s) x (D.verifyBatch s (x :: ds)) ds).1,
   D.rollback (commit D.push s (x :: ds)) (ds.length - acceptCount D sample seed s x ds),
   (acceptRun sample seed (D.pos s) x (D.verifyBatch s (x :: ds)) ds).2.2)

/-- Speculative decoding for `n` rounds with an ARBITRARY draft oracle. -/
def specLoop (oracle : Nat → σ → τ → List τ) : Nat → σ → τ → List τ × σ × τ
  | 0, s, x => ([], s, x)
  | n + 1, s, x =>
    ((specRound D sample seed s x (oracle n s x)).1 ++
       (specLoop oracle n (specRound D sample seed s x (oracle n s x)).2.1
          (specRound D sample seed s x (oracle n s x)).2.2).1,
     (specLoop oracle n (specRound D sample seed s x (oracle n s x)).2.1
          (specRound D sample seed s x (oracle n s x)).2.2).2)

theorem acceptCount_le (s : σ) (x : τ) (ds : List τ) : acceptCount D sample seed s x ds ≤ ds.length := by
  unfold acceptCount
  induction ds generalizing s x with
  | nil => simp [D.verify_cons, D.verify_nil, acceptRun]
  | cons d ds ih =>
    rw [D.verify_cons, D.verify_cons]
    simp only [acceptRun]
    split
    · have h := ih (D.push s x) d
      rw [D.verify_cons, D.pos_push] at h
      simp only [List.length_cons]
      omega
    · simp

/-- **Core lemma:** for any drafts, the emitted tokens, the pending token and the rolled-back state of one
    speculative round equal `j + 1` sequential M = 1 steps (`j` = number of accepted drafts). -/
theorem spec_core (ds : List τ) (hds : ds.length ≤ D.maxRollback) : ∀ (s : σ) (x : τ),
    (acceptRun sample seed (D.pos s) x (D.verifyBatch s (x :: ds)) ds).1 =
        (autoreg D sample seed (acceptCount D sample seed s x ds + 1) s x).1 ∧
    D.obs (D.rollback (commit D.push s (x :: ds)) (ds.length - acceptCount D sample seed s x ds)) =
        D.obs (autoreg D sample seed (acceptCount D sample seed s x ds + 1) s x).2.1 ∧
    (acceptRun sample seed (D.pos s) x (D.verifyBatch s (x :: ds)) ds).2.2 =
        (autoreg D sample seed (acceptCount D sample seed s x ds + 1) s x).2.2 := by
  unfold acceptCount
  induction ds with
  | nil =>
    intro s x
    have hr := D.rollback_commit s [x] [] (Nat.zero_le _)
    simp only [List.append_nil, List.length_nil] at hr
    rw [D.verify_cons, D.verify_nil]
    simp only [acceptRun, List.length_nil, Nat.zero_sub]
    rw [autoreg_succ]
    exact ⟨rfl, hr, rfl⟩
  | cons d ds ih =>
    intro s x
    have hds' : ds.length ≤ D.maxRollback := by simp at hds; omega
    rw [D.verify_cons, D.verify_cons]
    simp only [acceptRun]
    by_cases hy : sample seed (D.pos s + 1) (D.fwd s x) = d
    · have ⟨i1, i2, i3⟩ := ih hds' (D.push s x) d
      rw [D.verify_cons, D.pos_push] at i1 i2 i3
      simp only [hy, ↓reduceIte]
      generalize hJ : (acceptRun sample seed (D.pos s + 1) d
        (D.fwd (D.push s x) d :: D.verifyBatch (D.push (D.push s x) d) ds) ds).2.1 = J at i1 i2 i3 ⊢
      have hc : commit D.push s (x :: d :: ds) = commit D.push (D.push s x) (d :: ds) := rfl
      have hn : (d :: ds).length - (J + 1) = ds.length - J := by simp only [List.length_cons]; omega
      refine ⟨?_, ?_, ?_⟩
      · rw [autoreg_succ D sample seed (J + 1), hy, i1]
      · rw [hc, hn, i2, autoreg_succ D sample seed (J + 1), hy]
      · rw [i3, autoreg_succ D sample seed (J + 1), hy]
    · simp only [hy, ↓reduceIte]
      have hr := D.rollback_commit s [x] (d :: ds) hds
      simp only [List.singleton_append] at hr
      simp only [Nat.sub_zero]
      rw [autoreg_succ]
      exact ⟨rfl, hr, rfl⟩

/-- **Theorem `spec_step_eq_autoreg`:** one speculative round == `j + 1` autoregressive M = 1 steps. -/
theorem spec_step_eq_autoreg (s : σ) (x : τ) (ds : List τ) (hds : ds.length ≤ D.maxRollback) :
    (specRound D sample seed s x ds).1 = (autoreg D sample seed (acceptCount D sample seed s x ds + 1) s x).1 ∧
    D.obs (specRound D sample seed s x ds).2.1 =
      D.obs (autoreg D sample seed (acceptCount D sample seed s x ds + 1) s x).2.1 ∧
    (specRound D sample seed s x ds).2.2 = (autoreg D sample seed (acceptCount D sample seed s x ds + 1) s x).2.2 :=
  spec_core D sample seed ds hds s x

/-- **Theorem `spec_loop_eq_autoreg`:** for EVERY draft oracle (drafts of length `<= maxRollback`) and every
    number `n` of rounds, the speculative stream IS the autoregressive stream of some length `m >= n`, with the
    same pending token and an observationally equal final state. -/
theorem spec_loop_eq_autoreg (oracle : Nat → σ → τ → List τ)
    (horc : ∀ k s x, (oracle k s x).length ≤ D.maxRollback) (n : Nat) : ∀ (s : σ) (x : τ),
    ∃ m, n ≤ m ∧
      (specLoop D sample seed oracle n s x).1 = (autoreg D sample seed m s x).1 ∧
      D.obs (specLoop D sample seed oracle n s x).2.1 = D.obs (autoreg D sample seed m s x).2.1 ∧
      (specLoop D sample seed oracle n s x).2.2 = (autoreg D sample seed m s x).2.2 := by
  induction n with
  | zero => intro s x; exact ⟨0, Nat.le_refl 0, rfl, rfl, rfl⟩
  | succ n ih =>
    intro s x
    have ⟨r1, r2, r3⟩ := spec_step_eq_autoreg D sample seed s x (oracle n s x) (horc n s x)
    have ⟨m, hm, l1, l2, l3⟩ := ih (specRound D sample seed s x (oracle n s x)).2.1
      (specRound D sample seed s x (oracle n s x)).2.2
    have ⟨c1, c2, c3⟩ := autoreg_congr D sample seed m (specRound D sample seed s x (oracle n s x)).2.1
      (autoreg D sample seed (acceptCount D sample seed s x (oracle n s x) + 1) s x).2.1
      (specRound D sample seed s x (oracle n s x)).2.2 r2
    refine ⟨acceptCount D sample seed s x (oracle n s x) + 1 + m, by omega, ?_, ?_, ?_⟩
    · simp only [specLoop]
      rw [autoreg_add, l1, r1, c1, r3]
    · simp only [specLoop]
      rw [autoreg_add, l2, c2, r3]
    · simp only [specLoop]
      rw [autoreg_add, l3, c3, r3]

/-- Fixed-length form (what the experiment checks): the first `k <= n` tokens after `n` rounds are the first `k`
    tokens of plain decoding. -/
theorem spec_loop_take_eq_autoreg (oracle : Nat → σ → τ → List τ)
    (horc : ∀ k s x, (oracle k s x).length ≤ D.maxRollback) (n k : Nat) (hk : k ≤ n) (s : σ) (x : τ) :
    (specLoop D sample seed oracle n s x).1.take k = (autoreg D sample seed k s x).1 := by
  have ⟨m, hm, h1, _, _⟩ := spec_loop_eq_autoreg D sample seed oracle horc n s x
  rw [h1]
  exact autoreg_take D sample seed k m (by omega) s x

/-- Drafter invariance: two arbitrary draft oracles give the same first `k` tokens. -/
theorem spec_drafter_invariant (o1 o2 : Nat → σ → τ → List τ)
    (h1 : ∀ k s x, (o1 k s x).length ≤ D.maxRollback) (h2 : ∀ k s x, (o2 k s x).length ≤ D.maxRollback)
    (n1 n2 k : Nat) (hk1 : k ≤ n1) (hk2 : k ≤ n2) (s : σ) (x : τ) :
    (specLoop D sample seed o1 n1 s x).1.take k = (specLoop D sample seed o2 n2 s x).1.take k := by
  rw [spec_loop_take_eq_autoreg D sample seed o1 h1 n1 k hk1, spec_loop_take_eq_autoreg D sample seed o2 h2 n2 k hk2]

end Spec

/-! ## Part 2 -- a concrete ring buffer: slot = pos % R, rollback changes only `pos`, stale slots stay -/

/-- Two positions closer than `R` never share a slot. -/
theorem mod_ne_of_close (a b R : Nat) (hab : a < b) (hR : b - a < R) : a % R ≠ b % R := by
  intro h
  have h1 : (b - a) % R = 0 := Nat.sub_mod_eq_zero_of_mod_eq h.symm
  rw [Nat.mod_eq_of_lt hR] at h1
  omega

structure Ring (κ : Type) where
  pos : Nat
  buf : Nat → κ

section RingModel
variable {κ τ : Type} (R W : Nat) (kv : Nat → τ → κ)

/-- What a forward pass can read: the position and the last `W` KV rows (index 0 = newest). -/
def ringObs (s : Ring κ) : Nat × (Nat → Option κ) :=
  (s.pos, fun i => if i < W ∧ i < s.pos then some (s.buf ((s.pos - 1 - i) % R)) else none)

/-- M = 1 commit: write slot `pos % R`, advance `pos`. -/
def ringPush (s : Ring κ) (x : τ) : Ring κ :=
  { pos := s.pos + 1, buf := fun k => if k = s.pos % R then kv s.pos x else s.buf k }

/-- O(1) rollback: exactly one integer changes; the slots keep their (stale) contents. -/
def ringRollback (s : Ring κ) (k : Nat) : Ring κ := { pos := s.pos - k, buf := s.buf }

theorem ringObs_push (hW : W ≤ R) (s : Ring κ) (x : τ) :
    ringObs R W (ringPush R kv s x) =
      (s.pos + 1, fun i => if i < W ∧ i < s.pos + 1 then
        (if i = 0 then some (kv s.pos x) else (ringObs R W s).2 (i - 1)) else none) := by
  simp only [ringObs, ringPush]
  congr 1
  funext i
  by_cases hc : i < W ∧ i < s.pos + 1
  · simp only [hc, and_self, ite_true]
    by_cases h0 : i = 0
    · subst h0; simp
    · have hne : (s.pos - i) % R ≠ s.pos % R :=
        mod_ne_of_close (s.pos - i) s.pos R (by omega) (by omega)
      have h2 : s.pos - 1 - (i - 1) = s.pos - i := by omega
      have h3 : i - 1 < W ∧ i - 1 < s.pos := by omega
      simp [h0, h2, h3, hne]
  · simp only [hc, ite_false]

theorem ring_commit_pos (s : Ring κ) (ys : List τ) : (commit (ringPush R kv) s ys).pos = s.pos + ys.length := by
  induction ys generalizing s with
  | nil => rfl
  | cons y ys ih => simp only [commit, ih, ringPush, List.length_cons]; omega

/-- Frame lemma: a slot that no committed position maps to keeps its content. -/
theorem ring_commit_buf (s : Ring κ) (ys : List τ) (k : Nat)
    (hk : ∀ t, t < ys.length → k ≠ (s.pos + t) % R) : (commit (ringPush R kv) s ys).buf k = s.buf k := by
  induction ys generalizing s with
  | nil => rfl
  | cons y ys ih =>
    simp only [commit]
    have h0 : k ≠ s.pos % R := by have := hk 0 (by simp); simpa using this
    rw [ih (ringPush R kv s y)]
    · simp [ringPush, h0]
    · intro t ht
      have := hk (t + 1) (by simp; omega)
      have e : s.pos + 1 + t = s.pos + (t + 1) := by omega
      simp only [ringPush, e]
      exact this

/-- The ring-buffer invariant: rolling back `|ys| <= R - W` committed tokens restores the observable window. -/
theorem ring_rollback_commit (s : Ring κ) (xs ys : List τ) (hy : ys.length ≤ R - W) :
    ringObs R W (ringRollback (commit (ringPush R kv) s (xs ++ ys)) ys.length) =
      ringObs R W (commit (ringPush R kv) s xs) := by
  rw [commit_append]
  have hp := ring_commit_pos R kv (commit (ringPush R kv) s xs) ys
  simp only [ringObs, ringRollback, hp, Nat.add_sub_cancel]
  congr 1
  funext i
  by_cases hc : i < W ∧ i < (commit (ringPush R kv) s xs).pos
  · simp only [hc, and_self, ite_true]
    rw [ring_commit_buf R kv]
    intro t ht
    exact mod_ne_of_close _ _ R (by omega) (by omega)
  · simp only [hc, ite_false]

/-- Verify pass of the ring model, defined row by row (its batch invariance is what the GPU experiment measures). -/
def ringVerify {ρ : Type} (f : Nat × (Nat → Option κ) → τ → ρ) : Ring κ → List τ → List ρ
  | _, [] => []
  | s, x :: xs => f (ringObs R W s) x :: ringVerify f (ringPush R kv s x) xs

/-- The concrete ring is a `Decoder` (all obligations proven) for any window `W <= R` and logit function `f`. -/
def ringDecoder {ρ : Type} (hW : W ≤ R) (f : Nat × (Nat → Option κ) → τ → ρ) :
    Decoder (Ring κ) τ ρ (Nat × (Nat → Option κ)) where
  pos := Ring.pos
  obs := ringObs R W
  fwd s x := f (ringObs R W s) x
  push := ringPush R kv
  verifyBatch := ringVerify R W kv f
  rollback := ringRollback
  maxRollback := R - W
  fwd_obs := by intro s s' x h; simp only [h]
  push_obs := by
    intro s s' x h
    have hp : s.pos = s'.pos := congrArg Prod.fst h
    rw [ringObs_push R W kv hW, ringObs_push R W kv hW, hp, h]
  pos_obs := fun s s' h => congrArg Prod.fst h
  pos_push := fun _ _ => rfl
  verify_nil := fun _ => rfl
  verify_cons := fun _ _ _ => rfl
  rollback_commit := fun s xs ys hy => ring_rollback_commit R W kv s xs ys hy

/-- **Instance: the shipped geometry.** 4096-slot ring, window 2048: for every draft oracle with at most 2048 drafts
    per round (we use gamma = 16) the speculative stream equals the autoregressive stream. -/
theorem ring4096_spec_loop_eq_autoreg {ρ : Type} [DecidableEq τ] (f : Nat × (Nat → Option κ) → τ → ρ)
    (sample : Nat → Nat → ρ → τ) (seed : Nat) (oracle : Nat → Ring κ → τ → List τ)
    (horc : ∀ k s x, (oracle k s x).length ≤ 2048) (n k : Nat) (hk : k ≤ n) (s : Ring κ) (x : τ) :
    (specLoop (ringDecoder 4096 2048 kv (by decide) f) sample seed oracle n s x).1.take k =
      (autoreg (ringDecoder 4096 2048 kv (by decide) f) sample seed k s x).1 :=
  spec_loop_take_eq_autoreg (ringDecoder 4096 2048 kv (by decide) f) sample seed oracle horc n k hk s x

end RingModel

/-- **Formal negative control `ring_2048`:** a ring with no headroom (R = W = 2048) does NOT satisfy the
    rollback invariant: one rejected draft overwrites the slot of the oldest live position, and that stale value
    stays visible after the O(1) rollback. Hence `maxRollback = R - W` is not just sufficient but needed. -/
theorem ring2048_rollback_breaks :
    ringObs 2048 2048 (ringRollback (commit (ringPush 2048 (fun (_ : Nat) (_ : Nat) => (1 : Nat)))
        (⟨2048, fun _ => 0⟩ : Ring Nat) ([] ++ [0])) 1) ≠
      ringObs 2048 2048 (commit (ringPush 2048 (fun (_ : Nat) (_ : Nat) => (1 : Nat)))
        (⟨2048, fun _ => 0⟩ : Ring Nat) []) := by
  intro h
  have := congrFun (congrArg Prod.snd h) 2047
  simp [ringObs, ringRollback, commit, ringPush] at this

end SameText

#print axioms SameText.commit_append
#print axioms SameText.autoreg_succ
#print axioms SameText.rollback_commit_self
#print axioms SameText.acceptCount_le
#print axioms SameText.autoreg_length
#print axioms SameText.autoreg_congr
#print axioms SameText.autoreg_add
#print axioms SameText.spec_core
#print axioms SameText.spec_step_eq_autoreg
#print axioms SameText.spec_loop_eq_autoreg
#print axioms SameText.autoreg_take
#print axioms SameText.spec_loop_take_eq_autoreg
#print axioms SameText.spec_drafter_invariant
#print axioms SameText.mod_ne_of_close
#print axioms SameText.ringObs_push
#print axioms SameText.ring_commit_pos
#print axioms SameText.ring_commit_buf
#print axioms SameText.ring_rollback_commit
#print axioms SameText.ring4096_spec_loop_eq_autoreg
#print axioms SameText.ring2048_rollback_breaks
