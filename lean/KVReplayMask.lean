/-
  KVReplayMask.lean -- machine-checked with ZERO axioms: the integer KV page hash of KV-ReplayProof and the
  integer logit mask of MaskGuard.

  * Lean 4 v4.36.0, core library only (`Init`), no Mathlib, no Lake package, no import.
  * Check with:  `lean KVReplayMask.lean`
  * Every theorem of this file is followed by `#print axioms`, and every one of them reports
    `does not depend on any axioms`: not even `propext`, `Classical.choice` or `Quot.sound` is used.
    `lean/verify_proofs.py` enforces this (an empty axiom set for this file, unlike the two other files).
  * Why the file defines its own XOR and shift: in Lean 4.36.0 the core bit operators on machine words
    (`^^^`, `>>>`, `<<<`, `&&&` on `UInt32` / `UInt64`) carry `propext` (and `Quot.sound`) inside their own
    definitions (bound proofs of `Nat.bitwise` and of the shifts), so any statement that merely mentions them
    reports those axioms. `xorN` below is the C `^` written bit by bit from `Nat` division by 2 (whose core
    definition is axiom-free), and `shr32` is the C `>>` as division by a power of two. Core `UInt32` /
    `UInt64` addition, subtraction, multiplication, comparison and literals are axiom-free and are used as is.
  * Fidelity to the C99 reference `c_ref/kv_replay_cpu.c`: the model (`aval`, `kvSeed`, `pageHash`) is checked
    against digests computed by the compiled C library on pinned inputs (`c_vector_*`, kernel evaluation with
    `decide +kernel`, no `native_decide`). These pins tie the model to the C code on those inputs; the
    general theorems are about the model.

  Part A -- KV-ReplayProof
    - `xorN_assoc`, `xorN_comm`, `xorN_zero_left`, `xorN_self`: XOR on k-bit words is a commutative monoid with
      every element its own inverse, proven from the bit recursion; lifted to `UInt32` (`xor32_*`) and `UInt64`
      (`xor64_*`).
    - Generic for every associative operation with a two-sided unit (`fold_*`): the sequential C loop equals any
      split into consecutive chunks (`fold_chunks`), any binary tree with any split points (`fold_shape`), and,
      with commutativity, the GPU schedule where word `i` goes to thread `i mod T` for ANY threadgroup size `T`,
      followed by any reduction tree over the `T` per-thread values (`fold_deal`, `gpu_schedule_eq_loop`).
    - `kv_lane_gpu_eq_cpu`, `kv_lane_tg_invariant`: instantiated for the exact per-word terms of the C code, so
      every threadgroup size (32, 64, 128, 256, 512 or any other) and every reduction tree give the C digest.
    - `unsalted_swap_blind` shows why the position salt is needed (without it, swapping two words cannot be
      seen); `c_vector_swap_changes_hash` and `c_vector_bit_flip_changes_hash` are the salted counter-examples.
    - IEEE-754 ULP distance on the 32-bit patterns: `float32ToOrdered`, `ulpDist`; `ulpDist_self`,
      `ulpDist_comm`, `ulpDist_eq_zero_iff`; bit witnesses for +0.0 / -0.0, 1.0 and its successor, a sign
      change and +-Inf, each equal to the C formula `ulpC` and to the value of the compiled C library.
  Part B -- MaskGuard (integer logit mask)
    - `applyMask` keeps the logit bits of an allowed token and writes the canonical negative infinity of the
      format for a blocked one (`bf16` 0xFF80, `fp16` 0xFC00, `fp32` 0xFF800000; never a finite -1e9).
    - The selection is pure integer selection, so `bf16` subnormals 0x0001 .. 0x007F and NaN payloads pass
      bit-identically (`bf16_subnormals_kept`, `nan_payloads_kept`), unlike a modelled flush-to-zero float
      path (`ftz_path_breaks_subnormal`).
    - `fused_eq_sequential`: one fused kernel with `a && b` equals two sequential masks, for every logit and
      every pair of decisions; `fused_comm`, `mask_idem`, and the row-level version `row_fused_eq_sequential`.
    - Fail-closed on an empty allow set: `guard_empty_fails_closed`; and `guard_some_has_allowed`: whenever
      the guard returns a row, at least one token is allowed and keeps its original bits.
    - Batch invariance: `batch_row_eq_single`, `batch_position_invariant`, `row_entry_eq`: the output of a
      row depends only on (state A, state B, logits) of that row and token index, not on the batch position.

  Scope: statements about the integer / bit model. They are no proof about the Metal compiler, the GPU driver
  or the hardware; that the GPU kernel computes this model is measured (CPU == GPU digests), not proven here.
-/
set_option autoImplicit false

namespace KVReplayMask

/-! ## Part A.1 -- bit arithmetic from `Nat` division by 2 (axiom-free) -/

/-- Numeric value of a bit. -/
def bitVal : Bool → Nat
  | false => 0
  | true => 1

theorem two_step (r c : Nat) : (r + 1) + (r + 1) + c = (r + r + c) + 2 := by
  rw [Nat.succ_add, Nat.add_succ]
  exact Nat.add_right_comm (r + r) 2 c

theorem go_div_eq (fuel : Nat) : ∀ (x : Nat) (h : x < fuel) (r : Nat) (b : Bool), x = r + r + bitVal b →
    Nat.div.go 2 (Nat.zero_lt_succ 1) fuel x h = r := by
  induction fuel with
  | zero => intro x h; exact absurd h (Nat.not_lt_zero x)
  | succ f ih =>
    intro x h r b hx
    cases r with
    | zero =>
      cases b with
      | false => subst hx; rfl
      | true => subst hx; rfl
    | succ r =>
      have hx2 := hx.trans (two_step r (bitVal b))
      subst hx2
      show (if h2 : 2 ≤ r + r + bitVal b + 2 then
              Nat.div.go 2 (Nat.zero_lt_succ 1) f (r + r + bitVal b + 2 - 2) _ + 1 else 0) = r + 1
      rw [dite_eq_left (Nat.le_add_left 2 _)]
      exact congrArg (· + 1) (ih _ _ r b rfl)

theorem go_mod_eq (fuel : Nat) : ∀ (x : Nat) (h : x < fuel) (r : Nat) (b : Bool), x = r + r + bitVal b →
    Nat.modCore.go 2 (Nat.zero_lt_succ 1) fuel x h = bitVal b := by
  induction fuel with
  | zero => intro x h; exact absurd h (Nat.not_lt_zero x)
  | succ f ih =>
    intro x h r b hx
    cases r with
    | zero =>
      cases b with
      | false => subst hx; rfl
      | true => subst hx; rfl
    | succ r =>
      have hx2 := hx.trans (two_step r (bitVal b))
      subst hx2
      show (if h2 : 2 ≤ r + r + bitVal b + 2 then
              Nat.modCore.go 2 (Nat.zero_lt_succ 1) f (r + r + bitVal b + 2 - 2) _ else _) = bitVal b
      rw [dite_eq_left (Nat.le_add_left 2 _)]
      exact ih _ _ r b rfl

/-- Halving: `(2r + b) / 2 = r`. -/
theorem div_two_eq (r : Nat) (b : Bool) : (r + r + bitVal b) / 2 = r := by
  show Nat.div _ _ = r
  unfold Nat.div
  rw [dite_eq_left (Nat.zero_lt_succ 1)]
  exact go_div_eq _ _ _ r b rfl

/-- Low bit as the C expression `n & 1`. -/
def lowBit (n : Nat) : Bool := decide (n % 2 = 1)

/-- The low bit of `2r + b` is `b`. -/
theorem lowBit_eq (r : Nat) (b : Bool) : lowBit (r + r + bitVal b) = b := by
  cases r with
  | zero => cases b with
    | false => rfl
    | true => rfl
  | succ r =>
    show decide ((r + 1 + (r + 1) + bitVal b) % 2 = 1) = b
    rw [two_step r (bitVal b)]
    show decide ((if 2 ≤ r + r + bitVal b + 2 then Nat.modCore (r + r + bitVal b + 2) 2
      else r + r + bitVal b + 2) = 1) = b
    rw [ite_eq_left (Nat.le_add_left 2 _)]
    unfold Nat.modCore
    rw [dite_eq_left (Nat.zero_lt_succ 1), go_mod_eq _ _ _ (r + 1) b (two_step r (bitVal b)).symm]
    cases b with
    | false => rfl
    | true => rfl

/-- Every natural number is `2r + b`. -/
theorem decompose (n : Nat) : ∃ r b, n = r + r + bitVal b := by
  induction n with
  | zero => exact ⟨0, false, rfl⟩
  | succ n ih =>
    match ih with
    | ⟨r, false, h⟩ => exact ⟨r, true, congrArg (· + 1) h⟩
    | ⟨r, true, h⟩ => exact ⟨r + 1, false, (congrArg (· + 1) h).trans (two_step r 0).symm⟩

theorem double_lt (r P : Nat) (b : Bool) (h : r < P) : r + r + bitVal b < P * 2 := by
  have h1 : r + r + bitVal b < (r + 1) + (r + 1) := by
    rw [show (r + 1) + (r + 1) = r + r + 2 from two_step r 0]
    cases b with
    | false => exact Nat.lt_succ_of_le (Nat.le_succ _)
    | true => exact Nat.lt_succ_self _
  rw [Nat.mul_two]
  exact Nat.lt_of_lt_of_le h1 (Nat.add_le_add h h)

theorem half_lt (r P : Nat) (b : Bool) (h : r + r + bitVal b < P * 2) : r < P := by
  cases Nat.lt_or_ge r P with
  | inl hr => exact hr
  | inr hr =>
    rw [Nat.mul_two] at h
    exact absurd (Nat.lt_of_le_of_lt (Nat.le_trans (Nat.add_le_add hr hr) (Nat.le_add_right _ _)) h)
      (Nat.lt_irrefl _)

/-! ## Part A.2 -- XOR on k-bit words (the C `^`) -/

/-- Bitwise XOR of the low `k` bits, one bit per step: `2 * xor(a/2, b/2) + (low a != low b)`. -/
def xorN : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | k + 1, a, b =>
    xorN k (a / 2) (b / 2) + xorN k (a / 2) (b / 2) + bitVal (bne (lowBit a) (lowBit b))

theorem xorN_lt (k : Nat) : ∀ a b, xorN k a b < 2 ^ k := by
  induction k with
  | zero => intro a b; exact Nat.zero_lt_one
  | succ k ih => intro a b; exact double_lt _ _ _ (ih _ _)

theorem xorN_half (k a b : Nat) : xorN (k + 1) a b / 2 = xorN k (a / 2) (b / 2) :=
  div_two_eq _ _

theorem xorN_low (k a b : Nat) : lowBit (xorN (k + 1) a b) = bne (lowBit a) (lowBit b) :=
  lowBit_eq _ _

theorem xorN_assoc (k : Nat) : ∀ a b c, xorN k (xorN k a b) c = xorN k a (xorN k b c) := by
  induction k with
  | zero => intro a b c; rfl
  | succ k ih =>
    intro a b c
    show xorN k (xorN (k + 1) a b / 2) (c / 2) + xorN k (xorN (k + 1) a b / 2) (c / 2) +
        bitVal (bne (lowBit (xorN (k + 1) a b)) (lowBit c)) =
      xorN k (a / 2) (xorN (k + 1) b c / 2) + xorN k (a / 2) (xorN (k + 1) b c / 2) +
        bitVal (bne (lowBit a) (lowBit (xorN (k + 1) b c)))
    rw [xorN_half, xorN_half, xorN_low, xorN_low, ih]
    cases lowBit a <;> cases lowBit b <;> cases lowBit c <;> rfl

theorem xorN_comm (k : Nat) : ∀ a b, xorN k a b = xorN k b a := by
  induction k with
  | zero => intro a b; rfl
  | succ k ih =>
    intro a b
    show xorN k (a / 2) (b / 2) + xorN k (a / 2) (b / 2) + bitVal (bne (lowBit a) (lowBit b)) =
      xorN k (b / 2) (a / 2) + xorN k (b / 2) (a / 2) + bitVal (bne (lowBit b) (lowBit a))
    rw [ih]
    cases lowBit a <;> cases lowBit b <;> rfl

theorem xorN_self (k : Nat) : ∀ a, xorN k a a = 0 := by
  induction k with
  | zero => intro a; rfl
  | succ k ih =>
    intro a
    show xorN k (a / 2) (a / 2) + xorN k (a / 2) (a / 2) + bitVal (bne (lowBit a) (lowBit a)) = 0
    rw [ih]
    cases lowBit a <;> rfl

theorem xorN_zero_left (k : Nat) : ∀ a, a < 2 ^ k → xorN k 0 a = a := by
  induction k with
  | zero => intro a h; exact (Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ h)).symm
  | succ k ih =>
    intro a h
    match decompose a with
    | ⟨r, b, hab⟩ =>
      subst hab
      show xorN k (0 / 2) ((r + r + bitVal b) / 2) + xorN k (0 / 2) ((r + r + bitVal b) / 2) +
          bitVal (bne (lowBit 0) (lowBit (r + r + bitVal b))) = r + r + bitVal b
      rw [div_two_eq r b, lowBit_eq r b, show (0 : Nat) / 2 = 0 from div_two_eq 0 false,
        ih r (half_lt r _ b h)]
      cases b <;> rfl

/-! ## Part A.3 -- 32-bit and 64-bit words -/

theorem u32_ext : ∀ {a b : UInt32}, a.toNat = b.toNat → a = b
  | ⟨⟨⟨x, _⟩⟩⟩, ⟨⟨⟨y, _⟩⟩⟩, h => by
    have h' : x = y := h
    subst h'
    rfl

theorem u64_ext : ∀ {a b : UInt64}, a.toNat = b.toNat → a = b
  | ⟨⟨⟨x, _⟩⟩⟩, ⟨⟨⟨y, _⟩⟩⟩, h => by
    have h' : x = y := h
    subst h'
    rfl

/-- The C `a ^ b` on `uint32_t`. -/
def xor32 (a b : UInt32) : UInt32 := ⟨⟨⟨xorN 32 a.toNat b.toNat, xorN_lt 32 _ _⟩⟩⟩

/-- The C `a ^ b` on `uint64_t`. -/
def xor64 (a b : UInt64) : UInt64 := ⟨⟨⟨xorN 64 a.toNat b.toNat, xorN_lt 64 _ _⟩⟩⟩

theorem xor32_assoc (a b c : UInt32) : xor32 (xor32 a b) c = xor32 a (xor32 b c) :=
  u32_ext (xorN_assoc 32 a.toNat b.toNat c.toNat)

theorem xor32_comm (a b : UInt32) : xor32 a b = xor32 b a :=
  u32_ext (xorN_comm 32 a.toNat b.toNat)

theorem xor32_zero_left (a : UInt32) : xor32 0 a = a :=
  u32_ext (xorN_zero_left 32 a.toNat a.toBitVec.isLt)

theorem xor32_zero_right (a : UInt32) : xor32 a 0 = a :=
  (xor32_comm a 0).trans (xor32_zero_left a)

theorem xor32_self (a : UInt32) : xor32 a a = 0 :=
  u32_ext (xorN_self 32 a.toNat)

theorem xor64_assoc (a b c : UInt64) : xor64 (xor64 a b) c = xor64 a (xor64 b c) :=
  u64_ext (xorN_assoc 64 a.toNat b.toNat c.toNat)

theorem xor64_comm (a b : UInt64) : xor64 a b = xor64 b a :=
  u64_ext (xorN_comm 64 a.toNat b.toNat)

theorem xor64_zero_left (a : UInt64) : xor64 0 a = a :=
  u64_ext (xorN_zero_left 64 a.toNat a.toBitVec.isLt)

theorem xor64_zero_right (a : UInt64) : xor64 a 0 = a :=
  (xor64_comm a 0).trans (xor64_zero_left a)

/-! ## Part A.4 -- the C loop versus chunks, trees and the GPU thread schedule (generic) -/

section Fold
variable {α : Type} (op : α → α → α) (e : α)

/-- The sequential C loop `acc = e; for (i ...) acc = op(acc, x[i]);`. -/
def foldOp (l : List α) : α := l.foldl op e

/-- Concatenation of a list of chunks. -/
def joinL : List (List α) → List α
  | [] => []
  | x :: xs => x ++ joinL xs

/-- Split into chunks of `k` words (at most `fuel` chunks, the rest is the last chunk). -/
def chunks (k : Nat) : Nat → List α → List (List α)
  | 0, l => [l]
  | f + 1, l => l.take k :: chunks k f (l.drop k)

/-- A binary reduction tree: a leaf runs the loop, a node splits its words at an arbitrary index. -/
inductive Shape where
  | leaf : Shape
  | node : Nat → Shape → Shape → Shape

def evalShape : Shape → List α → α
  | .leaf, l => foldOp op e l
  | .node s L R, l => op (evalShape L (l.take s)) (evalShape R (l.drop s))

/-- One word goes to the first thread accumulator, which then moves to the back: word `i` lands in thread
    `i mod T` when there are `T` accumulators. -/
def dealStep : List α → α → List α
  | [], x => [x]
  | a :: as, x => as ++ [op a x]

/-- GPU schedule: every thread accumulates its words (strided by the threadgroup size). -/
def deal (accs : List α) (l : List α) : List α := l.foldl (dealStep op) accs

/-- GPU digest: `T` thread accumulators that start at the unit, then ANY reduction tree over them. -/
def gpuSchedule (T : Nat) (sh : Shape) (l : List α) : α :=
  evalShape op e sh (deal op (List.replicate T e) l)

theorem foldl_app (l1 l2 : List α) : ∀ a, (l1 ++ l2).foldl op a = l2.foldl op (l1.foldl op a) := by
  induction l1 with
  | nil => intro a; rfl
  | cons x xs ih => intro a; exact ih (op a x)

theorem append_nil' (l : List α) : l ++ [] = l := by
  induction l with
  | nil => rfl
  | cons x xs ih => exact congrArg (x :: ·) ih

theorem fold_shift (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a) (l : List α) : ∀ a, l.foldl op a = op a (foldOp op e l) := by
  induction l with
  | nil => intro a; exact (hR a).symm
  | cons x xs ih =>
    intro a
    show xs.foldl op (op a x) = op a (xs.foldl op (op e x))
    rw [ih (op a x), ih (op e x), hL x, hA]

theorem fold_nil : foldOp op e [] = e := rfl

theorem fold_cons2 (x y : α) (l : List α) : foldOp op e (x :: y :: l) = l.foldl op (op (op e x) y) := rfl

theorem fold_single (hL : ∀ a, op e a = a) (x : α) : foldOp op e [x] = x := hL x

theorem fold_append (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a)
    (l1 l2 : List α) : foldOp op e (l1 ++ l2) = op (foldOp op e l1) (foldOp op e l2) := by
  show (l1 ++ l2).foldl op e = _
  rw [foldl_app op l1 l2 e]
  exact fold_shift op e hA hL hR l2 _

theorem fold_join (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a)
    (ls : List (List α)) : foldOp op e (joinL ls) = foldOp op e (ls.map (foldOp op e)) := by
  induction ls with
  | nil => rfl
  | cons x xs ih =>
    show foldOp op e (x ++ joinL xs) = (xs.map (foldOp op e)).foldl op (op e (foldOp op e x))
    rw [fold_append op e hA hL hR, ih, fold_shift op e hA hL hR _ (op e (foldOp op e x)), hL]

theorem join_chunks (k : Nat) (f : Nat) : ∀ l : List α, joinL (chunks k f l) = l := by
  induction f with
  | zero => intro l; exact append_nil' l
  | succ f ih =>
    intro l
    show l.take k ++ joinL (chunks k f (l.drop k)) = l
    rw [ih]
    exact List.take_append_drop k l

/-- Chunk / threadgroup invariance: any chunk size `k`, any number of chunks. -/
theorem fold_chunks (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a) (k f : Nat) (l : List α) :
    foldOp op e ((chunks k f l).map (foldOp op e)) = foldOp op e l := by
  rw [← fold_join op e hA hL hR, join_chunks]

/-- Tree invariance: every binary tree with every split point gives the result of the loop. -/
theorem fold_shape (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a)
    (sh : Shape) : ∀ l : List α, evalShape op e sh l = foldOp op e l := by
  induction sh with
  | leaf => intro l; rfl
  | node s L R ihL ihR =>
    intro l
    show op (evalShape op e L (l.take s)) (evalShape op e R (l.drop s)) = foldOp op e l
    rw [ihL, ihR, ← fold_append op e hA hL hR, List.take_append_drop]

theorem fold_replicate (hL : ∀ a, op e a = a) (T : Nat) : foldOp op e (List.replicate T e) = e := by
  induction T with
  | zero => rfl
  | succ T ih =>
    show (List.replicate T e).foldl op (op e e) = e
    rw [hL]
    exact ih

theorem fold_dealStep (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a) (hC : ∀ a b, op a b = op b a)
    (accs : List α) (x : α) :
    foldOp op e (dealStep op accs x) = op (foldOp op e accs) x := by
  cases accs with
  | nil => rfl
  | cons a as =>
    show foldOp op e (as ++ [op a x]) = op (as.foldl op (op e a)) x
    rw [fold_append op e hA hL hR, fold_single op e hL, fold_shift op e hA hL hR as (op e a), hL,
      ← hA, hC (foldOp op e as) a]

theorem fold_deal (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a) (hC : ∀ a b, op a b = op b a)
    (l : List α) : ∀ accs, foldOp op e (deal op accs l) = op (foldOp op e accs) (foldOp op e l) := by
  induction l with
  | nil => intro accs; exact (hR _).symm
  | cons x xs ih =>
    intro accs
    show foldOp op e (deal op (dealStep op accs x) xs) = op (foldOp op e accs) (xs.foldl op (op e x))
    rw [ih, fold_dealStep op e hA hL hR hC, fold_shift op e hA hL hR xs (op e x), hL, hA]

/-- The GPU schedule (any threadgroup size `T`, any reduction tree) equals the sequential C loop. -/
theorem gpu_schedule_eq_loop (hA : ∀ a b c, op (op a b) c = op a (op b c)) (hL : ∀ a, op e a = a) (hR : ∀ a, op a e = a) (hC : ∀ a b, op a b = op b a)
    (T : Nat) (sh : Shape) (l : List α) :
    gpuSchedule op e T sh l = foldOp op e l := by
  show evalShape op e sh _ = _
  rw [fold_shape op e hA hL hR, fold_deal op e hA hL hR hC, fold_replicate op e hL, hL]

end Fold

/-! ## Part A.5 -- the code-faithful KV page hash of `c_ref/kv_replay_cpu.c` -/

def PRIME1 : UInt32 := 0x9E3779B1
def PRIME2 : UInt32 := 0x85EBCA77
def PRIME3 : UInt32 := 0xC2B2AE3D
def PRIME4 : UInt32 := 0x27D4EB2F
def PRIME5 : UInt32 := 0x165667B1

/-- The C `x >> s` on `uint32_t`. -/
def shr32 (x : UInt32) (s : Nat) : UInt32 := UInt32.ofNat (x.toNat / 2 ^ s)

/-- `kv_aval`: the xxHash32 final mix. -/
def aval (h0 : UInt32) : UInt32 :=
  let h1 := xor32 h0 (shr32 h0 15)
  let h2 := h1 * PRIME2
  let h3 := xor32 h2 (shr32 h2 13)
  let h4 := h3 * PRIME3
  xor32 h4 (shr32 h4 16)

/-- `kv_rotl17`: `(x << 17) | (x >> 15)`. The two parts have disjoint bits, so `|` is `+` here. -/
def rotl17 (x : UInt32) : UInt32 := x * 131072 + shr32 x 15

def seedLoop : UInt32 → List UInt32 → UInt32
  | h, [] => h
  | h, m :: ms => seedLoop (rotl17 (h + m * PRIME3) * PRIME4) ms

/-- `kv_seed_u32(meta_words, pass)`. -/
def kvSeed (metaWords : List UInt32) (pass : UInt32) : UInt32 :=
  aval (seedLoop (PRIME5 + pass * PRIME1 + 28) metaWords)

/-- Salted term of word `w` at position `i`: `kv_aval(w ^ (i * K + s))`. -/
def term (K s : UInt32) (i : Nat) (w : UInt32) : UInt32 := aval (xor32 w (UInt32.ofNat i * K + s))

def terms (K s : UInt32) : Nat → List UInt32 → List UInt32
  | _, [] => []
  | i, w :: ws => term K s i w :: terms K s (i + 1) ws

/-- One 32-bit lane of the digest, as in `kv_hash_words`: XOR over all terms, then `kv_aval(acc ^ s)`. -/
def laneDigest (K s : UInt32) (words : List UInt32) : UInt32 := aval (xor32 (foldOp xor32 0 (terms K s 0 words)) s)

/-- The same lane on the GPU: threadgroup size `T`, any reduction tree. -/
def laneDigestGpu (T : Nat) (sh : Shape) (K s : UInt32) (words : List UInt32) : UInt32 :=
  aval (xor32 (gpuSchedule xor32 0 T sh (terms K s 0 words)) s)

/-- `kv_page_hash_u32_cpu(words, n, layer, head, page, kv_tag, dtype_tag)` for pages below 2^32 words. -/
def pageHash (meta5 words : List UInt32) : UInt32 × UInt32 :=
  (laneDigest PRIME1 (kvSeed (meta5 ++ [UInt32.ofNat words.length, 0]) 0) words,
   laneDigest PRIME2 (kvSeed (meta5 ++ [UInt32.ofNat words.length, 0]) 1) words)

/-- GPU == C99 for one lane: every threadgroup size and every reduction tree give the digest of the C loop. -/
theorem kv_lane_gpu_eq_cpu (T : Nat) (sh : Shape) (K s : UInt32) (words : List UInt32) :
    laneDigestGpu T sh K s words = laneDigest K s words := by
  show aval (xor32 (gpuSchedule xor32 0 T sh _) s) = _
  rw [gpu_schedule_eq_loop xor32 0 xor32_assoc xor32_zero_left xor32_zero_right xor32_comm]
  rfl

/-- Threadgroup-size invariance: e.g. 32 versus 512 threads, with different reduction trees. -/
theorem kv_lane_tg_invariant (T1 T2 : Nat) (sh1 sh2 : Shape) (K s : UInt32) (words : List UInt32) :
    laneDigestGpu T1 sh1 K s words = laneDigestGpu T2 sh2 K s words :=
  (kv_lane_gpu_eq_cpu T1 sh1 K s words).trans (kv_lane_gpu_eq_cpu T2 sh2 K s words).symm

/-- Multi-block pass: per-block XOR partials of any block size, combined in order, equal the C loop. -/
theorem kv_blocks_eq_loop (k f : Nat) (xs : List UInt32) :
    foldOp xor32 0 ((chunks k f xs).map (foldOp xor32 0)) = foldOp xor32 0 xs :=
  fold_chunks xor32 0 xor32_assoc xor32_zero_left xor32_zero_right k f xs

/-- The same invariance for a 64-bit XOR lane (for example both 32-bit lanes packed into one word). -/
theorem kv_lane64_gpu_eq_cpu (T : Nat) (sh : Shape) (xs : List UInt64) :
    gpuSchedule xor64 0 T sh xs = foldOp xor64 0 xs :=
  gpu_schedule_eq_loop xor64 0 xor64_assoc xor64_zero_left xor64_zero_right xor64_comm T sh xs

/-- Without the position salt (`K = 0`) the digest cannot see a swap of two words: the salt is necessary. -/
theorem unsalted_swap_blind (s a b : UInt32) (ws : List UInt32) :
    foldOp xor32 0 (term 0 s 0 a :: term 0 s 1 b :: ws.map (term 0 s 2)) =
      foldOp xor32 0 (term 0 s 0 b :: term 0 s 1 a :: ws.map (term 0 s 2)) := by
  have h1 : UInt32.ofNat 1 * 0 = UInt32.ofNat 0 * 0 := by decide +kernel
  have hpos : ∀ w, term 0 s 1 w = term 0 s 0 w := fun w => congrArg (fun k => aval (xor32 w (k + s))) h1
  rw [fold_cons2, fold_cons2, hpos b, hpos a, xor32_zero_left, xor32_zero_left, xor32_comm (term 0 s 0 a)]

/-- Pinned C vectors: `kv_avalanche_u32` of the compiled C library. -/
theorem c_vector_aval : aval 0 = 0 ∧ aval 1 = 0x606D18A8 ∧ aval 0x12345678 = 0x7979F230 ∧
    aval 0xDEADBEEF = 0xA488A732 := by decide +kernel

/-- Pinned C vectors: `kv_seed_u32({1, 2, 3, 0, 1, 4, 0}, pass)`. -/
theorem c_vector_seed : kvSeed [1, 2, 3, 0, 1, 4, 0] 0 = 0xEE28D7CC ∧
    kvSeed [1, 2, 3, 0, 1, 4, 0] 1 = 0xD79ADB30 := by decide +kernel

/-- Pinned C vector: `kv_page_hash_u32_cpu` of 4 words (1.0, 2.0, -1.0, smallest subnormal), meta (1, 2, 3, 0, 1). -/
theorem c_vector_page : pageHash [1, 2, 3, 0, 1] [0x3F800000, 0x40000000, 0xBF800000, 0x00000001] =
    (0xAD086F2E, 0xDC9E13DB) := by decide +kernel

/-- Position-salt sensitivity: swapping the first two (different) words changes both halves (C value pinned). -/
theorem c_vector_swap_changes_hash :
    pageHash [1, 2, 3, 0, 1] [0x40000000, 0x3F800000, 0xBF800000, 0x00000001] = (0xF5A4619C, 0x7D60C736) ∧
    pageHash [1, 2, 3, 0, 1] [0x40000000, 0x3F800000, 0xBF800000, 0x00000001] ≠
      pageHash [1, 2, 3, 0, 1] [0x3F800000, 0x40000000, 0xBF800000, 0x00000001] := by decide +kernel

/-- 1-bit flip sensitivity: flipping bit 0 of the first word changes both halves (C value pinned). -/
theorem c_vector_bit_flip_changes_hash :
    pageHash [1, 2, 3, 0, 1] [0x3F800001, 0x40000000, 0xBF800000, 0x00000001] = (0xC654367E, 0xD4239614) ∧
    (pageHash [1, 2, 3, 0, 1] [0x3F800001, 0x40000000, 0xBF800000, 0x00000001]).1 ≠
      (pageHash [1, 2, 3, 0, 1] [0x3F800000, 0x40000000, 0xBF800000, 0x00000001]).1 ∧
    (pageHash [1, 2, 3, 0, 1] [0x3F800001, 0x40000000, 0xBF800000, 0x00000001]).2 ≠
      (pageHash [1, 2, 3, 0, 1] [0x3F800000, 0x40000000, 0xBF800000, 0x00000001]).2 := by decide +kernel

/-! ## Part A.6 -- IEEE-754 ULP distance on 32-bit patterns -/

/-- Monotone map of an fp32 bit pattern to an unsigned order: +0.0 and -0.0 both map to 0x80000000,
    positive patterns above it, negative patterns below it (`-x` is `2^32 - x` in `uint32_t`). -/
def float32ToOrdered (x : UInt32) : UInt32 := if x < 0x80000000 then x + 0x80000000 else 0 - x

def natDist (x y : Nat) : Nat := if y ≤ x then x - y else y - x

/-- ULP distance: the distance of the two ordered values. -/
def ulpDist (a b : UInt32) : UInt32 :=
  UInt32.ofNat (natDist (float32ToOrdered a).toNat (float32ToOrdered b).toNat)

/-- The C formula of `kv_block_exact`: different signs `mag a + mag b`, same sign `|mag a - mag b|`. -/
def magBits (x : UInt32) : UInt32 := if x < 0x80000000 then x else x - 0x80000000

def ulpC (a b : UInt32) : UInt32 :=
  if decide (a < 0x80000000) = decide (b < 0x80000000) then
    (if magBits b < magBits a then magBits a - magBits b else magBits b - magBits a)
  else magBits a + magBits b

theorem mod_eq_of_lt' (x N : Nat) (h : x < N) : x % N = x := by
  cases x with
  | zero => rfl
  | succ n =>
    show (if N ≤ n + 1 then Nat.modCore (n + 1) N else n + 1) = n + 1
    exact ite_eq_right (Nat.not_le_of_gt h)

theorem natDist_self (x : Nat) : natDist x x = 0 := by
  show (if x ≤ x then x - x else x - x) = 0
  rw [ite_eq_left (Nat.le_refl x)]
  exact Nat.sub_self x

theorem natDist_comm (x y : Nat) : natDist x y = natDist y x := by
  show (if y ≤ x then x - y else y - x) = (if x ≤ y then y - x else x - y)
  cases Nat.lt_or_ge x y with
  | inl h => rw [ite_eq_right (Nat.not_le_of_gt h), ite_eq_left (Nat.le_of_lt h)]
  | inr h =>
    rw [ite_eq_left h]
    cases Nat.lt_or_ge y x with
    | inl h2 => rw [ite_eq_right (Nat.not_le_of_gt h2)]
    | inr h2 =>
      have hxy : x = y := Nat.le_antisymm h2 h
      subst hxy
      rw [ite_eq_left (Nat.le_refl x)]

theorem natDist_eq_zero (x y : Nat) (h : natDist x y = 0) : x = y := by
  cases Nat.lt_or_ge x y with
  | inl hl =>
    have h' : y - x = 0 := (ite_eq_right (Nat.not_le_of_gt hl)).symm.trans h
    exact absurd (Nat.lt_of_lt_of_le hl (Nat.le_of_sub_eq_zero h')) (Nat.lt_irrefl x)
  | inr hg =>
    have h' : x - y = 0 := (ite_eq_left hg).symm.trans h
    exact Nat.le_antisymm (Nat.le_of_sub_eq_zero h') hg

theorem natDist_le (x y P : Nat) (hx : x < P) (hy : y < P) : natDist x y < P := by
  show (if y ≤ x then x - y else y - x) < P
  cases Nat.lt_or_ge x y with
  | inl h => rw [ite_eq_right (Nat.not_le_of_gt h)]; exact Nat.lt_of_le_of_lt (Nat.sub_le y x) hy
  | inr h => rw [ite_eq_left h]; exact Nat.lt_of_le_of_lt (Nat.sub_le x y) hx

theorem ulpDist_self (a : UInt32) : ulpDist a a = 0 := by
  show UInt32.ofNat (natDist _ _) = 0
  rw [natDist_self]
  rfl

theorem ulpDist_comm (a b : UInt32) : ulpDist a b = ulpDist b a := by
  show UInt32.ofNat (natDist _ _) = UInt32.ofNat (natDist _ _)
  rw [natDist_comm]

/-- Distance 0 exactly when the two patterns have the same canonical order value (bit equality, or +-0). -/
theorem ulpDist_eq_zero_iff (a b : UInt32) : ulpDist a b = 0 ↔ float32ToOrdered a = float32ToOrdered b := by
  constructor
  · intro h
    have h1 : natDist (float32ToOrdered a).toNat (float32ToOrdered b).toNat % 2 ^ 32 = 0 :=
      congrArg UInt32.toNat h
    have h2 : natDist (float32ToOrdered a).toNat (float32ToOrdered b).toNat % 2 ^ 32 =
        natDist (float32ToOrdered a).toNat (float32ToOrdered b).toNat :=
      mod_eq_of_lt' _ _ (natDist_le _ _ _ (float32ToOrdered a).toBitVec.isLt (float32ToOrdered b).toBitVec.isLt)
    exact u32_ext (natDist_eq_zero _ _ (h2.symm.trans h1))
  · intro h
    show UInt32.ofNat (natDist _ _) = 0
    rw [h, natDist_self]
    rfl

/-- Bit witnesses, each equal to the C formula and to the compiled C library (`kv_ulp_diff_f32`, `max_ulp`):
    +0.0 / -0.0: 0 ULP; 1.0 / next float: 1 ULP; smallest subnormals of both signs: 2 ULP;
    1.0 / -1.0: 0x7F000000 ULP; largest finite / +Inf: 1 ULP; -Inf / +Inf: 0xFF000000 ULP. -/
theorem ulp_witnesses :
    ulpDist 0x00000000 0x80000000 = 0 ∧ ulpC 0x00000000 0x80000000 = 0 ∧
    ulpDist 0x3F800000 0x3F800001 = 1 ∧ ulpC 0x3F800000 0x3F800001 = 1 ∧
    ulpDist 0x00000001 0x80000001 = 2 ∧ ulpC 0x00000001 0x80000001 = 2 ∧
    ulpDist 0x3F800000 0xBF800000 = 2130706432 ∧ ulpC 0x3F800000 0xBF800000 = 2130706432 ∧
    ulpDist 0x7F7FFFFF 0x7F800000 = 1 ∧ ulpC 0x7F7FFFFF 0x7F800000 = 1 ∧
    ulpDist 0xFF800000 0x7F800000 = 4278190080 ∧ ulpC 0xFF800000 0x7F800000 = 4278190080 := by
  decide +kernel

/-- +0.0 and -0.0 have different bits but the same order value. -/
theorem signed_zero_same_order : (0x00000000 : UInt32) ≠ 0x80000000 ∧
    float32ToOrdered 0x00000000 = float32ToOrdered 0x80000000 := by decide +kernel

/-! ## Part B -- MaskGuard: integer logit mask -/

/-- Canonical negative infinity per format. -/
def bf16NegInf : UInt16 := 0xFF80
def fp16NegInf : UInt16 := 0xFC00
def fp32NegInf : UInt32 := 0xFF800000

/-- The mask as pure integer selection: keep the bits, or write the sentinel. -/
def applyMask {β : Type} (negInf w : β) : Bool → β
  | true => w
  | false => negInf

def applyMask16 (negInf w : UInt16) (allowed : Bool) : UInt16 := applyMask negInf w allowed
def applyMask32 (negInf w : UInt32) (allowed : Bool) : UInt32 := applyMask negInf w allowed

/-- One fused kernel for two mask layers (for example grammar and policy). -/
def applyFusedMask {β : Type} (negInf w : β) (a b : Bool) : β := applyMask negInf w (a && b)

/-- The sentinels are exactly sign 1, exponent all ones, mantissa 0, and none is the finite -1e9
    (fp32 0xCE6E6B28, bf16 0xCE6E, fp16 -inf only: -1e9 overflows fp16). -/
theorem neg_inf_bits :
    bf16NegInf.toNat / 128 = 511 ∧ bf16NegInf.toNat % 128 = 0 ∧
    fp16NegInf.toNat / 1024 = 63 ∧ fp16NegInf.toNat % 1024 = 0 ∧
    fp32NegInf.toNat / 8388608 = 511 ∧ fp32NegInf.toNat % 8388608 = 0 ∧
    fp32NegInf ≠ 0xCE6E6B28 ∧ bf16NegInf ≠ 0xCE6E := by decide +kernel

theorem mask16_allowed (negInf w : UInt16) : applyMask16 negInf w true = w := rfl
theorem mask16_blocked (negInf w : UInt16) : applyMask16 negInf w false = negInf := rfl
theorem mask32_allowed (negInf w : UInt32) : applyMask32 negInf w true = w := rfl
theorem mask32_blocked (negInf w : UInt32) : applyMask32 negInf w false = negInf := rfl

/-- Per format: allowed keeps every bit, blocked gives the canonical -inf. -/
theorem mask_formats (w16 : UInt16) (w32 : UInt32) :
    applyMask16 bf16NegInf w16 true = w16 ∧ applyMask16 bf16NegInf w16 false = 0xFF80 ∧
    applyMask16 fp16NegInf w16 true = w16 ∧ applyMask16 fp16NegInf w16 false = 0xFC00 ∧
    applyMask32 fp32NegInf w32 true = w32 ∧ applyMask32 fp32NegInf w32 false = 0xFF800000 :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- `allBelow n p` is true when `p i` holds for every `i < n` (a plain recursion, no library list function). -/
def allBelow : Nat → (Nat → Bool) → Bool
  | 0, _ => true
  | n + 1, p => p n && allBelow n p

/-- All 127 positive `bf16` subnormals 0x0001 .. 0x007F and their negative twins pass bit-identically. -/
theorem bf16_subnormals_kept :
    allBelow 127 (fun i =>
      decide (applyMask16 bf16NegInf (UInt16.ofNat (i + 1)) true = UInt16.ofNat (i + 1)) &&
      decide (applyMask16 bf16NegInf (UInt16.ofNat (i + 0x8001)) true = UInt16.ofNat (i + 0x8001))) = true := by
  decide +kernel

/-- NaN payloads pass bit-identically, including 0xFF81 (a NaN one bit away from bf16 -inf). -/
theorem nan_payloads_kept :
    applyMask16 bf16NegInf 0x7FC1 true = 0x7FC1 ∧ applyMask16 bf16NegInf 0xFF81 true = 0xFF81 ∧
    applyMask16 fp16NegInf 0x7E01 true = 0x7E01 ∧ applyMask32 fp32NegInf 0x7FC00001 true = 0x7FC00001 ∧
    applyMask32 fp32NegInf 0xFF800001 true = 0xFF800001 ∧ (0xFF81 : UInt16) ≠ bf16NegInf := by decide +kernel

/-- A modelled float path with flush-to-zero of `bf16` subnormals (as a value conversion may do). -/
def ftzBf16 (w : UInt16) : UInt16 := if w.toNat % 32768 < 128 then UInt16.ofNat (w.toNat / 32768 * 32768) else w

/-- Counter-example: the flush-to-zero path turns the subnormal 0x0001 into +0.0 and 0x8001 into -0.0; the
    integer selection keeps both. -/
theorem ftz_path_breaks_subnormal :
    applyMask16 bf16NegInf (ftzBf16 0x0001) true = 0x0000 ∧ applyMask16 bf16NegInf 0x0001 true = 0x0001 ∧
    applyMask16 bf16NegInf (ftzBf16 0x8001) true = 0x8000 ∧ applyMask16 bf16NegInf 0x8001 true = 0x8001 := by
  decide +kernel

/-- One fused kernel == two sequential masks, for every logit and every pair of decisions. -/
theorem fused_eq_sequential {β : Type} (negInf w : β) (a b : Bool) :
    applyFusedMask negInf w a b = applyMask negInf (applyMask negInf w a) b := by
  cases a <;> cases b <;> rfl

theorem fused_comm {β : Type} (negInf w : β) (a b : Bool) :
    applyFusedMask negInf w a b = applyFusedMask negInf w b a := by
  cases a <;> cases b <;> rfl

theorem mask_idem {β : Type} (negInf w : β) (a : Bool) :
    applyMask negInf (applyMask negInf w a) a = applyMask negInf w a ∧ applyFusedMask negInf w a a = applyMask negInf w a := by
  cases a <;> exact ⟨rfl, rfl⟩

/-- Row-level mask over a vocabulary row. -/
def maskRow {β : Type} (negInf : β) : List β → List Bool → List β
  | [], _ => []
  | _ :: _, [] => []
  | w :: ws, m :: ms => applyMask negInf w m :: maskRow negInf ws ms

def andRow : List Bool → List Bool → List Bool
  | [], _ => []
  | _ :: _, [] => []
  | a :: as, b :: bs => (a && b) :: andRow as bs

theorem row_fused_eq_sequential {β : Type} (negInf : β) :
    ∀ (ws : List β) (ma mb : List Bool), ws.length = ma.length → ma.length = mb.length →
      maskRow negInf ws (andRow ma mb) = maskRow negInf (maskRow negInf ws ma) mb
  | [], _, _, _, _ => rfl
  | _ :: _, [], _, h, _ => Nat.noConfusion h
  | _ :: _, _ :: _, [], _, h => Nat.noConfusion h
  | w :: ws, a :: ma, b :: mb, h1, h2 => by
    show applyFusedMask negInf w a b :: maskRow negInf ws (andRow ma mb) =
      applyMask negInf (applyMask negInf w a) b :: maskRow negInf (maskRow negInf ws ma) mb
    rw [fused_eq_sequential, row_fused_eq_sequential negInf ws ma mb (Nat.succ.inj h1) (Nat.succ.inj h2)]

/-- Is any token allowed? -/
def anyAllowed : List Bool → Bool
  | [] => false
  | b :: bs => b || anyAllowed bs

/-- One guarded sampling step: refuse (fail closed) when no token is allowed or the shapes disagree. -/
def guardStep {β : Type} (negInf : β) (ws : List β) (mask : List Bool) : Option (List β) :=
  if ws.length = mask.length then (if anyAllowed mask = true then some (maskRow negInf ws mask) else none)
  else none

def nth {β : Type} : List β → Nat → Option β
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: xs, i + 1 => nth xs i

/-- Fail-closed: an empty allow set never yields a row (instead of a row of -inf only). -/
theorem guard_empty_fails_closed {β : Type} (negInf : β) (ws : List β) (mask : List Bool)
    (h : anyAllowed mask = false) : guardStep negInf ws mask = none := by
  show (if ws.length = mask.length then (if anyAllowed mask = true then _ else none) else none) = none
  rw [h]
  cases Nat.decEq ws.length mask.length with
  | isTrue hl => rw [ite_eq_left hl]; rfl
  | isFalse hl => rw [ite_eq_right hl]

theorem maskRow_has_allowed {β : Type} (negInf : β) :
    ∀ (ws : List β) (mask : List Bool), ws.length = mask.length → anyAllowed mask = true →
      ∃ i w, nth mask i = some true ∧ nth ws i = some w ∧ nth (maskRow negInf ws mask) i = some w
  | [], [], _, h => Bool.noConfusion h
  | [], _ :: _, h, _ => Nat.noConfusion h
  | _ :: _, [], h, _ => Nat.noConfusion h
  | w :: _, true :: _, _, _ => ⟨0, w, rfl, rfl, rfl⟩
  | _ :: ws, false :: ms, hl, ha =>
    match maskRow_has_allowed negInf ws ms (Nat.succ.inj hl) ha with
    | ⟨i, w, h1, h2, h3⟩ => ⟨i + 1, w, h1, h2, h3⟩

/-- Whenever the guard returns a row, some token is allowed and its logit bits are unchanged. -/
theorem guard_some_has_allowed {β : Type} (negInf : β) (ws : List β) (mask : List Bool) (out : List β)
    (h : guardStep negInf ws mask = some out) :
    ∃ i w, nth mask i = some true ∧ nth ws i = some w ∧ nth out i = some w := by
  cases Nat.decEq ws.length mask.length with
  | isFalse hl =>
    have h' : guardStep negInf ws mask = none := ite_eq_right hl
    exact Bool.noConfusion (congrArg Option.isSome (h'.symm.trans h))
  | isTrue hl =>
    cases ha : anyAllowed mask with
    | false =>
      exact Bool.noConfusion (congrArg Option.isSome ((guard_empty_fails_closed negInf ws mask ha).symm.trans h))
    | true =>
      have h' : guardStep negInf ws mask = some (maskRow negInf ws mask) := by
        show (if ws.length = mask.length then (if anyAllowed mask = true then _ else none) else none) = _
        rw [ite_eq_left hl, ha]
        rfl
      have hout : maskRow negInf ws mask = out := Option.some.inj (h'.symm.trans h)
      subst hout
      exact maskRow_has_allowed negInf ws mask hl ha

/-- Every blocked token of a returned row is exactly the sentinel. -/
theorem maskRow_blocked {β : Type} (negInf : β) :
    ∀ (ws : List β) (mask : List Bool) (i : Nat), i < ws.length → nth mask i = some false →
      nth (maskRow negInf ws mask) i = some negInf
  | [], _, _, h, _ => absurd h (Nat.not_lt_zero _)
  | _ :: _, [], _, _, h => Bool.noConfusion (congrArg Option.isSome h)
  | _ :: _, _ :: _, 0, _, h => by
    have hm := Option.some.inj h
    subst hm
    rfl
  | _ :: ws, _ :: ms, i + 1, hi, h => maskRow_blocked negInf ws ms i (Nat.lt_of_succ_lt_succ hi) h

section Batch
variable {σA σB : Type} (allowA : σA → Nat → Bool) (allowB : σB → Nat → Bool) (negInf : UInt16)

/-- One row of the fused mask kernel: token `t` is decided by `(stateA, stateB, t)` only. -/
def rowMask (sa : σA) (sb : σB) : Nat → List UInt16 → List UInt16
  | _, [] => []
  | t, w :: ws => applyFusedMask negInf w (allowA sa t) (allowB sb t) :: rowMask sa sb (t + 1) ws

/-- A batch of `M` rows (one per sequence) through the same kernel. -/
def batchMask (rows : List (σA × σB × List UInt16)) : List (List UInt16) :=
  rows.map (fun r => rowMask allowA allowB negInf r.1 r.2.1 0 r.2.2)

theorem nth_map {β γ : Type} (f : β → γ) : ∀ (l : List β) (m : Nat), nth (l.map f) m = (nth l m).map f
  | [], _ => rfl
  | _ :: _, 0 => rfl
  | _ :: xs, m + 1 => nth_map f xs m

/-- Batch invariance: row `m` of the batch is the single-row computation on that row's own input. -/
theorem batch_row_eq_single (rows : List (σA × σB × List UInt16)) (m : Nat) :
    nth (batchMask allowA allowB negInf rows) m =
      (nth rows m).map (fun r => rowMask allowA allowB negInf r.1 r.2.1 0 r.2.2) :=
  nth_map _ rows m

/-- The same input at batch position `m` of one batch and `m'` of another gives the same output row. -/
theorem batch_position_invariant (rows rows' : List (σA × σB × List UInt16)) (m m' : Nat)
    (h : nth rows m = nth rows' m') :
    nth (batchMask allowA allowB negInf rows) m = nth (batchMask allowA allowB negInf rows') m' := by
  rw [batch_row_eq_single, batch_row_eq_single, h]

/-- Entry `t` of a row depends only on `(stateA, stateB, t)` and the logit at `t`. -/
theorem row_entry_eq (sa : σA) (sb : σB) :
    ∀ (ws : List UInt16) (t0 t : Nat), nth (rowMask allowA allowB negInf sa sb t0 ws) t =
      (nth ws t).map (fun w => applyFusedMask negInf w (allowA sa (t0 + t)) (allowB sb (t0 + t)))
  | [], _, _ => rfl
  | _ :: _, _, 0 => rfl
  | _ :: ws, t0, t + 1 => by
    show nth (rowMask allowA allowB negInf sa sb (t0 + 1) ws) t = _
    rw [row_entry_eq sa sb ws (t0 + 1) t, Nat.add_right_comm t0 1 t]
    rfl

end Batch

end KVReplayMask

#print axioms KVReplayMask.two_step
#print axioms KVReplayMask.go_div_eq
#print axioms KVReplayMask.go_mod_eq
#print axioms KVReplayMask.div_two_eq
#print axioms KVReplayMask.lowBit_eq
#print axioms KVReplayMask.decompose
#print axioms KVReplayMask.double_lt
#print axioms KVReplayMask.half_lt
#print axioms KVReplayMask.xorN_lt
#print axioms KVReplayMask.xorN_half
#print axioms KVReplayMask.xorN_low
#print axioms KVReplayMask.xorN_assoc
#print axioms KVReplayMask.xorN_comm
#print axioms KVReplayMask.xorN_self
#print axioms KVReplayMask.xorN_zero_left
#print axioms KVReplayMask.u32_ext
#print axioms KVReplayMask.u64_ext
#print axioms KVReplayMask.xor32_assoc
#print axioms KVReplayMask.xor32_comm
#print axioms KVReplayMask.xor32_zero_left
#print axioms KVReplayMask.xor32_zero_right
#print axioms KVReplayMask.xor32_self
#print axioms KVReplayMask.xor64_assoc
#print axioms KVReplayMask.xor64_comm
#print axioms KVReplayMask.xor64_zero_left
#print axioms KVReplayMask.xor64_zero_right
#print axioms KVReplayMask.foldl_app
#print axioms KVReplayMask.append_nil'
#print axioms KVReplayMask.fold_shift
#print axioms KVReplayMask.fold_nil
#print axioms KVReplayMask.fold_cons2
#print axioms KVReplayMask.fold_single
#print axioms KVReplayMask.fold_append
#print axioms KVReplayMask.fold_join
#print axioms KVReplayMask.join_chunks
#print axioms KVReplayMask.fold_chunks
#print axioms KVReplayMask.fold_shape
#print axioms KVReplayMask.fold_replicate
#print axioms KVReplayMask.fold_dealStep
#print axioms KVReplayMask.fold_deal
#print axioms KVReplayMask.gpu_schedule_eq_loop
#print axioms KVReplayMask.kv_lane_gpu_eq_cpu
#print axioms KVReplayMask.kv_lane_tg_invariant
#print axioms KVReplayMask.kv_blocks_eq_loop
#print axioms KVReplayMask.kv_lane64_gpu_eq_cpu
#print axioms KVReplayMask.unsalted_swap_blind
#print axioms KVReplayMask.c_vector_aval
#print axioms KVReplayMask.c_vector_seed
#print axioms KVReplayMask.c_vector_page
#print axioms KVReplayMask.c_vector_swap_changes_hash
#print axioms KVReplayMask.c_vector_bit_flip_changes_hash
#print axioms KVReplayMask.mod_eq_of_lt'
#print axioms KVReplayMask.natDist_self
#print axioms KVReplayMask.natDist_comm
#print axioms KVReplayMask.natDist_eq_zero
#print axioms KVReplayMask.natDist_le
#print axioms KVReplayMask.ulpDist_self
#print axioms KVReplayMask.ulpDist_comm
#print axioms KVReplayMask.ulpDist_eq_zero_iff
#print axioms KVReplayMask.ulp_witnesses
#print axioms KVReplayMask.signed_zero_same_order
#print axioms KVReplayMask.neg_inf_bits
#print axioms KVReplayMask.mask16_allowed
#print axioms KVReplayMask.mask16_blocked
#print axioms KVReplayMask.mask32_allowed
#print axioms KVReplayMask.mask32_blocked
#print axioms KVReplayMask.mask_formats
#print axioms KVReplayMask.bf16_subnormals_kept
#print axioms KVReplayMask.nan_payloads_kept
#print axioms KVReplayMask.ftz_path_breaks_subnormal
#print axioms KVReplayMask.fused_eq_sequential
#print axioms KVReplayMask.fused_comm
#print axioms KVReplayMask.mask_idem
#print axioms KVReplayMask.row_fused_eq_sequential
#print axioms KVReplayMask.guard_empty_fails_closed
#print axioms KVReplayMask.maskRow_has_allowed
#print axioms KVReplayMask.guard_some_has_allowed
#print axioms KVReplayMask.maskRow_blocked
#print axioms KVReplayMask.nth_map
#print axioms KVReplayMask.batch_row_eq_single
#print axioms KVReplayMask.batch_position_invariant
#print axioms KVReplayMask.row_entry_eq
