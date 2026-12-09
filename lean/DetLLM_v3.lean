/-
  DetLLM_v3.lean (ZeroULP) -- machine-checked schedule invariance of the DetLayer reduction schedules (v1 to v3)

  v3 = every theorem of the earlier `DetLLM_v2.lean`, renamed to clean English, PLUS three additions that close
  the two medium findings of the independent audit of v2 and anchor the NAX kernels of DetLayer v3:

    * P1  `moe_chunk32_TP2_eq_TP1_Float32`
          Code-faithful two-stage MoE reduction: every thread reduces 32 consecutive elements sequentially
          (ANY leaf function `List ε -> Float32` over an arbitrary element type `ε`, so an element may carry its
          activation, its quantised weight and the scale and bias of its block: an FMA chain plus affine
          dequantisation is covered), 64 thread leaves per Mac form a balanced binary tree of depth 6, one AllSum
          adds the two Macs, and the result equals the depth-7 tree over 128 thread leaves that a single Mac
          (TP=1) computes.
    * P2  `full_layer_vec_TP2_eq_TP1_Float32`
          A real vector layer over `List Float32`: AllSum #1 (o_proj), an arbitrary cross-coordinate middle
          function (RMSNorm, router, projections), the code-faithful MoE-F split, AllSum #2, an arbitrary
          cross-coordinate post function. Both ranks return exactly the vector that TP=1 returns.
    * NAX `nax_two_half_chain_TP2_eq_TP1_Float32`
          Two sequential K/2 NAX chains plus one `Float32` addition (TP=1, `split_k_half=True`) equal rank 0
          plus rank 1 plus AllSum (TP=2). One single chain over the whole K is provably different.

  * Lean 4 v4.36.0, core library only (`Init`), no Mathlib, no Lake package, no import.
  * Check with:  `lean DetLLM_v3.lean`   (the whole file takes about a second)
  * Every floating point operation is a PARAMETER (an uninterpreted function symbol). Each statement therefore holds
    for EVERY deterministic semantics, in particular for IEEE-754 binary32 with round-to-nearest-even as modelled
    by Lean's own `Float32.Model`, which the `Float32` theorems instantiate without any extra assumption.
  * JACCL AllSum on two nodes adds in a fixed rank order (`out = r0; out += r1`); the model `allSumFixedOrder`
    therefore does not even need commutativity. The model `allSumLocalFirst` (rank r computes `p_r + p_(1-r)`)
    needs only commutativity, which is PROVEN for `Float32` below.
  * Scope: this proves the reduction ORDER of the model. It is no proof about the Metal compiler, the GPU or
    the network stack. See the table "real / model assumption" in the README truth table.
-/
set_option autoImplicit false

namespace ZeroULP

/-! ## Part 0 -- Balanced reduction tree (top-down halving) -/
section Tree
variable {α : Type} (add : α → α → α) (zero : α)

/-- Balanced binary tree over `2^n` leaves. `zero` only fills the empty list. -/
def treeSum : Nat → List α → α
  | 0, xs => xs.headD zero
  | n + 1, xs => add (treeSum n (xs.take (2 ^ n))) (treeSum n (xs.drop (2 ^ n)))

/-- **Core lemma of theorem 1:** the root of a depth-(n+1) tree is `add` of the two depth-n subtrees.
    No associativity, no commutativity and no IEEE property is used. -/
theorem treeSum_append (n : Nat) (l r : List α) (hl : l.length = 2 ^ n) :
    treeSum add zero (n + 1) (l ++ r) = add (treeSum add zero n l) (treeSum add zero n r) := by
  simp only [treeSum, List.take_left' hl, List.drop_left' hl]

/-- **Theorem 1 `TP2_eq_TP1_tree`** (K = 8192 = 2^13, tree depth 13):
    the undivided TP=1 tree is bit-identical to `add (tree_4096 left) (tree_4096 right)`. -/
theorem TP2_eq_TP1_tree (left right : List α) (h : left.length = 4096) :
    treeSum add zero 13 (left ++ right) =
      add (treeSum add zero 12 left) (treeSum add zero 12 right) :=
  treeSum_append add zero 12 left right h

/-- **Theorem 1' (FFN/MoE down projection, F = 4096 = 2048 + 2048, depth 12).** -/
theorem TP2_eq_TP1_tree_F (left right : List α) (h : left.length = 2048) :
    treeSum add zero 12 (left ++ right) =
      add (treeSum add zero 11 left) (treeSum add zero 11 right) :=
  treeSum_append add zero 11 left right h

/-! ### 0.1 Bridge to the Metal source: the stride loop `tree[tid] += tree[tid+stride]` -/

/-- One pass of the Metal loop, seen on the subsequence of active slots (`tid % (2*stride) == 0`):
    neighbouring active values are added pairwise. -/
def pairwise : List α → List α
  | a :: b :: rest => add a b :: pairwise rest
  | xs => xs

/-- The complete stride loop with `n` stages (`stride = 1, 2, 4, ..., 2^(n-1)`). -/
def strideLoop : Nat → List α → List α
  | 0, xs => xs
  | n + 1, xs => strideLoop n (pairwise add xs)

theorem pairwise_append : ∀ (l r : List α), l.length % 2 = 0 →
    pairwise add (l ++ r) = pairwise add l ++ pairwise add r
  | [], r, _ => rfl
  | [_], _, h => by simp at h
  | a :: b :: l, r, h => by
      have hl : l.length % 2 = 0 := by simp at h; omega
      simp only [List.cons_append, pairwise, pairwise_append l r hl]

theorem length_pairwise : ∀ (l : List α) (k : Nat), l.length = 2 * k → (pairwise add l).length = k
  | [], k, h => by simp at h; simp [pairwise]; omega
  | [_], _, h => by simp at h; omega
  | a :: b :: l, k, h => by
      have hl : l.length = 2 * (k - 1) := by simp at h; omega
      have ih := length_pairwise l (k - 1) hl
      simp only [pairwise, List.length_cons, ih]
      simp at h; omega

/-- Bottom-up pairing and top-down halving yield the same expression tree. -/
theorem treeSum_succ_eq_pairwise : ∀ (n : Nat) (xs : List α), xs.length = 2 ^ (n + 1) →
    treeSum add zero (n + 1) xs = treeSum add zero n (pairwise add xs)
  | 0, [a, b], _ => rfl
  | 0, [], h => by simp at h
  | 0, [_], h => by simp at h
  | 0, _ :: _ :: _ :: _, h => by simp at h
  | n + 1, xs, h => by
      have hp : 2 ^ (n + 1 + 1) = 2 ^ (n + 1) * 2 := Nat.pow_succ 2 (n + 1)
      have hq : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ 2 n
      rw [hp] at h
      have hl : (xs.take (2 ^ (n + 1))).length = 2 ^ (n + 1) := by
        simp [List.length_take]; omega
      have hr : (xs.drop (2 ^ (n + 1))).length = 2 ^ (n + 1) := by
        simp [List.length_drop]; omega
      have hev : (xs.take (2 ^ (n + 1))).length % 2 = 0 := by rw [hl, hq]; omega
      have hpl : (pairwise add (xs.take (2 ^ (n + 1)))).length = 2 ^ n :=
        length_pairwise add _ _ (by rw [hl, hq]; omega)
      have ihl := treeSum_succ_eq_pairwise n (xs.take (2 ^ (n + 1))) hl
      have ihr := treeSum_succ_eq_pairwise n (xs.drop (2 ^ (n + 1))) hr
      have hlhs : treeSum add zero (n + 1 + 1) xs =
          add (treeSum add zero (n + 1) (xs.take (2 ^ (n + 1))))
            (treeSum add zero (n + 1) (xs.drop (2 ^ (n + 1)))) := rfl
      have hpx : pairwise add xs =
          pairwise add (xs.take (2 ^ (n + 1))) ++ pairwise add (xs.drop (2 ^ (n + 1))) := by
        conv => lhs; rw [← List.take_append_drop (2 ^ (n + 1)) xs]
        exact pairwise_append add _ _ hev
      rw [hlhs, ihl, ihr, hpx, treeSum_append add zero n _ _ hpl]

/-- **Refinement lemma A1:** the Metal stride loop over `P_LEAVES = 2^n` leaves leaves exactly the
    balanced tree `treeSum n` in `tree[0]`. -/
theorem strideLoop_eq_treeSum : ∀ (n : Nat) (xs : List α), xs.length = 2 ^ n →
    strideLoop add n xs = [treeSum add zero n xs]
  | 0, [a], _ => rfl
  | 0, [], h => by simp at h
  | 0, _ :: _ :: _, h => by simp at h
  | n + 1, xs, h => by
      have hq : 2 ^ (n + 1) = 2 ^ n * 2 := Nat.pow_succ 2 n
      have hlen : (pairwise add xs).length = 2 ^ n := length_pairwise add _ _ (by rw [h, hq]; omega)
      simp only [strideLoop]
      rw [strideLoop_eq_treeSum n _ hlen, treeSum_succ_eq_pairwise add zero n xs h]

end Tree

/-! ## Part 1 -- Theorem 1 at kernel level: K tree with half padding and the dense cross-SIMD tree -/
section Kernel
variable {α β : Type} (add : α → α → α) (zero : α)

/-- Padding of one half to `p` leaves with the fill value (`leaf = 0.0f` in the kernel). -/
def padLeaves (p : Nat) (xs : List α) : List α := xs ++ List.replicate (p - xs.length) zero

theorem length_padLeaves (p : Nat) (xs : List α) (h : xs.length ≤ p) :
    (padLeaves zero p xs).length = p := by
  simp [padLeaves]; omega

/-- K tree `is_full_k = 1` (TP=1): both halves padded separately to `P_half = 2^k` leaves. -/
def kTreeTP1 (k : Nat) (h0 h1 : List α) : α :=
  treeSum add zero (k + 1) (padLeaves zero (2 ^ k) h0 ++ padLeaves zero (2 ^ k) h1)

/-- K tree of one rank (`is_full_k = 0`, `p_rank = next_pow2(n_b_half) = P_half`). -/
def kTreeRank (k : Nat) (hr : List α) : α := treeSum add zero k (padLeaves zero (2 ^ k) hr)

/-- Two-rank result of a collective. -/
structure RankPair (γ : Type) where
  rank0 : γ
  rank1 : γ

/-- AllSum in fixed rank order: both ranks compute `p0 + p1`. -/
def allSumFixedOrder (p0 p1 : α) : RankPair α := ⟨add p0 p1, add p0 p1⟩
/-- AllSum "local first": rank r computes `p_r + p_(1-r)`. -/
def allSumLocalFirst (p0 p1 : α) : RankPair α := ⟨add p0 p1, add p1 p0⟩

theorem kTree_TP2_eq_TP1 (k : Nat) (h0 h1 : List α) (hl : h0.length ≤ 2 ^ k) :
    add (kTreeRank add zero k h0) (kTreeRank add zero k h1) = kTreeTP1 add zero k h0 h1 := by
  unfold kTreeTP1 kTreeRank
  rw [treeSum_append add zero k _ _ (length_padLeaves zero _ _ hl)]

/-- **Theorem 1 (both ranks, fixed rank order):** no assumption about `add`. -/
theorem kTree_TP2_both_ranks_fixedOrder (k : Nat) (h0 h1 : List α) (hl : h0.length ≤ 2 ^ k) :
    let e := allSumFixedOrder add (kTreeRank add zero k h0) (kTreeRank add zero k h1)
    e.rank0 = kTreeTP1 add zero k h0 h1 ∧ e.rank1 = kTreeTP1 add zero k h0 h1 :=
  ⟨kTree_TP2_eq_TP1 add zero k h0 h1 hl, kTree_TP2_eq_TP1 add zero k h0 h1 hl⟩

/-- **Theorem 1 (both ranks, local first):** needs only commutativity of `add`
    (PROVEN, not assumed, for `Float32` in part 7). -/
theorem kTree_TP2_both_ranks_localFirst (hcomm : ∀ a b : α, add a b = add b a)
    (k : Nat) (h0 h1 : List α) (hl : h0.length ≤ 2 ^ k) :
    let e := allSumLocalFirst add (kTreeRank add zero k h0) (kTreeRank add zero k h1)
    e.rank0 = kTreeTP1 add zero k h0 h1 ∧ e.rank1 = kTreeTP1 add zero k h0 h1 := by
  refine ⟨kTree_TP2_eq_TP1 add zero k h0 h1 hl, ?_⟩
  show add (kTreeRank add zero k h1) (kTreeRank add zero k h0) = _
  rw [hcomm]; exact kTree_TP2_eq_TP1 add zero k h0 h1 hl

/-- Dense row (DetTree-Dense v1/v2/v3): cross-SIMD tree over `2^g` SIMD group values.
    `simdValue` (32-element FMA chain per lane + 5-stage xor butterfly) stays uninterpreted. -/
def denseRow (simdValue : β → α) (g : Nat) (groups : List β) : α :=
  treeSum add zero g (groups.map simdValue)

theorem denseRow_split (simdValue : β → α) (g : Nat) (lo hi : List β) (hlo : lo.length = 2 ^ g) :
    denseRow add zero simdValue (g + 1) (lo ++ hi) =
      add (denseRow add zero simdValue g lo) (denseRow add zero simdValue g hi) := by
  unfold denseRow
  rw [List.map_append]
  exact treeSum_append add zero g _ _ (by simp [hlo])

/-- The literal Metal expression at `NSIMD = 8` (K = 8192) is `treeSum 3`, by `rfl`. -/
theorem metal_nsimd8_is_tree (p0 p1 p2 p3 p4 p5 p6 p7 : α) :
    add (add (add p0 p1) (add p2 p3)) (add (add p4 p5) (add p6 p7)) =
      treeSum add zero 3 [p0, p1, p2, p3, p4, p5, p6, p7] := rfl

/-- The literal Metal expression at `NSIMD = 4` (K = 4096 per rank) is `treeSum 2`, by `rfl`. -/
theorem metal_nsimd4_is_tree (p0 p1 p2 p3 : α) :
    add (add p0 p1) (add p2 p3) = treeSum add zero 2 [p0, p1, p2, p3] := rfl

/-- `o_proj` at TP=2: rank r computes K = 4096 (NSIMD = 4), then AllSum. Rank 0 and rank 1 both
    return bit-identically the TP=1 value with K = 8192 (NSIMD = 8). -/
theorem oproj_TP2_eq_TP1 (hcomm : ∀ a b : α, add a b = add b a) (simdValue : β → α)
    (g0 g1 : List β) (h0 : g0.length = 4) :
    let e := allSumLocalFirst add (denseRow add zero simdValue 2 g0) (denseRow add zero simdValue 2 g1)
    e.rank0 = denseRow add zero simdValue 3 (g0 ++ g1) ∧
      e.rank1 = denseRow add zero simdValue 3 (g0 ++ g1) := by
  have hs := denseRow_split add zero simdValue 2 g0 g1 h0
  refine ⟨hs.symm, ?_⟩
  show add (denseRow add zero simdValue 2 g1) (denseRow add zero simdValue 2 g0) = _
  rw [hcomm, hs]

end Kernel

/-! ## Part 2 -- Theorem 2: batch invariance of DetTree-SDPA v2 (N_SPLITS = 16) -/
section SDPA
variable {Q R S O : Type} (nullRow : R) (start : S)
  (tileStep : Q → Nat → Nat → List R → S → S)  -- (q, pos_q, tile, 32 rows, state)
  (finish : List S → O)                          -- pass 2: fixed 16-leaf tree + division

/-- Fixed split count -- NOT a function of M. -/
def NSPLITS : Nat := 16
/-- `n_tiles = (pos_q + 32) / 32` in the kernel. -/
def nTiles (posq : Nat) : Nat := posq / 32 + 1
/-- `tps = (n_tiles + 15) / 16` -- depends on `pos_q` only. -/
def tilesPerSplit (posq : Nat) : Nat := (nTiles posq + 15) / 16

/-- Causally masked cache view (`ki <= pos_q ? cache[ki] : 0`). -/
def masked (posq : Nat) (kv : Nat → R) (i : Nat) : R := if i ≤ posq then kv i else nullRow

/-- The 32 cache rows of one tile from an (already masked) view. -/
def tileRows (tile : Nat) (view : Nat → R) : List R :=
  (List.range 32).map (fun j => view (tile * 32 + j))

/-- Tiles of split `sp`: `[sp*tps, min(n_tiles, sp*tps + tps))`. -/
def splitTiles (posq sp : Nat) : List Nat :=
  ((List.range (tilesPerSplit posq)).map (fun i => sp * tilesPerSplit posq + i)).filter
    (fun tile => decide (tile < nTiles posq))

/-- Pass 1 of one split: online-softmax fold in fixed tile order. -/
def pass1 (q : Q) (posq : Nat) (view : Nat → R) (sp : Nat) : S :=
  (splitTiles posq sp).foldl (fun s tile => tileStep q posq tile (tileRows tile view) s) start

/-- One token: all 16 splits, then pass 2. -/
def sdpaToken (q : Q) (posq : Nat) (kv : Nat → R) : O :=
  finish ((List.range NSPLITS).map (pass1 start tileStep q posq (masked nullRow posq kv)))

/-- Grid `(sp, t, kv_h)` with batch length `M`: token `t` sees `pos_q = L_prefix + t`.
    `M` is only read for the bounds check `t >= M -> return`. -/
def sdpaBatch (M : Nat) (qs : Nat → Q) (lPrefix : Nat) (kv : Nat → R) (t : Nat) : Option O :=
  if t < M then some (sdpaToken nullRow start tileStep finish (qs t) (lPrefix + t) kv) else none

theorem masked_congr (posq : Nat) (kv₁ kv₂ : Nat → R) (h : ∀ i, i ≤ posq → kv₁ i = kv₂ i) :
    masked nullRow posq kv₁ = masked nullRow posq kv₂ := by
  funext i
  unfold masked
  split
  · exact h i ‹_›
  · rfl

theorem sdpaToken_congr (q : Q) (posq : Nat) (kv₁ kv₂ : Nat → R) (h : ∀ i, i ≤ posq → kv₁ i = kv₂ i) :
    sdpaToken nullRow start tileStep finish q posq kv₁ =
      sdpaToken nullRow start tileStep finish q posq kv₂ := by
  unfold sdpaToken
  rw [masked_congr nullRow posq kv₁ kv₂ h]

/-- **Theorem 2 `Batch_Invariance_SDPA_S16`:** For every `M` and every token `t < M` the batch call returns
    bit-identically what the sequential `M = 1` call with prefix `L + t` returns, provided the rollout cache
    agrees with the batch cache on all rows `i ≤ L + t`. -/
theorem Batch_Invariance_SDPA_S16 (M : Nat) (qs : Nat → Q) (L : Nat)
    (kvBatch : Nat → R) (kvRollout : Nat → Nat → R)
    (hsame : ∀ t i, i ≤ L + t → kvBatch i = kvRollout t i) (t : Nat) (ht : t < M) :
    sdpaBatch nullRow start tileStep finish M qs L kvBatch t =
      sdpaBatch nullRow start tileStep finish 1 (fun _ => qs t) (L + t) (kvRollout t) 0 := by
  unfold sdpaBatch
  simp only [ht, Nat.zero_lt_one, ite_true, Nat.add_zero]
  rw [sdpaToken_congr nullRow start tileStep finish (qs t) (L + t) kvBatch (kvRollout t) (hsame t)]

end SDPA

/-! ## Part 3 -- Theorem 3: BM = 17 equals BM = 8 equals BM = 1 (dense weight reuse) -/
section BM
variable {X Y : Type}

/-- Token blocks of size `bm` (grid dimension `t_blk`), with fuel for easy termination. -/
def blocksAux (bm : Nat) : Nat → List X → List (List X)
  | 0, _ => []
  | f + 1, xs => if xs.isEmpty then [] else xs.take bm :: blocksAux bm f (xs.drop bm)

def blocks (bm : Nat) (xs : List X) : List (List X) := blocksAux bm xs.length xs

theorem flatten_blocksAux (bm : Nat) (hbm : 0 < bm) :
    ∀ (f : Nat) (xs : List X), xs.length ≤ f → (blocksAux bm f xs).flatten = xs
  | 0, xs, h => by
      have : xs = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst this; rfl
  | f + 1, xs, h => by
      unfold blocksAux
      cases hx : xs with
      | nil => rfl
      | cons a rest =>
        simp only [List.isEmpty_cons, Bool.false_eq_true, ite_false, List.flatten_cons]
        rw [← hx, flatten_blocksAux bm hbm f (xs.drop bm) (by simp [List.length_drop]; omega),
          List.take_append_drop]

/-- Dense kernel with token block size `bm`: every block loads the weights ONCE but computes, per token `r`
    (accumulators `s0..s3` reset to 0 per token), exactly `rowFn x_r`. -/
def denseBM (rowFn : X → Y) (bm : Nat) (xs : List X) : List Y :=
  (blocks bm xs).flatMap (fun blk => blk.map rowFn)

theorem denseBM_eq_map (rowFn : X → Y) (bm : Nat) (hbm : 0 < bm) (xs : List X) :
    denseBM rowFn bm xs = xs.map rowFn := by
  unfold denseBM blocks
  rw [List.flatMap_def, ← List.map_flatten, flatten_blocksAux bm hbm _ xs (Nat.le_refl _)]

/-- **Theorem 3 `BM17_eq_BM1_Dense`:** DetLayer v2 (BM = 17), DetLayer v1 (BM = 8) and the first single-row kernel (BM = 1) return
    bit-identical outputs for every token list, because the per-token expression tree `rowFn` does not
    depend on `BM`. -/
theorem BM17_eq_BM1_Dense (rowFn : X → Y) (xs : List X) :
    denseBM rowFn 17 xs = denseBM rowFn 1 xs ∧ denseBM rowFn 8 xs = denseBM rowFn 1 xs := by
  refine ⟨?_, ?_⟩ <;>
    rw [denseBM_eq_map rowFn _ (by decide), denseBM_eq_map rowFn 1 (by decide)]

end BM

/-! ## Part 4 -- Theorem 4: strict 1-bit sensitivity (sufficient condition) -/
section Sensitivity
variable {α : Type}

/-- Explicit reduction tree (every reduction of DetLayer v1 to v3 is such a tree). -/
inductive RTree (α : Type) where
  | leaf : α → RTree α
  | node : RTree α → RTree α → RTree α

def RTree.value (add : α → α → α) : RTree α → α
  | .leaf a => a
  | .node l r => add (l.value add) (r.value add)

/-- A one-leaf perturbation that is absorbed at NO node of its path.
    All siblings off the path are identical in both runs (locality). -/
inductive Propagates (add : α → α → α) : RTree α → RTree α → Prop
  | leaf {a a' : α} : a ≠ a' → Propagates add (.leaf a) (.leaf a')
  | left {l l' r : RTree α} : Propagates add l l' →
      (l.value add ≠ l'.value add → add (l.value add) (r.value add) ≠ add (l'.value add) (r.value add)) →
      Propagates add (.node l r) (.node l' r)
  | right {l r r' : RTree α} : Propagates add r r' →
      (r.value add ≠ r'.value add → add (l.value add) (r.value add) ≠ add (l.value add) (r'.value add)) →
      Propagates add (.node l r) (.node l r')

theorem propagates_ne {add : α → α → α} {t t' : RTree α} (h : Propagates add t t') :
    t.value add ≠ t'.value add := by
  induction h with
  | leaf hne => exact hne
  | left _ hna ih => exact hna ih
  | right _ hna ih => exact hna ih

/-- Rounded operation in the standard model (Higham, section 2.2): exact value `exact i` (an integer in units of
    the smallest step, for example 2^-149 for binary32), result `op i`, and
    `|val(op i) - exact i| <= ulp(exact i)/2` (round to nearest even). No further IEEE knowledge is used. -/
structure Rounded (ι α : Type) where
  op : ι → α
  val : α → Int
  exact : ι → Int
  ulp : Int → Int
  errLower : ∀ i, -(ulp (exact i)) ≤ 2 * (val (op i) - exact i)
  errUpper : ∀ i, 2 * (val (op i) - exact i) ≤ ulp (exact i)

/-- **Gap lemma (no absorption):** if the exact distance exceeds half the sum of both ULPs, the rounded
    results differ -- also correct for plus and minus zero, because only `val` (not the bit pattern) is compared. -/
theorem rounded_gap_ne {ι : Type} (F : Rounded ι α) (i j : ι)
    (hgap : F.ulp (F.exact i) + F.ulp (F.exact j) < 2 * (F.exact i - F.exact j) ∨
            F.ulp (F.exact i) + F.ulp (F.exact j) < 2 * (F.exact j - F.exact i)) :
    F.op i ≠ F.op j := by
  intro h
  have h1 := F.errLower i
  have h2 := F.errUpper i
  have h3 := F.errLower j
  have h4 := F.errUpper j
  rw [h] at h1 h2
  omega

/-- **Theorem 4 `strict_1bit_sensitivity_condition`:** A bit error confined to the data of rank 1
    (subtree `t1 -> t1'`) changes the final result on rank 0 AND rank 1 if
    (i) the error is absorbed nowhere on its path (`Propagates`) and
    (ii) the AllSum node `p0 + .` does not absorb it either.
    Model: JACCL AllSum with fixed rank order (both ranks compute `p0 + p1`). -/
theorem strict_1bit_sensitivity_condition (add : α → α → α) (p0 : α) (t1 t1' : RTree α)
    (hpath : Propagates add t1 t1')
    (hroot : t1.value add ≠ t1'.value add → add p0 (t1.value add) ≠ add p0 (t1'.value add)) :
    (allSumFixedOrder add p0 (t1.value add)).rank0 ≠ (allSumFixedOrder add p0 (t1'.value add)).rank0 ∧
    (allSumFixedOrder add p0 (t1.value add)).rank1 ≠ (allSumFixedOrder add p0 (t1'.value add)).rank1 := by
  have h := hroot (propagates_ne hpath)
  exact ⟨h, h⟩

/-- The same statement for a "local first" collective (rank 1 computes `p1 + p0`). -/
theorem strict_1bit_sensitivity_localFirst (add : α → α → α) (hcomm : ∀ a b : α, add a b = add b a)
    (p0 : α) (t1 t1' : RTree α) (hpath : Propagates add t1 t1')
    (hroot : t1.value add ≠ t1'.value add → add p0 (t1.value add) ≠ add p0 (t1'.value add)) :
    (allSumLocalFirst add p0 (t1.value add)).rank0 ≠ (allSumLocalFirst add p0 (t1'.value add)).rank0 ∧
    (allSumLocalFirst add p0 (t1.value add)).rank1 ≠ (allSumLocalFirst add p0 (t1'.value add)).rank1 := by
  have h := hroot (propagates_ne hpath)
  refine ⟨h, ?_⟩
  show add (t1.value add) p0 ≠ add (t1'.value add) p0
  rw [hcomm (t1.value add), hcomm (t1'.value add)]
  exact h

end Sensitivity

/-! ## Part 5 -- Corollary: full-layer batch invariance -/
section Layer
variable {X Q R S G O Y : Type} (nullRow : R) (start : S)
  (tileStep : Q → Nat → Nat → List R → S → S) (finish : List S → O)
  (pre : X → Q × R × G)        -- input_layernorm, qkvg_proj (theorem 3), qk_norm, split -- row-wise
  (post : X → G → O → Y)       -- gate, o_proj, residual norms, router, pre/post_expert, MoE -- row-wise

/-- Cache in a batch: the prefix, then the new rows of all `M` tokens. -/
def cacheBatch (prefixRows : Nat → R) (L : Nat) (xs : Nat → X) (i : Nat) : R :=
  if i < L then prefixRows i else (pre (xs (i - L))).2.1

/-- Cache in the sequential rollout before step `t`: only rows `≤ L + t` are written. -/
def cacheRollout (prefixRows : Nat → R) (L : Nat) (xs : Nat → X) (t i : Nat) : R :=
  if i < L then prefixRows i else if i - L ≤ t then (pre (xs (i - L))).2.1 else nullRow

def layerToken (x : X) (posq : Nat) (kv : Nat → R) : Y :=
  post x (pre x).2.2 (sdpaToken nullRow start tileStep finish (pre x).1 posq kv)

/-- **Corollary 5:** token `t` in a batch (any `M > t`) equals step `t` of the `M = 1` rollout. -/
theorem layer_batch_invariant (prefixRows : Nat → R) (L : Nat) (xs : Nat → X) (t : Nat) :
    layerToken nullRow start tileStep finish pre post (xs t) (L + t) (cacheBatch pre prefixRows L xs) =
      layerToken nullRow start tileStep finish pre post (xs t) (L + t)
        (cacheRollout nullRow pre prefixRows L xs t) := by
  unfold layerToken
  rw [sdpaToken_congr nullRow start tileStep finish (pre (xs t)).1 (L + t)
    (cacheBatch pre prefixRows L xs) (cacheRollout nullRow pre prefixRows L xs t) (by
    intro i hi
    unfold cacheBatch cacheRollout
    split
    · rfl
    · simp only [show i - L ≤ t by omega, ite_true])]

end Layer

/-! ## Part 6 -- Counterexamples in Lean's official IEEE binary32 model (`decide +kernel`) -/

/-- `Float32` addition is NOT associative (2^24 + 1 + 1). Pure kernel evaluation, no `native_decide`. -/
theorem f32_not_associative :
    ((16777216 : Float32) + 1) + 1 ≠ (16777216 : Float32) + (1 + 1) := by decide +kernel

/-- Linear fold versus tree over the same 4 values: different bit patterns.
    This is exactly why the tree must be fixed and independent of M and TP. -/
theorem f32_tree_ne_linear :
    ZeroULP.treeSum (· + ·) (0 : Float32) 2 [16777216, 1, 1, 1] ≠
      [(16777216 : Float32), 1, 1, 1].foldl (· + ·) 0 := by decide +kernel

/-- The "LocalCombine" bracketing (combine per half, then add) differs from the naive TP=1 bracketing
    (add the halves first) -- formal witness for an early review finding. -/
theorem f32_localcombine_ne_naive :
    ((16777216 : Float32) + 1) + (0 + 1) ≠ ((16777216 : Float32) + 0) + (1 + 1) := by decide +kernel

/-! ## Part 7 -- Instantiation with Lean's IEEE-754 binary32 model (no extra assumption) -/

open Float.Model in
/-- Commutativity of the unpacked IEEE addition (all cases including plus and minus zero, infinity, NaN). -/
theorem unpacked_add_comm (spec : Format) (x y : UnpackedFloat) :
    UnpackedFloat.add spec x y = UnpackedFloat.add spec y x := by
  cases x with
  | infinity s₁ => cases y <;> (try cases s₁) <;> (try rename_i s₂; cases s₂) <;> simp [UnpackedFloat.add]
  | notANumber => cases y <;> simp [UnpackedFloat.add]
  | zero s₁ => cases y <;> (try cases s₁) <;> (try rename_i s₂; cases s₂) <;> simp [UnpackedFloat.add]
  | finite s₁ m₁ e₁ h₁ =>
    cases y with
    | finite s₂ m₂ e₂ h₂ =>
      simp only [UnpackedFloat.add]
      rw [Int.min_comm e₂ e₁, Int.add_comm]
    | _ => simp [UnpackedFloat.add]

/-- **`Float32` addition is commutative** -- machine-proven from Lean's own IEEE model. -/
theorem f32_add_comm (a b : Float32) : a + b = b + a := by
  show Float32.add a b = Float32.add b a
  unfold Float32.add
  congr 1
  show Float32.Model.add _ _ = Float32.Model.add _ _
  unfold Float32.Model.add
  rw [unpacked_add_comm]

/-- **Theorem 1 for real `Float32`, both ranks, local first -- without any assumption.** -/
theorem kTree_TP2_eq_TP1_Float32 (k : Nat) (h0 h1 : List Float32) (hl : h0.length ≤ 2 ^ k) :
    let e := allSumLocalFirst (· + ·) (kTreeRank (· + ·) 0 k h0) (kTreeRank (· + ·) 0 k h1)
    e.rank0 = kTreeTP1 (· + ·) 0 k h0 h1 ∧ e.rank1 = kTreeTP1 (· + ·) 0 k h0 h1 :=
  kTree_TP2_both_ranks_localFirst (· + ·) 0 f32_add_comm k h0 h1 hl

/-- Theorem 1 (depth 13) for real `Float32`. -/
theorem TP2_eq_TP1_tree_Float32 (left right : List Float32) (h : left.length = 4096) :
    treeSum (· + ·) 0 13 (left ++ right) =
      treeSum (· + ·) 0 12 left + treeSum (· + ·) 0 12 right :=
  TP2_eq_TP1_tree (· + ·) 0 left right h

/-! ## Part 8 -- MoE AllSum #2 and `o_proj` for real `Float32`

  Two decompositions of the MoE reduction are proven:
  * (a) **Expert index split**: Mac 0 computes the experts `e < 128`, Mac 1 the experts `e >= 128`
        (one fixed depth-7 tree each, in index order), then ONE AllSum.
  * (b) **F split** (what the Metal code really runs: `pool_half` cuts the FFN dimension `F` into `f0:f1`,
        2048 of 4096 each, in the DetLayer v2 reference kernel) -- AllSum #2 adds the two tree halves.
        The code-faithful granularity of this split (thread leaves of 32 sequential elements) is part 11.
  The values of each expert (gate/up/SiLU, down leaves) stay uninterpreted. -/
section MoE
variable {α : Type} (add : α → α → α) (zero : α)

/-- Contribution of expert `e` to the row: the weighted expert value if `e` is among the top 8, else `zero`. -/
def expertContribution (inds : List Nat) (weighted : Nat → α) (e : Nat) : α :=
  if e ∈ inds then weighted e else zero

/-- The expert leaves `f from, ..., f (from+n-1)` in fixed index order. -/
def expertLeaves (f : Nat → α) (start n : Nat) : List α := (List.range n).map (fun i => f (start + i))

theorem expertLeaves_append (f : Nat → α) (c a b : Nat) :
    expertLeaves f c (a + b) = expertLeaves f c a ++ expertLeaves f (c + a) b := by
  unfold expertLeaves
  rw [List.range_add, List.map_append, List.map_map]
  congr 1
  apply List.map_congr_left
  intro i _
  simp only [Function.comp, Nat.add_assoc]

theorem length_expertLeaves (f : Nat → α) (start n : Nat) : (expertLeaves f start n).length = n := by
  simp [expertLeaves]

/-- TP=1: all 256 experts in one tree of depth 8. -/
def moeTP1 (f : Nat → α) : α := treeSum add zero 8 (expertLeaves f 0 256)
/-- Mac 0: experts `0 ... 127` (tree depth 7). -/
def moeRank0 (f : Nat → α) : α := treeSum add zero 7 (expertLeaves f 0 128)
/-- Mac 1: experts `128 ... 255` (tree depth 7). -/
def moeRank1 (f : Nat → α) : α := treeSum add zero 7 (expertLeaves f 128 128)

/-- Coverage: Mac 0 and Mac 1 together cover every expert `0..255` exactly once, in index order
    (catches "an expert missing on rank 1" and index swaps). -/
theorem moe_partition_complete (f : Nat → α) :
    expertLeaves f 0 128 ++ expertLeaves f 128 128 = expertLeaves f 0 256 :=
  (expertLeaves_append f 0 128 128).symm

theorem moe_sum_eq (f : Nat → α) : add (moeRank0 add zero f) (moeRank1 add zero f) = moeTP1 add zero f := by
  unfold moeRank0 moeRank1 moeTP1
  rw [← moe_partition_complete f]
  exact (treeSum_append add zero 7 _ _ (length_expertLeaves f 0 128)).symm

/-- **Theorem `moe_TP2_eq_TP1` (fixed rank order, no assumption about `add`).** -/
theorem moe_TP2_eq_TP1_fixedOrder (f : Nat → α) :
    let e := allSumFixedOrder add (moeRank0 add zero f) (moeRank1 add zero f)
    e.rank0 = moeTP1 add zero f ∧ e.rank1 = moeTP1 add zero f :=
  ⟨moe_sum_eq add zero f, moe_sum_eq add zero f⟩

/-- **Theorem `moe_TP2_eq_TP1` (generic, "local first", commutativity only).** -/
theorem moe_TP2_eq_TP1 (hcomm : ∀ a b : α, add a b = add b a) (f : Nat → α) :
    let e := allSumLocalFirst add (moeRank0 add zero f) (moeRank1 add zero f)
    e.rank0 = moeTP1 add zero f ∧ e.rank1 = moeTP1 add zero f := by
  refine ⟨moe_sum_eq add zero f, ?_⟩
  show add (moeRank1 add zero f) (moeRank0 add zero f) = _
  rw [hcomm]; exact moe_sum_eq add zero f

/-- The same for the real top-8 selection `inds` (experts outside it contribute `zero`). -/
theorem moe_top8_TP2_eq_TP1 (hcomm : ∀ a b : α, add a b = add b a) (inds : List Nat) (weighted : Nat → α) :
    let f := expertContribution zero inds weighted
    let e := allSumLocalFirst add (moeRank0 add zero f) (moeRank1 add zero f)
    e.rank0 = moeTP1 add zero f ∧ e.rank1 = moeTP1 add zero f :=
  moe_TP2_eq_TP1 add zero hcomm _

/-- **F split (flat model, depth 11/12 over F indices):** down projection per output element,
    `F = 4096 = 2048 + 2048` (depth 12 = 11 + 11). Both ranks, "local first".
    Superseded in code fidelity by `moe_chunk32_TP2_eq_TP1` (part 11), kept because the v2 file proved it. -/
theorem moeF_TP2_eq_TP1 (hcomm : ∀ a b : α, add a b = add b a) (fl fr : List α) (h : fl.length = 2048) :
    let e := allSumLocalFirst add (treeSum add zero 11 fl) (treeSum add zero 11 fr)
    e.rank0 = treeSum add zero 12 (fl ++ fr) ∧ e.rank1 = treeSum add zero 12 (fl ++ fr) := by
  have hs := TP2_eq_TP1_tree_F add zero fl fr h
  refine ⟨hs.symm, ?_⟩
  show add (treeSum add zero 11 fr) (treeSum add zero 11 fl) = _
  rw [hcomm, hs]

end MoE

/-- **Directly for real `Float32`:** AllSum #2 (MoE, expert index split 128 + 128) is bit-equal to the
    TP=1 tree on BOTH ranks -- without any extra assumption (commutativity is proven). -/
theorem moe_TP2_eq_TP1_Float32 (f : Nat → Float32) :
    let e := allSumLocalFirst (· + ·) (moeRank0 (· + ·) 0 f) (moeRank1 (· + ·) 0 f)
    e.rank0 = moeTP1 (· + ·) 0 f ∧ e.rank1 = moeTP1 (· + ·) 0 f :=
  moe_TP2_eq_TP1 (· + ·) 0 f32_add_comm f

/-- `Float32`, with the real top-8 selection. -/
theorem moe_top8_TP2_eq_TP1_Float32 (inds : List Nat) (weighted : Nat → Float32) :
    let f := expertContribution 0 inds weighted
    let e := allSumLocalFirst (· + ·) (moeRank0 (· + ·) 0 f) (moeRank1 (· + ·) 0 f)
    e.rank0 = moeTP1 (· + ·) 0 f ∧ e.rank1 = moeTP1 (· + ·) 0 f :=
  moe_top8_TP2_eq_TP1 (· + ·) 0 f32_add_comm inds weighted

/-- `Float32`, flat F split (depth 11/12 over F indices). -/
theorem moeF_TP2_eq_TP1_Float32 (fl fr : List Float32) (h : fl.length = 2048) :
    let e := allSumLocalFirst (· + ·) (treeSum (· + ·) 0 11 fl) (treeSum (· + ·) 0 11 fr)
    e.rank0 = treeSum (· + ·) 0 12 (fl ++ fr) ∧ e.rank1 = treeSum (· + ·) 0 12 (fl ++ fr) :=
  moeF_TP2_eq_TP1 (· + ·) 0 f32_add_comm fl fr h

/-- **`oproj_TP2_eq_TP1_Float32`:** `o_proj` (NSIMD 4+4 + AllSum #1 = NSIMD 8) for real `Float32`. -/
theorem oproj_TP2_eq_TP1_Float32 {β : Type} (simdValue : β → Float32) (g0 g1 : List β) (h0 : g0.length = 4) :
    let e := allSumLocalFirst (· + ·) (denseRow (· + ·) 0 simdValue 2 g0) (denseRow (· + ·) 0 simdValue 2 g1)
    e.rank0 = denseRow (· + ·) 0 simdValue 3 (g0 ++ g1) ∧
      e.rank1 = denseRow (· + ·) 0 simdValue 3 (g0 ++ g1) :=
  oproj_TP2_eq_TP1 (· + ·) 0 f32_add_comm simdValue g0 g1 h0

/-! ## Part 9 -- Full layer TP=2 equals TP=1 with BOTH AllSums (#1 `o_proj`, #2 MoE) and all intermediate steps
  (scalar model; the vector model of part 12 supersedes it). -/
section LayerTP2
variable {α X Z Y β : Type} (add : α → α → α) (zero : α) (simdValue : β → α)
  (middle : X → α → Z)   -- residual add + norm, router, replicated pre_expert_proj/norm ...: row-wise, depends ONLY on (x, o_proj value)
  (afterMoe : Z → α → Y) -- post_expert norm/combine, replicated post_expert_proj, residual norms: row-wise

/-- TP=1: one machine, `o_proj` with K = 8192 (NSIMD 8), MoE as one total value `moeWhole`. -/
def layerTP1 (moeWhole : Z → α) (x : X) (gs : List β) : Y :=
  let a := denseRow add zero simdValue 3 gs
  let z := middle x a
  afterMoe z (moeWhole z)

/-- TP=2: AllSum #1 (`o_proj`), the own middle computation on each rank, AllSum #2 (MoE partial values
    `moePart0/1`), the own post computation on each rank. Each rank's middle computation sees only its own
    AllSum result. -/
def layerTP2 (moePart0 moePart1 : Z → α) (x : X) (g0 g1 : List β) : RankPair Y :=
  let a := allSumLocalFirst add (denseRow add zero simdValue 2 g0) (denseRow add zero simdValue 2 g1)
  let z0 := middle x a.rank0
  let z1 := middle x a.rank1
  let m := allSumLocalFirst add (moePart0 z0) (moePart1 z1)
  ⟨afterMoe z0 m.rank0, afterMoe z1 m.rank1⟩

/-- **Full layer, generic:** under commutativity and `moePart0 z + moePart1 z = moeWhole z` both ranks
    return bit-identically the TP=1 result. -/
theorem layer_TP2_eq_TP1 (hcomm : ∀ a b : α, add a b = add b a)
    (moeWhole moePart0 moePart1 : Z → α) (hmoe : ∀ z, add (moePart0 z) (moePart1 z) = moeWhole z)
    (x : X) (g0 g1 : List β) (h0 : g0.length = 4) :
    let e := layerTP2 add zero simdValue middle afterMoe moePart0 moePart1 x g0 g1
    e.rank0 = layerTP1 add zero simdValue middle afterMoe moeWhole x (g0 ++ g1) ∧
      e.rank1 = layerTP1 add zero simdValue middle afterMoe moeWhole x (g0 ++ g1) := by
  have ha : (allSumLocalFirst add (denseRow add zero simdValue 2 g0) (denseRow add zero simdValue 2 g1)).rank0 =
        denseRow add zero simdValue 3 (g0 ++ g1) ∧
      (allSumLocalFirst add (denseRow add zero simdValue 2 g0) (denseRow add zero simdValue 2 g1)).rank1 =
        denseRow add zero simdValue 3 (g0 ++ g1) := oproj_TP2_eq_TP1 add zero hcomm simdValue g0 g1 h0
  obtain ⟨ha0, ha1⟩ := ha
  have hm : ∀ z, (allSumLocalFirst add (moePart0 z) (moePart1 z)).rank0 = moeWhole z ∧
      (allSumLocalFirst add (moePart0 z) (moePart1 z)).rank1 = moeWhole z := fun z =>
    ⟨hmoe z, by show add (moePart1 z) (moePart0 z) = _; rw [hcomm]; exact hmoe z⟩
  unfold layerTP2 layerTP1
  simp only [ha0, ha1]
  exact ⟨(hm _).1 ▸ rfl, (hm _).2 ▸ rfl⟩

end LayerTP2

/-- **`layer_TP2_eq_TP1_Float32`:** full layer, real `Float32`, MoE by expert index split
    (Mac 0: `e < 128`, Mac 1: `e >= 128`). Both AllSums (#1 `o_proj`, #2 MoE) with all row-wise intermediate
    steps: both ranks equal TP=1, no assumption except `g0.length = 4`. -/
theorem layer_TP2_eq_TP1_Float32 {X Z Y β : Type} (simdValue : β → Float32) (middle : X → Float32 → Z)
    (contribution : Z → Nat → Float32) (afterMoe : Z → Float32 → Y) (x : X) (g0 g1 : List β)
    (h0 : g0.length = 4) :
    let e := layerTP2 (· + ·) 0 simdValue middle afterMoe
      (fun z => moeRank0 (· + ·) 0 (contribution z)) (fun z => moeRank1 (· + ·) 0 (contribution z)) x g0 g1
    e.rank0 = layerTP1 (· + ·) 0 simdValue middle afterMoe (fun z => moeTP1 (· + ·) 0 (contribution z)) x (g0 ++ g1) ∧
      e.rank1 = layerTP1 (· + ·) 0 simdValue middle afterMoe (fun z => moeTP1 (· + ·) 0 (contribution z)) x (g0 ++ g1) :=
  layer_TP2_eq_TP1 (· + ·) 0 simdValue middle afterMoe f32_add_comm _ _ _
    (fun z => moe_sum_eq (· + ·) 0 (contribution z)) x g0 g1 h0

/-- **`layerF_TP2_eq_TP1_Float32`:** as above but with the flat F split (`fl z`/`fr z` = down leaves of the
    lower/upper 2048 F indices; per output element). -/
theorem layerF_TP2_eq_TP1_Float32 {X Z Y β : Type} (simdValue : β → Float32) (middle : X → Float32 → Z)
    (fl fr : Z → List Float32) (hfl : ∀ z, (fl z).length = 2048) (afterMoe : Z → Float32 → Y)
    (x : X) (g0 g1 : List β) (h0 : g0.length = 4) :
    let e := layerTP2 (· + ·) 0 simdValue middle afterMoe
      (fun z => treeSum (· + ·) 0 11 (fl z)) (fun z => treeSum (· + ·) 0 11 (fr z)) x g0 g1
    e.rank0 = layerTP1 (· + ·) 0 simdValue middle afterMoe (fun z => treeSum (· + ·) 0 12 (fl z ++ fr z)) x (g0 ++ g1) ∧
      e.rank1 = layerTP1 (· + ·) 0 simdValue middle afterMoe (fun z => treeSum (· + ·) 0 12 (fl z ++ fr z)) x (g0 ++ g1) :=
  layer_TP2_eq_TP1 (· + ·) 0 simdValue middle afterMoe f32_add_comm _ _ _
    (fun z => (TP2_eq_TP1_tree_F (· + ·) 0 (fl z) (fr z) (hfl z)).symm) x g0 g1 h0

/-! ## Part 10 -- Bridge standard model to strict 1-bit sensitivity: gap implies propagation

  `strict_1bit_sensitivity_condition` requires non-absorption at every path node. Here that premise is derived
  from the ULP gaps of the rounding model (`Rounded`) -- a sufficient, purely arithmetic criterion (node by node)
  that is satisfiable with concrete `Float32` (witness below). -/
section Bridge
variable {α : Type}

/-- The gap condition of `rounded_gap_ne` as a named predicate. -/
def Gap {ι : Type} (F : Rounded ι α) (i j : ι) : Prop :=
  F.ulp (F.exact i) + F.ulp (F.exact j) < 2 * (F.exact i - F.exact j) ∨
  F.ulp (F.exact i) + F.ulp (F.exact j) < 2 * (F.exact j - F.exact i)

theorem gap_ne {ι : Type} (F : Rounded ι α) (i j : ι) (h : Gap F i j) : F.op i ≠ F.op j :=
  rounded_gap_ne F i j h

/-- `add` is the rounded sum of the standard model `F` (input pair to result, exact sum of the `val`s). -/
structure RoundsAdd (add : α → α → α) (F : Rounded (α × α) α) : Prop where
  op_eq : ∀ a b, add a b = F.op (a, b)
  exact_eq : ∀ a b, F.exact (a, b) = F.val a + F.val b

theorem add_ne_left {add : α → α → α} {F : Rounded (α × α) α} (hF : RoundsAdd add F) (p q r : α)
    (h : Gap F (p, r) (q, r)) : add p r ≠ add q r := by
  rw [hF.op_eq, hF.op_eq]; exact gap_ne F _ _ h

theorem add_ne_right {add : α → α → α} {F : Rounded (α × α) α} (hF : RoundsAdd add F) (p q r : α)
    (h : Gap F (r, p) (r, q)) : add r p ≠ add r q := by
  rw [hF.op_eq, hF.op_eq]; exact gap_ne F _ _ h

/-- A path on which the ULP gap rules out absorption at EVERY node. -/
inductive GapPropagates (F : Rounded (α × α) α) (add : α → α → α) : RTree α → RTree α → Prop
  | leaf {a a' : α} : a ≠ a' → GapPropagates F add (.leaf a) (.leaf a')
  | left {l l' r : RTree α} : GapPropagates F add l l' →
      Gap F (l.value add, r.value add) (l'.value add, r.value add) →
      GapPropagates F add (.node l r) (.node l' r)
  | right {l r r' : RTree α} : GapPropagates F add r r' →
      Gap F (l.value add, r.value add) (l.value add, r'.value add) →
      GapPropagates F add (.node l r) (.node l r')

theorem gapPropagates_propagates {add : α → α → α} {F : Rounded (α × α) α} (hF : RoundsAdd add F)
    {t t' : RTree α} (h : GapPropagates F add t t') : Propagates add t t' := by
  induction h with
  | leaf hne => exact Propagates.leaf hne
  | left _ hl ih => exact Propagates.left ih (fun _ => add_ne_left hF _ _ _ hl)
  | right _ hl ih => exact Propagates.right ih (fun _ => add_ne_right hF _ _ _ hl)

/-- **Bridge `strict_1bit_sensitivity_with_gap`:** a one-leaf perturbation in rank 1, ULP gap at every path
    node AND at the AllSum node, implies that both ranks differ (directly from `rounded_gap_ne`). -/
theorem strict_1bit_sensitivity_with_gap (add : α → α → α) (F : Rounded (α × α) α) (hF : RoundsAdd add F)
    (p0 : α) (t1 t1' : RTree α) (hpath : GapPropagates F add t1 t1')
    (hroot : Gap F (p0, t1.value add) (p0, t1'.value add)) :
    (allSumFixedOrder add p0 (t1.value add)).rank0 ≠ (allSumFixedOrder add p0 (t1'.value add)).rank0 ∧
    (allSumFixedOrder add p0 (t1.value add)).rank1 ≠ (allSumFixedOrder add p0 (t1'.value add)).rank1 :=
  strict_1bit_sensitivity_condition add p0 t1 t1' (gapPropagates_propagates hF hpath)
    (fun _ => add_ne_right hF _ _ _ hroot)

end Bridge

/-- **Witness `strict_1bit_sensitivity_Float32_witness`:** the premises of
    `strict_1bit_sensitivity_condition` are satisfiable with REAL `Float32`: leaf `1.0` becomes `1.0 + 2^-23`
    (exactly one mantissa bit, `0x3F800000 -> 0x3F800001`) next to `0.5`, AllSum partner `0.25`.
    Both ranks differ. Pure kernel evaluation (`decide +kernel`), no `native_decide`. -/
theorem strict_1bit_sensitivity_Float32_witness :
    ∃ (p0 : Float32) (t1 t1' : RTree Float32),
      Propagates (· + ·) t1 t1' ∧
      (t1.value (· + ·) ≠ t1'.value (· + ·) → p0 + t1.value (· + ·) ≠ p0 + t1'.value (· + ·)) ∧
      (allSumFixedOrder (· + ·) p0 (t1.value (· + ·))).rank0 ≠ (allSumFixedOrder (· + ·) p0 (t1'.value (· + ·))).rank0 ∧
      (allSumFixedOrder (· + ·) p0 (t1.value (· + ·))).rank1 ≠ (allSumFixedOrder (· + ·) p0 (t1'.value (· + ·))).rank1 := by
  refine ⟨0.25, .node (.leaf 1.0) (.leaf 0.5), .node (.leaf 1.00000011920928955078125) (.leaf 0.5),
    ?_, ?_, ?_, ?_⟩
  · exact Propagates.left (Propagates.leaf (by decide +kernel)) (fun _ => by decide +kernel)
  · intro _; decide +kernel
  · decide +kernel
  · decide +kernel

/-- Control: the same one-bit perturbation next to `1.0` is ABSORBED (`1 + 1 = 2 = (1 + 2^-23) + 1` in the
    round-to-nearest-even model) -- so the condition is neither empty nor always true. -/
theorem strict_1bit_Float32_absorbed :
    (1.0 : Float32) + 1.0 = (1.00000011920928955078125 : Float32) + 1.0 := by decide +kernel

/-! ## Part 11 -- P1: code-faithful two-stage MoE-F reduction (32-element sequential thread chains)

  What the compact 4-bit MoE Metal kernel does per Mac and output element (per-thread chain, SIMD shuffle tree,
  cross-SIMD stride loop): the 2048 F elements of one Mac are cut into 64 consecutive blocks of 32.
  Thread `t` reduces block `t` with a SEQUENTIAL 32-step chain. The leaf is a function `List β -> α` over an
  ARBITRARY element type `β`, so each element can carry its activation `x_i`, its quantised weight `q_i` and the
  scale `s` and bias `b` of its quantisation block; the real leaf `s * sum fma(x_i, q_i) + b * sum x_i` is
  therefore an instance (see `dequantLeaf` below). Elements beyond the 64 blocks of a Mac are ignored on BOTH
  sides (the kernel has no such elements: 64 * 32 = 2048). The 64 thread results are then combined by the SIMD
  shuffle-down tree (stages 1, 2, 4, 8, 16) and the cross-SIMD stride loop (`NSIMD = 2`): a balanced tree of depth 6.
  For TP=1 the same thread-to-block assignment holds with 128 thread leaves (`NSIMD = 4`): a balanced tree of
  depth 7. The top cut of the depth-7 tree falls exactly on the rank boundary, so one AllSum finishes the job. -/
section Chunk32
variable {α : Type} (add : α → α → α) (zero : α)

/-- Number of F elements per Mac, per thread, and thread leaves per Mac (all as named constants). -/
def fPerMac : Nat := 2048
def elementsPerThread : Nat := 32
def threadLeavesPerMac : Nat := 64

theorem chunk_geometry : elementsPerThread * threadLeavesPerMac = fPerMac ∧ 2 ^ 6 = threadLeavesPerMac := by
  decide

/-- Cut `xs` into `n` consecutive blocks of `size` elements: block `t` is the work of thread `t`. -/
def chunks (size : Nat) : Nat → List α → List (List α)
  | 0, _ => []
  | n + 1, xs => xs.take size :: chunks size n (xs.drop size)

theorem length_chunks (size n : Nat) (xs : List α) : (chunks size n xs).length = n := by
  induction n generalizing xs with
  | zero => rfl
  | succ n ih => simp [chunks, ih]

theorem chunks_append (size : Nat) : ∀ (a b : Nat) (l r : List α), l.length = size * a →
    chunks size (a + b) (l ++ r) = chunks size a l ++ chunks size b r
  | 0, b, l, r, h => by
      have hl : l = [] := List.eq_nil_of_length_eq_zero (by simpa using h)
      subst hl
      simp [chunks]
  | a + 1, b, l, r, h => by
      have h1 : size ≤ l.length := by rw [h, Nat.mul_succ]; omega
      have h2 : (l.drop size).length = size * a := by rw [List.length_drop, h, Nat.mul_succ]; omega
      have e : a + 1 + b = (a + b) + 1 := by omega
      rw [e]
      simp only [chunks]
      rw [List.take_append_of_le_length h1, List.drop_append_of_le_length h1,
        chunks_append size a b (l.drop size) r h2]
      rfl

/-- One thread's sequential chain: a plain left fold with `add` (the `Float32` sum variant of a thread leaf). -/
def seqSum (xs : List α) : α := xs.foldl add zero

/-- Code-faithful reduction of one Mac and one output element: `2^depth` thread leaves, each `leaf` applied to a
    block of `size` consecutive elements (of any element type `β`), combined by the balanced tree of depth `depth`. -/
def chunkTree {β : Type} (leaf : List β → α) (size depth : Nat) (xs : List β) : α :=
  treeSum add zero depth ((chunks size (2 ^ depth) xs).map leaf)

/-- **Core lemma of P1:** the depth-(d+1) thread tree over `l ++ r` is `add` of the two depth-d thread trees,
    for ANY leaf function and any block size, as long as `l` holds exactly `2^d` blocks. -/
theorem chunkTree_split {β : Type} (leaf : List β → α) (size d : Nat) (l r : List β) (hl : l.length = size * 2 ^ d) :
    chunkTree add zero leaf size (d + 1) (l ++ r) =
      add (chunkTree add zero leaf size d l) (chunkTree add zero leaf size d r) := by
  unfold chunkTree
  have hp : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by rw [Nat.pow_succ]; omega
  rw [hp, chunks_append size _ _ l r hl, List.map_append]
  exact treeSum_append add zero d _ _ (by simp [length_chunks])

/-- **P1 generic (`moe_chunk32_TP2_eq_TP1`):** Mac 0 reduces its 2048 elements as 64 thread blocks of 32 (depth 6),
    Mac 1 likewise, one AllSum ("local first": rank r computes `p_r + p_(1-r)`); both ranks equal the depth-7 tree
    over the 128 thread blocks that TP=1 computes. Needs only commutativity of `add`. -/
theorem moe_chunk32_TP2_eq_TP1 {β : Type} (hcomm : ∀ a b : α, add a b = add b a) (leaf : List β → α)
    (fl fr : List β) (h : fl.length = 2048) :
    let e := allSumLocalFirst add (chunkTree add zero leaf 32 6 fl) (chunkTree add zero leaf 32 6 fr)
    e.rank0 = chunkTree add zero leaf 32 7 (fl ++ fr) ∧ e.rank1 = chunkTree add zero leaf 32 7 (fl ++ fr) := by
  have hs := chunkTree_split add zero leaf 32 6 fl fr h
  refine ⟨hs.symm, ?_⟩
  show add (chunkTree add zero leaf 32 6 fr) (chunkTree add zero leaf 32 6 fl) = _
  rw [hcomm, hs]

/-- P1 with a fixed rank order (no assumption about `add` at all). -/
theorem moe_chunk32_TP2_eq_TP1_fixedOrder {β : Type} (leaf : List β → α) (fl fr : List β) (h : fl.length = 2048) :
    let e := allSumFixedOrder add (chunkTree add zero leaf 32 6 fl) (chunkTree add zero leaf 32 6 fr)
    e.rank0 = chunkTree add zero leaf 32 7 (fl ++ fr) ∧ e.rank1 = chunkTree add zero leaf 32 7 (fl ++ fr) :=
  ⟨(chunkTree_split add zero leaf 32 6 fl fr h).symm, (chunkTree_split add zero leaf 32 6 fl fr h).symm⟩

end Chunk32

/-- **P1 `moe_chunk32_TP2_eq_TP1_Float32`:** real `Float32`, ANY thread leaf function `leaf : List ε -> Float32`
    over ANY element type `ε` (a sequential sum, an FMA chain over activation/weight pairs, affine dequantisation
    with per-block scale and bias, ...): both ranks return the TP=1 depth-7 tree over 128 thread leaves.
    No extra assumption (`Float32` commutativity is proven). -/
theorem moe_chunk32_TP2_eq_TP1_Float32 {ε : Type} (leaf : List ε → Float32) (fl fr : List ε)
    (h : fl.length = 2048) :
    let e := allSumLocalFirst (· + ·) (chunkTree (· + ·) 0 leaf 32 6 fl) (chunkTree (· + ·) 0 leaf 32 6 fr)
    e.rank0 = chunkTree (· + ·) 0 leaf 32 7 (fl ++ fr) ∧ e.rank1 = chunkTree (· + ·) 0 leaf 32 7 (fl ++ fr) :=
  moe_chunk32_TP2_eq_TP1 (· + ·) 0 f32_add_comm leaf fl fr h

/-- P1 with the concrete leaf "32 sequential `Float32` sums per thread" (`seqSum`). -/
theorem moe_chunk32_seqSum_TP2_eq_TP1_Float32 (fl fr : List Float32) (h : fl.length = 2048) :
    let leaf := seqSum (· + ·) (0 : Float32)
    let e := allSumLocalFirst (· + ·) (chunkTree (· + ·) 0 leaf 32 6 fl) (chunkTree (· + ·) 0 leaf 32 6 fr)
    e.rank0 = chunkTree (· + ·) 0 leaf 32 7 (fl ++ fr) ∧ e.rank1 = chunkTree (· + ·) 0 leaf 32 7 (fl ++ fr) :=
  moe_chunk32_TP2_eq_TP1_Float32 _ fl fr h

/-- Witness that the granularity matters: sequential sums over 32-blocks are NOT the same as a flat tree over
    the elements (so the flat F model of part 8 is a different expression than the kernel's). Small analogue:
    two blocks of 4, leaf = sequential sum. -/
theorem f32_chunk_tree_ne_flat_tree :
    chunkTree (· + ·) (0 : Float32) (seqSum (· + ·) 0) 4 1 [16777216, 1, 1, 1, 0, 0, 0, 0] ≠
      treeSum (· + ·) (0 : Float32) 3 [16777216, 1, 1, 1, 0, 0, 0, 0] := by decide +kernel

/-- One element of a thread block as the 4-bit MoE kernel sees it: activation `x`, dequantised weight code `q`,
    and the scale `s` and bias `b` of the quantisation block the element belongs to. -/
structure QElem where
  x : Float32
  q : Float32
  s : Float32
  b : Float32

/-- The kernel's thread leaf `s * sum (x_i * q_i) + b * sum x_i`: two sequential chains over the 32 elements, scale
    and bias read from the block's first element. (Lean's `Float32` has no fused multiply-add primitive, so the chain
    is written with separate multiply and add; the theorem below holds for EVERY leaf, so the exact rounding of the
    leaf does not matter for the reduction order.) -/
def dequantLeaf : List QElem → Float32
  | [] => 0
  | e :: rest =>
      let blk := e :: rest
      e.s * blk.foldl (fun acc a => acc + a.x * a.q) 0 + e.b * blk.foldl (fun acc a => acc + a.x) 0

/-- P1 instantiated with the weighted dequantisation leaf (type check of the instance; the statement is
    `moe_chunk32_TP2_eq_TP1_Float32` itself, so it adds no new theorem and no new axiom). -/
example (fl fr : List QElem) (h : fl.length = 2048) :
    let e := allSumLocalFirst (· + ·) (chunkTree (· + ·) 0 dequantLeaf 32 6 fl)
      (chunkTree (· + ·) 0 dequantLeaf 32 6 fr)
    e.rank0 = chunkTree (· + ·) 0 dequantLeaf 32 7 (fl ++ fr) ∧
      e.rank1 = chunkTree (· + ·) 0 dequantLeaf 32 7 (fl ++ fr) :=
  moe_chunk32_TP2_eq_TP1_Float32 dequantLeaf fl fr h

/-! ## Part 12 -- P2: real vector layer over `List Float32` with cross-coordinate middle and post functions

  Part 9 modelled `o_proj` and the MoE value as ONE scalar. Here every tensor is a `List` of coordinates.
  AllSum acts element-wise (`vecAdd`: one `add` per coordinate). The middle function `midFn` sees the WHOLE
  vector (RMSNorm, router, replicated projections need all coordinates), and so does the post function.
  Each rank applies them to its OWN AllSum result; the theorem shows that both ranks nevertheless return exactly
  the vector TP=1 returns. -/
section VecLayer
variable {α : Type} (add : α → α → α)

/-- Element-wise vector addition: the AllSum on a tensor (one addition per coordinate). -/
def vecAdd (u v : List α) : List α := List.zipWith add u v

theorem vecAdd_comm (hcomm : ∀ a b : α, add a b = add b a) : ∀ (u v : List α), vecAdd add u v = vecAdd add v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: u, b :: v => by
      have ih := vecAdd_comm hcomm u v
      simp only [vecAdd, List.zipWith_cons_cons] at ih ⊢
      rw [hcomm a b, ih]

/-- A vector given by its coordinate function. -/
def coordVec (n : Nat) (f : Nat → α) : List α := (List.range n).map f

theorem vecAdd_coordVec (n : Nat) (f g : Nat → α) :
    vecAdd add (coordVec n f) (coordVec n g) = coordVec n (fun j => add (f j) (g j)) := by
  unfold vecAdd coordVec
  apply List.ext_getElem
  · simp
  · intro i h1 h2
    simp

/-- AllSum on vectors, "local first": rank r computes `v_r + v_(1-r)` coordinate by coordinate. -/
def allSumVec (u0 u1 : List α) : RankPair (List α) := ⟨vecAdd add u0 u1, vecAdd add u1 u0⟩

section Generic
variable {Z : Type} (midFn : List α → Z) (postFn : Z → List α → List α)

/-- TP=1: one machine; `aWhole` = o_proj vector, `moeWhole z` = MoE vector. -/
def layerVecTP1 (moeWhole : Z → List α) (aWhole : List α) : List α :=
  let z := midFn aWhole
  postFn z (moeWhole z)

/-- TP=2: AllSum #1 on the o_proj partial vectors, own middle function on each rank, AllSum #2 on the MoE partial
    vectors (each rank contributes the part computed from ITS OWN `z`), own post function on each rank. -/
def layerVecTP2 (moe0 moe1 : Z → List α) (a0 a1 : List α) : RankPair (List α) :=
  let a := allSumVec add a0 a1
  let z0 := midFn a.rank0
  let z1 := midFn a.rank1
  let m := allSumVec add (moe0 z0) (moe1 z1)
  ⟨postFn z0 m.rank0, postFn z1 m.rank1⟩

/-- **Generic vector layer:** with commutativity, `a0 + a1 = aWhole` and `moe0 z + moe1 z = moeWhole z` for all `z`,
    both ranks return bit-identically the TP=1 vector, for ANY cross-coordinate `midFn` and `postFn`. -/
theorem layer_vec_TP2_eq_TP1 (hcomm : ∀ a b : α, add a b = add b a) (moe0 moe1 moeWhole : Z → List α)
    (hmoe : ∀ z, vecAdd add (moe0 z) (moe1 z) = moeWhole z) (a0 a1 aWhole : List α)
    (ha : vecAdd add a0 a1 = aWhole) :
    let e := layerVecTP2 add midFn postFn moe0 moe1 a0 a1
    e.rank0 = layerVecTP1 midFn postFn moeWhole aWhole ∧ e.rank1 = layerVecTP1 midFn postFn moeWhole aWhole := by
  have ha1 : vecAdd add a1 a0 = aWhole := by rw [vecAdd_comm add hcomm, ha]
  have hm1 : ∀ z, vecAdd add (moe1 z) (moe0 z) = moeWhole z := fun z => by
    rw [vecAdd_comm add hcomm, hmoe]
  unfold layerVecTP2 layerVecTP1 allSumVec
  simp only [ha, ha1, hmoe, hm1, and_self]

end Generic

/-- o_proj partial vector of one rank: coordinate `j` is the cross-SIMD tree (depth 2, NSIMD = 4) over the SIMD
    group values `g j` of that rank. -/
def oprojPartVec (zero : α) {β : Type} (simdValue : β → α) (n : Nat) (g : Nat → List β) : List α :=
  coordVec n (fun j => denseRow add zero simdValue 2 (g j))

/-- o_proj vector of TP=1: coordinate `j` is the depth-3 tree (NSIMD = 8) over both ranks' groups. -/
def oprojWholeVec (zero : α) {β : Type} (simdValue : β → α) (n : Nat) (g0 g1 : Nat → List β) : List α :=
  coordVec n (fun j => denseRow add zero simdValue 3 (g0 j ++ g1 j))

/-- MoE partial vector of one rank: coordinate `j` is the code-faithful thread tree (depth 6) over that rank's
    2048 F elements `f j`. -/
def moePartVec (zero : α) {β : Type} (leaf : List β → α) (n : Nat) (f : Nat → List β) : List α :=
  coordVec n (fun j => chunkTree add zero leaf 32 6 (f j))

/-- MoE vector of TP=1: coordinate `j` is the depth-7 thread tree over all 4096 F elements `fl j ++ fr j`. -/
def moeWholeVec (zero : α) {β : Type} (leaf : List β → α) (n : Nat) (fl fr : Nat → List β) : List α :=
  coordVec n (fun j => chunkTree add zero leaf 32 7 (fl j ++ fr j))

theorem oproj_vec_sum_eq (zero : α) {β : Type} (simdValue : β → α)
    (n : Nat) (g0 g1 : Nat → List β) (hg : ∀ j, (g0 j).length = 4) :
    vecAdd add (oprojPartVec add zero simdValue n g0) (oprojPartVec add zero simdValue n g1) =
      oprojWholeVec add zero simdValue n g0 g1 := by
  unfold oprojPartVec oprojWholeVec
  rw [vecAdd_coordVec]
  unfold coordVec
  apply List.map_congr_left
  intro j _
  exact (denseRow_split add zero simdValue 2 (g0 j) (g1 j) (hg j)).symm

theorem moe_vec_sum_eq (zero : α) {β : Type} (leaf : List β → α) (n : Nat) (fl fr : Nat → List β)
    (hfl : ∀ j, (fl j).length = 2048) :
    vecAdd add (moePartVec add zero leaf n fl) (moePartVec add zero leaf n fr) =
      moeWholeVec add zero leaf n fl fr := by
  unfold moePartVec moeWholeVec
  rw [vecAdd_coordVec]
  unfold coordVec
  apply List.map_congr_left
  intro j _
  exact (chunkTree_split add zero leaf 32 6 (fl j) (fr j) (hfl j)).symm

end VecLayer

/-- **P2 `full_layer_vec_TP2_eq_TP1_Float32`:** the full vector layer for real `Float32`.
    * `o_proj`: for each of the `n` output coordinates `j`, rank r holds 4 SIMD group values `g_r j`
      (`g0 j` has length 4); AllSum #1 adds the two partial vectors coordinate-wise.
    * `midFn : List Float32 -> List Float32` is ANY cross-coordinate function (residual + RMSNorm, router,
      replicated projections); each rank applies it to its own AllSum result.
    * MoE: for each coordinate `j` and each `z`, the F elements `fl z j` / `fr z j` (2048 each, of ANY element type
      `ε`, e.g. activation plus quantised weight plus block scale and bias) of rank 0 / rank 1
      are reduced by the code-faithful thread trees of P1 (64 leaves of 32 each, depth 6); AllSum #2 adds the
      two partial vectors.
    * `postFn` is ANY cross-coordinate function of `(z, MoE vector)`.
    Both ranks return exactly the vector that TP=1 returns. The length hypotheses `_hg1` and `_hfr` only document the
    modelled well-formed case (rank 1 has the same shape as rank 0); the proof does not need them. -/
theorem full_layer_vec_TP2_eq_TP1_Float32 {β ε : Type} (simdValue : β → Float32) (leaf : List ε → Float32)
    (n : Nat) (g0 g1 : Nat → List β) (hg0 : ∀ j, (g0 j).length = 4) (_hg1 : ∀ j, (g1 j).length = 4)
    (midFn : List Float32 → List Float32) (postFn : List Float32 → List Float32 → List Float32)
    (fl fr : List Float32 → Nat → List ε)
    (hfl : ∀ z j, (fl z j).length = 2048) (_hfr : ∀ z j, (fr z j).length = 2048) :
    let e := layerVecTP2 (· + ·) midFn postFn
      (fun z => moePartVec (· + ·) 0 leaf n (fl z)) (fun z => moePartVec (· + ·) 0 leaf n (fr z))
      (oprojPartVec (· + ·) 0 simdValue n g0) (oprojPartVec (· + ·) 0 simdValue n g1)
    e.rank0 = layerVecTP1 midFn postFn (fun z => moeWholeVec (· + ·) 0 leaf n (fl z) (fr z))
        (oprojWholeVec (· + ·) 0 simdValue n g0 g1) ∧
      e.rank1 = layerVecTP1 midFn postFn (fun z => moeWholeVec (· + ·) 0 leaf n (fl z) (fr z))
        (oprojWholeVec (· + ·) 0 simdValue n g0 g1) :=
  layer_vec_TP2_eq_TP1 (· + ·) midFn postFn f32_add_comm _ _ _
    (fun z => moe_vec_sum_eq (· + ·) 0 leaf n (fl z) (fr z) (hfl z)) _ _ _
    (oproj_vec_sum_eq (· + ·) 0 simdValue n g0 g1 hg0)

/-! ## Part 13 -- NAX: two sequential K/2 chains plus one addition equal TP=2 (anchor to DetLayer v3)

  `det_dense_nax_bf16` (`zeroulp/nax_kernels.py`): per output value ONE sequential chain of `matmul2d` instructions with
  K step 16, starting at accumulator `C = 0`. With `split_k_half=True` (TP=1) it runs two such chains, over
  `0..K/2` and `K/2..K`, each from `C = 0`, followed by exactly one `fp32` addition `p0 + p1`. At TP=2 rank r runs
  the chain over its own half and one AllSum adds the two. Each `matmul2d` instruction is an uninterpreted
  deterministic step function `step : Float32 -> kBlock -> Float32`. -/
section Nax
variable {κ : Type}

/-- One NAX chain: fold the K blocks in order, starting at the accumulator `init` (`C = 0` in the kernel). -/
def naxChain (step : Float32 → κ → Float32) (init : Float32) (ks : List κ) : Float32 := ks.foldl step init

/-- TP=1 with `split_k_half = True`: two chains from `C = 0` plus one `Float32` addition. -/
def naxTwoHalvesTP1 (step : Float32 → κ → Float32) (k0 k1 : List κ) : Float32 :=
  naxChain step 0 k0 + naxChain step 0 k1

/-- TP=1 with `split_k_half = False`: ONE chain over the whole K. -/
def naxSingleChainTP1 (step : Float32 → κ → Float32) (k0 k1 : List κ) : Float32 :=
  naxChain step 0 (k0 ++ k1)

/-- TP=2: rank r runs its own K/2 chain; AllSum "local first". -/
def naxTP2 (step : Float32 → κ → Float32) (k0 k1 : List κ) : RankPair Float32 :=
  allSumLocalFirst (· + ·) (naxChain step 0 k0) (naxChain step 0 k1)

/-- **`nax_two_half_chain_TP2_eq_TP1_Float32`:** both ranks of TP=2 return bit-identically the TP=1 value computed
    with `split_k_half = True`, for ANY deterministic NAX step function and any K split. -/
theorem nax_two_half_chain_TP2_eq_TP1_Float32 (step : Float32 → κ → Float32) (k0 k1 : List κ) :
    (naxTP2 step k0 k1).rank0 = naxTwoHalvesTP1 step k0 k1 ∧
      (naxTP2 step k0 k1).rank1 = naxTwoHalvesTP1 step k0 k1 := by
  refine ⟨rfl, ?_⟩
  show naxChain step 0 k1 + naxChain step 0 k0 = naxChain step 0 k0 + naxChain step 0 k1
  exact f32_add_comm _ _

/-- A single chain over the whole K continues in the accumulator of the first half (this is what
    `split_k_half = False` does, and what TP=2 can NOT reproduce). -/
theorem naxChain_append (step : Float32 → κ → Float32) (init : Float32) (k0 k1 : List κ) :
    naxChain step init (k0 ++ k1) = naxChain step (naxChain step init k0) k1 := by
  simp [naxChain, List.foldl_append]

end Nax

/-- Witness that the two variants differ in real `Float32`: with the K-block value `2^24, 1, 1, 1` and the
    additive step, one chain gives `2^24`, two half chains give `2^24 + 2`. Hence `split_k_half = True` is the
    one and only TP=1 mode that TP=2 reproduces. -/
theorem nax_single_chain_ne_two_halves_witness :
    naxSingleChainTP1 (fun c k => c + k) [16777216, 1] [1, 1] ≠
      naxTwoHalvesTP1 (fun c k => c + k) [16777216, 1] [1, 1] := by decide +kernel

/-- o_proj of the NAX layer as a vector layer (anchor of P2 to DetLayer v3): coordinate `j` of rank r is the chain
    over its own K/2 blocks `ks_r j`; TP=1 is the two-half-chain value. Both ranks equal TP=1 for ANY
    cross-coordinate `midFn`, `postFn` and the code-faithful MoE of P1. -/
theorem full_layer_vec_nax_TP2_eq_TP1_Float32 {κ ε : Type} (step : Float32 → κ → Float32)
    (leaf : List ε → Float32) (n : Nat) (ks0 ks1 : Nat → List κ)
    (midFn : List Float32 → List Float32) (postFn : List Float32 → List Float32 → List Float32)
    (fl fr : List Float32 → Nat → List ε)
    (hfl : ∀ z j, (fl z j).length = 2048) (_hfr : ∀ z j, (fr z j).length = 2048) :
    let e := layerVecTP2 (· + ·) midFn postFn
      (fun z => moePartVec (· + ·) 0 leaf n (fl z)) (fun z => moePartVec (· + ·) 0 leaf n (fr z))
      (coordVec n (fun j => naxChain step 0 (ks0 j))) (coordVec n (fun j => naxChain step 0 (ks1 j)))
    e.rank0 = layerVecTP1 midFn postFn (fun z => moeWholeVec (· + ·) 0 leaf n (fl z) (fr z))
        (coordVec n (fun j => naxTwoHalvesTP1 step (ks0 j) (ks1 j))) ∧
      e.rank1 = layerVecTP1 midFn postFn (fun z => moeWholeVec (· + ·) 0 leaf n (fl z) (fr z))
        (coordVec n (fun j => naxTwoHalvesTP1 step (ks0 j) (ks1 j))) :=
  layer_vec_TP2_eq_TP1 (· + ·) midFn postFn f32_add_comm _ _ _
    (fun z => moe_vec_sum_eq (· + ·) 0 leaf n (fl z) (fr z) (hfl z)) _ _ _
    (by rw [vecAdd_coordVec]; rfl)

end ZeroULP

/-! ## Axiom footprint of EVERY theorem (printed on every check) -/
#print axioms ZeroULP.treeSum_append
#print axioms ZeroULP.TP2_eq_TP1_tree
#print axioms ZeroULP.TP2_eq_TP1_tree_F
#print axioms ZeroULP.pairwise_append
#print axioms ZeroULP.length_pairwise
#print axioms ZeroULP.treeSum_succ_eq_pairwise
#print axioms ZeroULP.strideLoop_eq_treeSum
#print axioms ZeroULP.length_padLeaves
#print axioms ZeroULP.kTree_TP2_eq_TP1
#print axioms ZeroULP.kTree_TP2_both_ranks_fixedOrder
#print axioms ZeroULP.kTree_TP2_both_ranks_localFirst
#print axioms ZeroULP.denseRow_split
#print axioms ZeroULP.metal_nsimd8_is_tree
#print axioms ZeroULP.metal_nsimd4_is_tree
#print axioms ZeroULP.oproj_TP2_eq_TP1
#print axioms ZeroULP.masked_congr
#print axioms ZeroULP.sdpaToken_congr
#print axioms ZeroULP.Batch_Invariance_SDPA_S16
#print axioms ZeroULP.flatten_blocksAux
#print axioms ZeroULP.denseBM_eq_map
#print axioms ZeroULP.BM17_eq_BM1_Dense
#print axioms ZeroULP.propagates_ne
#print axioms ZeroULP.rounded_gap_ne
#print axioms ZeroULP.strict_1bit_sensitivity_condition
#print axioms ZeroULP.strict_1bit_sensitivity_localFirst
#print axioms ZeroULP.layer_batch_invariant
#print axioms ZeroULP.f32_not_associative
#print axioms ZeroULP.f32_tree_ne_linear
#print axioms ZeroULP.f32_localcombine_ne_naive
#print axioms ZeroULP.unpacked_add_comm
#print axioms ZeroULP.f32_add_comm
#print axioms ZeroULP.kTree_TP2_eq_TP1_Float32
#print axioms ZeroULP.TP2_eq_TP1_tree_Float32
#print axioms ZeroULP.expertLeaves_append
#print axioms ZeroULP.length_expertLeaves
#print axioms ZeroULP.moe_partition_complete
#print axioms ZeroULP.moe_sum_eq
#print axioms ZeroULP.moe_TP2_eq_TP1_fixedOrder
#print axioms ZeroULP.moe_TP2_eq_TP1
#print axioms ZeroULP.moe_top8_TP2_eq_TP1
#print axioms ZeroULP.moeF_TP2_eq_TP1
#print axioms ZeroULP.moe_TP2_eq_TP1_Float32
#print axioms ZeroULP.moe_top8_TP2_eq_TP1_Float32
#print axioms ZeroULP.moeF_TP2_eq_TP1_Float32
#print axioms ZeroULP.oproj_TP2_eq_TP1_Float32
#print axioms ZeroULP.layer_TP2_eq_TP1
#print axioms ZeroULP.layer_TP2_eq_TP1_Float32
#print axioms ZeroULP.layerF_TP2_eq_TP1_Float32
#print axioms ZeroULP.gap_ne
#print axioms ZeroULP.add_ne_left
#print axioms ZeroULP.add_ne_right
#print axioms ZeroULP.gapPropagates_propagates
#print axioms ZeroULP.strict_1bit_sensitivity_with_gap
#print axioms ZeroULP.strict_1bit_sensitivity_Float32_witness
#print axioms ZeroULP.strict_1bit_Float32_absorbed
#print axioms ZeroULP.chunk_geometry
#print axioms ZeroULP.length_chunks
#print axioms ZeroULP.chunks_append
#print axioms ZeroULP.chunkTree_split
#print axioms ZeroULP.moe_chunk32_TP2_eq_TP1
#print axioms ZeroULP.moe_chunk32_TP2_eq_TP1_fixedOrder
#print axioms ZeroULP.moe_chunk32_TP2_eq_TP1_Float32
#print axioms ZeroULP.moe_chunk32_seqSum_TP2_eq_TP1_Float32
#print axioms ZeroULP.f32_chunk_tree_ne_flat_tree
#print axioms ZeroULP.vecAdd_comm
#print axioms ZeroULP.vecAdd_coordVec
#print axioms ZeroULP.layer_vec_TP2_eq_TP1
#print axioms ZeroULP.oproj_vec_sum_eq
#print axioms ZeroULP.moe_vec_sum_eq
#print axioms ZeroULP.full_layer_vec_TP2_eq_TP1_Float32
#print axioms ZeroULP.nax_two_half_chain_TP2_eq_TP1_Float32
#print axioms ZeroULP.naxChain_append
#print axioms ZeroULP.nax_single_chain_ne_two_halves_witness
#print axioms ZeroULP.full_layer_vec_nax_TP2_eq_TP1_Float32
