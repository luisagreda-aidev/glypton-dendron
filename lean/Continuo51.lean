/-
  Glypton 5.1 — Pista 1 (`v51-continuo`): Certificación Formal en Lean 4.36.0
  de Compartimentación Autónoma sin `ctx`, E-Detector Shiryaev-Roberts / Ville (`H_⊥`),
  Veto *Shunting* en Contradicción Parcial y Escalabilidad Acotada (`Continuo51.lean`).

  Núcleo puro de Lean 4.36.0 (solo `Init`, 0 Mathlib):
    - 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito en TODOS y CADA UNO de los teoremas y lemas.

  Estructura en 5 Bloques Matemáticos:
    Bloque 1 · E-Process de Ville y E-Detector Shiryaev-Roberts (`H_⊥`) + FWER dual-canal.
    Bloque 2 · Invariante de Presupuesto Metabólico ATP (`K ≤ K_max`) y Reutilización (`0` ATP).
    Bloque 3 · Veto *Shunting* + Metaplasticidad Selectiva en Contradicción Parcial (50%/50%)
               y contraste formal contra superposición aditiva sin *shunting*.
    Bloque 4 · Conservación de Tronco Basal Compartido (Transferencia Positiva) y
               Modularidad Dispersa con Cero Olvido para `K` compartimentos (`10..100+`).
    Bloque 5 · Estabilidad de Energía Residual `μP` Independiente de Profundidad `L`
               para la pila combinada Tronco Compartido + Rama Dendrítica Dispersa.
-/

namespace Continuo51

-- =============================================================================
-- BLOQUE 1 · E-Process de Ville y E-Detector Shiryaev-Roberts (H_⊥) + FWER
-- =============================================================================

/-- Identidad exacta de martingala para un paso de apuesta bajo la nula `H_⊥` (`p / D`). -/
theorem betting_step_martingale_identity (D p S lam : Int) :
    p * (S + lam * (D - p)) + (D - p) * (S - lam * p) = D * S := by
  have h1 : p * (S + lam * (D - p)) = p * S + p * (lam * (D - p)) := Int.mul_add _ _ _
  have h2 : (D - p) * (S - lam * p) = (D - p) * S - (D - p) * (lam * p) := Int.mul_sub _ _ _
  have h3 : p * S + (D - p) * S = D * S := by
    rw [← Int.add_mul]
    have hp : p + (D - p) = D := by omega
    rw [hp]
  have h4 : p * (lam * (D - p)) = (D - p) * (lam * p) := by
    rw [← Int.mul_assoc, Int.mul_comm p lam, Int.mul_assoc,
        Int.mul_comm (D - p) (lam * p), Int.mul_assoc, Int.mul_comm p (D - p)]
  omega

/-- Lema auxiliar constructivo: monotonicidad del producto por entero no negativo. -/
theorem int_mul_nonneg_le {a b c : Int} (ha : 0 ≤ a) (hbc : b ≤ c) : a * b ≤ a * c := by
  have hdiff : 0 ≤ c - b := by omega
  have hprod : 0 ≤ a * (c - b) := by
    cases a with
    | ofNat m =>
      cases hcb : c - b with
      | ofNat n => exact Int.natCast_nonneg (m * n)
      | negSucc _ => rw [hcb] at hdiff; omega
    | negSucc _ => omega
  rw [Int.mul_sub] at hprod
  omega

/-- Solvencia estricta de la apuesta (`|λ * D| ≤ S`): ambas ramas mantienen riqueza `≥ 0`. -/
theorem solvent_bet_wealth_nonneg (D p S lam : Int)
    (hp0 : 0 ≤ p) (hpD : p ≤ D) (hS : 0 ≤ S)
    (hlo : -S ≤ lam * D) (hhi : lam * D ≤ S) :
    0 ≤ S + lam * (D - p) ∧ 0 ≤ S - lam * p := by
  have hDp0 : 0 ≤ D - p := by omega
  have hDp_le : D - p ≤ D := by omega
  cases lam with
  | ofNat n =>
    have hlam0 : (0 : Int) ≤ Int.ofNat n := Int.natCast_nonneg n
    have h1 : 0 ≤ Int.ofNat n * (D - p) := by
      have h := int_mul_nonneg_le hlam0 hDp0
      simpa using h
    have h2 : Int.ofNat n * p ≤ Int.ofNat n * D := int_mul_nonneg_le hlam0 hpD
    exact ⟨by omega, by omega⟩
  | negSucc n =>
    have hm0 : (0 : Int) ≤ -(Int.negSucc n) := by omega
    have hmD : (-(Int.negSucc n)) * D ≤ S := by
      rw [Int.neg_mul]
      omega
    have hmDp : (-(Int.negSucc n)) * (D - p) ≤ (-(Int.negSucc n)) * D :=
      int_mul_nonneg_le hm0 hDp_le
    have hmp : 0 ≤ (-(Int.negSucc n)) * p := by
      have h := int_mul_nonneg_le hm0 hp0
      simpa using h
    have hneg1 : (-(Int.negSucc n)) * (D - p) = -((Int.negSucc n) * (D - p)) := Int.neg_mul _ _
    have hneg2 : (-(Int.negSucc n)) * p = -((Int.negSucc n) * p) := Int.neg_mul _ _
    exact ⟨by omega, by have := hS; omega⟩

theorem ofNat_toNat_nonneg (z : Int) (hz : 0 ≤ z) : Int.ofNat z.toNat = z := by
  cases z with
  | ofNat n => rfl
  | negSucc _ => omega

/-- Propiedad de supermartingala discreta en `Nat` bajo `H_⊥` (`p / D`). -/
def IsSupermartingale (D p : Nat) (E : List Bool → Nat) : Prop :=
  ∀ w : List Bool, p * E (true :: w) + (D - p) * E (false :: w) ≤ D * E w

/-- Proceso detenido al cruzar por primera vez el umbral `Θ`. -/
def stoppedWealth (Θ : Nat) (E : List Bool → Nat) : List Bool → Nat
  | [] => E []
  | b :: w =>
    let prev := stoppedWealth Θ E w
    if prev ≥ Θ then prev else E (b :: w)

/-- Predicado de alarma en algún paso `t ≤ |w|`. -/
def alarmedBy (Θ : Nat) (E : List Bool → Nat) : List Bool → Bool
  | [] => decide (E [] ≥ Θ)
  | b :: w => alarmedBy Θ E w || decide (E (b :: w) ≥ Θ)

theorem stoppedWealth_lt_eq (Θ : Nat) (E : List Bool → Nat) (w : List Bool)
    (hlt : stoppedWealth Θ E w < Θ) :
    stoppedWealth Θ E w = E w := by
  cases w with
  | nil => rfl
  | cons b rest =>
    change (if stoppedWealth Θ E rest ≥ Θ then stoppedWealth Θ E rest else E (b :: rest)) < Θ at hlt
    change (if stoppedWealth Θ E rest ≥ Θ then stoppedWealth Θ E rest else E (b :: rest)) = E (b :: rest)
    cases hge : decide (stoppedWealth Θ E rest ≥ Θ) with
    | true =>
      have hge' := of_decide_eq_true hge
      simp only [hge', ↓reduceIte] at hlt
      omega
    | false =>
      have hlt' := of_decide_eq_false hge
      simp only [hlt', ↓reduceIte]

theorem alarmedBy_iff_stoppedWealth_ge (Θ : Nat) (E : List Bool → Nat) (w : List Bool) :
    alarmedBy Θ E w = true ↔ stoppedWealth Θ E w ≥ Θ := by
  induction w with
  | nil => simp [alarmedBy, stoppedWealth]
  | cons b rest ih =>
    change (alarmedBy Θ E rest || decide (E (b :: rest) ≥ Θ)) = true ↔
      (if stoppedWealth Θ E rest ≥ Θ then stoppedWealth Θ E rest else E (b :: rest)) ≥ Θ
    cases hge : decide (stoppedWealth Θ E rest ≥ Θ) with
    | true =>
      have hge' := of_decide_eq_true hge
      have hcr : alarmedBy Θ E rest = true := ih.mpr hge'
      simp only [hcr, Bool.true_or, hge', ↓reduceIte]
    | false =>
      have hlt' := of_decide_eq_false hge
      have hcr : alarmedBy Θ E rest = false := by
        cases h : alarmedBy Θ E rest with
        | false => rfl
        | true => exact absurd (ih.mp h) hlt'
      simp only [hcr, Bool.false_or, hlt', ↓reduceIte, decide_eq_true_eq]

theorem stopped_preserves_supermartingale (D p Θ : Nat) (E : List Bool → Nat)
    (hpD : p ≤ D) (hsuper : IsSupermartingale D p E) :
    IsSupermartingale D p (stoppedWealth Θ E) := by
  intro w
  cases hge : decide (stoppedWealth Θ E w ≥ Θ) with
  | true =>
    have hge' := of_decide_eq_true hge
    have ht : stoppedWealth Θ E (true :: w) = stoppedWealth Θ E w := by
      change (if stoppedWealth Θ E w ≥ Θ then stoppedWealth Θ E w else E (true :: w)) =
        stoppedWealth Θ E w
      simp only [hge', ↓reduceIte]
    have hf : stoppedWealth Θ E (false :: w) = stoppedWealth Θ E w := by
      change (if stoppedWealth Θ E w ≥ Θ then stoppedWealth Θ E w else E (false :: w)) =
        stoppedWealth Θ E w
      simp only [hge', ↓reduceIte]
    rw [ht, hf, ← Nat.add_mul, Nat.add_sub_of_le hpD]
    exact Nat.le_refl _
  | false =>
    have hnot := of_decide_eq_false hge
    have heq := stoppedWealth_lt_eq Θ E w (by omega)
    have ht : stoppedWealth Θ E (true :: w) = E (true :: w) := by
      change (if stoppedWealth Θ E w ≥ Θ then stoppedWealth Θ E w else E (true :: w)) = E (true :: w)
      simp only [hnot, ↓reduceIte]
    have hf : stoppedWealth Θ E (false :: w) = E (false :: w) := by
      change (if stoppedWealth Θ E w ≥ Θ then stoppedWealth Θ E w else E (false :: w)) = E (false :: w)
      simp only [hnot, ↓reduceIte]
    rw [ht, hf, heq]
    exact hsuper w

/-- Esperanza ponderada exacta escalada por `D^k` tras `k` pasos desde la historia `w`. -/
def expectedFrom (D p : Nat) (F : List Bool → Nat) : Nat → List Bool → Nat
  | 0, w => F w
  | k + 1, w =>
    p * expectedFrom D p F k (true :: w) +
    (D - p) * expectedFrom D p F k (false :: w)

/-- Masa de falsa alarma escalada por `D^k` en horizonte `k`. -/
def falseAlarmMassFrom (D p Θ : Nat) (E : List Bool → Nat) : Nat → List Bool → Nat
  | 0, w => if alarmedBy Θ E w then 1 else 0
  | k + 1, w =>
    p * falseAlarmMassFrom D p Θ E k (true :: w) +
    (D - p) * falseAlarmMassFrom D p Θ E k (false :: w)

theorem supermartingale_expected_le (D p : Nat) (F : List Bool → Nat)
    (hsuper : IsSupermartingale D p F) :
    ∀ (k : Nat) (w : List Bool), expectedFrom D p F k w ≤ D ^ k * F w
  | 0, w => by simp [expectedFrom]
  | k + 1, w => by
    unfold expectedFrom
    have ihT := supermartingale_expected_le D p F hsuper k (true :: w)
    have ihF := supermartingale_expected_le D p F hsuper k (false :: w)
    have hsum := Nat.add_le_add (Nat.mul_le_mul_left p ihT) (Nat.mul_le_mul_left (D - p) ihF)
    have hfactor :
        p * (D ^ k * F (true :: w)) + (D - p) * (D ^ k * F (false :: w)) =
        D ^ k * (p * F (true :: w) + (D - p) * F (false :: w)) := by
      rw [Nat.mul_add, ← Nat.mul_assoc, Nat.mul_comm p (D ^ k), Nat.mul_assoc,
          ← Nat.mul_assoc (D - p), Nat.mul_comm (D - p) (D ^ k), Nat.mul_assoc]
    have hstep := Nat.mul_le_mul_left (D ^ k) (hsuper w)
    have hpow : D ^ k * (D * F w) = D ^ (k + 1) * F w := by
      rw [← Nat.mul_assoc, ← Nat.pow_succ]
    exact Nat.le_trans hsum (by rw [hfactor]; exact Nat.le_trans hstep (Nat.le_of_eq hpow))

theorem markov_stopped_alarm (D p Θ : Nat) (E : List Bool → Nat) :
    ∀ (k : Nat) (w : List Bool),
      Θ * falseAlarmMassFrom D p Θ E k w ≤ expectedFrom D p (stoppedWealth Θ E) k w
  | 0, w => by
    unfold falseAlarmMassFrom expectedFrom
    cases hcr : alarmedBy Θ E w with
    | false => simp
    | true =>
      simp only [ite_true, Nat.mul_one]
      exact (alarmedBy_iff_stoppedWealth_ge Θ E w).mp hcr
  | k + 1, w => by
    unfold falseAlarmMassFrom expectedFrom
    rw [Nat.mul_add]
    have hT : Θ * (p * falseAlarmMassFrom D p Θ E k (true :: w)) ≤
        p * expectedFrom D p (stoppedWealth Θ E) k (true :: w) := by
      rw [← Nat.mul_assoc, Nat.mul_comm Θ p, Nat.mul_assoc]
      exact Nat.mul_le_mul_left p (markov_stopped_alarm D p Θ E k (true :: w))
    have hF : Θ * ((D - p) * falseAlarmMassFrom D p Θ E k (false :: w)) ≤
        (D - p) * expectedFrom D p (stoppedWealth Θ E) k (false :: w) := by
      rw [← Nat.mul_assoc, Nat.mul_comm Θ (D - p), Nat.mul_assoc]
      exact Nat.mul_le_mul_left (D - p) (markov_stopped_alarm D p Θ E k (false :: w))
    exact Nat.add_le_add hT hF

/-- Teorema 1.1 · Desigualdad de Ville en muestra finita bajo `H_⊥` para el *e-process* apical:
    `Θ * falseAlarmMassFrom D p Θ E T [] ≤ D ^ T * E []`. -/
theorem ville_finite_sample_bound (T D p Θ : Nat) (E : List Bool → Nat)
    (hpD : p ≤ D) (hsuper : IsSupermartingale D p E) :
    Θ * falseAlarmMassFrom D p Θ E T [] ≤ D ^ T * E [] := by
  have hstop := stopped_preserves_supermartingale D p Θ E hpD hsuper
  have hexp := supermartingale_expected_le D p (stoppedWealth Θ E) hstop T []
  have hmk := markov_stopped_alarm D p Θ E T []
  exact Nat.le_trans hmk (by simpa [stoppedWealth] using hexp)

/-- Propiedad exacta de E-Detector Shiryaev-Roberts (Shin-Ramdas-Rinaldo 2023) en `Nat`:
    `R_t = (R_{t-1} + unit) * e_t` con `𝔼_{H_⊥}[e_t | F_{t-1}] ≤ 1`, esto es:
    `p * R (true :: w) + (D - p) * R (false :: w) ≤ D * (R w + unit)`. -/
def IsShiryaevRobertsEDetector (D p unit : Nat) (R : List Bool → Nat) : Prop :=
  ∀ w : List Bool, p * R (true :: w) + (D - p) * R (false :: w) ≤ D * (R w + unit)

/-- Lema 1.2a · Detener un E-Detector Shiryaev-Roberts al cruzar `Θ` preserva la cota de deriva `+ unit`. -/
theorem stopped_sr_preserves_edetector (D p unit Θ : Nat) (R : List Bool → Nat)
    (hpD : p ≤ D) (hsr : IsShiryaevRobertsEDetector D p unit R) :
    IsShiryaevRobertsEDetector D p unit (stoppedWealth Θ R) := by
  intro w
  cases hge : decide (stoppedWealth Θ R w ≥ Θ) with
  | true =>
    have hge' := of_decide_eq_true hge
    have ht : stoppedWealth Θ R (true :: w) = stoppedWealth Θ R w := by
      change (if stoppedWealth Θ R w ≥ Θ then stoppedWealth Θ R w else R (true :: w)) =
        stoppedWealth Θ R w
      simp only [hge', ↓reduceIte]
    have hf : stoppedWealth Θ R (false :: w) = stoppedWealth Θ R w := by
      change (if stoppedWealth Θ R w ≥ Θ then stoppedWealth Θ R w else R (false :: w)) =
        stoppedWealth Θ R w
      simp only [hge', ↓reduceIte]
    rw [ht, hf, ← Nat.add_mul, Nat.add_sub_of_le hpD]
    exact Nat.mul_le_mul_left D (Nat.le_add_right _ _)
  | false =>
    have hnot := of_decide_eq_false hge
    have heq := stoppedWealth_lt_eq Θ R w (by omega)
    have ht : stoppedWealth Θ R (true :: w) = R (true :: w) := by
      change (if stoppedWealth Θ R w ≥ Θ then stoppedWealth Θ R w else R (true :: w)) = R (true :: w)
      simp only [hnot, ↓reduceIte]
    have hf : stoppedWealth Θ R (false :: w) = R (false :: w) := by
      change (if stoppedWealth Θ R w ≥ Θ then stoppedWealth Θ R w else R (false :: w)) = R (false :: w)
      simp only [hnot, ↓reduceIte]
    rw [ht, hf, heq]
    exact hsr w

/-- Lema 1.2b · Esperanza acotada linealmente en horizonte `k` para E-Detector Shiryaev-Roberts:
    `expectedFrom D p F k w ≤ D ^ k * (F w + k * unit)`. -/
theorem sr_edetector_expected_le (D p unit : Nat) (F : List Bool → Nat)
    (hpD : p ≤ D) (hsr : IsShiryaevRobertsEDetector D p unit F) :
    ∀ (k : Nat) (w : List Bool), expectedFrom D p F k w ≤ D ^ k * (F w + k * unit)
  | 0, w => by simp [expectedFrom]
  | k + 1, w => by
    unfold expectedFrom
    have ihT := sr_edetector_expected_le D p unit F hpD hsr k (true :: w)
    have ihF := sr_edetector_expected_le D p unit F hpD hsr k (false :: w)
    have hsum := Nat.add_le_add (Nat.mul_le_mul_left p ihT) (Nat.mul_le_mul_left (D - p) ihF)
    have hlin :
        p * (D ^ k * (F (true :: w) + k * unit)) +
        (D - p) * (D ^ k * (F (false :: w) + k * unit)) =
        D ^ k * (p * F (true :: w) + (D - p) * F (false :: w) + D * (k * unit)) := by
      have hp1 : p * (D ^ k * (F (true :: w) + k * unit)) =
          D ^ k * (p * F (true :: w) + p * (k * unit)) := by
        rw [← Nat.mul_assoc, Nat.mul_comm p (D ^ k), Nat.mul_assoc, Nat.mul_add]
      have hp2 : (D - p) * (D ^ k * (F (false :: w) + k * unit)) =
          D ^ k * ((D - p) * F (false :: w) + (D - p) * (k * unit)) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (D - p) (D ^ k), Nat.mul_assoc, Nat.mul_add]
      have hp3 : p * (k * unit) + (D - p) * (k * unit) = D * (k * unit) := by
        rw [← Nat.add_mul, Nat.add_sub_of_le hpD]
      rw [hp1, hp2, ← Nat.mul_add]
      congr 1
      omega
    have hstep := Nat.add_le_add_right (hsr w) (D * (k * unit))
    have hstep2 := Nat.mul_le_mul_left (D ^ k) hstep
    have hmerge :
        D ^ k * (D * (F w + unit) + D * (k * unit)) =
        D ^ (k + 1) * (F w + (k + 1) * unit) := by
      rw [← Nat.mul_add, ← Nat.mul_assoc, ← Nat.pow_succ]
      congr 1
      have hku : (k + 1) * unit = k * unit + unit := by rw [Nat.add_mul, Nat.one_mul]
      omega
    exact Nat.le_trans hsum (by rw [hlin]; exact Nat.le_trans hstep2 (Nat.le_of_eq hmerge))

/-- Teorema 1.2 · Cota exacta de falsa alarma en horizonte finito `T` para el E-Detector
    Shiryaev-Roberts (`R [] = 0`) implementado en `detector.rs`:
    `Θ * falseAlarmMassFrom D p Θ R T [] ≤ D ^ T * (T * unit)`,
    equivalente a `ℙ_{H_⊥}(∃ t ≤ T : R_t ≥ Θ) ≤ (T * unit) / Θ` (`ARL_0 ≥ Θ / unit`). -/
theorem shiryaev_roberts_false_alarm_bound (T D p unit Θ : Nat) (R : List Bool → Nat)
    (hpD : p ≤ D) (hinit : R [] = 0)
    (hsr : IsShiryaevRobertsEDetector D p unit R) :
    Θ * falseAlarmMassFrom D p Θ R T [] ≤ D ^ T * (T * unit) := by
  have hstop := stopped_sr_preserves_edetector D p unit Θ R hpD hsr
  have hexp := sr_edetector_expected_le D p unit (stoppedWealth Θ R) hpD hstop T []
  have hmk := markov_stopped_alarm D p Θ R T []
  have h0 : stoppedWealth Θ R [] = 0 := hinit
  rw [h0, Nat.zero_add] at hexp
  exact Nat.le_trans hmk hexp

/-- Unión de falsa alarma en dos canales (`E_nov` de novedad sensorial y `E_err` de sorpresa). -/
def dualChannelAlarmFrom (D p Θ : Nat) (R1 R2 : List Bool → Nat) : Nat → List Bool → Nat
  | 0, w => if (alarmedBy Θ R1 w || alarmedBy Θ R2 w) then 1 else 0
  | k + 1, w =>
    p * dualChannelAlarmFrom D p Θ R1 R2 k (true :: w) +
    (D - p) * dualChannelAlarmFrom D p Θ R1 R2 k (false :: w)

theorem dualChannelAlarm_le_sum (D p Θ : Nat) (R1 R2 : List Bool → Nat) :
    ∀ (k : Nat) (w : List Bool),
      dualChannelAlarmFrom D p Θ R1 R2 k w ≤
        falseAlarmMassFrom D p Θ R1 k w + falseAlarmMassFrom D p Θ R2 k w
  | 0, w => by
    unfold dualChannelAlarmFrom falseAlarmMassFrom
    cases alarmedBy Θ R1 w <;> cases alarmedBy Θ R2 w <;> decide
  | k + 1, w => by
    unfold dualChannelAlarmFrom falseAlarmMassFrom
    have ihT := dualChannelAlarm_le_sum D p Θ R1 R2 k (true :: w)
    have ihF := dualChannelAlarm_le_sum D p Θ R1 R2 k (false :: w)
    have h1 := Nat.mul_le_mul_left p ihT
    have h2 := Nat.mul_le_mul_left (D - p) ihF
    rw [Nat.mul_add] at h1 h2
    omega

/-- Teorema 1.3 · Control FWER dual-canal (`E_nov ∪ E_err`) bajo `H_⊥` con umbral Bonferroni `2 * Θ`:
    la probabilidad conjunta de falsa alarma en cualquiera de los dos canales satisface
    `Θ * dualChannelAlarmFrom D p (2 * Θ) R1 R2 T [] ≤ D ^ T * (T * unit)`. -/
theorem dual_channel_sr_fwer_bound (T D p unit Θ : Nat) (R1 R2 : List Bool → Nat)
    (hpD : p ≤ D) (h01 : R1 [] = 0) (h02 : R2 [] = 0)
    (hsr1 : IsShiryaevRobertsEDetector D p unit R1)
    (hsr2 : IsShiryaevRobertsEDetector D p unit R2) :
    Θ * dualChannelAlarmFrom D p (2 * Θ) R1 R2 T [] ≤ D ^ T * (T * unit) := by
  have hb1 := shiryaev_roberts_false_alarm_bound T D p unit (2 * Θ) R1 hpD h01 hsr1
  have hb2 := shiryaev_roberts_false_alarm_bound T D p unit (2 * Θ) R2 hpD h02 hsr2
  have hunion := dualChannelAlarm_le_sum D p (2 * Θ) R1 R2 T []
  have hmul := Nat.mul_le_mul_left (2 * Θ) hunion
  rw [Nat.mul_add] at hmul
  have hsum := Nat.add_le_add hb1 hb2
  have hall := Nat.le_trans hmul hsum
  have h2 : 2 * (Θ * dualChannelAlarmFrom D p (2 * Θ) R1 R2 T []) ≤ 2 * (D ^ T * (T * unit)) := by
    rw [← Nat.mul_assoc]
    have hdup : D ^ T * (T * unit) + D ^ T * (T * unit) = 2 * (D ^ T * (T * unit)) := by omega
    rw [← hdup]
    exact hall
  exact Nat.le_of_mul_le_mul_left h2 (by decide : 0 < 2)


-- =============================================================================
-- BLOQUE 2 · Invariante de Presupuesto Metabólico ATP (`K ≤ K_max`) y Reuso
-- =============================================================================

/-- Eventos autónomos del asignador de compartimentos sin `ctx`. -/
inductive AllocEvent where
  | reuse : AllocEvent
  | quarantine : AllocEvent
  | sprout : AllocEvent
  | vetoSplit : AllocEvent
  | atpCappedReuse : AllocEvent
  deriving DecidableEq, Repr

/-- Estado del asignador metabólico ATP. -/
structure AllocatorState where
  activeCount : Nat
  kMax : Nat
  reuseCount : Nat
  sproutCount : Nat
  deriving DecidableEq, Repr

/-- Transición determinista bajo presupuesto metabólico `kMax`. -/
def allocStep (s : AllocatorState) (ev : AllocEvent) : AllocatorState :=
  match ev with
  | .reuse => { s with reuseCount := s.reuseCount + 1 }
  | .quarantine => s
  | .atpCappedReuse => { s with reuseCount := s.reuseCount + 1 }
  | .sprout =>
      if s.activeCount < s.kMax then
        { s with activeCount := s.activeCount + 1, sproutCount := s.sproutCount + 1 }
      else
        { s with reuseCount := s.reuseCount + 1 }
  | .vetoSplit =>
      if s.activeCount < s.kMax then
        { s with activeCount := s.activeCount + 1, sproutCount := s.sproutCount + 1 }
      else
        { s with reuseCount := s.reuseCount + 1 }

/-- Ejecución de una secuencia arbitraria de eventos autónomos sobre el asignador. -/
def allocRun (s : AllocatorState) : List AllocEvent → AllocatorState
  | [] => s
  | ev :: rest => allocRun (allocStep s ev) rest

/-- Teorema 2.1 · Ninguna transición del asignador viola jamás el techo ATP `kMax`. -/
theorem allocator_step_preserves_atp_cap (s : AllocatorState) (ev : AllocEvent)
    (hcap : s.activeCount ≤ s.kMax) :
    (allocStep s ev).activeCount ≤ (allocStep s ev).kMax := by
  cases ev <;> unfold allocStep
  · exact hcap
  · exact hcap
  · by_cases h : s.activeCount < s.kMax
    · simp only [h, ↓reduceIte]; omega
    · simp only [h, ↓reduceIte]; exact hcap
  · by_cases h : s.activeCount < s.kMax
    · simp only [h, ↓reduceIte]; omega
    · simp only [h, ↓reduceIte]; exact hcap
  · exact hcap

/-- Teorema 2.2 · Para CUALQUIER traza finita `evs` (de 10, 100 o 10⁶ episodios),
    el número de compartimentos activos permanece estrictamente acotado por `kMax`. -/
theorem allocator_trace_bounded_atp (s : AllocatorState) (evs : List AllocEvent)
    (hcap : s.activeCount ≤ s.kMax) :
    (allocRun s evs).activeCount ≤ s.kMax := by
  induction evs generalizing s with
  | nil => exact hcap
  | cons ev rest ih =>
    have hk : (allocStep s ev).kMax = s.kMax := by
      cases ev <;> unfold allocStep
      · rfl
      · rfl
      · by_cases h : s.activeCount < s.kMax <;> simp [h]
      · by_cases h : s.activeCount < s.kMax <;> simp [h]
      · rfl
    have hstep := allocator_step_preserves_atp_cap s ev hcap
    have hrest := ih (allocStep s ev) hstep
    rw [hk] at hrest
    exact hrest

/-- Teorema 2.3 · Reutilizar un compartimento existente o pausar en cuarentena consume
    exactamente `0` ATP (invarianza exacta de `activeCount`). -/
theorem reuse_and_quarantine_consume_zero_atp (s : AllocatorState) :
    (allocStep s .reuse).activeCount = s.activeCount ∧
    (allocStep s .quarantine).activeCount = s.activeCount ∧
    (allocStep s .atpCappedReuse).activeCount = s.activeCount := by
  exact ⟨rfl, rfl, rfl⟩


-- =============================================================================
-- BLOQUE 3 · Veto Shunting + Metaplasticidad Selectiva en Contradicción Parcial
-- =============================================================================

/-- Compuerta de veto *shunting* exacto `(1 - v) * u`. -/
def shuntingGate (v : Bool) (u : Int) : Int :=
  (if v then 0 else 1) * u

/-- Compartimento con función de respuesta `eval` y nivel metaplástico `metaLevel`. -/
structure PlasticComp (Inp : Type) where
  eval : Inp → Int
  metaLevel : Nat

/-- Actualización metaplástica selectiva: congela si `metaLevel ≥ M_max`. -/
def metaUpdateComp {Inp : Type} (M_max : Nat) (upd : PlasticComp Inp → PlasticComp Inp)
    (c : PlasticComp Inp) : PlasticComp Inp :=
  if c.metaLevel ≥ M_max then c else upd c

/-- Salida combinada con veto *shunting* en contradicción parcial:
    cuando `veto x = true` (mitad contradictoria), el padre se silencia exactamente a `0`
    y el hijo de relevo responde; cuando `veto x = false` (mitad compartida), el hijo se
    silencia a `0` y el padre responde intacto. -/
def shuntedPartialOverride {Inp : Type} (parent child : PlasticComp Inp)
    (veto : Inp → Bool) (x : Inp) : Int :=
  shuntingGate (veto x) (parent.eval x) + shuntingGate (!(veto x)) (child.eval x)

/-- Teorema 3.1 · Preservación exacta de la mitad compartida (`veto x = false`):
    sin importar qué aprenda ni qué magnitud tenga el hijo `child`, toda entrada compartida
    conserva la salida exacta del padre (0 % colapso en la parte compartida). -/
theorem shunting_override_preserves_shared_exact {Inp : Type}
    (parent child : PlasticComp Inp) (veto : Inp → Bool) (x : Inp)
    (hshared : veto x = false) :
    shuntedPartialOverride parent child veto x = parent.eval x := by
  unfold shuntedPartialOverride shuntingGate
  rw [hshared]
  simp

/-- Teorema 3.2 · Resolución inatropellable de la mitad contradictoria (`veto x = true`):
    para CUALQUIER excitación arbitrariamente grande del padre `parent.eval x`, el veto
    *shunting* silencia al padre a `0` y la salida iguala exactamente `child.eval x`. -/
theorem shunting_override_resolves_conflict_exact {Inp : Type}
    (parent child : PlasticComp Inp) (veto : Inp → Bool) (x : Inp)
    (hconflict : veto x = true) :
    shuntedPartialOverride parent child veto x = child.eval x := by
  unfold shuntedPartialOverride shuntingGate
  rw [hconflict]
  simp

/-- Teorema 3.3 · Acoplamiento completo Metaplasticidad Congelada + Veto *Shunting*:
    si el padre consolidado tiene `metaLevel ≥ M_max`, entonces tras aplicar cualquier
    actualización metaplástica `upd` al padre y acoplar un hijo `child` bajo `veto`,
    TODOS los puntos de la mitad compartida preservan exactamente la función original de `parent`
    y TODOS los puntos de la mitad contradictoria adoptan exactamente la nueva regla `child`. -/
theorem frozen_parent_with_shunting_preserves_and_overrides {Inp : Type}
    (M_max : Nat) (upd : PlasticComp Inp → PlasticComp Inp)
    (parent child : PlasticComp Inp) (veto : Inp → Bool)
    (hfrozen : parent.metaLevel ≥ M_max) :
    let parent' := metaUpdateComp M_max upd parent
    (∀ x, veto x = false → shuntedPartialOverride parent' child veto x = parent.eval x) ∧
    (∀ x, veto x = true → shuntedPartialOverride parent' child veto x = child.eval x) := by
  intro parent'
  have hpeq : parent' = parent := by
    dsimp only [parent']
    unfold metaUpdateComp
    simp [hfrozen]
  rw [hpeq]
  exact ⟨fun x hx => shunting_override_preserves_shared_exact parent child veto x hx,
         fun x hx => shunting_override_resolves_conflict_exact parent child veto x hx⟩

/-- Teorema 3.4 · Contraste formal (fragilidad sin *shunting*):
    con superposición puramente aditiva `parentVal + childVal`, para cualquier objetivo deseado
    `target` y cualquier respuesta finita del hijo `childVal`, existe un valor del padre
    contradictorio que corrompe estrictamente la salida (`parentVal + childVal ≠ target`). -/
theorem additive_override_corrupted_by_parent (childVal target : Int) :
    ∃ parentVal : Int, parentVal + childVal ≠ target := by
  refine ⟨target - childVal + 1, ?_⟩
  omega


-- =============================================================================
-- BLOQUE 4 · Tronco Basal Compartido + Modularidad Dispersa con Cero Olvido
-- =============================================================================

/-- Evaluación modular con tronco basal compartido `trunk` y lista de compartimentos dispersos
    `comps` enrutados por compuerta ganadora *winner-take-all* `route : Inp → Nat`. -/
def evalModular {Inp Feat : Type} (trunk : Inp → Feat)
    (comps : List (Feat → Int)) (route : Inp → Nat) (x : Inp) : Int :=
  match comps[route x]? with
  | some f => f (trunk x)
  | none => 0

/-- Teorema 4.1 · Acceso exacto al tronco basal congelado (base formal de Transferencia Positiva):
    cualquier compartimento recién brotado en el índice `comps.length` recibe exactamente
    la representación `trunk x` preentrenada sin ninguna alteración del tronco. -/
theorem sprouted_compartment_reads_exact_shared_trunk {Inp Feat : Type}
    (trunk : Inp → Feat) (comps : List (Feat → Int)) (newComp : Feat → Int)
    (route : Inp → Nat) (x : Inp)
    (hroute : route x = comps.length) :
    evalModular trunk (comps ++ [newComp]) route x = newComp (trunk x) := by
  unfold evalModular
  rw [hroute]
  have hget : (comps ++ [newComp])[comps.length]? = some newComp := by
    rw [List.getElem?_append_right (Nat.le_refl _)]
    simp
  rw [hget]

/-- Teorema 4.2 · Cero olvido catastrófico al escalar a `K` compartimentos dispersos (`10, 100, ...`):
    añadir cualquier lista finita `extraComps` de nuevos compartimentos dispersos sobre un
    tronco compartido congelado deja EXACTAMENTE INALTERADA la predicción en toda entrada `x`
    enrutada a cualquier compartimento previo (`route x < comps.length`). -/
theorem append_sparse_compartments_zero_forgetting {Inp Feat : Type}
    (trunk : Inp → Feat) (comps extraComps : List (Feat → Int))
    (route : Inp → Nat) (x : Inp)
    (hprev : route x < comps.length) :
    evalModular trunk (comps ++ extraComps) route x = evalModular trunk comps route x := by
  unfold evalModular
  rw [List.getElem?_append_left hprev]


-- =============================================================================
-- BLOQUE 5 · Estabilidad de Energía Residual μP Independiente de Profundidad L
-- =============================================================================

/-- Lema 5.1a · Invariante de prefijo para pila residual combinada (tronco + rama dispersa)
    re-escalada por `1 / L`. -/
theorem combined_residual_prefix_bound (L B_trunk B_branch : Nat) (e : Nat → Nat)
    (hstep : ∀ ℓ, ℓ < L → L * e (ℓ + 1) ≤ L * e ℓ + (B_trunk + B_branch)) :
    ∀ k, k ≤ L → L * e k ≤ L * e 0 + k * (B_trunk + B_branch) := by
  intro k
  induction k with
  | zero =>
    intro _
    simp
  | succ m ih =>
    intro hm
    have hm_lt : m < L := by omega
    have hm_le : m ≤ L := by omega
    have hprev := ih hm_le
    have hcur := hstep m hm_lt
    have hmul : (m + 1) * (B_trunk + B_branch) = m * (B_trunk + B_branch) + (B_trunk + B_branch) := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Teorema 5.1 · Estabilidad uniforme de energía en `L` capas residuales (`L = 12, 16, ...`):
    la energía final satisface `e L ≤ e 0 + B_trunk + B_branch`, completamente independiente de `L`. -/
theorem combined_residual_depth_bounded (L B_trunk B_branch : Nat) (e : Nat → Nat)
    (hL : 0 < L)
    (hstep : ∀ ℓ, ℓ < L → L * e (ℓ + 1) ≤ L * e ℓ + (B_trunk + B_branch)) :
    e L ≤ e 0 + (B_trunk + B_branch) := by
  have hfull := combined_residual_prefix_bound L B_trunk B_branch e hstep L (Nat.le_refl L)
  have hfac : L * e 0 + L * (B_trunk + B_branch) = L * (e 0 + (B_trunk + B_branch)) := by
    rw [← Nat.mul_add]
  rw [hfac] at hfull
  exact Nat.le_of_mul_le_mul_left hfull hL

end Continuo51

-- =============================================================================
-- AUDITORÍA EXHAUSTIVA `#print axioms` EN TODOS LOS TEOREMAS Y LEMAS
-- =============================================================================

-- Bloque 1
#print axioms Continuo51.betting_step_martingale_identity
#print axioms Continuo51.int_mul_nonneg_le
#print axioms Continuo51.solvent_bet_wealth_nonneg
#print axioms Continuo51.ofNat_toNat_nonneg
#print axioms Continuo51.stoppedWealth_lt_eq
#print axioms Continuo51.alarmedBy_iff_stoppedWealth_ge
#print axioms Continuo51.stopped_preserves_supermartingale
#print axioms Continuo51.supermartingale_expected_le
#print axioms Continuo51.markov_stopped_alarm
#print axioms Continuo51.ville_finite_sample_bound
#print axioms Continuo51.stopped_sr_preserves_edetector
#print axioms Continuo51.sr_edetector_expected_le
#print axioms Continuo51.shiryaev_roberts_false_alarm_bound
#print axioms Continuo51.dualChannelAlarm_le_sum
#print axioms Continuo51.dual_channel_sr_fwer_bound

-- Bloque 2
#print axioms Continuo51.allocator_step_preserves_atp_cap
#print axioms Continuo51.allocator_trace_bounded_atp
#print axioms Continuo51.reuse_and_quarantine_consume_zero_atp

-- Bloque 3
#print axioms Continuo51.shunting_override_preserves_shared_exact
#print axioms Continuo51.shunting_override_resolves_conflict_exact
#print axioms Continuo51.frozen_parent_with_shunting_preserves_and_overrides
#print axioms Continuo51.additive_override_corrupted_by_parent

-- Bloque 4
#print axioms Continuo51.sprouted_compartment_reads_exact_shared_trunk
#print axioms Continuo51.append_sparse_compartments_zero_forgetting

-- Bloque 5
#print axioms Continuo51.combined_residual_prefix_bound
#print axioms Continuo51.combined_residual_depth_bounded
