/-
  Glypton 5.2 · Pista 2 (`p52-enrutado`) — Certificación Formal en Lean 4.36.0 (`VoiRouter52.lean`)

  Núcleo puro de Lean 4.36.0 (sin Mathlib, solo `Init`):
    - 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito sobre TODOS y CADA UNO de los teoremas y lemas declarados.

  Estructura en 3 Bloques Matemáticos (atacando el Límite 2 de Glypton 5.1):
    Bloque 1 · Cota dura del coste amortizado del Enrutador VoI con Controlador de Cuota CPU `q_max`
               (`voi_quota_cost_hard_bound`): para TODA distribución o flujo de entradas —incluyendo
               incertidumbre aleatoria 100 % adversarial— el coste medio nunca excede
               `c_fast + q_max * c_slow` (y `≤ 2.2×` en la instanciación cuantitativa de Glypton 5.2).
    Bloque 2 · Conservación exacta de monotonicidad energética `E(h_k) ≤ E(h_0)` bajo
               Warm-Start directo desde `E-Stitch` + Parada Temprana Monótona
               (`warmstart_early_stop_monotone`).
    Bloque 3 · Optimalidad del filtro VoI (`voi_filter_never_escalates_when_gain_le_cost`,
               `voi_filter_pointwise_optimal`, `voi_policy_batch_optimal`): nunca escalar
               si la ganancia esperada `≤ coste`, y dominancia de utilidad neta frente a
               cualquier política alternativa sobre cualquier lote de consultas.
-/

namespace VoiRouter52

-- =============================================================================
-- BLOQUE 1 · Cota Dura del Coste Amortizado bajo Controlador de Cuota CPU `q_max`
-- =============================================================================

/-- Paso de actualización de tokens del controlador de cuota determinista (token bucket entero
    con tasa racional `q_max = qNum / qDen` y capacidad máxima `burstCap`). -/
def quotaNextTok (qNum qDen burstCap : Nat) (want : Bool) (tok : Nat) : Nat :=
  let t' := min (tok + qNum) burstCap
  if want && decide (qDen ≤ t') then t' - qDen else t'

/-- Indica si la consulta actual efectivamente escala bajo la política `want` y la cuota. -/
def quotaDoesEsc (qNum qDen burstCap : Nat) (want : Bool) (tok : Nat) : Bool :=
  let t' := min (tok + qNum) burstCap
  want && decide (qDen ≤ t')

/-- Coste total acumulado del Enrutador VoI con cuota sobre un flujo arbitrario `qs : List Q`. -/
def quotaRunCost {Q : Type} (cFast cSlow qNum qDen burstCap : Nat)
    (wantEsc : Q → Bool) : Nat → List Q → Nat
  | _, [] => 0
  | tok, q :: rest =>
    let doEsc := quotaDoesEsc qNum qDen burstCap (wantEsc q) tok
    let nextTok := quotaNextTok qNum qDen burstCap (wantEsc q) tok
    (if doEsc then cFast + cSlow else cFast) +
      quotaRunCost cFast cSlow qNum qDen burstCap wantEsc nextTok rest

/-- Número total de escalaciones efectivas permitidas por el controlador de cuota. -/
def quotaEscCount {Q : Type} (qNum qDen burstCap : Nat)
    (wantEsc : Q → Bool) : Nat → List Q → Nat
  | _, [] => 0
  | tok, q :: rest =>
    let doEsc := quotaDoesEsc qNum qDen burstCap (wantEsc q) tok
    let nextTok := quotaNextTok qNum qDen burstCap (wantEsc q) tok
    (if doEsc then 1 else 0) + quotaEscCount qNum qDen burstCap wantEsc nextTok rest

/-- Tokens remanentes al final del flujo `qs`. -/
def quotaFinalTok {Q : Type} (qNum qDen burstCap : Nat)
    (wantEsc : Q → Bool) : Nat → List Q → Nat
  | tok, [] => tok
  | tok, q :: rest =>
    let nextTok := quotaNextTok qNum qDen burstCap (wantEsc q) tok
    quotaFinalTok qNum qDen burstCap wantEsc nextTok rest

/-- Lema 1.1 · Invariante exacto de conservación del token bucket:
    los tokens gastados en escalaciones (`nEsc * qDen`) más los remanentes (`finalTok`)
    NUNCA superan los tokens iniciales más los acreditados (`tok + N * qNum`). -/
theorem quota_token_conservation {Q : Type}
    (qNum qDen burstCap : Nat) (wantEsc : Q → Bool) (tok : Nat) (qs : List Q) :
    quotaEscCount qNum qDen burstCap wantEsc tok qs * qDen +
      quotaFinalTok qNum qDen burstCap wantEsc tok qs ≤
      tok + qs.length * qNum := by
  induction qs generalizing tok with
  | nil =>
    simp [quotaEscCount, quotaFinalTok]
  | cons q rest ih =>
    unfold quotaEscCount quotaFinalTok
    simp only [List.length_cons]
    have hNext := ih (quotaNextTok qNum qDen burstCap (wantEsc q) tok)
    unfold quotaDoesEsc quotaNextTok at *
    dsimp only at *
    have hMin : min (tok + qNum) burstCap ≤ tok + qNum := Nat.min_le_left (tok + qNum) burstCap
    cases hw : wantEsc q with
    | false =>
      simp only [hw, Bool.false_and, Bool.false_eq_true, ↓reduceIte, Nat.zero_add] at hNext ⊢
      have hMul : (rest.length + 1) * qNum = rest.length * qNum + qNum := by
        rw [Nat.add_mul, Nat.one_mul]
      rw [hMul]
      omega
    | true =>
      simp only [hw, Bool.true_and] at hNext ⊢
      by_cases hle : qDen ≤ min (tok + qNum) burstCap
      · simp only [hle, decide_true, ↓reduceIte] at hNext ⊢
        have hAdd1 : (1 + quotaEscCount qNum qDen burstCap wantEsc (min (tok + qNum) burstCap - qDen) rest) * qDen =
            qDen + quotaEscCount qNum qDen burstCap wantEsc (min (tok + qNum) burstCap - qDen) rest * qDen := by
          rw [Nat.add_mul, Nat.one_mul]
        have hMul : (rest.length + 1) * qNum = rest.length * qNum + qNum := by
          rw [Nat.add_mul, Nat.one_mul]
        rw [hAdd1, hMul]
        omega
      · simp only [hle, decide_false, Bool.false_eq_true, ↓reduceIte, Nat.zero_add] at hNext ⊢
        have hMul : (rest.length + 1) * qNum = rest.length * qNum + qNum := by
          rw [Nat.add_mul, Nat.one_mul]
        rw [hMul]
        omega

/-- Lema 1.2 · Cota dura sobre el número de escalaciones con ráfaga inicial `tok`. -/
theorem quota_escalations_hard_bound_with_burst {Q : Type}
    (qNum qDen burstCap : Nat) (wantEsc : Q → Bool) (tok : Nat) (qs : List Q) :
    quotaEscCount qNum qDen burstCap wantEsc tok qs * qDen ≤ tok + qs.length * qNum := by
  have h := quota_token_conservation qNum qDen burstCap wantEsc tok qs
  omega

/-- Lema 1.3 · Descomposición exacta del coste total del enrutador con cuota:
    `quotaRunCost = N * cFast + nEsc * cSlow`. -/
theorem quota_total_cost_eq {Q : Type}
    (cFast cSlow qNum qDen burstCap : Nat) (wantEsc : Q → Bool) (tok : Nat) (qs : List Q) :
    quotaRunCost cFast cSlow qNum qDen burstCap wantEsc tok qs =
      qs.length * cFast + quotaEscCount qNum qDen burstCap wantEsc tok qs * cSlow := by
  induction qs generalizing tok with
  | nil =>
    simp [quotaRunCost, quotaEscCount]
  | cons q rest ih =>
    unfold quotaRunCost quotaEscCount
    simp only [List.length_cons]
    rw [ih (quotaNextTok qNum qDen burstCap (wantEsc q) tok)]
    cases quotaDoesEsc qNum qDen burstCap (wantEsc q) tok with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
      rw [Nat.add_mul, Nat.one_mul]
      omega
    | true =>
      simp only [↓reduceIte]
      rw [Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.one_mul]
      omega

/-- Teorema 1.4 (Obligatorio · `voi_quota_cost_hard_bound`) · Cota dura del coste amortizado
    del Enrutador VoI con cuota `q_max = qNum / qDen` (`tok = 0`):
    para TODA distribución o secuencia de entradas `qs : List Q` y CUALQUIER compuerta
    `wantEsc : Q → Bool` (incluyendo incertidumbre aleatoria 100 % donde `wantEsc = fun _ => true`),
    el coste medio NUNCA excede `cFast + (qNum / qDen) * cSlow`:
      `qDen * quotaRunCost ≤ (qDen * cFast + qNum * cSlow) * N`. -/
theorem voi_quota_cost_hard_bound {Q : Type}
    (cFast cSlow qNum qDen burstCap : Nat)
    (wantEsc : Q → Bool) (qs : List Q) :
    qDen * quotaRunCost cFast cSlow qNum qDen burstCap wantEsc 0 qs ≤
      (qDen * cFast + qNum * cSlow) * qs.length := by
  rw [quota_total_cost_eq cFast cSlow qNum qDen burstCap wantEsc 0 qs]
  have hEsc : quotaEscCount qNum qDen burstCap wantEsc 0 qs * qDen ≤ qs.length * qNum := by
    have h0 := quota_escalations_hard_bound_with_burst qNum qDen burstCap wantEsc 0 qs
    omega
  have hLeft :
      qDen * (qs.length * cFast + quotaEscCount qNum qDen burstCap wantEsc 0 qs * cSlow) =
        (qDen * cFast) * qs.length +
          (quotaEscCount qNum qDen burstCap wantEsc 0 qs * qDen) * cSlow := by
    rw [Nat.mul_add]
    have ha : qDen * (qs.length * cFast) = (qDen * cFast) * qs.length := by
      rw [← Nat.mul_assoc, Nat.mul_comm qDen qs.length, Nat.mul_assoc,
          Nat.mul_comm qs.length (qDen * cFast)]
    have hb :
        qDen * (quotaEscCount qNum qDen burstCap wantEsc 0 qs * cSlow) =
          (quotaEscCount qNum qDen burstCap wantEsc 0 qs * qDen) * cSlow := by
      rw [← Nat.mul_assoc, Nat.mul_comm qDen (quotaEscCount qNum qDen burstCap wantEsc 0 qs)]
    rw [ha, hb]
  rw [hLeft]
  have hMul :
      (quotaEscCount qNum qDen burstCap wantEsc 0 qs * qDen) * cSlow ≤
        (qs.length * qNum) * cSlow :=
    Nat.mul_le_mul_right cSlow hEsc
  have hRearr : (qs.length * qNum) * cSlow = (qNum * cSlow) * qs.length := by
    rw [Nat.mul_assoc, Nat.mul_comm qs.length (qNum * cSlow)]
  rw [hRearr] at hMul
  rw [Nat.add_mul]
  exact Nat.add_le_add_left hMul ((qDen * cFast) * qs.length)

/-- Teorema 1.5 · Versión general con ráfaga inicial arbitraria `tok`:
    el término de ráfaga está estrictamente acotado por `tok * cSlow` (amortizándose como `O(1/N)`). -/
theorem voi_quota_cost_hard_bound_with_burst {Q : Type}
    (cFast cSlow qNum qDen burstCap tok : Nat)
    (wantEsc : Q → Bool) (qs : List Q) :
    qDen * quotaRunCost cFast cSlow qNum qDen burstCap wantEsc tok qs ≤
      (qDen * cFast + qNum * cSlow) * qs.length + tok * cSlow := by
  rw [quota_total_cost_eq cFast cSlow qNum qDen burstCap wantEsc tok qs]
  have hEsc := quota_escalations_hard_bound_with_burst qNum qDen burstCap wantEsc tok qs
  have hLeft :
      qDen * (qs.length * cFast + quotaEscCount qNum qDen burstCap wantEsc tok qs * cSlow) =
        (qDen * cFast) * qs.length +
          (quotaEscCount qNum qDen burstCap wantEsc tok qs * qDen) * cSlow := by
    rw [Nat.mul_add]
    have ha : qDen * (qs.length * cFast) = (qDen * cFast) * qs.length := by
      rw [← Nat.mul_assoc, Nat.mul_comm qDen qs.length, Nat.mul_assoc,
          Nat.mul_comm qs.length (qDen * cFast)]
    have hb :
        qDen * (quotaEscCount qNum qDen burstCap wantEsc tok qs * cSlow) =
          (quotaEscCount qNum qDen burstCap wantEsc tok qs * qDen) * cSlow := by
      rw [← Nat.mul_assoc, Nat.mul_comm qDen (quotaEscCount qNum qDen burstCap wantEsc tok qs)]
    rw [ha, hb]
  rw [hLeft]
  have hMul :
      (quotaEscCount qNum qDen burstCap wantEsc tok qs * qDen) * cSlow ≤
        (tok + qs.length * qNum) * cSlow :=
    Nat.mul_le_mul_right cSlow hEsc
  have hSplit : (tok + qs.length * qNum) * cSlow = tok * cSlow + (qNum * cSlow) * qs.length := by
    rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm qs.length (qNum * cSlow)]
  rw [hSplit] at hMul
  rw [Nat.add_mul]
  omega

/-- Corolario 1.6 · Especialización explícita bajo incertidumbre aleatoria 100 % adversarial
    (`wantEsc := fun _ => true`): la cota `cFast + q_max * cSlow` sigue siendo inquebrantable. -/
theorem voi_quota_100pct_aleatoric_hard_bound {Q : Type}
    (cFast cSlow qNum qDen burstCap : Nat) (qs : List Q) :
    qDen * quotaRunCost cFast cSlow qNum qDen burstCap (fun _ => true) 0 qs ≤
      (qDen * cFast + qNum * cSlow) * qs.length :=
  voi_quota_cost_hard_bound cFast cSlow qNum qDen burstCap (fun _ => true) qs

/-- Corolario 1.7 · Instanciación cuantitativa de Glypton 5.2 para `deep_chain`:
    en centésimas de `1×`, con `cFast = 20` (`0.20×`), `cSlow = 700` (`7.00×` tras Warm-Start +
    Early-Stop) y cuota `q_max = 25/100 = 0.25`, el coste medio sobre CUALQUIER flujo `qs`
    es `≤ 1.95× ≤ 2.20×` (`100 * totalCost ≤ 22000 * N`). -/
theorem voi_router_v52_deep_chain_below_2_2x {Q : Type}
    (burstCap : Nat) (wantEsc : Q → Bool) (qs : List Q) :
    100 * quotaRunCost 20 700 25 100 burstCap wantEsc 0 qs ≤ 22000 * qs.length := by
  have h1 := voi_quota_cost_hard_bound 20 700 25 100 burstCap wantEsc qs
  have h2 : (100 * 20 + 25 * 700) * qs.length ≤ 22000 * qs.length :=
    Nat.mul_le_mul_right qs.length (by decide)
  exact Nat.le_trans h1 h2


-- =============================================================================
-- BLOQUE 2 · Conservación de Monotonicidad Energética bajo Warm-Start + Early-Stop
-- =============================================================================

/-- Búsqueda de línea monótona desde índice `idx` con hasta `rem` reducciones `ω ← ω / 2`. -/
def backtrackFrom {State : Type} (E : State → Int) (propose : Nat → State)
    (cur : State) (idx : Nat) : Nat → State
  | 0 => cur
  | rem + 1 =>
    let cand := propose idx
    if E cand ≤ E cur then cand else backtrackFrom E propose cur (idx + 1) rem

/-- Paso de actualización monótona de `μPC` con presupuesto `maxTrials` de backtracking. -/
def backtrackStep {State : Type} (E : State → Int) (propose : Nat → State)
    (cur : State) (maxTrials : Nat) : State :=
  backtrackFrom E propose cur 0 maxTrials

/-- Lema 2.1 · `backtrackFrom` nunca incrementa la energía libre variacional `E`. -/
theorem backtrackFrom_monotone {State : Type}
    (E : State → Int) (propose : Nat → State) (cur : State) (rem idx : Nat) :
    E (backtrackFrom E propose cur idx rem) ≤ E cur := by
  induction rem generalizing idx with
  | zero =>
    exact Int.le_refl (E cur)
  | succ r ih =>
    unfold backtrackFrom
    dsimp only
    split
    · rename_i hle
      exact hle
    · exact ih (idx + 1)

/-- Lema 2.2 · Un paso de `backtrackStep` preserva `E(h_next) ≤ E(h_cur)`. -/
theorem backtrackStep_monotone {State : Type}
    (E : State → Int) (propose : Nat → State) (cur : State) (maxTrials : Nat) :
    E (backtrackStep E propose cur maxTrials) ≤ E cur :=
  backtrackFrom_monotone E propose cur maxTrials 0

/-- Relajación monótona con parada temprana (`shouldStop stepIdx hNext`):
    ejecuta barridos monótonos consecutivos y se detiene en cuanto la predicción/margen
    estabiliza o el descenso relativo cae por debajo de `ε_stop` (2–6 barridos). -/
def relaxEarlyStop {State : Type} (E : State → Int)
    (proposeAt : Nat → State → Nat → State)
    (shouldStop : Nat → State → Bool)
    (maxTrials : Nat) : Nat → Nat → State → State
  | 0, _, h => h
  | rem + 1, stepIdx, h =>
    let hNext := backtrackStep E (proposeAt stepIdx h) h maxTrials
    if shouldStop stepIdx hNext then
      hNext
    else
      relaxEarlyStop E proposeAt shouldStop maxTrials rem (stepIdx + 1) hNext

/-- Número efectivo de barridos ejecutados bajo parada temprana. -/
def relaxEarlyStopSweeps {State : Type} (E : State → Int)
    (proposeAt : Nat → State → Nat → State)
    (shouldStop : Nat → State → Bool)
    (maxTrials : Nat) : Nat → Nat → State → Nat
  | 0, _, _ => 0
  | rem + 1, stepIdx, h =>
    let hNext := backtrackStep E (proposeAt stepIdx h) h maxTrials
    if shouldStop stepIdx hNext then
      1
    else
      1 + relaxEarlyStopSweeps E proposeAt shouldStop maxTrials rem (stepIdx + 1) hNext

/-- Lema 2.3 · Invariante inductivo de `relaxEarlyStop` para cualquier estado inicial `h`. -/
theorem relaxEarlyStop_monotone {State : Type}
    (E : State → Int)
    (proposeAt : Nat → State → Nat → State)
    (shouldStop : Nat → State → Bool)
    (maxTrials rem stepIdx : Nat) (h : State) :
    E (relaxEarlyStop E proposeAt shouldStop maxTrials rem stepIdx h) ≤ E h := by
  induction rem generalizing stepIdx h with
  | zero =>
    exact Int.le_refl (E h)
  | succ r ih =>
    unfold relaxEarlyStop
    dsimp only
    have hStep : E (backtrackStep E (proposeAt stepIdx h) h maxTrials) ≤ E h :=
      backtrackStep_monotone E (proposeAt stepIdx h) h maxTrials
    split
    · exact hStep
    · have hTail := ih (stepIdx + 1) (backtrackStep E (proposeAt stepIdx h) h maxTrials)
      exact Int.le_trans hTail hStep

/-- Teorema 2.4 (Obligatorio · `warmstart_early_stop_monotone`) · Conservación de monotonicidad
    energética `E(h_k) ≤ E(h_0)` bajo Warm-Start directo desde `E-Stitch` (`h0 := warmStart hEst`)
    y Parada Temprana Monótona con cualquier predicado `shouldStop` y cualquier presupuesto
    `maxSweeps` (`0` fallos `ef > ei` garantizados!). -/
theorem warmstart_early_stop_monotone {EstState State : Type}
    (E : State → Int)
    (warmStart : EstState → State)
    (proposeAt : Nat → State → Nat → State)
    (shouldStop : Nat → State → Bool)
    (maxTrials maxSweeps : Nat) (hEst : EstState) :
    E (relaxEarlyStop E proposeAt shouldStop maxTrials maxSweeps 0 (warmStart hEst)) ≤
      E (warmStart hEst) :=
  relaxEarlyStop_monotone E proposeAt shouldStop maxTrials maxSweeps 0 (warmStart hEst)

/-- Teorema 2.5 · El número de barridos efectivos ejecutados por `relaxEarlyStop` nunca supera
    el presupuesto `maxSweeps`. -/
theorem warmstart_early_stop_sweeps_le_max {State : Type}
    (E : State → Int)
    (proposeAt : Nat → State → Nat → State)
    (shouldStop : Nat → State → Bool)
    (maxTrials rem stepIdx : Nat) (h : State) :
    relaxEarlyStopSweeps E proposeAt shouldStop maxTrials rem stepIdx h ≤ rem := by
  induction rem generalizing stepIdx h with
  | zero =>
    exact Nat.le_refl 0
  | succ r ih =>
    unfold relaxEarlyStopSweeps
    dsimp only
    split
    · omega
    · have hTail := ih (stepIdx + 1) (backtrackStep E (proposeAt stepIdx h) h maxTrials)
      omega

/-- Teorema 2.6 · Si el criterio de parada temprana se dispara en el primer barrido tras el
    warm-start, ejecuta exactamente 1 barrido y conserva `E(h_1) ≤ E(h_0)`. -/
theorem warmstart_early_stop_immediate_trigger {EstState State : Type}
    (E : State → Int)
    (warmStart : EstState → State)
    (proposeAt : Nat → State → Nat → State)
    (shouldStop : Nat → State → Bool)
    (maxTrials k : Nat) (hEst : EstState)
    (hTrig : shouldStop 0 (backtrackStep E (proposeAt 0 (warmStart hEst)) (warmStart hEst) maxTrials) = true) :
    relaxEarlyStopSweeps E proposeAt shouldStop maxTrials (k + 1) 0 (warmStart hEst) = 1 ∧
    E (relaxEarlyStop E proposeAt shouldStop maxTrials (k + 1) 0 (warmStart hEst)) ≤
      E (warmStart hEst) := by
  constructor
  · unfold relaxEarlyStopSweeps
    dsimp only
    rw [hTrig]
    rfl
  · exact warmstart_early_stop_monotone E warmStart proposeAt shouldStop maxTrials (k + 1) hEst

/-- Teorema 2.7 · Localidad telescópica bajo Warm-Start: una reducción local en la capa `k`
    con resto fijo `eRest` implica no-crecimiento de la energía libre global. -/
theorem warmstart_local_layer_monotone_global
    (eLocal eLocalNew eRest : Int) (hloc : eLocalNew ≤ eLocal) :
    eLocalNew + eRest ≤ eLocal + eRest := by
  omega


-- =============================================================================
-- BLOQUE 3 · Optimalidad del Filtro VoI (Nunca Escalar si Ganancia Esperada ≤ Coste)
-- =============================================================================

/-- Utilidad neta incremental de una decisión de enrutamiento `esc : Bool`:
    si escala (`true`), obtiene `expGain - escCost`; si permanece en `E-Stitch` (`false`), obtiene `0`. -/
def voiNetUtility (expGain escCost : Int) (esc : Bool) : Int :=
  if esc then expGain - escCost else 0

/-- Regla de filtro VoI óptimo: escala ÚNICAMENTE si la ganancia esperada supera estrictamente al coste. -/
def voiFilter (expGain escCost : Int) : Bool :=
  decide (escCost < expGain)

/-- Utilidad neta acumulada de una política de enrutamiento `π : Q → Bool` sobre un lote `qs`. -/
def batchNetUtility {Q : Type} (expGain escCost : Q → Int) (π : Q → Bool) : List Q → Int
  | [] => 0
  | q :: rest => voiNetUtility (expGain q) (escCost q) (π q) + batchNetUtility expGain escCost π rest

/-- Teorema 3.1 (Obligatorio · `voi_filter_never_escalates_when_gain_le_cost`) ·
    El filtro VoI NUNCA escala cuando la ganancia esperada es menor o igual al coste
    (`expGain ≤ escCost → voiFilter expGain escCost = false`). -/
theorem voi_filter_never_escalates_when_gain_le_cost (expGain escCost : Int)
    (hLe : expGain ≤ escCost) :
    voiFilter expGain escCost = false := by
  unfold voiFilter
  have hNot : ¬ (escCost < expGain) := by omega
  simp [hNot]

/-- Teorema 3.2 · Equivalencia exacta: el filtro VoI escala si y solo si la utilidad neta
    esperada es estrictamente positiva (`0 < expGain - escCost`). -/
theorem voi_filter_escalates_iff_positive_net_utility (expGain escCost : Int) :
    voiFilter expGain escCost = true ↔ 0 < expGain - escCost := by
  unfold voiFilter
  constructor
  · intro h
    have hlt : escCost < expGain := of_decide_eq_true h
    omega
  · intro h
    have hlt : escCost < expGain := by omega
    exact decide_eq_true hlt

/-- Teorema 3.3 (Optimalidad puntual) · Para CUALQUIER decisión alternativa `d : Bool`,
    el filtro VoI logra utilidad neta mayor o igual que `d`. -/
theorem voi_filter_pointwise_optimal (expGain escCost : Int) (d : Bool) :
    voiNetUtility expGain escCost d ≤
      voiNetUtility expGain escCost (voiFilter expGain escCost) := by
  unfold voiNetUtility voiFilter
  by_cases h : escCost < expGain
  · simp only [h, decide_true, ↓reduceIte]
    cases d with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      omega
    | true =>
      simp only [↓reduceIte]
      exact Int.le_refl (expGain - escCost)
  · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte]
    cases d with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact Int.le_refl 0
    | true =>
      simp only [↓reduceIte]
      omega

/-- Teorema 3.4 · El filtro VoI garantiza utilidad neta no negativa en cada consulta. -/
theorem voi_filter_nonnegative_utility (expGain escCost : Int) :
    0 ≤ voiNetUtility expGain escCost (voiFilter expGain escCost) := by
  have h := voi_filter_pointwise_optimal expGain escCost false
  simpa [voiNetUtility] using h

/-- Teorema 3.5 · En consultas de incertidumbre aleatoria irreducible (`expGain < escCost`),
    el filtro VoI domina ESTRICTAMENTE a escalar (`voiNetUtility true < voiNetUtility (voiFilter)`). -/
theorem voi_filter_strictly_beats_escalating_on_aleatoric (expGain escCost : Int)
    (hAleatoric : expGain < escCost) :
    voiNetUtility expGain escCost true <
      voiNetUtility expGain escCost (voiFilter expGain escCost) := by
  have hNo : voiFilter expGain escCost = false :=
    voi_filter_never_escalates_when_gain_le_cost expGain escCost (Int.le_of_lt hAleatoric)
  rw [hNo]
  unfold voiNetUtility
  simp only [↓reduceIte, Bool.false_eq_true]
  omega

/-- Teorema 3.6 (Optimalidad global por lote · `voi_policy_batch_optimal`) ·
    Sobre CUALQUIER lote de consultas `qs : List Q` y frente a CUALQUIER política alternativa
    `π : Q → Bool` (como escalar siempre o el enrutador v5.1 por margen fijo), la política VoI
    maximiza exactamente la utilidad neta total esperada. -/
theorem voi_policy_batch_optimal {Q : Type}
    (expGain escCost : Q → Int) (π : Q → Bool) (qs : List Q) :
    batchNetUtility expGain escCost π qs ≤
      batchNetUtility expGain escCost (fun q => voiFilter (expGain q) (escCost q)) qs := by
  induction qs with
  | nil =>
    exact Int.le_refl 0
  | cons q rest ih =>
    unfold batchNetUtility
    have hHead := voi_filter_pointwise_optimal (expGain q) (escCost q) (π q)
    omega

end VoiRouter52

-- =============================================================================
-- AUDITORÍA COMPLETA DE AXIOMAS (`#print axioms` en TODOS los teoremas y lemas)
-- =============================================================================
#print axioms VoiRouter52.quota_token_conservation
#print axioms VoiRouter52.quota_escalations_hard_bound_with_burst
#print axioms VoiRouter52.quota_total_cost_eq
#print axioms VoiRouter52.voi_quota_cost_hard_bound
#print axioms VoiRouter52.voi_quota_cost_hard_bound_with_burst
#print axioms VoiRouter52.voi_quota_100pct_aleatoric_hard_bound
#print axioms VoiRouter52.voi_router_v52_deep_chain_below_2_2x
#print axioms VoiRouter52.backtrackFrom_monotone
#print axioms VoiRouter52.backtrackStep_monotone
#print axioms VoiRouter52.relaxEarlyStop_monotone
#print axioms VoiRouter52.warmstart_early_stop_monotone
#print axioms VoiRouter52.warmstart_early_stop_sweeps_le_max
#print axioms VoiRouter52.warmstart_early_stop_immediate_trigger
#print axioms VoiRouter52.warmstart_local_layer_monotone_global
#print axioms VoiRouter52.voi_filter_never_escalates_when_gain_le_cost
#print axioms VoiRouter52.voi_filter_escalates_iff_positive_net_utility
#print axioms VoiRouter52.voi_filter_pointwise_optimal
#print axioms VoiRouter52.voi_filter_nonnegative_utility
#print axioms VoiRouter52.voi_filter_strictly_beats_escalating_on_aleatoric
#print axioms VoiRouter52.voi_policy_batch_optimal
