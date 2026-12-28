/-
  Glypton 5.1 · Pista 3 (`v51-enrutado`) — Certificación Formal en Lean 4.36.0 (`Enrutado51.lean`)

  Núcleo puro de Lean 4.36.0 (sin Mathlib, solo `Init`):
    - 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito sobre TODOS y CADA UNO de los teoremas y lemas declarados.

  Estructura en 3 Bloques Matemáticos:
    Bloque 1 · Monotonicidad energética garantizada de `μPC` bajo búsqueda de línea monótona
               con halving adaptativo de `ω` (`monotone_backtracking_never_increases_energy`).
    Bloque 2 · Cota de coste esperado del Enrutador Adaptativo (`adaptive_router_cost_bound`)
               y aceleración estricta por compresión física de saltos `E-Stitch`.
    Bloque 3 · Preservación de `0 %` error bajo relevo OOG (`Brújula-Dendrón` → biblioteca
               *Sleep* consolidada invariante a renombrado → `PureSym L# / SL^λ_=`)
               y abstención total en trampas extremas (`oog_handoff_preserves_zero_error`).
-/

namespace Enrutado51

-- =============================================================================
-- BLOQUE 1 · Monotonicidad Energética de `μPC` bajo Backtracking Monótono
-- =============================================================================

/-- Búsqueda de línea monótona desde índice `idx` con hasta `rem` intentos (halving `ω ← ω/2`):
    acepta la primera propuesta `cand` con `E cand ≤ E cur`; si ninguna mejora o empata,
    devuelve `cur` intacto (`ΔE = 0`). -/
def backtrackFrom {State : Type} (E : State → Int) (propose : Nat → State)
    (cur : State) (idx : Nat) : Nat → State
  | 0 => cur
  | rem + 1 =>
    let cand := propose idx
    if E cand ≤ E cur then cand else backtrackFrom E propose cur (idx + 1) rem

/-- Paso de búsqueda de línea monótona con tope `maxTrials` de reducciones `ω ← ω / 2`. -/
def backtrackStep {State : Type} (E : State → Int) (propose : Nat → State)
    (cur : State) (maxTrials : Nat) : State :=
  backtrackFrom E propose cur 0 maxTrials

/-- Lema 1.1 · Invariante inductivo de `backtrackFrom`: nunca incrementa la energía `E`. -/
theorem backtrackFrom_never_increases_energy {State : Type}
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

/-- Teorema 1.2 (Obligatorio) · Monotonicidad no-creciente de energía bajo *backtracking*
    monótono (`monotone_backtracking_never_increases_energy`):
    para CUALQUIER función de energía `E`, generador de propuestas `propose` (e.g. halving
    de `ω`), estado actual `cur` y presupuesto `maxTrials`, la energía NUNCA aumenta. -/
theorem monotone_backtracking_never_increases_energy {State : Type}
    (E : State → Int) (propose : Nat → State) (cur : State) (maxTrials : Nat) :
    E (backtrackStep E propose cur maxTrials) ≤ E cur :=
  backtrackFrom_never_increases_energy E propose cur maxTrials 0

/-- Teorema 1.3 · Descenso estricto si el primer intento ya reduce `E` estrictamente. -/
theorem monotone_backtracking_strict_first_hit {State : Type}
    (E : State → Int) (propose : Nat → State) (cur : State) (k : Nat)
    (hlt : E (propose 0) < E cur) :
    E (backtrackStep E propose cur (k + 1)) < E cur := by
  unfold backtrackStep backtrackFrom
  dsimp only
  have hle : E (propose 0) ≤ E cur := Int.le_of_lt hlt
  simp only [hle, ↓reduceIte]
  exact hlt

/-- Lema auxiliar para descenso estricto en el primer testigo `j` tras rechazar los `i < j`. -/
theorem backtrackFrom_strict_at_first_witness {State : Type}
    (E : State → Int) (propose : Nat → State) (cur : State)
    (rem idx offset : Nat)
    (hlt_rem : offset < rem)
    (hreject : ∀ t : Nat, t < offset → ¬ (E (propose (idx + t)) ≤ E cur))
    (hwit : E (propose (idx + offset)) < E cur) :
    E (backtrackFrom E propose cur idx rem) < E cur := by
  induction offset generalizing rem idx with
  | zero =>
    cases rem with
    | zero => omega
    | succ r =>
      unfold backtrackFrom
      dsimp only
      have hw0 : E (propose idx) < E cur := by simpa using hwit
      have hw0_le : E (propose idx) ≤ E cur := Int.le_of_lt hw0
      simp only [hw0_le, ↓reduceIte]
      exact hw0
  | succ m ih =>
    cases rem with
    | zero => omega
    | succ r =>
      unfold backtrackFrom
      dsimp only
      have hrej0 : ¬ (E (propose idx) ≤ E cur) := by
        have h0 := hreject 0 (Nat.zero_lt_succ m)
        simpa using h0
      simp only [hrej0, ↓reduceIte]
      apply ih r (idx + 1) (by omega)
      · intro t ht
        have hstep := hreject (t + 1) (Nat.succ_lt_succ ht)
        have hidx : idx + (t + 1) = (idx + 1) + t := by omega
        rw [← hidx]
        exact hstep
      · have hidx : idx + (m + 1) = (idx + 1) + m := by omega
        rw [← hidx]
        exact hwit

/-- Teorema 1.4 · Descenso energético estricto en el primer halving `j < maxTrials` que
    logra `E(propose j) < E cur` después de rechazar los pasos sobre-relajados anteriores. -/
theorem monotone_backtracking_strict_if_first_witness {State : Type}
    (E : State → Int) (propose : Nat → State) (cur : State) (maxTrials j : Nat)
    (hj : j < maxTrials)
    (hreject : ∀ i : Nat, i < j → ¬ (E (propose i) ≤ E cur))
    (hwit : E (propose j) < E cur) :
    E (backtrackStep E propose cur maxTrials) < E cur := by
  unfold backtrackStep
  apply backtrackFrom_strict_at_first_witness E propose cur maxTrials 0 j hj
  · intro t ht
    simpa using hreject t ht
  · simpa using hwit

/-- Relajación iterada de `T` barridos monótonos sobre los nodos de valor de `μPC`. -/
def relaxSweeps {State : Type} (E : State → Int)
    (proposeAt : Nat → State → Nat → State) (maxTrials : Nat) : Nat → State → State
  | 0, h => h
  | t + 1, h =>
    let hPrev := relaxSweeps E proposeAt maxTrials t h
    backtrackStep E (proposeAt t hPrev) hPrev maxTrials

/-- Teorema 1.5 · Cero fallos de descenso energético (`ef ≤ ei`) tras cualquier número
    arbitrario `T` de barridos monótonos (válido para toda profundidad `L` y toda época `ep`). -/
theorem monotone_relaxation_iterated_never_increases_energy {State : Type}
    (E : State → Int) (proposeAt : Nat → State → Nat → State)
    (maxTrials T : Nat) (h0 : State) :
    E (relaxSweeps E proposeAt maxTrials T h0) ≤ E h0 := by
  induction T with
  | zero =>
    exact Int.le_refl (E h0)
  | succ t ih =>
    unfold relaxSweeps
    dsimp only
    have hstep := monotone_backtracking_never_increases_energy
      E (proposeAt t (relaxSweeps E proposeAt maxTrials t h0))
      (relaxSweeps E proposeAt maxTrials t h0) maxTrials
    exact Int.le_trans hstep ih

/-- Teorema 1.6 · Localidad telescópica de `μPC`: si una actualización local de la capa `k`
    no incrementa `eLocal` y deja invariante el resto `eRest`, la energía global no aumenta. -/
theorem local_layer_monotone_implies_global_energy_monotone
    (eLocal eLocalNew eRest : Int) (hloc : eLocalNew ≤ eLocal) :
    eLocalNew + eRest ≤ eLocal + eRest := by
  omega

/-- Reducción repetida `ω ← ω / 2` (halving adaptativo en representación entera escalada). -/
def halveOmega : Nat → Nat → Nat
  | ω, 0 => ω
  | ω, k + 1 => halveOmega (ω / 2) k

/-- Teorema 1.7 · El halving adaptativo de `ω` es monótono no-creciente (`halveOmega ω k ≤ ω`)
    y estrictamente decreciente en el primer paso siempre que `ω > 0`. -/
theorem adaptive_omega_halving_monotone (ω k : Nat) :
    halveOmega ω k ≤ ω ∧ (0 < ω → halveOmega ω 1 < ω) := by
  constructor
  · induction k generalizing ω with
    | zero => exact Nat.le_refl ω
    | succ m ih =>
      unfold halveOmega
      have h1 : halveOmega (ω / 2) m ≤ ω / 2 := ih (ω / 2)
      have h2 : ω / 2 ≤ ω := Nat.div_le_self ω 2
      exact Nat.le_trans h1 h2
  · intro hpos
    change ω / 2 < ω
    omega


-- =============================================================================
-- BLOQUE 2 · Cota de Coste Esperado del Enrutador Adaptativo y `E-Stitch`
-- =============================================================================

/-- Coste de una consulta en el enrutador adaptativo:
    siempre ejecuta el camino rápido `cFast` (`E-Stitch`), y suma `cRef` (`μPC` monótono)
    únicamente cuando el predicado libre de etiquetas `escalate q = true`. -/
def queryRouterCost {Q : Type} (cFast cRef : Nat) (escalate : Q → Bool) (q : Q) : Nat :=
  if escalate q then cFast + cRef else cFast

/-- Coste acumulado del enrutador adaptativo sobre un lote de consultas `qs`. -/
def totalRouterCost {Q : Type} (cFast cRef : Nat) (escalate : Q → Bool) : List Q → Nat
  | [] => 0
  | q :: qs => queryRouterCost cFast cRef escalate q + totalRouterCost cFast cRef escalate qs

/-- Número de consultas escaladas al camino reflexivo `μPC` en el lote `qs`. -/
def escalatedCount {Q : Type} (escalate : Q → Bool) : List Q → Nat
  | [] => 0
  | q :: qs => (if escalate q then 1 else 0) + escalatedCount escalate qs

/-- Lema 2.1a · El número de escalaciones nunca supera el total de consultas `qs.length`. -/
theorem escalatedCount_le_length {Q : Type} (escalate : Q → Bool) (qs : List Q) :
    escalatedCount escalate qs ≤ qs.length := by
  induction qs with
  | nil => simp [escalatedCount]
  | cons q rest ih =>
    unfold escalatedCount
    simp only [List.length_cons]
    cases escalate q <;> simp <;> omega

/-- Teorema 2.1 · Descomposición exacta del coste total del enrutador adaptativo:
    `totalRouterCost = N * cFast + nEsc * cRef`. -/
theorem adaptive_router_total_cost_eq {Q : Type}
    (cFast cRef : Nat) (escalate : Q → Bool) (qs : List Q) :
    totalRouterCost cFast cRef escalate qs =
      qs.length * cFast + escalatedCount escalate qs * cRef := by
  induction qs with
  | nil =>
    simp [totalRouterCost, escalatedCount]
  | cons q rest ih =>
    unfold totalRouterCost escalatedCount queryRouterCost
    simp only [List.length_cons]
    rw [ih]
    cases escalate q with
    | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, Nat.zero_add, Nat.add_mul, Nat.one_mul]
      omega
    | true =>
      simp only [↓reduceIte, Nat.add_mul, Nat.one_mul]
      omega

/-- Teorema 2.2 (Obligatorio) · Cota de coste esperado del enrutador adaptativo
    (`adaptive_router_cost_bound`):
    si la fracción de escalación satisface `nEsc * D ≤ pNum * N` (es decir `p_esc ≤ pNum / D`)
    y la combinación `D * cFast + pNum * cRef ≤ cMaxScaled`, entonces el coste medio del
    enrutador está acotado por `cMaxScaled / D`:
      `D * totalRouterCost ≤ cMaxScaled * N`. -/
theorem adaptive_router_cost_bound {Q : Type}
    (cFast cRef D pNum cMaxScaled : Nat)
    (escalate : Q → Bool) (qs : List Q)
    (hRate : escalatedCount escalate qs * D ≤ pNum * qs.length)
    (hBudget : D * cFast + pNum * cRef ≤ cMaxScaled) :
    D * totalRouterCost cFast cRef escalate qs ≤ cMaxScaled * qs.length := by
  rw [adaptive_router_total_cost_eq cFast cRef escalate qs]
  have h1 :
      D * (qs.length * cFast + escalatedCount escalate qs * cRef) =
        (D * cFast) * qs.length + (escalatedCount escalate qs * D) * cRef := by
    rw [Nat.mul_add]
    have ha : D * (qs.length * cFast) = (D * cFast) * qs.length := by
      rw [← Nat.mul_assoc, Nat.mul_comm D qs.length, Nat.mul_assoc,
          Nat.mul_comm qs.length (D * cFast)]
    have hb : D * (escalatedCount escalate qs * cRef) = (escalatedCount escalate qs * D) * cRef := by
      rw [← Nat.mul_assoc, Nat.mul_comm D (escalatedCount escalate qs)]
    rw [ha, hb]
  rw [h1]
  have h2 : (escalatedCount escalate qs * D) * cRef ≤ (pNum * qs.length) * cRef :=
    Nat.mul_le_mul_right cRef hRate
  have h3 : (pNum * qs.length) * cRef = (pNum * cRef) * qs.length := by
    rw [Nat.mul_assoc, Nat.mul_comm qs.length cRef, ← Nat.mul_assoc]
  rw [h3] at h2
  have h4 :
      (D * cFast) * qs.length + (escalatedCount escalate qs * D) * cRef ≤
        (D * cFast + pNum * cRef) * qs.length := by
    rw [Nat.add_mul]
    exact Nat.add_le_add_left h2 ((D * cFast) * qs.length)
  have h5 : (D * cFast + pNum * cRef) * qs.length ≤ cMaxScaled * qs.length :=
    Nat.mul_le_mul_right qs.length hBudget
  exact Nat.le_trans h4 h5

/-- Corolario 2.2b · Instanciación cuantitativa de Glypton 5.1 (`< 2.5×` vs `17.4×`):
    en décimas de `1×`, con camino rápido `E-Stitch` de coste `4` (`0.4×`), `μPC` reflexivo
    de coste `170` (`17.0×`), y tasa de escalación `≤ 1/10` (`10 %`), el coste medio es
    `≤ 21/10 = 2.1×` (`10 * totalCost ≤ 210 * N ≤ 250 * N`, estrictamente `< 2.5×` frente
    a `17.4×` de `μPC` siempre activo). -/
theorem adaptive_router_glypton51_below_2_5x {Q : Type}
    (escalate : Q → Bool) (qs : List Q)
    (hRate : escalatedCount escalate qs * 10 ≤ 1 * qs.length) :
    10 * totalRouterCost 4 170 escalate qs ≤ 250 * qs.length :=
  adaptive_router_cost_bound 4 170 10 1 250 escalate qs hRate (by decide)

/-- Corolario 2.2c · Cota exacta en unidades `1×`: con camino rápido `≤ 1×` (`cFast = 1`),
    `μPC` reflexivo `15×` (`cRef = 15`) y escalación `≤ 10 %` (`D = 10, pNum = 1`),
    el coste esperado es `≤ 2.5×` (`10 * totalCost ≤ 25 * N`). -/
theorem adaptive_router_unit_scale_below_2_5x {Q : Type}
    (escalate : Q → Bool) (qs : List Q)
    (hRate : escalatedCount escalate qs * 10 ≤ 1 * qs.length) :
    10 * totalRouterCost 1 15 escalate qs ≤ 25 * qs.length :=
  adaptive_router_cost_bound 1 15 10 1 25 escalate qs hRate (by decide)

/-- Teorema 2.3 · El enrutador adaptativo es ESTRICTAMENTE más barato que `μPC` siempre
    activo siempre que `cRef > 0` y exista al menos una consulta resuelta por el camino rápido. -/
theorem adaptive_router_strictly_cheaper_than_always_reflective {Q : Type}
    (cFast cRef : Nat) (escalate : Q → Bool) (qs : List Q)
    (hRefPos : 0 < cRef)
    (hFastHit : escalatedCount escalate qs < qs.length) :
    totalRouterCost cFast cRef escalate qs < qs.length * (cFast + cRef) := by
  rw [adaptive_router_total_cost_eq cFast cRef escalate qs, Nat.mul_add]
  have hlt : escalatedCount escalate qs * cRef < qs.length * cRef :=
    Nat.mul_lt_mul_of_pos_right hFastHit hRefPos
  exact Nat.add_lt_add_left hlt (qs.length * cFast)

/-- Teorema 2.4 · Compresión física `E-Stitch` (`4*H → H` saltos, e.g. `16 → 4`):
    si `H > 0` y cada salto comprimido cuesta estrictamente menos que `4` capas completas
    (`cHop < 4 * cLayer`), el coste total de inferencia `E-Stitch` es estrictamente menor. -/
theorem estitch_hop_compression_strict_speedup (H cHop cLayer : Nat)
    (hH : 0 < H) (hHop : cHop < 4 * cLayer) :
    H * cHop < (4 * H) * cLayer := by
  have h1 : H * cHop < H * (4 * cLayer) := Nat.mul_lt_mul_of_pos_left hHop hH
  have h2 : H * (4 * cLayer) = (4 * H) * cLayer := by
    rw [← Nat.mul_assoc, Nat.mul_comm H 4, Nat.mul_assoc]
  rw [h2] at h1
  exact h1


-- =============================================================================
-- BLOQUE 3 · Preservación de `0 %` Error bajo Relevo OOG + Consolidación *Sleep*
-- =============================================================================

/-- Autómata determinista de Moore (representación canónica de una regla OOG consolidada). -/
structure MooreMachine (State Act Out : Type) where
  init : State
  step : State → Act → State
  out : State → Out

/-- Ejecución determinista de una traza de acciones desde el estado `s`. -/
def runState {S A O : Type} (m : MooreMachine S A O) : S → List A → S
  | s, [] => s
  | s, a :: rest => runState m (m.step s a) rest

/-- Salida producida por el autómata `m` tras consumir la traza `tr`. -/
def evalMachine {S A O : Type} (m : MooreMachine S A O) (tr : List A) : O :=
  m.out (runState m m.init tr)

/-- Isomorfismo por renombrado de símbolos `(φ, π, σ)` entre un nuevo mundo OOG `mNew`
    (con símbolos inéditos `A_new`, salidas `O_new`) y una regla canónica consolidada
    en *Sleep* `mCanon` (sobre `A_c`, `O_c`). -/
structure IsRenamingIso {SNew SCan ANew ACan ONew OCan : Type}
    (mNew : MooreMachine SNew ANew ONew)
    (mCanon : MooreMachine SCan ACan OCan)
    (φ : SNew → SCan) (π : ANew → ACan) (σ : OCan → ONew) : Prop where
  init_eq : φ mNew.init = mCanon.init
  step_eq : ∀ (s : SNew) (a : ANew), φ (mNew.step s a) = mCanon.step (φ s) (π a)
  out_eq  : ∀ (s : SNew), mNew.out s = σ (mCanon.out (φ s))

/-- Lema 3.1 · Un isomorfismo de renombrado conmuta con `runState` para trazas de
    longitud arbitraria. -/
theorem renaming_iso_preserves_runState {SNew SCan ANew ACan ONew OCan : Type}
    (mNew : MooreMachine SNew ANew ONew)
    (mCanon : MooreMachine SCan ACan OCan)
    (φ : SNew → SCan) (π : ANew → ACan) (σ : OCan → ONew)
    (hIso : IsRenamingIso mNew mCanon φ π σ)
    (tr : List ANew) (s : SNew) :
    φ (runState mNew s tr) = runState mCanon (φ s) (tr.map π) := by
  induction tr generalizing s with
  | nil =>
    rfl
  | cons a rest ih =>
    simp only [runState, List.map_cons]
    rw [ih (mNew.step s a), hIso.step_eq s a]

/-- Teorema 3.2 · Exactitud absoluta (`0 %` error) de la regla *Sleep* consolidada bajo
    renombrado arbitrario de símbolos (`sleep_consolidated_rule_exact_on_renamed_world`):
    para TODA traza `tr : List ANew`, evaluar la regla canónica vía `(π, σ)` coincide
    exactamente con la verdad del nuevo mundo OOG isomorfo `mNew`. -/
theorem sleep_consolidated_rule_exact_on_renamed_world {SNew SCan ANew ACan ONew OCan : Type}
    (mNew : MooreMachine SNew ANew ONew)
    (mCanon : MooreMachine SCan ACan OCan)
    (φ : SNew → SCan) (π : ANew → ACan) (σ : OCan → ONew)
    (hIso : IsRenamingIso mNew mCanon φ π σ)
    (tr : List ANew) :
    σ (evalMachine mCanon (tr.map π)) = evalMachine mNew tr := by
  unfold evalMachine
  rw [hIso.out_eq (runState mNew mNew.init tr)]
  rw [renaming_iso_preserves_runState mNew mCanon φ π σ hIso tr mNew.init]
  rw [hIso.init_eq]

/-- Enrutador de relevo OOG en 3 etapas:
    1) `compass` (`Brújula-Dendrón`),
    2) `sleepLib` (reglas OOG consolidadas invariantes a renombrado, `< 2 ms`, sin `L#`),
    3) `puresym` (`PureSym L# / SL^λ_=` bajo demanda con abstención calibrada). -/
def oogHandoffRouter {Q Out : Type}
    (compass sleepLib puresym : Q → Option Out) (q : Q) : Option Out :=
  match compass q with
  | some y => some y
  | none =>
    match sleepLib q with
    | some y => some y
    | none => puresym q

/-- Teorema 3.3 (Obligatorio) · Preservación exacta de `0 %` error selectivo bajo relevo
    OOG + consolidación *Sleep* (`oog_handoff_preserves_zero_error`):
    si las tres etapas satisfacen corrección selectiva (`some y → y = truth q`, pudiendo
    abstenerse devolviendo `none`), entonces la composición completa emite `0` errores. -/
theorem oog_handoff_preserves_zero_error {Q Out : Type}
    (truth : Q → Out)
    (compass sleepLib puresym : Q → Option Out)
    (hComp : ∀ q y, compass q = some y → y = truth q)
    (hSleep : ∀ q y, sleepLib q = some y → y = truth q)
    (hPure : ∀ q y, puresym q = some y → y = truth q) :
    ∀ q y, oogHandoffRouter compass sleepLib puresym q = some y → y = truth q := by
  intro q y hOut
  unfold oogHandoffRouter at hOut
  cases hc : compass q with
  | some yc =>
    rw [hc] at hOut
    injection hOut with hy
    subst hy
    exact hComp q yc hc
  | none =>
    rw [hc] at hOut
    cases hs : sleepLib q with
    | some ys =>
      rw [hs] at hOut
      injection hOut with hy
      subst hy
      exact hSleep q ys hs
    | none =>
      rw [hs] at hOut
      exact hPure q y hOut

/-- Teorema 3.4 · Cuando `Brújula-Dendrón` abstiene en un mundo OOG isomorfo y la biblioteca
    *Sleep* resuelve la consulta vía renombrado verificado, `oogHandoffRouter` emite la respuesta
    exacta SIN invocar ni depender de `PureSym L#`. -/
theorem oog_handoff_bypasses_lsharp_when_sleep_resolves {Q Out : Type}
    (compass sleepLib puresym1 puresym2 : Q → Option Out) (q : Q) (y : Out)
    (hCompNone : compass q = none)
    (hSleepSome : sleepLib q = some y) :
    oogHandoffRouter compass sleepLib puresym1 q = some y ∧
    oogHandoffRouter compass sleepLib puresym1 q =
      oogHandoffRouter compass sleepLib puresym2 q := by
  unfold oogHandoffRouter
  rw [hCompNone, hSleepSome]
  exact ⟨rfl, rfl⟩

/-- Teorema 3.5 · Abstención total (`100 %`, `0` errores) en trampas extremas OOG
    (`coupled_product |Q|=56`, `combination_lock d=8`) cuando las 3 etapas abstienen. -/
theorem oog_extreme_trap_full_abstention {Q Out : Type}
    (compass sleepLib puresym : Q → Option Out) (q : Q)
    (hComp : compass q = none)
    (hSleep : sleepLib q = none)
    (hPure : puresym q = none) :
    oogHandoffRouter compass sleepLib puresym q = none := by
  unfold oogHandoffRouter
  rw [hComp, hSleep, hPure]

/-- Guarda de consenso entre dos reglas candidatas consolidadas: emite solo si coinciden. -/
def consensusGuard {Out : Type} [DecidableEq Out] (r1 r2 : Option Out) : Option Out :=
  match r1, r2 with
  | some y1, some y2 => if y1 = y2 then some y1 else none
  | _, _ => none

/-- Teorema 3.6 · La guarda de consenso preserva `0 %` error selectivo: si al menos una
    de las dos candidatas es correcta cuando responde, cualquier emisión consensuada es exacta. -/
theorem consensus_guard_preserves_zero_error {Out : Type} [DecidableEq Out]
    (truth : Out) (r1 r2 : Option Out)
    (hSound1 : ∀ y, r1 = some y → y = truth) :
    ∀ y, consensusGuard r1 r2 = some y → y = truth := by
  intro y hOut
  unfold consensusGuard at hOut
  cases hr1 : r1 with
  | none =>
    rw [hr1] at hOut
    contradiction
  | some y1 =>
    cases hr2 : r2 with
    | none =>
      rw [hr1, hr2] at hOut
      contradiction
    | some y2 =>
      rw [hr1, hr2] at hOut
      dsimp only at hOut
      split at hOut
      · injection hOut with hy
        subst hy
        exact hSound1 y1 hr1
      · contradiction

/-- Teorema 3.7 · Cierre extremo a extremo: si `sleepLib` evalúa una regla canónica consolidada
    `mCanon` vía isomorfismo de renombrado `(φ, π, σ)` sobre un mundo OOG inédito `mNew`,
    el enrutador de relevo OOG preserva exactamente `0 %` error sobre toda traza `tr`. -/
theorem oog_end_to_end_renamed_sleep_zero_error {SNew SCan ANew ACan ONew OCan : Type}
    (mNew : MooreMachine SNew ANew ONew)
    (mCanon : MooreMachine SCan ACan OCan)
    (φ : SNew → SCan) (π : ANew → ACan) (σ : OCan → ONew)
    (hIso : IsRenamingIso mNew mCanon φ π σ)
    (compass puresym : List ANew → Option ONew)
    (hComp : ∀ tr y, compass tr = some y → y = evalMachine mNew tr)
    (hPure : ∀ tr y, puresym tr = some y → y = evalMachine mNew tr) :
    let sleepLib : List ANew → Option ONew := fun tr => some (σ (evalMachine mCanon (tr.map π)))
    ∀ tr y, oogHandoffRouter compass sleepLib puresym tr = some y → y = evalMachine mNew tr := by
  intro sleepLib
  apply oog_handoff_preserves_zero_error (evalMachine mNew) compass sleepLib puresym hComp _ hPure
  intro tr y hs
  dsimp only [sleepLib] at hs
  injection hs with hy
  rw [← hy]
  exact sleep_consolidated_rule_exact_on_renamed_world mNew mCanon φ π σ hIso tr

end Enrutado51

-- =============================================================================
-- AUDITORÍA COMPLETA DE AXIOMAS (`#print axioms` en TODOS los teoremas y lemas)
-- =============================================================================
#print axioms Enrutado51.backtrackFrom_never_increases_energy
#print axioms Enrutado51.monotone_backtracking_never_increases_energy
#print axioms Enrutado51.monotone_backtracking_strict_first_hit
#print axioms Enrutado51.backtrackFrom_strict_at_first_witness
#print axioms Enrutado51.monotone_backtracking_strict_if_first_witness
#print axioms Enrutado51.monotone_relaxation_iterated_never_increases_energy
#print axioms Enrutado51.local_layer_monotone_implies_global_energy_monotone
#print axioms Enrutado51.adaptive_omega_halving_monotone
#print axioms Enrutado51.escalatedCount_le_length
#print axioms Enrutado51.adaptive_router_total_cost_eq
#print axioms Enrutado51.adaptive_router_cost_bound
#print axioms Enrutado51.adaptive_router_glypton51_below_2_5x
#print axioms Enrutado51.adaptive_router_unit_scale_below_2_5x
#print axioms Enrutado51.adaptive_router_strictly_cheaper_than_always_reflective
#print axioms Enrutado51.estitch_hop_compression_strict_speedup
#print axioms Enrutado51.renaming_iso_preserves_runState
#print axioms Enrutado51.sleep_consolidated_rule_exact_on_renamed_world
#print axioms Enrutado51.oog_handoff_preserves_zero_error
#print axioms Enrutado51.oog_handoff_bypasses_lsharp_when_sleep_resolves
#print axioms Enrutado51.oog_extreme_trap_full_abstention
#print axioms Enrutado51.consensus_guard_preserves_zero_error
#print axioms Enrutado51.oog_end_to_end_renamed_sleep_zero_error
