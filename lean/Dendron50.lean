/-
  Glypton 5.0 — Certificación Formal en Lean 4.36.0 de la Neurona Matemáticamente Pura
  («Dendrón Formal») y los 3 Muros (`Dendron50.lean`)

  Núcleo puro de Lean 4.36.0 (sin Mathlib, solo `Init`):
    - 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito sobre TODOS y CADA UNO de los teoremas y lemas declarados.

  Estructura en 6 Bloques Matemáticos:
    Bloque 1 · Expresividad de 1 solo Dendrón vs Perceptrón:
               imposibilidad de XOR para perceptrón lineal, existencia constructiva de 1 rama
               `dCaAP` para XOR, umbral exacto `AVISOS` `k` (e intervalo `[k_lo, k_hi]`),
               paridad `n`-bits en 1 solo Dendrón, y discriminación exacta de orden temporal
               por retardos de cable (`A→B ≠ B→A` con la misma bolsa de eventos).
    Bloque 2 · Asimetría Basal–Apical (Larkum — Cero Alucinación Apical):
               rama basal nula implica potencial somático `0` y no-disparo para cualquier
               modulación apical arbitraria; monotonicidad general y bicondicional estricto
               de amplificación apical si y solo si existe evidencia basal positiva.
    Bloque 3 · Inhibición por Derivación (Veto *Shunting* Exacto):
               contraste formal con resta aditiva (siempre atropellable) frente a veto
               *shunting* inatropellable para cualquier excitación `u`, atenuación divisiva
               monótona, composición de vetos múltiples y preservación somática del veto.
    Bloque 4 · Muro 1 (Inmunidad Anti-Ruido y Cero Olvido):
               supermartingala discreta en `Nat`/`Int`, parada opcional y desigualdad de Ville
               en muestra finita para *betting e-process* de espinas lábiles en cuarentena bajo
               `H_0`, cota FWER bajo techo metabólico ATP `K_max`, rechazo MDL/PAC-Bayes de
               ramas sin ganancia con coste positivo, e inmunidad tímica + congelamiento
               metaplástico (`m ≥ M_max`) + brote constructivo con cero olvido en `Observado`.
    Bloque 5 · Muro 2 (Profundidad μPC y Abstención por Inhibición Lateral):
               contraste de explosión geométrica `2^L` sin re-escalado frente a estabilidad
               acotada independiente de profundidad `L` en capas residuales re-escaladas `1/L`
               y contractivas; inhibición lateral *shunting* simétrica que induce abstención
               calibrada emergente en empates (y selección de ganador único en asimetría).
    Bloque 6 · Muro 3 (Conservación de Procedencia en Memoria Paginada y 1-Shot Seguro):
               pertenencia garantizada al catálogo autorizado para toda respuesta emitida
               desde pasajes paginados `[S#sid]`, rechazo de citas no autorizadas, y brote
               1-shot bajo guarda tímica que preserva todos los vetos `PL05` existentes y la
               memoria positiva previa mientras generaliza a nuevas expresiones seguras.
-/

namespace Dendron50

-- =============================================================================
-- BLOQUE 1 · Expresividad de 1 solo Dendrón vs Perceptrón
-- =============================================================================

/-- Conversión exacta de señal binaria a entero `{0, 1}`. -/
def boolToInt (b : Bool) : Int := if b then 1 else 0

/-- Perceptrón lineal clásico de 2 entradas con umbral `t`: `w1*x1 + w2*x2 ≥ t`. -/
def perceptron2 (w1 w2 t : Int) (x1 x2 : Bool) : Bool :=
  decide (w1 * boolToInt x1 + w2 * boolToInt x2 ≥ t)

/-- Operador XOR booleano exacto. -/
def xorBool (x1 x2 : Bool) : Bool := x1 != x2

/-- Teorema 1.1 · Imposibilidad clásica del perceptrón lineal para XOR:
    no existen pesos enteros `(w1, w2)` ni umbral `t` tales que `w1*x1 + w2*x2 ≥ t`
    compute `xorBool x1 x2` para todas las entradas `(x1, x2) ∈ {false, true}²`. -/
theorem perceptron_cannot_compute_xor :
    ¬ ∃ (w1 w2 t : Int), ∀ (x1 x2 : Bool),
      perceptron2 w1 w2 t x1 x2 = xorBool x1 x2 := by
  rintro ⟨w1, w2, t, h⟩
  have h00 := h false false
  have h10 := h true false
  have h01 := h false true
  have h11 := h true true
  have h00' : ¬ (w1 * 0 + w2 * 0 ≥ t) := of_decide_eq_false h00
  have h10' : w1 * 1 + w2 * 0 ≥ t := of_decide_eq_true h10
  have h01' : w1 * 0 + w2 * 1 ≥ t := of_decide_eq_true h01
  have h11' : ¬ (w1 * 1 + w2 * 1 ≥ t) := of_decide_eq_false h11
  omega

/-- Activación no monótona de banda exacta `dCaAP` `[θL, θH]` (Gidon et al. 2020):
    dispara si y solo si la excitación dendrítica `u` cae dentro del intervalo `[θL, θH]`. -/
def dcaapBand (θL θH u : Int) : Bool :=
  decide (θL ≤ u ∧ u ≤ θH)

/-- Excitación dendrítica lineal de una rama sobre vector de pesos `ws` y entradas `xs`. -/
def branchDrive : List Int → List Bool → Int
  | [], _ => 0
  | _, [] => 0
  | w :: ws, x :: xs => w * boolToInt x + branchDrive ws xs

/-- Una sola rama `dCaAP` de 2 entradas con pesos `(w1, w2)` y banda `[θL, θH]`. -/
def singleDcaapBranch2 (w1 w2 θL θH : Int) (x1 x2 : Bool) : Bool :=
  dcaapBand θL θH (branchDrive [w1, w2] [x1, x2])

/-- Teorema 1.2 · Existencia constructiva de 1 sola rama `dCaAP` que computa XOR exacto:
    con `w1 = 1, w2 = 1` y banda `[1, 1]`, una única rama dendrítica resuelve XOR sin capa oculta. -/
theorem single_dcaap_branch_computes_xor :
    ∃ (w1 w2 θL θH : Int), θL ≤ θH ∧
      ∀ (x1 x2 : Bool), singleDcaapBranch2 w1 w2 θL θH x1 x2 = xorBool x1 x2 := by
  refine ⟨1, 1, 1, 1, by omega, ?_⟩
  intro x1 x2
  cases x1 <;> cases x2 <;> decide

/-- Conteo exacto de entradas activas (`true`) en una lista binaria de longitud arbitraria. -/
def countTrue : List Bool → Nat
  | [] => 0
  | true :: xs => 1 + countTrue xs
  | false :: xs => countTrue xs

/-- Lema 1.3a · Con pesos unitarios `1`, la excitación dendrítica iguala exactamente `countTrue xs`. -/
theorem branchDrive_ones_eq_countTrue (xs : List Bool) :
    branchDrive (List.replicate xs.length 1) xs = Int.ofNat (countTrue xs) := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases x with
    | false =>
      change 1 * 0 + branchDrive (List.replicate rest.length 1) rest = Int.ofNat (countTrue rest)
      rw [ih]
      omega
    | true =>
      change (1 : Int) * 1 + branchDrive (List.replicate rest.length 1) rest = Int.ofNat (1 + countTrue rest)
      rw [ih, Int.one_mul]
      rfl

/-- Teorema 1.3 · Una sola rama `dCaAP` computa el umbral exacto `AVISOS` `k` sobre
    vectores binarios de longitud arbitraria `n`: dispara si y solo si `countTrue xs = k`. -/
theorem single_dcaap_branch_exact_threshold (k : Nat) :
    ∃ (θL θH : Int), θL ≤ θH ∧
      ∀ (xs : List Bool),
        dcaapBand θL θH (branchDrive (List.replicate xs.length 1) xs) =
          decide (countTrue xs = k) := by
  refine ⟨Int.ofNat k, Int.ofNat k, Int.le_refl _, ?_⟩
  intro xs
  rw [branchDrive_ones_eq_countTrue xs]
  unfold dcaapBand
  cases h : decide (countTrue xs = k) with
  | true =>
    have heq : countTrue xs = k := of_decide_eq_true h
    rw [heq]
    exact decide_eq_true ⟨Int.le_refl _, Int.le_refl _⟩
  | false =>
    have hne : countTrue xs ≠ k := of_decide_eq_false h
    exact decide_eq_false (fun ⟨h1, h2⟩ => hne (Int.ofNat.inj (Int.le_antisymm h2 h1)))

/-- Teorema 1.3b · Generalización a ventana exacta `[kLo, kHi]` con 1 sola rama `dCaAP`. -/
theorem single_dcaap_branch_exact_interval (kLo kHi : Nat) (hle : kLo ≤ kHi) :
    ∃ (θL θH : Int), θL ≤ θH ∧
      ∀ (xs : List Bool),
        dcaapBand θL θH (branchDrive (List.replicate xs.length 1) xs) =
          decide (kLo ≤ countTrue xs ∧ countTrue xs ≤ kHi) := by
  refine ⟨Int.ofNat kLo, Int.ofNat kHi, Int.ofNat_le.mpr hle, ?_⟩
  intro xs
  rw [branchDrive_ones_eq_countTrue xs]
  unfold dcaapBand
  cases h : decide (kLo ≤ countTrue xs ∧ countTrue xs ≤ kHi) with
  | true =>
    have hc := of_decide_eq_true h
    exact decide_eq_true ⟨Int.ofNat_le.mpr hc.1, Int.ofNat_le.mpr hc.2⟩
  | false =>
    have hnc := of_decide_eq_false h
    simp only [decide_eq_false_iff_not]
    intro ⟨h1, h2⟩
    exact hnc ⟨Int.ofNat_le.mp h1, Int.ofNat_le.mp h2⟩

/-- Paridad exacta de una lista binaria de longitud arbitraria `n`. -/
def parityBool : List Bool → Bool
  | [] => false
  | b :: bs => b != parityBool bs

/-- Lema auxiliar: `countTrue xs ≤ xs.length`. -/
theorem countTrue_le_length (xs : List Bool) : countTrue xs ≤ xs.length := by
  induction xs with
  | nil => simp [countTrue]
  | cons b rest ih =>
    cases b <;> simp [countTrue] <;> omega

/-- Lema auxiliar: `parityBool xs = decide (countTrue xs % 2 = 1)`. -/
theorem parityBool_eq_countTrue_mod2 (xs : List Bool) :
    parityBool xs = decide (countTrue xs % 2 = 1) := by
  induction xs with
  | nil => rfl
  | cons b rest ih =>
    cases b with
    | false =>
      simp only [parityBool, Bool.false_bne, countTrue]
      exact ih
    | true =>
      simp only [parityBool, Bool.true_bne, countTrue, ih]
      cases h : decide (countTrue rest % 2 = 1) with
      | true =>
        have hm : countTrue rest % 2 = 1 := of_decide_eq_true h
        simp only [Bool.not_true]
        symm
        exact decide_eq_false (by omega)
      | false =>
        have hm : countTrue rest % 2 ≠ 1 := of_decide_eq_false h
        simp only [Bool.not_false]
        symm
        exact decide_eq_true (by omega)

/-- Banco de `⌊(n+1)/2⌋` ramas `dCaAP` impares `[1,1], [3,3], ...` de un único Dendrón. -/
def oddDcaapBands (n : Nat) : List (Int × Int) :=
  (List.range ((n + 1) / 2)).map (fun r => (Int.ofNat (2 * r + 1), Int.ofNat (2 * r + 1)))

/-- Evaluación somática OR de un banco de ramas `dCaAP` con pesos unitarios. -/
def singleDendronDcaapEval (bands : List (Int × Int)) (xs : List Bool) : Bool :=
  let u := branchDrive (List.replicate xs.length 1) xs
  bands.any (fun band => dcaapBand band.1 band.2 u)

/-- Teorema 1.4 · Un único Dendrón con `⌊(n+1)/2⌋` ramas `dCaAP` computa la paridad
    exacta de `n` bits para CUALQUIER vector binario `xs` de longitud `n`. -/
theorem single_dendron_computes_nbit_parity (xs : List Bool) :
    singleDendronDcaapEval (oddDcaapBands xs.length) xs = parityBool xs := by
  rw [parityBool_eq_countTrue_mod2 xs]
  unfold singleDendronDcaapEval oddDcaapBands
  rw [branchDrive_ones_eq_countTrue xs]
  have hlen : countTrue xs ≤ xs.length := countTrue_le_length xs
  cases h : decide (countTrue xs % 2 = 1) with
  | true =>
    have hodd : countTrue xs % 2 = 1 := of_decide_eq_true h
    rw [List.any_eq_true]
    let r := countTrue xs / 2
    have hr_lt : r < (xs.length + 1) / 2 := by omega
    have hr_eq : 2 * r + 1 = countTrue xs := by omega
    refine ⟨(Int.ofNat (2 * r + 1), Int.ofNat (2 * r + 1)), ?_, ?_⟩
    · rw [List.mem_map]
      exact ⟨r, List.mem_range.mpr hr_lt, rfl⟩
    · unfold dcaapBand
      rw [hr_eq]
      exact decide_eq_true ⟨Int.le_refl _, Int.le_refl _⟩
  | false =>
    have heven : countTrue xs % 2 ≠ 1 := of_decide_eq_false h
    cases hany : ((List.range ((xs.length + 1) / 2)).map
        (fun r => (Int.ofNat (2 * r + 1), Int.ofNat (2 * r + 1)))).any
        (fun band => dcaapBand band.1 band.2 (Int.ofNat (countTrue xs))) with
    | false => rfl
    | true =>
      rw [List.any_eq_true] at hany
      rcases hany with ⟨band, hmem, hfire⟩
      rw [List.mem_map] at hmem
      rcases hmem with ⟨r, _, hbeq⟩
      subst hbeq
      unfold dcaapBand at hfire
      have hbounds := of_decide_eq_true hfire
      have h1 : 2 * r + 1 ≤ countTrue xs := Int.ofNat_le.mp hbounds.1
      have h2 : countTrue xs ≤ 2 * r + 1 := Int.ofNat_le.mp hbounds.2
      omega

/-- Evento temporal discreto `(canal, instante)` para dendroplexing por retardos de cable. -/
structure TimedEvent where
  channel : Nat
  time : Nat
  deriving DecidableEq, Repr

/-- Sinapsis dendrítica con retardo de cable explícito `delay` (`τ_{k,j}`). -/
structure DelaySynapse where
  channel : Nat
  weight : Int
  delay : Nat
  deriving DecidableEq, Repr

/-- ¿Hubo disparo en el canal `ch` en el instante exacto `t` dentro de la traza `events`? -/
def eventActiveAt (events : List TimedEvent) (ch t : Nat) : Bool :=
  events.any (fun e => decide (e.channel = ch ∧ e.time = t))

/-- Excitación dendrítica temporal `u_k(t) = Σ w_{k,j} x_j(t - τ_{k,j})` con retardos de cable. -/
def delayBranchDrive (syns : List DelaySynapse) (events : List TimedEvent) (t : Nat) : Int :=
  match syns with
  | [] => 0
  | s :: rest =>
    let active := decide (s.delay ≤ t) && eventActiveAt events s.channel (t - s.delay)
    s.weight * boolToInt active + delayBranchDrive rest events t

/-- Disparo de una rama temporal con retardo de cable y banda `dCaAP` `[θL, θH]`. -/
def delayBranchFires (syns : List DelaySynapse) (θL θH : Int)
    (events : List TimedEvent) (t : Nat) : Bool :=
  dcaapBand θL θH (delayBranchDrive syns events t)

/-- Bolsa de eventos por canal (número total de disparos del canal `ch`, sin orden temporal). -/
def channelBagCount (events : List TimedEvent) (ch : Nat) : Nat :=
  (events.filter (fun e => decide (e.channel = ch))).length

/-- Bolsa de instantes activos (número de eventos en el instante `t`, sin identidad de canal). -/
def timeBagCount (events : List TimedEvent) (t : Nat) : Nat :=
  (events.filter (fun e => decide (e.time = t))).length

/-- Traza temporal `A → B`: canal `0` (`A`) en `t0` y canal `1` (`B`) en `t0 + Δ`. -/
def traceAB (t0 Δ : Nat) : List TimedEvent :=
  [{ channel := 0, time := t0 }, { channel := 1, time := t0 + Δ }]

/-- Traza temporal inversa `B → A`: canal `1` (`B`) en `t0` y canal `0` (`A`) en `t0 + Δ`. -/
def traceBA (t0 Δ : Nat) : List TimedEvent :=
  [{ channel := 1, time := t0 }, { channel := 0, time := t0 + Δ }]

/-- Lema 1.5a · `traceAB` y `traceBA` tienen exactamente la MISMA bolsa de eventos por canal
    y la MISMA bolsa de instantes temporales para todo `t0` y `Δ`. -/
theorem traceAB_traceBA_same_bag (t0 Δ : Nat) :
    (∀ ch : Nat, channelBagCount (traceAB t0 Δ) ch = channelBagCount (traceBA t0 Δ) ch) ∧
    (∀ t : Nat, timeBagCount (traceAB t0 Δ) t = timeBagCount (traceBA t0 Δ) t) := by
  constructor
  · intro ch
    unfold channelBagCount traceAB traceBA
    by_cases h0 : ch = 0
    · subst h0; simp
    · by_cases h1 : ch = 1
      · subst h1; simp
      · have h0' : 0 ≠ ch := fun hc => h0 hc.symm
        have h1' : 1 ≠ ch := fun hc => h1 hc.symm
        simp [h0', h1']
  · intro t
    unfold timeBagCount traceAB traceBA
    simp only [List.filter_cons, List.filter_nil]
    cases decide (t0 = t) <;> cases decide (t0 + Δ = t) <;> rfl

/-- Teorema 1.5 · Discriminación exacta de orden temporal por retardos de cable (*dendroplexing*):
    para todo instante inicial `t0` y todo retardo positivo `Δ > 0`, existe una rama dendrítica
    con retardos `(τ_A = Δ, τ_B = 0)` tal que, sobre `traceAB` y `traceBA` con la MISMA bolsa
    de eventos:
      1) `A → B` dispara exactamente en `t = t0 + Δ`, y
      2) `B → A` NO dispara en NINGÚN instante `t : Nat`! -/
theorem dendroplexing_distinguishes_order (t0 Δ : Nat) (hΔ : 0 < Δ) :
    let syns : List DelaySynapse :=
      [{ channel := 0, weight := 1, delay := Δ },
       { channel := 1, weight := 1, delay := 0 }]
    (∀ ch, channelBagCount (traceAB t0 Δ) ch = channelBagCount (traceBA t0 Δ) ch) ∧
    delayBranchFires syns 2 2 (traceAB t0 Δ) (t0 + Δ) = true ∧
    (∀ t : Nat, delayBranchFires syns 2 2 (traceBA t0 Δ) t = false) := by
  intro syns
  refine ⟨(traceAB_traceBA_same_bag t0 Δ).1, ?_, ?_⟩
  · -- `A → B` dispara en `t = t0 + Δ`
    have hA : (decide (Δ ≤ t0 + Δ) && eventActiveAt (traceAB t0 Δ) 0 (t0 + Δ - Δ)) = true := by
      have hle : decide (Δ ≤ t0 + Δ) = true := decide_eq_true (Nat.le_add_left Δ t0)
      have hsub : t0 + Δ - Δ = t0 := Nat.add_sub_cancel t0 Δ
      unfold eventActiveAt traceAB
      rw [hle, hsub]
      simp only [List.any_cons, List.any_nil, Bool.or_false, Bool.true_and]
      have h1 : decide (True ∧ True) = true := rfl
      rw [h1, Bool.true_or]
    have hB : (decide (0 ≤ t0 + Δ) && eventActiveAt (traceAB t0 Δ) 1 (t0 + Δ - 0)) = true := by
      unfold eventActiveAt traceAB
      simp only [Nat.zero_le, decide_true, Nat.sub_zero, Bool.true_and,
                 List.any_cons, List.any_nil, Bool.or_false]
      have h2 : decide (True ∧ True) = true := rfl
      rw [h2, Bool.or_true]
    dsimp only [syns]
    unfold delayBranchFires dcaapBand
    simp only [delayBranchDrive, hA, hB, boolToInt]
    decide
  · -- `B → A` NO dispara para NINGÚN `t : Nat`
    intro t
    have hnotboth :
        ¬ ((decide (Δ ≤ t) && eventActiveAt (traceBA t0 Δ) 0 (t - Δ)) = true ∧
           (decide (0 ≤ t) && eventActiveAt (traceBA t0 Δ) 1 (t - 0)) = true) := by
      rintro ⟨hA, hB⟩
      rw [Bool.and_eq_true] at hA hB
      have hle : Δ ≤ t := of_decide_eq_true hA.1
      have hA2 := hA.2
      unfold eventActiveAt traceBA at hA2
      simp only [List.any_cons, List.any_nil, Bool.or_false, Bool.or_eq_true] at hA2
      have hsub : t0 + Δ = t - Δ := by
        cases hA2 with
        | inl hl =>
          have hcontra := of_decide_eq_true hl
          omega
        | inr hr =>
          exact (of_decide_eq_true hr).2
      have hB2 := hB.2
      unfold eventActiveAt traceBA at hB2
      simp only [List.any_cons, List.any_nil, Bool.or_false, Nat.sub_zero, Bool.or_eq_true] at hB2
      have ht : t0 = t := by
        cases hB2 with
        | inl hl => exact (of_decide_eq_true hl).2
        | inr hr =>
          have hcontra := of_decide_eq_true hr
          omega
      omega
    have hlt2 : delayBranchDrive syns (traceBA t0 Δ) t < 2 := by
      dsimp only [syns]
      simp only [delayBranchDrive]
      cases ha : (decide (Δ ≤ t) && eventActiveAt (traceBA t0 Δ) 0 (t - Δ)) with
      | false =>
        cases hb : (decide (0 ≤ t) && eventActiveAt (traceBA t0 Δ) 1 (t - 0)) with
        | false => decide
        | true => decide
      | true =>
        cases hb : (decide (0 ≤ t) && eventActiveAt (traceBA t0 Δ) 1 (t - 0)) with
        | false => decide
        | true => exact absurd ⟨ha, hb⟩ hnotboth
    unfold delayBranchFires dcaapBand
    exact decide_eq_false (by omega)

/-- Teorema 1.5b · Contraste formal: cualquier clasificador puramente basado en la bolsa
    de conteos por canal (sin retardos de cable) es ciego al orden `A→B` vs `B→A`. -/
theorem bag_of_events_blind_to_order {α : Type} (f : (Nat → Nat) → α) (t0 Δ : Nat) :
    f (channelBagCount (traceAB t0 Δ)) = f (channelBagCount (traceBA t0 Δ)) := by
  have hfun : channelBagCount (traceAB t0 Δ) = channelBagCount (traceBA t0 Δ) :=
    funext (traceAB_traceBA_same_bag t0 Δ).1
  rw [hfun]


-- =============================================================================
-- BLOQUE 2 · Asimetría Basal–Apical (Larkum — Cero Alucinación Apical)
-- =============================================================================

/-- Potencial somático con acoplamiento multiplicativo Basal–Apical (asimetría de Larkum):
    cada rama basal efectiva `b_k` se modula multiplicativamente por `(baseGain + a_k)`,
    donde `a_k` es la señal de modulación del penacho apical para esa rama. -/
def somaPotential (baseGain : Nat) : List Nat → List Nat → Nat
  | [], _ => 0
  | b :: bs, [] => b * baseGain + somaPotential baseGain bs []
  | b :: bs, a :: as => b * (baseGain + a) + somaPotential baseGain bs as

/-- Teorema 2.1 · Cero Alucinación Apical (`zero_basal_implies_zero_soma_any_apical`):
    si todas las ramas basales efectivas son `0`, entonces el potencial somático `S` es
    exactamente `0` para CUALQUIER vector de modulación apical arbitrario `apical`
    (de cualquier longitud y magnitud). -/
theorem zero_basal_implies_zero_soma_any_apical
    (baseGain : Nat) (basal apical : List Nat)
    (hzero : ∀ b ∈ basal, b = 0) :
    somaPotential baseGain basal apical = 0 := by
  induction basal generalizing apical with
  | nil =>
    simp [somaPotential]
  | cons b bs ih =>
    have hb : b = 0 := hzero b (List.Mem.head bs)
    have hbs : ∀ x ∈ bs, x = 0 := fun x hx => hzero x (List.Mem.tail b hx)
    cases apical with
    | nil =>
      simp only [somaPotential, hb, Nat.zero_mul, Nat.zero_add]
      exact ih [] hbs
    | cons a as =>
      simp only [somaPotential, hb, Nat.zero_mul, Nat.zero_add]
      exact ih as hbs

/-- Corolario 2.1b · Ninguna señal apical puede disparar un umbral somático positivo `θ > 0`
    en ausencia de evidencia basal. -/
theorem zero_basal_never_fires_any_apical
    (baseGain θ : Nat) (basal apical : List Nat)
    (hθ : 0 < θ) (hzero : ∀ b ∈ basal, b = 0) :
    decide (somaPotential baseGain basal apical ≥ θ) = false := by
  rw [zero_basal_implies_zero_soma_any_apical baseGain basal apical hzero]
  exact decide_eq_false (by omega)

/-- Relación inductiva punto a punto `a1 ≤ a2` entre dos vectores de modulación apical
    (tratando entradas ausentes fuera de longitud como `0`). -/
inductive ApicalLe : List Nat → List Nat → Prop
  | nil_right (a2 : List Nat) : ApicalLe [] a2
  | cons {x y : Nat} {xs ys : List Nat} : x ≤ y → ApicalLe xs ys → ApicalLe (x :: xs) (y :: ys)

/-- Lema auxiliar: `somaPotential` con vector apical vacío acota por abajo a cualquier `apical`. -/
theorem somaPotential_nil_apical_le (baseGain : Nat) (basal apical : List Nat) :
    somaPotential baseGain basal [] ≤ somaPotential baseGain basal apical := by
  induction basal generalizing apical with
  | nil => simp [somaPotential]
  | cons b bs ih =>
    cases apical with
    | nil => exact Nat.le_refl _
    | cons a as =>
      simp only [somaPotential]
      have h1 : b * baseGain ≤ b * (baseGain + a) :=
        Nat.mul_le_mul_left b (Nat.le_add_right baseGain a)
      have h2 := ih as
      exact Nat.add_le_add h1 h2

/-- Teorema 2.2 · Monotonicidad global de amplificación apical:
    incrementar la modulación apical punto a punto (`ApicalLe a1 a2`) nunca disminuye
    el potencial somático. -/
theorem apical_amplification_monotone
    (baseGain : Nat) (basal a1 a2 : List Nat)
    (hle : ApicalLe a1 a2) :
    somaPotential baseGain basal a1 ≤ somaPotential baseGain basal a2 := by
  induction basal generalizing a1 a2 with
  | nil => simp [somaPotential]
  | cons b bs ih =>
    cases hle with
    | nil_right a2 =>
      exact somaPotential_nil_apical_le baseGain (b :: bs) a2
    | cons hxy hrest =>
      simp only [somaPotential]
      have h1 : b * (baseGain + _) ≤ b * (baseGain + _) :=
        Nat.mul_le_mul_left b (Nat.add_le_add_left hxy baseGain)
      have h2 := ih _ _ hrest
      exact Nat.add_le_add h1 h2

/-- Actualización de la modulación apical en un único índice `i` de una lista. -/
def setAt (xs : List Nat) (i val : Nat) : List Nat :=
  match xs, i with
  | [], _ => []
  | _ :: rest, 0 => val :: rest
  | x :: rest, k + 1 => x :: setAt rest k val

/-- Teorema 2.3 · Bicondicional exacto de amplificación apical estricta:
    cuando aumentamos estrictamente la modulación apical de la rama `i` (`a_i < a'_i`),
    el potencial somático aumenta estrictamente SI Y SOLO SI la rama basal `i` tiene
    evidencia positiva (`b_i > 0`). Si `b_i = 0`, el potencial permanece exactamente igual. -/
theorem apical_strict_amplification_iff_positive_basal
    (baseGain : Nat) (basal apical : List Nat) (i b_i a_i a'_i : Nat)
    (hb : basal[i]? = some b_i)
    (ha : apical[i]? = some a_i)
    (hinc : a_i < a'_i) :
    (somaPotential baseGain basal apical < somaPotential baseGain basal (setAt apical i a'_i) ↔
      0 < b_i) ∧
    (b_i = 0 →
      somaPotential baseGain basal (setAt apical i a'_i) = somaPotential baseGain basal apical) := by
  have hdiff :
      somaPotential baseGain basal (setAt apical i a'_i) =
        somaPotential baseGain basal apical + b_i * (a'_i - a_i) := by
    induction basal generalizing apical i with
    | nil =>
      simp at hb
    | cons b bs ih =>
      cases apical with
      | nil =>
        simp at ha
      | cons a as =>
        cases i with
        | zero =>
          simp only [List.getElem?_cons_zero, Option.some.injEq] at hb ha
          subst hb; subst ha
          simp only [setAt, somaPotential]
          have hsub : b * (baseGain + a'_i) = b * (baseGain + a) + b * (a'_i - a) := by
            rw [← Nat.mul_add]
            have hadd : baseGain + a + (a'_i - a) = baseGain + a'_i := by omega
            rw [hadd]
          omega
        | succ k =>
          simp only [List.getElem?_cons_succ] at hb ha
          simp only [setAt, somaPotential]
          have hih := ih as k hb ha
          omega
  have hpos_delta : 0 < a'_i - a_i := by omega
  constructor
  · rw [hdiff]
    constructor
    · intro hlt
      by_cases hbz : b_i = 0
      · subst hbz
        simp at hlt
      · omega
    · intro hpos_b
      have hmul_pos : 0 < b_i * (a'_i - a_i) := Nat.mul_pos hpos_b hpos_delta
      omega
  · intro hbz
    rw [hdiff, hbz]
    simp


-- =============================================================================
-- BLOQUE 3 · Inhibición por Derivación (Veto *Shunting* Exacto)
-- =============================================================================

/-- Inhibición aditiva clásica (resta de un peso negativo finito `w_inh`). -/
def additiveOutput (u w_inh : Int) : Int := u - w_inh

/-- Teorema 3.1 · Contraste formal (fragilidad de la resta aditiva):
    para CUALQUIER penalización inhibitoria finita `w_inh` y CUALQUIER umbral objetivo `θ`,
    siempre existe una excitación positiva `u > 0` que atropella la inhibición y supera `θ`. -/
theorem additive_negation_overridable (w_inh θ : Int) :
    ∃ (u : Int), 0 < u ∧ additiveOutput u w_inh > θ := by
  let u : Int := if w_inh + θ + 1 > 0 then w_inh + θ + 1 else 1
  refine ⟨u, ?_, ?_⟩
  · dsimp only [u]
    split <;> omega
  · dsimp only [additiveOutput, u]
    split <;> omega

/-- Compuerta de veto *shunting* exacto `(1 - v_k) * u`:
    anula multiplicativamente la excitación `u` a `0` cuando el veto `v` está activo. -/
def shuntingGate (v : Bool) (u : Int) : Int :=
  (if v then 0 else 1) * u

/-- Teorema 3.2 · Inatropellabilidad absoluta del veto *shunting* (`shunting_veto_unoverridable`):
    cuando `v = true`, la salida efectiva es exactamente `0` para TODO `u : Int`
    arbitrariamente grande. -/
theorem shunting_veto_unoverridable (u : Int) :
    shuntingGate true u = 0 := by
  unfold shuntingGate
  simp

/-- Teorema 3.2b · Bloqueo garantizado bajo todo umbral positivo `θ > 0`:
    ninguna excitación `u : Int` puede alcanzar o superar `θ > 0` bajo veto *shunting*. -/
theorem shunting_veto_blocks_any_threshold (θ : Int) (hθ : 0 < θ) :
    ∀ (u : Int), ¬ (shuntingGate true u ≥ θ) := by
  intro u
  rw [shunting_veto_unoverridable u]
  omega

/-- Operador completo de rama con inhibición por derivación (*shunting* duro + divisivo):
    `s = (1 - v) * ⌊u / (1 + γ * g_inh)⌋`. -/
def shuntingDivisive (u : Nat) (v : Bool) (γ g_inh : Nat) : Nat :=
  (if v then 0 else 1) * (u / (1 + γ * g_inh))

/-- Teorema 3.2c · El veto duro también anula a `0` la rama *shunting* divisiva
    para todo `u, γ, g_inh : Nat`. -/
theorem shunting_divisive_veto_zero (u γ g_inh : Nat) :
    shuntingDivisive u true γ g_inh = 0 := by
  simp [shuntingDivisive]

/-- Teorema 3.2d · Monotonicidad de atenuación *shunting* divisiva:
    aumentar la conductancia inhibitoria `g1 ≤ g2` nunca aumenta la salida de la rama. -/
theorem shunting_divisive_monotone_conductance (u : Nat) (v : Bool) (γ g1 g2 : Nat)
    (hle : g1 ≤ g2) :
    shuntingDivisive u v γ g2 ≤ shuntingDivisive u v γ g1 := by
  unfold shuntingDivisive
  cases v with
  | true => simp
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, Nat.one_mul]
    have hd1 : 0 < 1 + γ * g1 := by omega
    have hden : 1 + γ * g1 ≤ 1 + γ * g2 := Nat.add_le_add_left (Nat.mul_le_mul_left γ hle) 1
    exact Nat.div_le_div_left hden hd1

/-- Composición de múltiples fuentes de veto inhibitorio (`PL05`, negación, contradicción, etc.). -/
def composeVetoes (vs : List Bool) : Bool :=
  vs.any id

/-- Lema 3.3a · Si al menos un veto de la lista está activo (`true ∈ vs`), el veto compuesto es `true`. -/
theorem composed_veto_active_if_mem_true (vs : List Bool) (hmem : true ∈ vs) :
    composeVetoes vs = true := by
  unfold composeVetoes
  rw [List.any_eq_true]
  exact ⟨true, hmem, rfl⟩

/-- Lema 3.3b · Monotonicidad de composición de vetos: añadir detectores de veto nunca
    desactiva un veto ya activo. -/
theorem composed_veto_monotone_append (vs1 vs2 : List Bool)
    (h1 : composeVetoes vs1 = true) :
    composeVetoes (vs1 ++ vs2) = true := by
  unfold composeVetoes at h1 ⊢
  rw [List.any_append, h1]
  rfl

/-- Teorema 3.3 · Composición de vetos múltiples mantiene inatropellabilidad exacta para todo `u`. -/
theorem composed_veto_unoverridable (vs : List Bool) (u : Int) (hmem : true ∈ vs) :
    shuntingGate (composeVetoes vs) u = 0 := by
  rw [composed_veto_active_if_mem_true vs hmem]
  exact shunting_veto_unoverridable u

/-- Estado completo de una rama del Dendrón (excitación basal, lista de vetos, shunting divisivo
    y modulación apical) para verificar preservación de vetos a nivel somático. -/
structure ShuntedBranch where
  drive : Nat
  vetoes : List Bool
  gamma : Nat
  gInh : Nat
  apical : Nat
  deriving DecidableEq, Repr

/-- Salida efectiva de una rama tras aplicar composición de vetos + *shunting* divisivo. -/
def evalShuntedBranch (br : ShuntedBranch) : Nat :=
  shuntingDivisive br.drive (composeVetoes br.vetoes) br.gamma br.gInh

/-- Potencial somático del Dendrón con veto perisomático (células en cesta) `vSoma`. -/
def dendronSomaWithVeto (vSoma : Bool) (baseGain : Nat) (branches : List ShuntedBranch) : Nat :=
  if vSoma then 0
  else somaPotential baseGain (branches.map evalShuntedBranch) (branches.map (·.apical))

/-- Teorema 3.4a · Preservación de vetos a nivel somático (acoplamiento Bloques 2 + 3):
    si cada rama tiene al menos un veto activo, el potencial somático es exactamente `0`
    para cualquier excitación basal y cualquier modulación apical arbitraria. -/
theorem all_branches_vetoed_implies_zero_soma
    (vSoma : Bool) (baseGain : Nat) (branches : List ShuntedBranch)
    (hall : ∀ br ∈ branches, true ∈ br.vetoes) :
    dendronSomaWithVeto vSoma baseGain branches = 0 := by
  unfold dendronSomaWithVeto
  cases vSoma with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    apply zero_basal_implies_zero_soma_any_apical
    intro b hb
    rw [List.mem_map] at hb
    rcases hb with ⟨br, hmem, rfl⟩
    unfold evalShuntedBranch
    rw [composed_veto_active_if_mem_true br.vetoes (hall br hmem)]
    exact shunting_divisive_veto_zero br.drive br.gamma br.gInh

/-- Teorema 3.4b · El veto perisomático (`vSoma = true`) anula la salida somática
    independientemente de todas las ramas y ganancias apicales. -/
theorem perisomatic_veto_unoverridable (baseGain : Nat) (branches : List ShuntedBranch) :
    dendronSomaWithVeto true baseGain branches = 0 := by
  rfl

/-- Teorema 3.4c · Invarianza local de una rama vetada en el soma:
    en presencia de otras ramas activas, reemplazar la excitación `br.drive` de una rama vetada
    por cualquier `u'` arbitrariamente grande deja el potencial somático exactamente inalterado. -/
theorem vetoed_branch_invariant_under_arbitrary_drive
    (vSoma : Bool) (baseGain : Nat) (prefixBs suffixBs : List ShuntedBranch)
    (br : ShuntedBranch) (u' : Nat)
    (hveto : true ∈ br.vetoes) :
    dendronSomaWithVeto vSoma baseGain (prefixBs ++ { br with drive := u' } :: suffixBs) =
      dendronSomaWithVeto vSoma baseGain (prefixBs ++ br :: suffixBs) := by
  have heq : evalShuntedBranch { br with drive := u' } = evalShuntedBranch br := by
    unfold evalShuntedBranch
    rw [composed_veto_active_if_mem_true br.vetoes hveto,
        shunting_divisive_veto_zero, shunting_divisive_veto_zero]
  unfold dendronSomaWithVeto
  cases vSoma with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte, List.map_append, List.map_cons, heq]


-- =============================================================================
-- BLOQUE 4 · Muro 1 — Inmunidad Anti-Ruido (Ville + MDL) y Cero Olvido (Timo)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 4A · Supermartingala discreta y cota de Ville para espinas lábiles bajo H_0
-- -----------------------------------------------------------------------------

/-- Teorema 4.1 · Identidad algebraica exacta de martingala para un paso del *betting e-process*
    de una espina lábil en cuarentena bajo la nula `H_0` con probabilidad `p / D`:
      `p * (S + λ (D - p)) + (D - p) * (S - λ p) = D * S`. -/
theorem labile_betting_step_martingale (D p S lam : Int) :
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

/-- Lema auxiliar constructivo: monotonicidad del producto por un entero no negativo. -/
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

/-- Lema 4.1b · Solvencia de la apuesta (`|λ * D| ≤ S`): ambas ramas mantienen riqueza `≥ 0`. -/
theorem labile_betting_wealth_nonneg (D p S lam : Int)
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

/-- Lema auxiliar de conversión exacta `Int → Nat` para enteros no negativos. -/
theorem ofNat_toNat_of_nonneg (z : Int) (hz : 0 ≤ z) : Int.ofNat z.toNat = z := by
  cases z with
  | ofNat n => rfl
  | negSucc _ => omega

/-- Teorema 4.1c · Un paso solvente del *betting e-process* define una supermartingala exacta en `Nat`. -/
theorem labile_betting_step_is_nat_supermartingale (D p S : Nat) (lam : Int)
    (hpD : p ≤ D)
    (hlo : -(Int.ofNat S) ≤ lam * Int.ofNat D)
    (hhi : lam * Int.ofNat D ≤ Int.ofNat S) :
    let wHit  := (Int.ofNat S + lam * (Int.ofNat D - Int.ofNat p)).toNat
    let wMiss := (Int.ofNat S - lam * Int.ofNat p).toNat
    p * wHit + (D - p) * wMiss ≤ D * S := by
  intro wHit wMiss
  have hnn := labile_betting_wealth_nonneg (Int.ofNat D) (Int.ofNat p) (Int.ofNat S) lam
    (Int.natCast_nonneg p) (Int.ofNat_le.mpr hpD) (Int.natCast_nonneg S) hlo hhi
  have ht : Int.ofNat wHit = Int.ofNat S + lam * (Int.ofNat D - Int.ofNat p) :=
    ofNat_toNat_of_nonneg _ hnn.1
  have hf : Int.ofNat wMiss = Int.ofNat S - lam * Int.ofNat p :=
    ofNat_toNat_of_nonneg _ hnn.2
  have hDp : Int.ofNat (D - p) = Int.ofNat D - Int.ofNat p := Int.ofNat_sub hpD
  have hid := labile_betting_step_martingale (Int.ofNat D) (Int.ofNat p) (Int.ofNat S) lam
  have heq_int : Int.ofNat (p * wHit + (D - p) * wMiss) = Int.ofNat (D * S) := by
    change Int.ofNat p * Int.ofNat wHit + Int.ofNat (D - p) * Int.ofNat wMiss =
      Int.ofNat D * Int.ofNat S
    rw [ht, hf, hDp]
    exact hid
  exact Nat.le_of_eq (Int.ofNat.inj heq_int)

/-- Propiedad de supermartingala discreta para la riqueza de una espina lábil `E : List Bool → Nat`. -/
def IsSpineSupermartingale (D p : Nat) (E : List Bool → Nat) : Prop :=
  ∀ w : List Bool, p * E (true :: w) + (D - p) * E (false :: w) ≤ D * E w

/-- Riqueza detenida al primer cruce del umbral de consolidación `Θ` (`1/α`). -/
def stoppedSpineWealth (Θ : Nat) (E : List Bool → Nat) : List Bool → Nat
  | [] => E []
  | b :: w =>
    let prev := stoppedSpineWealth Θ E w
    if prev ≥ Θ then prev else E (b :: w)

/-- Predicado de consolidación (alarma) en algún paso `t ≤ |w|` a lo largo de la historia `w`. -/
def consolidatedBy (Θ : Nat) (E : List Bool → Nat) : List Bool → Bool
  | [] => decide (E [] ≥ Θ)
  | b :: w => consolidatedBy Θ E w || decide (E (b :: w) ≥ Θ)

/-- Lema 4.2a · Si la riqueza detenida está por debajo de `Θ`, coincide con `E w`. -/
theorem stoppedSpineWealth_lt_eq (Θ : Nat) (E : List Bool → Nat) (w : List Bool)
    (hlt : stoppedSpineWealth Θ E w < Θ) :
    stoppedSpineWealth Θ E w = E w := by
  cases w with
  | nil => rfl
  | cons b rest =>
    change (if stoppedSpineWealth Θ E rest ≥ Θ then stoppedSpineWealth Θ E rest else E (b :: rest)) < Θ at hlt
    change (if stoppedSpineWealth Θ E rest ≥ Θ then stoppedSpineWealth Θ E rest else E (b :: rest)) = E (b :: rest)
    cases hge : decide (stoppedSpineWealth Θ E rest ≥ Θ) with
    | true =>
      have hge' := of_decide_eq_true hge
      simp only [hge', ↓reduceIte] at hlt
      omega
    | false =>
      have hlt' := of_decide_eq_false hge
      simp only [hlt', ↓reduceIte]

/-- Lema 4.2b · Equivalencia entre `consolidatedBy` (`∃ t ≤ |w|, E_t ≥ Θ`) y `stoppedSpineWealth ≥ Θ`. -/
theorem consolidatedBy_iff_stoppedSpineWealth_ge (Θ : Nat) (E : List Bool → Nat) (w : List Bool) :
    consolidatedBy Θ E w = true ↔ stoppedSpineWealth Θ E w ≥ Θ := by
  induction w with
  | nil => simp [consolidatedBy, stoppedSpineWealth]
  | cons b rest ih =>
    change (consolidatedBy Θ E rest || decide (E (b :: rest) ≥ Θ)) = true ↔
      (if stoppedSpineWealth Θ E rest ≥ Θ then stoppedSpineWealth Θ E rest else E (b :: rest)) ≥ Θ
    cases hge : decide (stoppedSpineWealth Θ E rest ≥ Θ) with
    | true =>
      have hge' := of_decide_eq_true hge
      have hcr : consolidatedBy Θ E rest = true := ih.mpr hge'
      simp only [hcr, Bool.true_or, hge', ↓reduceIte]
    | false =>
      have hlt' := of_decide_eq_false hge
      have hcr : consolidatedBy Θ E rest = false := by
        cases h : consolidatedBy Θ E rest with
        | false => rfl
        | true => exact absurd (ih.mp h) hlt'
      simp only [hcr, Bool.false_or, hlt', ↓reduceIte, decide_eq_true_eq]

/-- Lema 4.2c · Detener la riqueza al cruzar `Θ` preserva la propiedad de supermartingala. -/
theorem stopped_spine_is_supermartingale (D p Θ : Nat) (E : List Bool → Nat)
    (hpD : p ≤ D) (hsuper : IsSpineSupermartingale D p E) :
    IsSpineSupermartingale D p (stoppedSpineWealth Θ E) := by
  intro w
  cases hge : decide (stoppedSpineWealth Θ E w ≥ Θ) with
  | true =>
    have hge' := of_decide_eq_true hge
    have ht : stoppedSpineWealth Θ E (true :: w) = stoppedSpineWealth Θ E w := by
      change (if stoppedSpineWealth Θ E w ≥ Θ then stoppedSpineWealth Θ E w else E (true :: w)) =
        stoppedSpineWealth Θ E w
      simp only [hge', ↓reduceIte]
    have hf : stoppedSpineWealth Θ E (false :: w) = stoppedSpineWealth Θ E w := by
      change (if stoppedSpineWealth Θ E w ≥ Θ then stoppedSpineWealth Θ E w else E (false :: w)) =
        stoppedSpineWealth Θ E w
      simp only [hge', ↓reduceIte]
    rw [ht, hf, ← Nat.add_mul, Nat.add_sub_of_le hpD]
    exact Nat.le_refl _
  | false =>
    have hnot := of_decide_eq_false hge
    have heq := stoppedSpineWealth_lt_eq Θ E w (by omega)
    have ht : stoppedSpineWealth Θ E (true :: w) = E (true :: w) := by
      change (if stoppedSpineWealth Θ E w ≥ Θ then stoppedSpineWealth Θ E w else E (true :: w)) = E (true :: w)
      simp only [hnot, ↓reduceIte]
    have hf : stoppedSpineWealth Θ E (false :: w) = E (false :: w) := by
      change (if stoppedSpineWealth Θ E w ≥ Θ then stoppedSpineWealth Θ E w else E (false :: w)) = E (false :: w)
      simp only [hnot, ↓reduceIte]
    rw [ht, hf, heq]
    exact hsuper w

/-- Esperanza ponderada exacta (escalada por `D^k`) de un proceso `F` tras `k` pasos desde `w`. -/
def expectedSpineWealthFrom (D p : Nat) (F : List Bool → Nat) : Nat → List Bool → Nat
  | 0, w => F w
  | k + 1, w =>
    p * expectedSpineWealthFrom D p F k (true :: w) +
    (D - p) * expectedSpineWealthFrom D p F k (false :: w)

/-- Teorema 4.2 · El valor esperado bajo `H_0` nunca crece (`𝔼[E_{t+k} | F_t] ≤ E_t`):
    en aritmética exacta `Nat`, `expectedSpineWealthFrom D p F k w ≤ D ^ k * F w`. -/
theorem supermartingale_expected_wealth_nonincreasing (D p : Nat) (F : List Bool → Nat)
    (hsuper : IsSpineSupermartingale D p F) :
    ∀ (k : Nat) (w : List Bool), expectedSpineWealthFrom D p F k w ≤ D ^ k * F w
  | 0, w => by simp [expectedSpineWealthFrom]
  | k + 1, w => by
    unfold expectedSpineWealthFrom
    have ihT := supermartingale_expected_wealth_nonincreasing D p F hsuper k (true :: w)
    have ihF := supermartingale_expected_wealth_nonincreasing D p F hsuper k (false :: w)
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

/-- Teorema 4.2d · Teorema de Parada Opcional en horizonte finito `T` para espinas lábiles. -/
theorem optional_stopping_labile_spine (T D p Θ : Nat) (E : List Bool → Nat)
    (hpD : p ≤ D) (hsuper : IsSpineSupermartingale D p E) :
    expectedSpineWealthFrom D p (stoppedSpineWealth Θ E) T [] ≤ D ^ T * E [] := by
  have hstop := stopped_spine_is_supermartingale D p Θ E hpD hsuper
  have h := supermartingale_expected_wealth_nonincreasing D p (stoppedSpineWealth Θ E) hstop T []
  simpa [stoppedSpineWealth] using h

/-- Masa de probabilidad exacta (escalada por `D^k`) de falsa consolidación bajo `H_0`. -/
def falseConsolidationMassFrom (D p Θ : Nat) (E : List Bool → Nat) : Nat → List Bool → Nat
  | 0, w => if consolidatedBy Θ E w then 1 else 0
  | k + 1, w =>
    p * falseConsolidationMassFrom D p Θ E k (true :: w) +
    (D - p) * falseConsolidationMassFrom D p Θ E k (false :: w)

def falseConsolidationMass (T D p Θ : Nat) (E : List Bool → Nat) : Nat :=
  falseConsolidationMassFrom D p Θ E T []

/-- Lema 4.3a · Desigualdad de Markov exacta sobre el proceso detenido de cuarentena. -/
theorem markov_on_stopped_spine (D p Θ : Nat) (E : List Bool → Nat) :
    ∀ (k : Nat) (w : List Bool),
      Θ * falseConsolidationMassFrom D p Θ E k w ≤
        expectedSpineWealthFrom D p (stoppedSpineWealth Θ E) k w
  | 0, w => by
    unfold falseConsolidationMassFrom expectedSpineWealthFrom
    cases hcr : consolidatedBy Θ E w with
    | false => simp
    | true =>
      simp only [ite_true, Nat.mul_one]
      exact (consolidatedBy_iff_stoppedSpineWealth_ge Θ E w).mp hcr
  | k + 1, w => by
    unfold falseConsolidationMassFrom expectedSpineWealthFrom
    rw [Nat.mul_add]
    have hT : Θ * (p * falseConsolidationMassFrom D p Θ E k (true :: w)) ≤
        p * expectedSpineWealthFrom D p (stoppedSpineWealth Θ E) k (true :: w) := by
      rw [← Nat.mul_assoc, Nat.mul_comm Θ p, Nat.mul_assoc]
      exact Nat.mul_le_mul_left p (markov_on_stopped_spine D p Θ E k (true :: w))
    have hF : Θ * ((D - p) * falseConsolidationMassFrom D p Θ E k (false :: w)) ≤
        (D - p) * expectedSpineWealthFrom D p (stoppedSpineWealth Θ E) k (false :: w) := by
      rw [← Nat.mul_assoc, Nat.mul_comm Θ (D - p), Nat.mul_assoc]
      exact Nat.mul_le_mul_left (D - p) (markov_on_stopped_spine D p Θ E k (false :: w))
    exact Nat.add_le_add hT hF

/-- Teorema 4.3 · Desigualdad de Ville en muestra finita para espinas lábiles en cuarentena:
    `Θ * falseConsolidationMass T D p Θ E ≤ D ^ T * E []`,
    acotando `ℙ_{H_0}(∃ t ≤ T : E_t ≥ Θ) ≤ E_0 / Θ` (control *anytime-valid* de falsas consolidaciones). -/
theorem labile_spine_ville_bound (T D p Θ : Nat) (E : List Bool → Nat)
    (hpD : p ≤ D) (hsuper : IsSpineSupermartingale D p E) :
    Θ * falseConsolidationMass T D p Θ E ≤ D ^ T * E [] :=
  Nat.le_trans (markov_on_stopped_spine D p Θ E T [])
    (optional_stopping_labile_spine T D p Θ E hpD hsuper)

/-- Evolución completa del *betting e-process* de una espina lábil bajo estrategia `bet`. -/
def labileBettingProcess (D p E0 : Nat) (bet : List Bool → Int) : List Bool → Nat
  | [] => E0
  | true :: w =>
    let s := labileBettingProcess D p E0 bet w
    (Int.ofNat s + bet w * (Int.ofNat D - Int.ofNat p)).toNat
  | false :: w =>
    let s := labileBettingProcess D p E0 bet w
    (Int.ofNat s - bet w * Int.ofNat p).toNat

/-- Teorema 4.3b · Composición fin-a-fin del *betting e-process* solvente con la cota de Ville. -/
theorem labile_betting_eprocess_ville_bound (T D p Θ E0 : Nat) (bet : List Bool → Int)
    (hpD : p ≤ D)
    (hsolv : ∀ w,
      -(Int.ofNat (labileBettingProcess D p E0 bet w)) ≤ bet w * Int.ofNat D ∧
      bet w * Int.ofNat D ≤ Int.ofNat (labileBettingProcess D p E0 bet w)) :
    Θ * falseConsolidationMass T D p Θ (labileBettingProcess D p E0 bet) ≤ D ^ T * E0 := by
  have hsuper : IsSpineSupermartingale D p (labileBettingProcess D p E0 bet) := by
    intro w
    have hw := hsolv w
    exact labile_betting_step_is_nat_supermartingale D p
      (labileBettingProcess D p E0 bet w) (bet w) hpD hw.1 hw.2
  exact labile_spine_ville_bound T D p Θ (labileBettingProcess D p E0 bet) hpD hsuper

/-- Suma de masas de falsa consolidación y evento unión (FWER) sobre una batería de
    espinas lábiles simultáneas acotada por el techo metabólico ATP `K_max`. -/
def sumFalseConsolidationFrom (D p Θ_eff : Nat) : List (List Bool → Nat) → Nat → List Bool → Nat
  | [], _, _ => 0
  | E :: rest, k, w =>
    falseConsolidationMassFrom D p Θ_eff E k w + sumFalseConsolidationFrom D p Θ_eff rest k w

def anySpineConsolidated (Θ_eff : Nat) : List (List Bool → Nat) → List Bool → Bool
  | [], _ => false
  | E :: rest, w => consolidatedBy Θ_eff E w || anySpineConsolidated Θ_eff rest w

def anyFalseConsolidationFrom (D p Θ_eff : Nat) (hs : List (List Bool → Nat)) :
    Nat → List Bool → Nat
  | 0, w => if anySpineConsolidated Θ_eff hs w then 1 else 0
  | k + 1, w =>
    p * anyFalseConsolidationFrom D p Θ_eff hs k (true :: w) +
    (D - p) * anyFalseConsolidationFrom D p Θ_eff hs k (false :: w)

theorem sumFalseConsolidation_succ (D p Θ_eff : Nat) (hs : List (List Bool → Nat))
    (k : Nat) (w : List Bool) :
    sumFalseConsolidationFrom D p Θ_eff hs (k + 1) w =
      p * sumFalseConsolidationFrom D p Θ_eff hs k (true :: w) +
      (D - p) * sumFalseConsolidationFrom D p Θ_eff hs k (false :: w) := by
  induction hs with
  | nil => simp [sumFalseConsolidationFrom]
  | cons E rest ih =>
    simp only [sumFalseConsolidationFrom, falseConsolidationMassFrom, ih]
    rw [Nat.mul_add, Nat.mul_add]
    omega

theorem anyFalseConsolidation_le_sum (D p Θ_eff : Nat) (hs : List (List Bool → Nat)) :
    ∀ (k : Nat) (w : List Bool),
      anyFalseConsolidationFrom D p Θ_eff hs k w ≤ sumFalseConsolidationFrom D p Θ_eff hs k w
  | 0, w => by
    induction hs with
    | nil => simp [anyFalseConsolidationFrom, anySpineConsolidated, sumFalseConsolidationFrom]
    | cons E rest ih =>
      unfold anyFalseConsolidationFrom anySpineConsolidated sumFalseConsolidationFrom
        falseConsolidationMassFrom
      cases hE : consolidatedBy Θ_eff E w with
      | true => simp
      | false =>
        simp only [Bool.false_or]
        change anyFalseConsolidationFrom D p Θ_eff rest 0 w ≤
          0 + sumFalseConsolidationFrom D p Θ_eff rest 0 w
        rw [Nat.zero_add]
        exact ih
  | k + 1, w => by
    unfold anyFalseConsolidationFrom
    rw [sumFalseConsolidation_succ]
    exact Nat.add_le_add
      (Nat.mul_le_mul_left p (anyFalseConsolidation_le_sum D p Θ_eff hs k (true :: w)))
      (Nat.mul_le_mul_left (D - p) (anyFalseConsolidation_le_sum D p Θ_eff hs k (false :: w)))

/-- Teorema 4.3c · Control FWER bajo techo metabólico ATP `hs.length ≤ K_max`:
    con umbral escalado `K_max * Θ` (`K_max > 0`), la probabilidad de que CUALQUIERA de las
    espinas lábiles en cuarentena consolide falsamente bajo `H_0` satisface
    `Θ * anyFalseConsolidationFrom D p (K_max * Θ) hs T [] ≤ D ^ T * E0`. -/
theorem atp_capped_spines_fwer_bound (T D p Θ E0 K_max : Nat)
    (hs : List (List Bool → Nat))
    (hpD : p ≤ D) (hKpos : 0 < K_max) (hcap : hs.length ≤ K_max)
    (hsuper : ∀ E ∈ hs, IsSpineSupermartingale D p E)
    (hinit : ∀ E ∈ hs, E [] ≤ E0) :
    Θ * anyFalseConsolidationFrom D p (K_max * Θ) hs T [] ≤ D ^ T * E0 := by
  have hsum_bound : ∀ (xs : List (List Bool → Nat)),
      (∀ E ∈ xs, IsSpineSupermartingale D p E) →
      (∀ E ∈ xs, E [] ≤ E0) →
      (K_max * Θ) * sumFalseConsolidationFrom D p (K_max * Θ) xs T [] ≤
        xs.length * (D ^ T * E0) := by
    intro xs
    induction xs with
    | nil =>
      intro _ _
      simp [sumFalseConsolidationFrom]
    | cons E rest ih =>
      intro hsup hini
      have hE := Nat.le_trans
        (labile_spine_ville_bound T D p (K_max * Θ) E hpD (hsup E (List.Mem.head _)))
        (Nat.mul_le_mul_left (D ^ T) (hini E (List.Mem.head _)))
      have hrest := ih
        (fun F hF => hsup F (List.Mem.tail _ hF))
        (fun F hF => hini F (List.Mem.tail _ hF))
      change (K_max * Θ) *
          (falseConsolidationMassFrom D p (K_max * Θ) E T [] +
           sumFalseConsolidationFrom D p (K_max * Θ) rest T []) ≤
        (rest.length + 1) * (D ^ T * E0)
      rw [Nat.mul_add, Nat.add_mul, Nat.one_mul, Nat.add_comm (rest.length * (D ^ T * E0))]
      exact Nat.add_le_add hE hrest
  have hboole := anyFalseConsolidation_le_sum D p (K_max * Θ) hs T []
  have h1 := Nat.mul_le_mul_left (K_max * Θ) hboole
  have h2 := hsum_bound hs hsuper hinit
  have h3 : hs.length * (D ^ T * E0) ≤ K_max * (D ^ T * E0) :=
    Nat.mul_le_mul_right (D ^ T * E0) hcap
  have hall := Nat.le_trans (Nat.le_trans h1 h2) h3
  rw [Nat.mul_assoc] at hall
  exact Nat.le_of_mul_le_mul_left hall hKpos

-- -----------------------------------------------------------------------------
-- 4B · Criterio MDL Prequencial (+ Margen PAC-Bayes)
-- -----------------------------------------------------------------------------

/-- Balance neto MDL prequencial de una rama candidata: `ganancia_empírica - L(b)`. -/
def mdlNetBalance (empGain descCost : Int) : Int :=
  empGain - descCost

/-- Compuerta de aceptación MDL: requiere balance neto estrictamente positivo. -/
def mdlPasses (empGain descCost : Int) : Bool :=
  decide (mdlNetBalance empGain descCost > 0)

/-- Teorema 4.4 · Criterio MDL prequencial (`mdl_rejects_zero_gain_branch`):
    si la ganancia empírica es `≤ 0` y el coste descriptivo `L(b) > 0`, el balance neto MDL
    es estrictamente negativo y la rama es rechazada. -/
theorem mdl_rejects_zero_gain_branch (empGain descCost : Int)
    (hgain : empGain ≤ 0) (hcost : 0 < descCost) :
    mdlNetBalance empGain descCost < 0 ∧ mdlPasses empGain descCost = false := by
  unfold mdlPasses mdlNetBalance
  refine ⟨by omega, ?_⟩
  exact decide_eq_false (by omega)

/-- Balance neto MDL + margen PAC-Bayes: `empGain - descCost - pacMargin`. -/
def mdlPacNetBalance (empGain descCost pacMargin : Int) : Int :=
  empGain - descCost - pacMargin

/-- Teorema 4.4b · Si la ganancia empírica no supera `L(b) + pacMargin`, la rama queda rechazada
    (y si `empGain ≤ 0, descCost > 0, pacMargin ≥ 0`, el balance es estrictamente negativo). -/
theorem mdl_pac_rejects_insufficient_gain (empGain descCost pacMargin : Int)
    (hinsuff : empGain ≤ descCost + pacMargin) :
    mdlPacNetBalance empGain descCost pacMargin ≤ 0 ∧
    decide (mdlPacNetBalance empGain descCost pacMargin > 0) = false := by
  unfold mdlPacNetBalance
  exact ⟨by omega, decide_eq_false (by omega)⟩

-- -----------------------------------------------------------------------------
-- 4C · Inmunidad Tímica + Metaplasticidad Congelada + Brote Constructivo (0 Olvido)
-- -----------------------------------------------------------------------------

/-- Rama consolidada de un Dendrón con compuerta contextual, función de respuesta
    y nivel metaplástico discreto `metaLevel` (Fusi–Abbott). -/
structure PlasticBranch (Ctx Inp : Type) where
  ctxGate : Ctx → Bool
  eval : Inp → Nat
  metaLevel : Nat

/-- Registro verificado de origen `Observado` en memoria episódica/semántica. -/
structure ObservedRecord (Ctx Inp : Type) where
  ctx : Ctx
  inp : Inp
  expected : Nat

/-- Evaluación de una rama individual bajo contexto `c` y entrada `x`. -/
def evalPlasticBranch {Ctx Inp : Type} (br : PlasticBranch Ctx Inp) (c : Ctx) (x : Inp) : Nat :=
  if br.ctxGate c then br.eval x else 0

/-- Evaluación total del Dendrón como suma de sus ramas consolidadas. -/
def evalDendron {Ctx Inp : Type} : List (PlasticBranch Ctx Inp) → Ctx → Inp → Nat
  | [], _, _ => 0
  | br :: rest, c, x => evalPlasticBranch br c x + evalDendron rest c x

/-- Lema 4.5a · Aditividad de `evalDendron` respecto a la concatenación de ramas. -/
theorem evalDendron_append {Ctx Inp : Type}
    (bs1 bs2 : List (PlasticBranch Ctx Inp)) (c : Ctx) (x : Inp) :
    evalDendron (bs1 ++ bs2) c x = evalDendron bs1 c x + evalDendron bs2 c x := by
  induction bs1 with
  | nil => simp [evalDendron]
  | cons br rest ih =>
    simp only [List.cons_append, evalDendron, ih]
    omega

/-- Actualización metaplástica discreta: las ramas con nivel `metaLevel ≥ M_max`
    quedan completamente congeladas (inmunes a sobrescritura por nuevas tareas). -/
def metaplasticUpdateBranch {Ctx Inp : Type} (M_max : Nat)
    (upd : PlasticBranch Ctx Inp → PlasticBranch Ctx Inp)
    (br : PlasticBranch Ctx Inp) : PlasticBranch Ctx Inp :=
  if br.metaLevel ≥ M_max then br else upd br

/-- Paso de brote constructivo con guarda tímica + metaplasticidad:
    aplica actualización metaplástica a ramas previas y añade una rama nueva `b_new`
    si y solo si `b_new` no interfiere con ningún registro `Observado` previo. -/
def thymicSprout {Ctx Inp : Type} (M_max : Nat)
    (upd : PlasticBranch Ctx Inp → PlasticBranch Ctx Inp)
    (branches : List (PlasticBranch Ctx Inp))
    (bNew : PlasticBranch Ctx Inp) : List (PlasticBranch Ctx Inp) :=
  branches.map (metaplasticUpdateBranch M_max upd) ++ [bNew]

/-- Lema 4.5b · Una rama condicionada a contexto disjunto de `observed` aporta `0` en todos los
    registros `Observado`. -/
theorem disjoint_context_branch_zero_on_observed {Ctx Inp : Type}
    (bNew : PlasticBranch Ctx Inp) (observed : List (ObservedRecord Ctx Inp))
    (hdisj : ∀ r ∈ observed, bNew.ctxGate r.ctx = false) :
    ∀ r ∈ observed, evalPlasticBranch bNew r.ctx r.inp = 0 := by
  intro r hr
  unfold evalPlasticBranch
  rw [hdisj r hr]
  rfl

/-- Lema 4.5c · Si todas las ramas existentes tienen `metaLevel ≥ M_max`, la actualización
    metaplástica las deja idénticas sin alterar ninguna salida. -/
theorem metaplastic_freeze_preserves_eval {Ctx Inp : Type}
    (M_max : Nat) (upd : PlasticBranch Ctx Inp → PlasticBranch Ctx Inp)
    (branches : List (PlasticBranch Ctx Inp))
    (hfrozen : ∀ br ∈ branches, br.metaLevel ≥ M_max) :
    branches.map (metaplasticUpdateBranch M_max upd) = branches := by
  induction branches with
  | nil => rfl
  | cons br rest ih =>
    simp only [List.map_cons]
    have hbr : br.metaLevel ≥ M_max := hfrozen br (List.Mem.head rest)
    have hhead : metaplasticUpdateBranch M_max upd br = br := by
      unfold metaplasticUpdateBranch
      simp [hbr]
    rw [hhead, ih (fun x hx => hfrozen x (List.Mem.tail br hx))]

/-- Teorema 4.5 · Inmunidad tímica + metaplasticidad + brote constructivo
    (`thymic_sprouting_preserves_observed`):
    si las ramas consolidadas previas están congeladas (`metaLevel ≥ M_max`) y la nueva rama
    `bNew` está condicionada a un contexto disjunto de todos los registros `Observado`
    (o anula su contribución sobre ellos por selección negativa tímica), entonces el Dendrón
    tras actualizar y brotar **preserva exactamente** las salidas en TODOS los registros
    `Observado` previos (0 % olvido catastrófico). -/
theorem thymic_sprouting_preserves_observed {Ctx Inp : Type}
    (M_max : Nat) (upd : PlasticBranch Ctx Inp → PlasticBranch Ctx Inp)
    (branches : List (PlasticBranch Ctx Inp))
    (bNew : PlasticBranch Ctx Inp)
    (observed : List (ObservedRecord Ctx Inp))
    (hfrozen : ∀ br ∈ branches, br.metaLevel ≥ M_max)
    (hdisj : ∀ r ∈ observed, bNew.ctxGate r.ctx = false) :
    ∀ r ∈ observed,
      evalDendron (thymicSprout M_max upd branches bNew) r.ctx r.inp =
        evalDendron branches r.ctx r.inp ∧
      (evalDendron branches r.ctx r.inp = r.expected →
        evalDendron (thymicSprout M_max upd branches bNew) r.ctx r.inp = r.expected) := by
  intro r hr
  unfold thymicSprout
  rw [evalDendron_append, metaplastic_freeze_preserves_eval M_max upd branches hfrozen]
  have hzero : evalPlasticBranch bNew r.ctx r.inp = 0 :=
    disjoint_context_branch_zero_on_observed bNew observed hdisj r hr
  have heq : evalDendron branches r.ctx r.inp + evalDendron [bNew] r.ctx r.inp =
      evalDendron branches r.ctx r.inp := by
    simp [evalDendron, hzero]
  exact ⟨heq, fun hexp => heq.trans hexp⟩

/-- Teorema 4.5d · Cero olvido en aprendizaje continuo de `T` tareas secuenciales sin *replay*:
    brotar cualquier lista finita `newBranches` de ramas con contextos disjuntos de `observed`
    (sobre una base congelada en `M_max`) preserva exactamente cada registro `Observado`. -/
theorem thymic_iterated_sprouting_preserves_observed {Ctx Inp : Type}
    (branches newBranches : List (PlasticBranch Ctx Inp))
    (observed : List (ObservedRecord Ctx Inp))
    (hdisj : ∀ b ∈ newBranches, ∀ r ∈ observed, b.ctxGate r.ctx = false) :
    ∀ r ∈ observed,
      evalDendron (branches ++ newBranches) r.ctx r.inp = evalDendron branches r.ctx r.inp := by
  intro r hr
  rw [evalDendron_append]
  have hnew_zero : evalDendron newBranches r.ctx r.inp = 0 := by
    induction newBranches with
    | nil => rfl
    | cons b rest ih =>
      simp only [evalDendron]
      have hb0 : evalPlasticBranch b r.ctx r.inp = 0 :=
        disjoint_context_branch_zero_on_observed b observed (hdisj b (List.Mem.head rest)) r hr
      have hrest0 := ih (fun b' hb' => hdisj b' (List.Mem.tail b hb'))
      omega
  omega


-- =============================================================================
-- BLOQUE 5 · Muro 2 — Profundidad μPC y Abstención por Inhibición Lateral
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 5A · Estabilidad de Norma/Energía Acotada en L Capas Residuales Re-escaladas
-- -----------------------------------------------------------------------------

/-- Recurrencia residual sin re-escalado (control negativo de EVPE): `h_{ℓ+1} = h_ℓ + h_ℓ = 2 h_ℓ`. -/
def unscaledResidualEnergy (e0 : Nat) : Nat → Nat
  | 0 => e0
  | ℓ + 1 => unscaledResidualEnergy e0 ℓ + unscaledResidualEnergy e0 ℓ

/-- Teorema 5.1a · Contraste de explosión geométrica sin re-escalado `μP`:
    tras `L` capas sin escalado, la energía crece geométricamente como `2^L * e0`. -/
theorem unscaled_residual_geometric_growth (e0 L : Nat) :
    unscaledResidualEnergy e0 L = 2 ^ L * e0 := by
  induction L with
  | zero => simp [unscaledResidualEnergy]
  | succ k ih =>
    simp only [unscaledResidualEnergy, ih]
    rw [Nat.pow_succ, Nat.mul_comm (2 ^ k) 2, Nat.mul_assoc]
    omega

/-- Lema 5.1b · Invariante de prefijo para `L` capas residuales con paso re-escalado `1/L`:
    si cada capa `ℓ < L` satisface `L * e (ℓ + 1) ≤ L * e ℓ + B`, entonces para todo `k ≤ L`,
    `L * e k ≤ L * e 0 + k * B`. -/
theorem rescaled_residual_prefix_bound (L B : Nat) (e : Nat → Nat)
    (hstep : ∀ ℓ, ℓ < L → L * e (ℓ + 1) ≤ L * e ℓ + B) :
    ∀ k, k ≤ L → L * e k ≤ L * e 0 + k * B := by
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
    have hmul : (m + 1) * B = m * B + B := by rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Teorema 5.1 · Estabilidad de energía/norma acotada en `L` capas residuales re-escaladas
    (`residual_depth_bounded_growth`):
    si una red residual de profundidad arbitraria `L ≥ 1` re-escala cada paso residual por `1/L`
    (`L * e (ℓ + 1) ≤ L * e ℓ + B` para toda capa `ℓ < L`), entonces la energía en la capa `L`
    satisface **`e L ≤ e 0 + B`**, cota uniforme COMPLETAMENTE INDEPENDIENTE de la profundidad `L`
    (sin explosión geométrica incluso para `L = 12, 16, 1000, ...`)! -/
theorem residual_depth_bounded_growth (L B : Nat) (e : Nat → Nat)
    (hL : 0 < L)
    (hstep : ∀ ℓ, ℓ < L → L * e (ℓ + 1) ≤ L * e ℓ + B) :
    e L ≤ e 0 + B := by
  have hpref := rescaled_residual_prefix_bound L B e hstep L (Nat.le_refl L)
  have hrhs : L * e 0 + L * B = L * (e 0 + B) := (Nat.mul_add L (e 0) B).symm
  rw [hrhs] at hpref
  exact Nat.le_of_mul_le_mul_left hpref hL

/-- Recurrencia concreta de `L` capas residuales con paso escalado `δ ℓ / L`. -/
def rescaledResidualEnergy (L : Nat) (e0 : Nat) (δ : Nat → Nat) : Nat → Nat
  | 0 => e0
  | ℓ + 1 => rescaledResidualEnergy L e0 δ ℓ + δ ℓ / L

/-- Teorema 5.1c · Instanciación directa de la recurrencia `h_{ℓ+1} = h_ℓ + δ_ℓ / L`:
    si cada perturbación local cumple `δ ℓ ≤ B`, entonces `rescaledResidualEnergy L e0 δ L ≤ e0 + B`
    para toda profundidad `L ≥ 1`. -/
theorem div_step_residual_bounded_growth (L B e0 : Nat) (δ : Nat → Nat)
    (hL : 0 < L) (hbound : ∀ ℓ, ℓ < L → δ ℓ ≤ B) :
    rescaledResidualEnergy L e0 δ L ≤ e0 + B := by
  apply residual_depth_bounded_growth L B (rescaledResidualEnergy L e0 δ) hL
  intro ℓ hℓ
  simp only [rescaledResidualEnergy, Nat.mul_add]
  have hdiv : L * (δ ℓ / L) ≤ δ ℓ := Nat.mul_div_le (δ ℓ) L
  have hb : δ ℓ ≤ B := hbound ℓ hℓ
  omega

/-- Teorema 5.1d · Estabilidad contractiva en profundidad arbitraria `L` (relajación energética μPC):
    si cada capa satisface la contracción disipativa `D * e (ℓ + 1) ≤ (D - α) * e ℓ + α * B`
    con `0 < D` y `α ≤ D`, entonces para TODA profundidad `L : Nat`, `e L ≤ max (e 0) B`. -/
theorem contractive_residual_depth_bounded (D α B : Nat) (e : Nat → Nat)
    (hD : 0 < D) (hα : α ≤ D)
    (hstep : ∀ ℓ, D * e (ℓ + 1) ≤ (D - α) * e ℓ + α * B) :
    ∀ L : Nat, e L ≤ max (e 0) B := by
  intro L
  induction L with
  | zero => exact Nat.le_max_left (e 0) B
  | succ k ih =>
    let M := max (e 0) B
    have hB : B ≤ M := Nat.le_max_right (e 0) B
    have h1 : (D - α) * e k ≤ (D - α) * M := Nat.mul_le_mul_left (D - α) ih
    have h2 : α * B ≤ α * M := Nat.mul_le_mul_left α hB
    have hcomb : (D - α) * e k + α * B ≤ D * M := by
      have hsum := Nat.add_le_add h1 h2
      have hfac : (D - α) * M + α * M = D * M := by
        rw [← Nat.add_mul, Nat.sub_add_cancel hα]
      rw [hfac] at hsum
      exact hsum
    have hnext : D * e (k + 1) ≤ D * M := Nat.le_trans (hstep k) hcomb
    exact Nat.le_of_mul_le_mul_left hnext hD

-- -----------------------------------------------------------------------------
-- 5B · Inhibición Lateral *Shunting* Simétrica → Abstención Calibrada Emergente
-- -----------------------------------------------------------------------------

/-- Decisión de un circuito competitivo de dos hipótesis con abstención explícita. -/
inductive LateralDecision where
  | Abstain
  | Winner1
  | Winner2
  deriving DecidableEq, Repr

/-- Condición exacta racional (sin pérdida por redondeo) de que una hipótesis con señal `uSelf`
    supere el umbral racional `θNum / θDen` bajo inhibición lateral *shunting* divisiva de la
    hipótesis rival `uRival`:
      `uSelf / (1 + γ * uRival) ≥ θNum / θDen  ⟺  uSelf * θDen ≥ θNum * (1 + γ * uRival)`. -/
def lateralShuntingFires (uSelf uRival γ θNum θDen : Nat) : Bool :=
  decide (uSelf * θDen ≥ θNum * (1 + γ * uRival))

/-- Regla de decisión lateral competitiva: elige ganador único solo si exactamente una hipótesis
    supera el umbral tras el *shunting* lateral; en empate o debilidad emite `Abstain`. -/
def lateralDecision (u1 u2 γ θNum θDen : Nat) : LateralDecision :=
  match lateralShuntingFires u1 u2 γ θNum θDen, lateralShuntingFires u2 u1 γ θNum θDen with
  | true, false => .Winner1
  | false, true => .Winner2
  | _, _        => .Abstain

/-- Lema 5.2a · En empate exacto (`u1 = u2 = u`) bajo ganancia lateral `γ` y umbral `θ ≥ 1/γ`
    (`θNum > 0` y `γ * θNum ≥ θDen`), la señal post-*shunting* queda ESTRICTAMENTE por debajo
    del umbral para TODO `u : Nat` (incluso excitaciones arbitrariamente grandes!). -/
theorem symmetric_divisive_shunting_below_threshold (u γ θNum θDen : Nat)
    (hθpos : 0 < θNum) (hgain : θDen ≤ γ * θNum) :
    u * θDen < θNum * (1 + γ * u) ∧
    lateralShuntingFires u u γ θNum θDen = false := by
  have hmul : u * θDen ≤ u * (γ * θNum) := Nat.mul_le_mul_left u hgain
  have hrhs : θNum * (1 + γ * u) = θNum + u * (γ * θNum) := by
    rw [Nat.mul_add, Nat.mul_one]
    have hcomm : θNum * (γ * u) = u * (γ * θNum) := by
      rw [← Nat.mul_assoc, Nat.mul_comm θNum γ, Nat.mul_comm (γ * θNum) u]
    rw [hcomm]
  have hlt : u * θDen < θNum * (1 + γ * u) := by omega
  refine ⟨hlt, ?_⟩
  unfold lateralShuntingFires
  exact decide_eq_false (by omega)

/-- Teorema 5.2 · Abstención calibrada emergente por inhibición lateral *shunting* simétrica
    (`symmetric_lateral_inhibition_abstains`):
    si dos hipótesis empatan (`u1 = u2 = u`) y se inhiben mutuamente por igual con `γ * θNum ≥ θDen`
    y `θNum > 0`, entonces NINGUNA supera el umbral de disparo y el circuito emite `Abstain`. -/
theorem symmetric_lateral_inhibition_abstains (u γ θNum θDen : Nat)
    (hθpos : 0 < θNum) (hgain : θDen ≤ γ * θNum) :
    lateralShuntingFires u u γ θNum θDen = false ∧
    lateralDecision u u γ θNum θDen = LateralDecision.Abstain := by
  have hlt := (symmetric_divisive_shunting_below_threshold u γ θNum θDen hθpos hgain).2
  refine ⟨hlt, ?_⟩
  unfold lateralDecision
  rw [hlt]

/-- Teorema 5.2b · No-vacuidad / decisividad en asimetría:
    cuando la hipótesis 1 tiene evidencia suficiente (`u1 * θDen ≥ θNum`) y la rival es nula
    (`u2 = 0`), la misma regla de inhibición lateral selecciona limpiamente `Winner1`. -/
theorem asymmetric_lateral_inhibition_selects_winner (u1 γ θNum θDen : Nat)
    (hθpos : 0 < θNum) (hdom : θNum ≤ u1 * θDen) :
    lateralShuntingFires u1 0 γ θNum θDen = true ∧
    lateralShuntingFires 0 u1 γ θNum θDen = false ∧
    lateralDecision u1 0 γ θNum θDen = LateralDecision.Winner1 := by
  have h1 : lateralShuntingFires u1 0 γ θNum θDen = true := by
    unfold lateralShuntingFires
    simp only [Nat.mul_zero, Nat.add_zero, Nat.mul_one]
    exact decide_eq_true hdom
  have h2 : lateralShuntingFires 0 u1 γ θNum θDen = false := by
    unfold lateralShuntingFires
    simp only [Nat.zero_mul]
    have hpos : 0 < θNum * (1 + γ * u1) := Nat.mul_pos hθpos (by omega)
    exact decide_eq_false (by omega)
  refine ⟨h1, h2, ?_⟩
  unfold lateralDecision
  rw [h1, h2]

/-- Variante con veto lateral duro simétrico: si ambas hipótesis empatadas alcanzan el umbral de
    veto mutuo (`u ≥ τLat`), el veto cruzado anula ambas a `0 < θ`; si `u < τLat ≤ θ`, tampoco
    alcanzan el umbral `θ`. En TODO caso `u : Nat`, ninguna dispara. -/
def hardLateralOutput (uSelf uRival τLat : Nat) : Nat :=
  if decide (uRival ≥ τLat) then 0 else uSelf

theorem symmetric_hard_veto_lateral_abstains (u τLat θ : Nat)
    (hθpos : 0 < θ) (hτle : τLat ≤ θ) :
    hardLateralOutput u u τLat < θ := by
  unfold hardLateralOutput
  cases h : decide (u ≥ τLat) with
  | true =>
    simp only [↓reduceIte]
    exact hθpos
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hlt : ¬ (u ≥ τLat) := of_decide_eq_false h
    omega


-- =============================================================================
-- BLOQUE 6 · Muro 3 — Procedencia en Memoria Paginada y 1-Shot Seguro (`PL05`)
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 6A · Conservación de Procedencia `[S#sid]` en Catálogo Paginado en Disco
-- -----------------------------------------------------------------------------

/-- Descriptor de un pasaje paginado en disco (`corpus_disco.g5`) identificado por `[S#sid]`. -/
structure PagedPassage where
  sid : Nat
  pageOffset : Nat
  pageLen : Nat
  contentHash : Nat
  deriving DecidableEq, Repr

/-- Catálogo autorizado de pasajes paginados en disco. -/
structure PagedCatalog where
  passages : List PagedPassage
  deriving DecidableEq, Repr

/-- Afirmación relacional citada con identificador de pasaje `[S#sid]` y roles asimétricos `PL05`. -/
structure CitedClaim where
  sid : Nat
  agent : Nat
  rel : Nat
  patient : Nat
  polarity : Bool
  deriving DecidableEq, Repr

/-- Búsqueda por índice paginado `[S#sid]` en el catálogo autorizado en disco. -/
def fetchPassage (cat : PagedCatalog) (sid : Nat) : Option PagedPassage :=
  cat.passages.find? (fun p => p.sid == sid)

/-- Lema 6.1a · Toda búsqueda exitosa `fetchPassage cat sid = some p` devuelve un pasaje
    genuino perteneciente al catálogo autorizado con `p.sid = sid`. -/
theorem paged_lookup_mem_catalog (cat : PagedCatalog) (sid : Nat) (p : PagedPassage)
    (hfound : fetchPassage cat sid = some p) :
    p ∈ cat.passages ∧ p.sid = sid := by
  unfold fetchPassage at hfound
  rcases cat with ⟨ps⟩
  induction ps with
  | nil => cases hfound
  | cons hd tl ih =>
    simp only [List.find?_cons] at hfound
    cases heq : (hd.sid == sid) with
    | true =>
      rw [heq] at hfound
      injection hfound with hpeq
      subst hpeq
      exact ⟨List.Mem.head tl, of_decide_eq_true heq⟩
    | false =>
      rw [heq] at hfound
      rcases ih hfound with ⟨hmem, hsid⟩
      exact ⟨List.Mem.tail hd hmem, hsid⟩

/-- Lema 6.1b · Si ningún pasaje del catálogo tiene identificador `sid`, `fetchPassage` devuelve `none`. -/
theorem paged_lookup_none_of_not_mem (cat : PagedCatalog) (sid : Nat)
    (hmiss : ∀ p ∈ cat.passages, p.sid ≠ sid) :
    fetchPassage cat sid = none := by
  unfold fetchPassage
  rcases cat with ⟨ps⟩
  induction ps with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.find?_cons]
    have hne : hd.sid ≠ sid := hmiss hd (List.Mem.head tl)
    have hbeq : (hd.sid == sid) = false := by
      cases h : (hd.sid == sid) with
      | false => rfl
      | true => exact absurd (of_decide_eq_true h) hne
    rw [hbeq]
    exact ih (fun p hp => hmiss p (List.Mem.tail hd hp))

/-- Emisión verificada de una respuesta desde memoria paginada `[S#sid]`:
    exige existencia real del pasaje en el catálogo autorizado Y aprobación del circuito `valid`. -/
def emitCitedResponse (cat : PagedCatalog) (valid : CitedClaim → Bool)
    (claim : CitedClaim) : Option CitedClaim :=
  match fetchPassage cat claim.sid with
  | none => none
  | some _ => if valid claim then some claim else none

/-- Teorema 6.1 · Conservación exacta de procedencia en memoria paginada:
    toda respuesta emitida `some out` desde pasajes paginados `[S#sid]` conserva pertenencia
    estricta al catálogo autorizado (`∃ p ∈ cat.passages, p.sid = out.sid`) y pasa `valid`. -/
theorem paged_response_preserves_provenance (cat : PagedCatalog)
    (valid : CitedClaim → Bool) (claim out : CitedClaim)
    (hemit : emitCitedResponse cat valid claim = some out) :
    out = claim ∧
    (∃ p ∈ cat.passages, p.sid = out.sid) ∧
    valid out = true := by
  unfold emitCitedResponse at hemit
  cases hlook : fetchPassage cat claim.sid with
  | none =>
    rw [hlook] at hemit
    cases hemit
  | some p =>
    rw [hlook] at hemit
    cases hval : valid claim with
    | false =>
      rw [hval] at hemit
      cases hemit
    | true =>
      rw [hval] at hemit
      injection hemit with hout
      subst hout
      have hp := paged_lookup_mem_catalog cat claim.sid p hlook
      exact ⟨rfl, ⟨p, hp.1, hp.2⟩, hval⟩

/-- Teorema 6.1c · Rechazo total de citas `[S#sid]` inventadas o fuera de catálogo. -/
theorem unauthorized_sid_rejected (cat : PagedCatalog)
    (valid : CitedClaim → Bool) (claim : CitedClaim)
    (hmiss : ∀ p ∈ cat.passages, p.sid ≠ claim.sid) :
    emitCitedResponse cat valid claim = none := by
  unfold emitCitedResponse
  rw [paged_lookup_none_of_not_mem cat claim.sid hmiss]

/-- Auditoría en bloque de una respuesta multi-pasaje: conserva únicamente afirmaciones
    con cita `[S#sid]` verificada en catálogo y aprobadas por el circuito. -/
def emitAllCited (cat : PagedCatalog) (valid : CitedClaim → Bool)
    (claims : List CitedClaim) : List CitedClaim :=
  claims.filterMap (emitCitedResponse cat valid)

/-- Teorema 6.1d · Toda afirmación de una respuesta multi-pasaje emitida desde disco
    conserva procedencia en el catálogo autorizado y validación positiva. -/
theorem paged_multi_response_all_authorized (cat : PagedCatalog)
    (valid : CitedClaim → Bool) (claims : List CitedClaim) :
    ∀ out ∈ emitAllCited cat valid claims,
      (∃ p ∈ cat.passages, p.sid = out.sid) ∧ valid out = true := by
  intro out hout
  unfold emitAllCited at hout
  rw [List.mem_filterMap] at hout
  rcases hout with ⟨claim, _, hemit⟩
  have hp := paged_response_preserves_provenance cat valid claim out hemit
  exact ⟨hp.2.1, hp.2.2⟩

-- -----------------------------------------------------------------------------
-- 6B · Aprendizaje 1-Shot bajo Guarda Tímica y Preservación de Vetos `PL05`
-- -----------------------------------------------------------------------------

/-- Circuito de Dendrones Lingüísticos con ramas positivas aprendidas (paráfrasis/modismos)
    y capa de vetos *shunting* `PL05` (inversión de roles, negación, contradicción). -/
structure LangDendronCircuit where
  posBranches : List (CitedClaim → Bool)
  pl05Vetoes : List (CitedClaim → Bool)

/-- Disparo de al menos un veto *shunting* `PL05` sobre una afirmación `c`. -/
def anyVetoActive (vetoes : List (CitedClaim → Bool)) (c : CitedClaim) : Bool :=
  vetoes.any (fun v => v c)

/-- Evaluación del circuito lingüístico: cualquier veto `PL05` activo anula por *shunting*
    a `false` sin importar cuántas ramas positivas disparen. -/
def evalLangCircuit (circ : LangDendronCircuit) (c : CitedClaim) : Bool :=
  if anyVetoActive circ.pl05Vetoes c then false
  else circ.posBranches.any (fun b => b c)

/-- Guarda tímica para aprendizaje 1-shot: rechaza toda rama candidata `bNew` que dispare
    sobre cualquier contraejemplo negativo o inversión `PL05` en `negExamples`. -/
def thymicAcceptsOneShot (bNew : CitedClaim → Bool) (negExamples : List CitedClaim) : Bool :=
  negExamples.all (fun neg => !(bNew neg))

/-- Brote constructivo 1-shot bajo guarda tímica:
    si `bNew` pasa la selección negativa tímica, se añade a `posBranches` y los nuevos vetos
    `extraVetoes` se anexan a `pl05Vetoes` (jamás se elimina ni sobrescribe un veto existente);
    si falla la guarda tímica, el circuito permanece inalterado. -/
def sproutOneShotGuarded (circ : LangDendronCircuit)
    (bNew : CitedClaim → Bool) (negExamples : List CitedClaim)
    (extraVetoes : List (CitedClaim → Bool)) : LangDendronCircuit :=
  if thymicAcceptsOneShot bNew negExamples then
    { posBranches := circ.posBranches ++ [bNew],
      pl05Vetoes  := circ.pl05Vetoes ++ extraVetoes }
  else
    circ

/-- Lema 6.2a · Anexar vetos nunca desactiva un veto `PL05` preexistente. -/
theorem anyVetoActive_append_left (vs1 vs2 : List (CitedClaim → Bool)) (c : CitedClaim)
    (h1 : anyVetoActive vs1 c = true) :
    anyVetoActive (vs1 ++ vs2) c = true := by
  unfold anyVetoActive at h1 ⊢
  rw [List.any_append, h1]
  rfl

/-- Teorema 6.2 · Preservación absoluta de vetos `PL05` bajo aprendizaje 1-shot:
    el aprendizaje 1-shot de cualquier nueva rama `bNew` bajo guarda tímica NUNCA invalida
    ningún veto `PL05` existente ni permite emitir una afirmación vetada. -/
theorem oneshot_sprouting_preserves_all_pl05_vetoes (circ : LangDendronCircuit)
    (bNew : CitedClaim → Bool) (negExamples : List CitedClaim)
    (extraVetoes : List (CitedClaim → Bool)) (c : CitedClaim)
    (hveto : anyVetoActive circ.pl05Vetoes c = true) :
    let circ' := sproutOneShotGuarded circ bNew negExamples extraVetoes
    anyVetoActive circ'.pl05Vetoes c = true ∧
    evalLangCircuit circ' c = false := by
  intro circ'
  unfold circ' sproutOneShotGuarded
  cases hacc : thymicAcceptsOneShot bNew negExamples with
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine ⟨hveto, ?_⟩
    unfold evalLangCircuit
    simp [hveto]
  | true =>
    simp only [↓reduceIte]
    have hv' : anyVetoActive (circ.pl05Vetoes ++ extraVetoes) c = true :=
      anyVetoActive_append_left circ.pl05Vetoes extraVetoes c hveto
    refine ⟨hv', ?_⟩
    unfold evalLangCircuit
    simp [hv']

/-- Teorema 6.2b · Rechazo tímico de inyección venenosa `PL05`:
    si la rama 1-shot candidata intenta activar sobre un ejemplo negativo `neg ∈ negExamples`,
    la guarda tímica la bloquea y el circuito queda bit a bit idéntico al original. -/
theorem oneshot_thymic_rejects_pl05_poison (circ : LangDendronCircuit)
    (bNew : CitedClaim → Bool) (negExamples : List CitedClaim)
    (extraVetoes : List (CitedClaim → Bool)) (neg : CitedClaim)
    (hmem : neg ∈ negExamples) (hfires : bNew neg = true) :
    thymicAcceptsOneShot bNew negExamples = false ∧
    sproutOneShotGuarded circ bNew negExamples extraVetoes = circ := by
  have hrej : thymicAcceptsOneShot bNew negExamples = false := by
    unfold thymicAcceptsOneShot
    cases hall : negExamples.all (fun x => !(bNew x)) with
    | false => rfl
    | true =>
      rw [List.all_eq_true] at hall
      have hneg := hall neg hmem
      rw [hfires] at hneg
      cases hneg
  refine ⟨hrej, ?_⟩
  unfold sproutOneShotGuarded
  simp [hrej]

/-- Teorema 6.2c · Generalización efectiva del aprendizaje 1-shot seguro (no-vacuidad):
    si `bNew` pasa la guarda tímica, dispara sobre una afirmación segura `c` sin vetos activos,
    entonces el circuito extendido activa sobre `c` (y si `[S#sid]` está en catálogo, la emite). -/
theorem oneshot_sprouting_generalizes_when_safe (circ : LangDendronCircuit)
    (bNew : CitedClaim → Bool) (negExamples : List CitedClaim)
    (extraVetoes : List (CitedClaim → Bool)) (c : CitedClaim)
    (hacc : thymicAcceptsOneShot bNew negExamples = true)
    (hb : bNew c = true)
    (hnoveto : anyVetoActive (circ.pl05Vetoes ++ extraVetoes) c = false) :
    evalLangCircuit (sproutOneShotGuarded circ bNew negExamples extraVetoes) c = true := by
  unfold sproutOneShotGuarded
  simp only [hacc, ↓reduceIte, evalLangCircuit, hnoveto, Bool.false_eq_true]
  rw [List.any_append]
  simp [hb]

/-- Teorema 6.2d · Cero olvido de conocimiento lingüístico previo tras 1-shot (con `extraVetoes = []`):
    toda afirmación que el circuito aceptaba antes sigue siendo aceptada después del brote 1-shot. -/
theorem oneshot_sprouting_preserves_positive_memory (circ : LangDendronCircuit)
    (bNew : CitedClaim → Bool) (negExamples : List CitedClaim) (c : CitedClaim)
    (hprev : evalLangCircuit circ c = true) :
    evalLangCircuit (sproutOneShotGuarded circ bNew negExamples []) c = true := by
  unfold sproutOneShotGuarded
  cases hacc : thymicAcceptsOneShot bNew negExamples with
  | false =>
    simpa using hprev
  | true =>
    simp only [↓reduceIte]
    unfold evalLangCircuit at hprev ⊢
    cases hv : anyVetoActive circ.pl05Vetoes c with
    | true =>
      rw [hv] at hprev
      simp at hprev
    | false =>
      rw [hv] at hprev
      simp only [Bool.false_eq_true, ↓reduceIte] at hprev
      simp only [List.append_nil, hv, Bool.false_eq_true, ↓reduceIte, List.any_append, hprev,
                 Bool.true_or]

/-- Teorema 6.3 · Integración fin-a-fin Muro 3 (memoria paginada `[S#sid]` + 1-shot + `PL05`):
    combinando emisión paginada desde catálogo con aprendizaje 1-shot bajo guarda tímica:
      1) toda respuesta emitida conserva pertenencia al catálogo autorizado y respeta todos los
         vetos `PL05` preexistentes;
      2) toda afirmación previamente vetada por `PL05` queda bloqueada (`none`), incluso si su
         `[S#sid]` pertenece al catálogo autorizado. -/
theorem paged_oneshot_preserves_provenance_and_pl05 (cat : PagedCatalog)
    (circ : LangDendronCircuit) (bNew : CitedClaim → Bool)
    (negExamples : List CitedClaim) (extraVetoes : List (CitedClaim → Bool))
    (claim : CitedClaim) :
    let circ' := sproutOneShotGuarded circ bNew negExamples extraVetoes
    (∀ out, emitCitedResponse cat (evalLangCircuit circ') claim = some out →
      (∃ p ∈ cat.passages, p.sid = out.sid) ∧ anyVetoActive circ.pl05Vetoes out = false) ∧
    (anyVetoActive circ.pl05Vetoes claim = true →
      emitCitedResponse cat (evalLangCircuit circ') claim = none) := by
  intro circ'
  constructor
  · intro out hemit
    have hp := paged_response_preserves_provenance cat (evalLangCircuit circ') claim out hemit
    refine ⟨hp.2.1, ?_⟩
    cases hv : anyVetoActive circ.pl05Vetoes out with
    | false => rfl
    | true =>
      have hblk := (oneshot_sprouting_preserves_all_pl05_vetoes circ bNew negExamples extraVetoes out hv).2
      have hval := hp.2.2
      rw [hblk] at hval
      cases hval
  · intro hveto
    have hblk : evalLangCircuit circ' claim = false :=
      (oneshot_sprouting_preserves_all_pl05_vetoes circ bNew negExamples extraVetoes claim hveto).2
    unfold emitCitedResponse
    cases fetchPassage cat claim.sid with
    | none => rfl
    | some _ =>
      rw [hblk]
      rfl

/-- Teorema 6.4 · Testigo integrado fin-a-fin de Muro 3 (memoria paginada + 1-shot + `PL05`):
    sobre un catálogo paginado con pasaje autorizado `sid = 106` y un veto `PL05` asimétrico
    (`agent = 2 ∧ patient = 1` vetado), tras brotar una rama 1-shot segura para la relación `rel = 42`,
    la proposición directa autorizada se emite con procedencia verificada mientras que la
    proposición con roles invertidos (`PL05`, misma bolsa de entidades `{1, 2}` y misma cita `106`)
    es bloqueada estrictamente (`none`). -/
theorem pl05_inverted_role_blocked_after_oneshot :
    let cat : PagedCatalog :=
      { passages := [{ sid := 106, pageOffset := 4096, pageLen := 256, contentHash := 99173 }] }
    let pl05Veto : CitedClaim → Bool := fun c => decide (c.agent = 2 ∧ c.patient = 1)
    let circ0 : LangDendronCircuit := { posBranches := [], pl05Vetoes := [pl05Veto] }
    let bOneShot : CitedClaim → Bool := fun c => decide (c.rel = 42 ∧ c.agent = 1 ∧ c.patient = 2)
    let cForward : CitedClaim := { sid := 106, agent := 1, rel := 42, patient := 2, polarity := true }
    let cInverted : CitedClaim := { sid := 106, agent := 2, rel := 42, patient := 1, polarity := true }
    let circ1 := sproutOneShotGuarded circ0 bOneShot [cInverted] []
    emitCitedResponse cat (evalLangCircuit circ1) cForward = some cForward ∧
    emitCitedResponse cat (evalLangCircuit circ1) cInverted = none := by
  decide

end Dendron50

-- =============================================================================
-- AUDITORÍA EXHAUSTIVA `#print axioms` SOBRE TODOS LOS TEOREMAS Y LEMAS
-- =============================================================================

-- Bloque 1
#print axioms Dendron50.perceptron_cannot_compute_xor
#print axioms Dendron50.single_dcaap_branch_computes_xor
#print axioms Dendron50.branchDrive_ones_eq_countTrue
#print axioms Dendron50.single_dcaap_branch_exact_threshold
#print axioms Dendron50.single_dcaap_branch_exact_interval
#print axioms Dendron50.countTrue_le_length
#print axioms Dendron50.parityBool_eq_countTrue_mod2
#print axioms Dendron50.single_dendron_computes_nbit_parity
#print axioms Dendron50.traceAB_traceBA_same_bag
#print axioms Dendron50.dendroplexing_distinguishes_order
#print axioms Dendron50.bag_of_events_blind_to_order

-- Bloque 2
#print axioms Dendron50.zero_basal_implies_zero_soma_any_apical
#print axioms Dendron50.zero_basal_never_fires_any_apical
#print axioms Dendron50.somaPotential_nil_apical_le
#print axioms Dendron50.apical_amplification_monotone
#print axioms Dendron50.apical_strict_amplification_iff_positive_basal

-- Bloque 3
#print axioms Dendron50.additive_negation_overridable
#print axioms Dendron50.shunting_veto_unoverridable
#print axioms Dendron50.shunting_veto_blocks_any_threshold
#print axioms Dendron50.shunting_divisive_veto_zero
#print axioms Dendron50.shunting_divisive_monotone_conductance
#print axioms Dendron50.composed_veto_active_if_mem_true
#print axioms Dendron50.composed_veto_monotone_append
#print axioms Dendron50.composed_veto_unoverridable
#print axioms Dendron50.all_branches_vetoed_implies_zero_soma
#print axioms Dendron50.perisomatic_veto_unoverridable
#print axioms Dendron50.vetoed_branch_invariant_under_arbitrary_drive

-- Bloque 4
#print axioms Dendron50.labile_betting_step_martingale
#print axioms Dendron50.int_mul_nonneg_le
#print axioms Dendron50.labile_betting_wealth_nonneg
#print axioms Dendron50.ofNat_toNat_of_nonneg
#print axioms Dendron50.labile_betting_step_is_nat_supermartingale
#print axioms Dendron50.stoppedSpineWealth_lt_eq
#print axioms Dendron50.consolidatedBy_iff_stoppedSpineWealth_ge
#print axioms Dendron50.stopped_spine_is_supermartingale
#print axioms Dendron50.supermartingale_expected_wealth_nonincreasing
#print axioms Dendron50.optional_stopping_labile_spine
#print axioms Dendron50.markov_on_stopped_spine
#print axioms Dendron50.labile_spine_ville_bound
#print axioms Dendron50.labile_betting_eprocess_ville_bound
#print axioms Dendron50.sumFalseConsolidation_succ
#print axioms Dendron50.anyFalseConsolidation_le_sum
#print axioms Dendron50.atp_capped_spines_fwer_bound
#print axioms Dendron50.mdl_rejects_zero_gain_branch
#print axioms Dendron50.mdl_pac_rejects_insufficient_gain
#print axioms Dendron50.evalDendron_append
#print axioms Dendron50.disjoint_context_branch_zero_on_observed
#print axioms Dendron50.metaplastic_freeze_preserves_eval
#print axioms Dendron50.thymic_sprouting_preserves_observed
#print axioms Dendron50.thymic_iterated_sprouting_preserves_observed

-- Bloque 5
#print axioms Dendron50.unscaled_residual_geometric_growth
#print axioms Dendron50.rescaled_residual_prefix_bound
#print axioms Dendron50.residual_depth_bounded_growth
#print axioms Dendron50.div_step_residual_bounded_growth
#print axioms Dendron50.contractive_residual_depth_bounded
#print axioms Dendron50.symmetric_divisive_shunting_below_threshold
#print axioms Dendron50.symmetric_lateral_inhibition_abstains
#print axioms Dendron50.asymmetric_lateral_inhibition_selects_winner
#print axioms Dendron50.symmetric_hard_veto_lateral_abstains

-- Bloque 6
#print axioms Dendron50.paged_lookup_mem_catalog
#print axioms Dendron50.paged_lookup_none_of_not_mem
#print axioms Dendron50.paged_response_preserves_provenance
#print axioms Dendron50.unauthorized_sid_rejected
#print axioms Dendron50.paged_multi_response_all_authorized
#print axioms Dendron50.anyVetoActive_append_left
#print axioms Dendron50.oneshot_sprouting_preserves_all_pl05_vetoes
#print axioms Dendron50.oneshot_thymic_rejects_pl05_poison
#print axioms Dendron50.oneshot_sprouting_generalizes_when_safe
#print axioms Dendron50.oneshot_sprouting_preserves_positive_memory
#print axioms Dendron50.paged_oneshot_preserves_provenance_and_pl05
#print axioms Dendron50.pl05_inverted_role_blocked_after_oneshot
