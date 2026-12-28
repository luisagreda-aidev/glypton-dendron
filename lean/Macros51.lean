/-
  Glypton 5.1 · Pista 2 (`v51-macros`) — Certificación Formal en Lean 4.36.0
  de Macros Epigenéticas / Apicales en Brújula-Dendrón (`Macros51.lean`)

  Núcleo puro de Lean 4.36.0 (sin Mathlib, solo `Init`):
    - 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito sobre TODOS y CADA UNO de los teoremas y lemas declarados.

  Estructura en 4 Bloques Matemáticos:
    Bloque 1 · Metilación por defecto (`gate = 0`) y Coste Cero en Presupuesto:
               ley de compuerta cromatínica (`lofoGain ≤ 0`, auto-silenciamiento negativo
               `negMethyl ≥ maxMethyl`, asimetría basal–apical de Larkum `basal = 0`),
               y teorema principal `methylated_macro_zero_budget_cost`: cuando toda macro
               está metilada (`gate = 0`), el MDL efectivo, los puntajes, el orden de
               primitivas y el prefijo de búsqueda hasta presupuesto `B` son EXACTAMENTE
               idénticos a primitivas puras con coste `0` de macros.
    Bloque 2 · Escala de Biblioteca Sin Degradación (`24 → 200` o `k` arbitrario):
               añadir cualquier lista de `k` macros señuelo/irrelevantes metiladas
               (`lofoGain ≤ 0` o auto-silenciadas) deja exactamente invariantes los
               puntajes, el orden y las expansiones de la búsqueda.
    Bloque 3 · Completitud Preservada con Compuerta Epigenética + Suelo Frío `ε`:
               en búsqueda intercalada con deduplicación (flujo frío MDL puro metilado
               con cuota `coldQuota` + flujo guiado epigenético arbitrario o envenenado),
               todo programa objetivo en el prefijo `coldQuota` del flujo frío es
               visitado garantizadamente dentro del presupuesto total `B`.
    Bloque 4 · Calibración Exacta `0 %` Error en OOG y Seguridad por Consenso Guardado:
               en mundos fuera de gramática (`OOG`, ningún programa pasa verificación
               `train+val`), el filtro determinista + `ConsensusGuardedModel` devuelve
               `ABSTAIN` (`none`) en toda consulta con `0` errores selectivos bajo
               cualquier biblioteca de macros y compuertas epigenéticas; y si el programa
               verdadero sobrevive, nunca se emite una predicción errónea.
-/

namespace Macros51

-- =============================================================================
-- BLOQUE 1 · Metilación por Defecto (`gate = 0`) y Coste Cero en Presupuesto
-- =============================================================================

/-- Descriptor formal de una macro epigenética con estado de metilación, utilidad `LOFO`,
    auto-silenciamiento negativo y umbral promotor contextual. -/
structure EpigeneticMacro where
  templateId : Nat
  mdlSaving : Nat
  logitBoost : Nat
  lofoGain : Int
  negMethyl : Nat
  maxMethyl : Nat
  tauProm : Nat
  deriving DecidableEq, Repr

/-- Toda macro nace metilada por defecto (`lofoGain = 0`, aún no verificada en Sleep). -/
def newMethylatedMacro (templateId mdlSaving logitBoost maxMethyl tauProm : Nat) :
    EpigeneticMacro :=
  { templateId := templateId
  , mdlSaving := mdlSaving
  , logitBoost := logitBoost
  , lofoGain := 0
  , negMethyl := 0
  , maxMethyl := maxMethyl
  , tauProm := tauProm }

/-- Compuerta epigenética/apical efectiva (`0` = metilada/silenciada, `> 0` = abierta):
    exige simultáneamente:
      (1) utilidad marginal verificada `lofoGain > 0`,
      (2) no auto-silenciada (`negMethyl < maxMethyl`),
      (3) evidencia basal positiva (`basal > 0`, asimetría de Larkum),
      (4) coincidencia del promotor contextual (`prom ≥ tauProm`). -/
def effectiveGate (m : EpigeneticMacro) (basal prom : Nat) : Nat :=
  if decide (0 < m.lofoGain) &&
     decide (m.negMethyl < m.maxMethyl) &&
     decide (0 < basal) &&
     decide (m.tauProm ≤ prom)
  then m.maxMethyl - m.negMethyl
  else 0

/-- Lema 1.1 · Toda macro recién creada nace metilada con compuerta exactamente `0`. -/
theorem born_methylated_zero_gate
    (tid sav bst maxM tauP basal prom : Nat) :
    effectiveGate (newMethylatedMacro tid sav bst maxM tauP) basal prom = 0 := by
  unfold effectiveGate newMethylatedMacro
  rfl

/-- Lema 1.2 · Utilidad `LOFO ≤ 0` mantiene la macro estrictamente metilada (`gate = 0`). -/
theorem lofo_nonpositive_forces_methylation
    (m : EpigeneticMacro) (basal prom : Nat) (hlofo : m.lofoGain ≤ 0) :
    effectiveGate m basal prom = 0 := by
  unfold effectiveGate
  have h : decide (0 < m.lofoGain) = false := decide_eq_false (by omega)
  simp [h]

/-- Lema 1.3 · Auto-silenciamiento dinámico (metilación negativa `negMethyl ≥ maxMethyl`)
    cierra la compuerta a `0` independientemente de la señal promotora o basal. -/
theorem negative_methylation_auto_silences
    (m : EpigeneticMacro) (basal prom : Nat) (hsil : m.maxMethyl ≤ m.negMethyl) :
    effectiveGate m basal prom = 0 := by
  unfold effectiveGate
  have h : decide (m.negMethyl < m.maxMethyl) = false := decide_eq_false (by omega)
  simp [h]

/-- Lema 1.4 · Asimetría Basal–Apical (Larkum): sin evidencia basal (`basal = 0`),
    ninguna señal promotora apical puede abrir la macro (`gate = 0`, cero alucinación). -/
theorem zero_basal_blocks_apical_macro
    (m : EpigeneticMacro) (prom : Nat) :
    effectiveGate m 0 prom = 0 := by
  unfold effectiveGate
  simp

/-- Lema 1.5 · Promotor contextual por debajo de umbral (`prom < tauProm`) mantiene `gate = 0`. -/
theorem promoter_below_threshold_stays_methylated
    (m : EpigeneticMacro) (basal prom : Nat) (hlow : prom < m.tauProm) :
    effectiveGate m basal prom = 0 := by
  unfold effectiveGate
  have h : decide (m.tauProm ≤ prom) = false := decide_eq_false (by omega)
  simp [h]

/-- Contexto observable de un mundo para evaluar la compuerta de cada macro. -/
structure WorldContext where
  basalOf : Nat → Nat
  promOf : Nat → Nat

/-- MDL efectivo de una plantilla `t` bajo una biblioteca de macros epigenéticas:
    cada macro metilada (`gate = 0`) aporta descuento `0`. -/
def effectiveMdl (baseMdl : Nat → Nat) (ctx : WorldContext)
    (lib : List EpigeneticMacro) (t : Nat) : Nat :=
  match lib with
  | [] => baseMdl t
  | m :: rest =>
    let g := effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId)
    let cur := effectiveMdl baseMdl ctx rest t
    if m.templateId == t && decide (0 < g) then
      cur - m.mdlSaving
    else
      cur

/-- Impulso acumulado de puntaje sobre plantilla `t` aportado por las macros activas. -/
def libraryBoost (ctx : WorldContext) (lib : List EpigeneticMacro) (t : Nat) : Int :=
  match lib with
  | [] => 0
  | m :: rest =>
    let g := effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId)
    let contrib : Int :=
      if m.templateId == t then Int.ofNat (g * m.logitBoost) else 0
    contrib + libraryBoost ctx rest t

/-- Puntaje efectivo de búsqueda de la plantilla `t`: puntaje base + impulso epigenético. -/
def scoreWithLibrary (baseScore : Nat → Int) (ctx : WorldContext)
    (lib : List EpigeneticMacro) (t : Nat) : Int :=
  baseScore t + libraryBoost ctx lib t

/-- Inserción estable descendente por puntaje (desempate determinista por id ascendente). -/
def insertByScore (scoreFn : Nat → Int) (t : Nat) : List Nat → List Nat
  | [] => [t]
  | h :: rest =>
    if decide (scoreFn t > scoreFn h) ||
       (decide (scoreFn t = scoreFn h) && decide (t ≤ h))
    then t :: h :: rest
    else h :: insertByScore scoreFn t rest

/-- Ordenamiento determinista de primitivas según `scoreFn`. -/
def rankPrimitives (scoreFn : Nat → Int) : List Nat → List Nat
  | [] => []
  | t :: rest => insertByScore scoreFn t (rankPrimitives scoreFn rest)

/-- Coste de presupuesto consumido por propuestas directas de macros activas (`gate > 0`). -/
def macroBudgetCost (ctx : WorldContext) (lib : List EpigeneticMacro) : Nat :=
  match lib with
  | [] => 0
  | m :: rest =>
    let g := effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId)
    (if decide (0 < g) then 1 else 0) + macroBudgetCost ctx rest

/-- Expansión de búsqueda hasta presupuesto `budget` con propuestas epigenéticas (solo si
    `gate > 0`) antepuestas al flujo ordenado de primitivas. -/
def epigeneticExpansionPrefix (baseScore : Nat → Int) (ctx : WorldContext)
    (lib : List EpigeneticMacro) (primitives : List Nat) (budget : Nat) : List Nat :=
  let activeMacroProposals : List Nat :=
    (lib.filter (fun m =>
      decide (0 < effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId)))).map
      (·.templateId)
  let ranked := rankPrimitives (scoreWithLibrary baseScore ctx lib) primitives
  (activeMacroProposals ++ ranked).take budget

/-- Expansión de referencia puramente de primitivas (biblioteca vacía). -/
def purePrimitiveExpansionPrefix (baseScore : Nat → Int)
    (primitives : List Nat) (budget : Nat) : List Nat :=
  (rankPrimitives baseScore primitives).take budget

/-- Lema 1.6a · Si todas las macros de `lib` están metiladas (`gate = 0`), `effectiveMdl`
    iguala exactamente `baseMdl`. -/
theorem all_methylated_preserves_mdl
    (baseMdl : Nat → Nat) (ctx : WorldContext) (lib : List EpigeneticMacro) (t : Nat)
    (hmeth : ∀ m ∈ lib, effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0) :
    effectiveMdl baseMdl ctx lib t = baseMdl t := by
  induction lib with
  | nil => rfl
  | cons m rest ih =>
    have hm0 : effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0 :=
      hmeth m (List.Mem.head rest)
    have hrest : ∀ x ∈ rest,
        effectiveGate x (ctx.basalOf x.templateId) (ctx.promOf x.templateId) = 0 :=
      fun x hx => hmeth x (List.Mem.tail m hx)
    simp only [effectiveMdl, hm0]
    have hfalse : decide (0 < (0 : Nat)) = false := by decide
    simp only [hfalse, Bool.and_false, Bool.false_eq_true, ↓reduceIte]
    exact ih hrest

/-- Lema 1.6b · Si todas las macros de `lib` están metiladas (`gate = 0`), `libraryBoost = 0`. -/
theorem all_methylated_zero_boost
    (ctx : WorldContext) (lib : List EpigeneticMacro) (t : Nat)
    (hmeth : ∀ m ∈ lib, effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0) :
    libraryBoost ctx lib t = 0 := by
  induction lib with
  | nil => rfl
  | cons m rest ih =>
    have hm0 : effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0 :=
      hmeth m (List.Mem.head rest)
    have hrest : ∀ x ∈ rest,
        effectiveGate x (ctx.basalOf x.templateId) (ctx.promOf x.templateId) = 0 :=
      fun x hx => hmeth x (List.Mem.tail m hx)
    simp only [libraryBoost, hm0, Nat.zero_mul]
    rw [ih hrest]
    cases (m.templateId == t) <;> rfl

/-- Lema 1.6c · Si todas las macros están metiladas, el coste en presupuesto de macros es `0`. -/
theorem all_methylated_zero_macro_cost
    (ctx : WorldContext) (lib : List EpigeneticMacro)
    (hmeth : ∀ m ∈ lib, effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0) :
    macroBudgetCost ctx lib = 0 := by
  induction lib with
  | nil => rfl
  | cons m rest ih =>
    have hm0 : effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0 :=
      hmeth m (List.Mem.head rest)
    have hrest : ∀ x ∈ rest,
        effectiveGate x (ctx.basalOf x.templateId) (ctx.promOf x.templateId) = 0 :=
      fun x hx => hmeth x (List.Mem.tail m hx)
    simp only [macroBudgetCost, hm0]
    have hfalse : decide (0 < (0 : Nat)) = false := by decide
    simp only [hfalse, Bool.false_eq_true, ↓reduceIte, Nat.zero_add]
    exact ih hrest

/-- Lema auxiliar: filtrar una lista con predicado siempre falso devuelve `[]`. -/
theorem filter_eq_nil_of_all_false {α : Type} (p : α → Bool) (xs : List α)
    (h : ∀ x ∈ xs, p x = false) :
    xs.filter p = [] := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    have hx : p x = false := h x (List.Mem.head rest)
    have hr : ∀ y ∈ rest, p y = false := fun y hy => h y (List.Mem.tail x hy)
    simp only [List.filter_cons, hx, Bool.false_eq_true, ↓reduceIte]
    exact ih hr

/-- Lema auxiliar: `insertByScore` coincide para dos funciones de puntaje extensionalmente iguales. -/
theorem insertByScore_congr (f g : Nat → Int) (hfg : ∀ x, f x = g x) (t : Nat) (xs : List Nat) :
    insertByScore f t xs = insertByScore g t xs := by
  induction xs with
  | nil => rfl
  | cons h rest ih =>
    simp only [insertByScore, hfg t, hfg h, ih]

/-- Lema auxiliar: `rankPrimitives` coincide para dos funciones de puntaje extensionalmente iguales. -/
theorem rankPrimitives_congr (f g : Nat → Int) (hfg : ∀ x, f x = g x) (xs : List Nat) :
    rankPrimitives f xs = rankPrimitives g xs := by
  induction xs with
  | nil => rfl
  | cons t rest ih =>
    simp only [rankPrimitives, ih]
    exact insertByScore_congr f g hfg t (rankPrimitives g rest)

/-- TEOREMA PRINCIPAL 1.7 · Coste Cero de Macros Metiladas (`methylated_macro_zero_budget_cost`):
    Si todas las macros en una biblioteca `lib` de tamaño arbitrario tienen `gate = 0`, entonces:
      (1) el MDL efectivo coincide exactamente con `baseMdl`,
      (2) los puntajes efectivos coinciden exactamente con `baseScore`,
      (3) el orden de primitivas `rankPrimitives` es idéntico al de primitivas puras,
      (4) el prefijo de búsqueda hasta CUALQUIER presupuesto `budget` es idéntico, y
      (5) el coste de presupuesto consumido por macros es exactamente `0`. -/
theorem methylated_macro_zero_budget_cost
    (baseMdl : Nat → Nat) (baseScore : Nat → Int) (ctx : WorldContext)
    (lib : List EpigeneticMacro) (primitives : List Nat) (budget : Nat)
    (hmeth : ∀ m ∈ lib, effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId) = 0) :
    (∀ t, effectiveMdl baseMdl ctx lib t = baseMdl t) ∧
    (∀ t, scoreWithLibrary baseScore ctx lib t = baseScore t) ∧
    rankPrimitives (scoreWithLibrary baseScore ctx lib) primitives =
      rankPrimitives baseScore primitives ∧
    epigeneticExpansionPrefix baseScore ctx lib primitives budget =
      purePrimitiveExpansionPrefix baseScore primitives budget ∧
    macroBudgetCost ctx lib = 0 := by
  have hmdl : ∀ t, effectiveMdl baseMdl ctx lib t = baseMdl t :=
    fun t => all_methylated_preserves_mdl baseMdl ctx lib t hmeth
  have hsc : ∀ t, scoreWithLibrary baseScore ctx lib t = baseScore t := by
    intro t
    unfold scoreWithLibrary
    rw [all_methylated_zero_boost ctx lib t hmeth]
    exact Int.add_zero (baseScore t)
  have hrank : rankPrimitives (scoreWithLibrary baseScore ctx lib) primitives =
      rankPrimitives baseScore primitives :=
    rankPrimitives_congr _ _ hsc primitives
  have hfilt :
      lib.filter (fun m =>
        decide (0 < effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId))) = [] := by
    apply filter_eq_nil_of_all_false
    intro m hm
    rw [hmeth m hm]
    decide
  have hexp :
      epigeneticExpansionPrefix baseScore ctx lib primitives budget =
        purePrimitiveExpansionPrefix baseScore primitives budget := by
    unfold epigeneticExpansionPrefix purePrimitiveExpansionPrefix
    dsimp only
    rw [hfilt, List.map_nil, List.nil_append, hrank]
  exact ⟨hmdl, hsc, hrank, hexp, all_methylated_zero_macro_cost ctx lib hmeth⟩


-- =============================================================================
-- BLOQUE 2 · Escala de Biblioteca Sin Degradación (`24 → 200` o `k` arbitrario)
-- =============================================================================

/-- Lema 2.1 · `libraryBoost` es aditivo sobre concatenación de bibliotecas (`lib ++ decoys`). -/
theorem libraryBoost_append (ctx : WorldContext)
    (lib decoys : List EpigeneticMacro) (t : Nat) :
    libraryBoost ctx (lib ++ decoys) t =
      libraryBoost ctx lib t + libraryBoost ctx decoys t := by
  induction lib with
  | nil =>
    simp only [List.nil_append, libraryBoost, Int.zero_add]
  | cons m rest ih =>
    simp only [List.cons_append, libraryBoost, ih, Int.add_assoc]

/-- Lema 2.2 · `macroBudgetCost` es aditivo sobre concatenación de bibliotecas. -/
theorem macroBudgetCost_append (ctx : WorldContext)
    (lib decoys : List EpigeneticMacro) :
    macroBudgetCost ctx (lib ++ decoys) =
      macroBudgetCost ctx lib + macroBudgetCost ctx decoys := by
  induction lib with
  | nil => simp [macroBudgetCost]
  | cons m rest ih =>
    simp only [List.cons_append, macroBudgetCost, ih, Nat.add_assoc]

/-- Teorema 2.3 · Escala de Biblioteca Sin Degradación (`library_scaling_zero_degradation_when_silenced`):
    Añadir CUALQUIER lista `decoys` de macros silenciadas (`gate = 0`, p. ej. escalar
    de `24` a `200` o `24 + k` macros) a una biblioteca existente `lib` conserva EXACTAMENTE
    los puntajes, el orden de primitivas, el prefijo de expansión hasta presupuesto `B` y el
    coste de presupuesto de macros. -/
theorem library_scaling_zero_degradation_when_silenced
    (baseScore : Nat → Int) (ctx : WorldContext)
    (lib decoys : List EpigeneticMacro) (primitives : List Nat) (budget : Nat)
    (hdec : ∀ d ∈ decoys, effectiveGate d (ctx.basalOf d.templateId) (ctx.promOf d.templateId) = 0) :
    (∀ t, scoreWithLibrary baseScore ctx (lib ++ decoys) t =
          scoreWithLibrary baseScore ctx lib t) ∧
    rankPrimitives (scoreWithLibrary baseScore ctx (lib ++ decoys)) primitives =
      rankPrimitives (scoreWithLibrary baseScore ctx lib) primitives ∧
    epigeneticExpansionPrefix baseScore ctx (lib ++ decoys) primitives budget =
      epigeneticExpansionPrefix baseScore ctx lib primitives budget ∧
    macroBudgetCost ctx (lib ++ decoys) = macroBudgetCost ctx lib := by
  have hsc : ∀ t, scoreWithLibrary baseScore ctx (lib ++ decoys) t =
      scoreWithLibrary baseScore ctx lib t := by
    intro t
    unfold scoreWithLibrary
    rw [libraryBoost_append, all_methylated_zero_boost ctx decoys t hdec, Int.add_zero]
  have hrank :
      rankPrimitives (scoreWithLibrary baseScore ctx (lib ++ decoys)) primitives =
        rankPrimitives (scoreWithLibrary baseScore ctx lib) primitives :=
    rankPrimitives_congr _ _ hsc primitives
  have hfilt_dec :
      decoys.filter (fun m =>
        decide (0 < effectiveGate m (ctx.basalOf m.templateId) (ctx.promOf m.templateId))) = [] := by
    apply filter_eq_nil_of_all_false
    intro d hd
    rw [hdec d hd]
    decide
  have hexp :
      epigeneticExpansionPrefix baseScore ctx (lib ++ decoys) primitives budget =
        epigeneticExpansionPrefix baseScore ctx lib primitives budget := by
    unfold epigeneticExpansionPrefix
    rw [List.filter_append, hfilt_dec, List.append_nil, hrank]
  have hcost : macroBudgetCost ctx (lib ++ decoys) = macroBudgetCost ctx lib := by
    rw [macroBudgetCost_append, all_methylated_zero_macro_cost ctx decoys hdec, Nat.add_zero]
  exact ⟨hsc, hrank, hexp, hcost⟩

/-- Corolario 2.4 · Si todas las macros añadidas tienen `lofoGain ≤ 0` o están auto-silenciadas
    (`negMethyl ≥ maxMethyl`), escalar la biblioteca produce exactamente `0` degradación. -/
theorem lofo_filtered_decoys_zero_degradation
    (baseScore : Nat → Int) (ctx : WorldContext)
    (lib decoys : List EpigeneticMacro) (primitives : List Nat) (budget : Nat)
    (hfail : ∀ d ∈ decoys, d.lofoGain ≤ 0 ∨ d.maxMethyl ≤ d.negMethyl) :
    epigeneticExpansionPrefix baseScore ctx (lib ++ decoys) primitives budget =
      epigeneticExpansionPrefix baseScore ctx lib primitives budget ∧
    macroBudgetCost ctx (lib ++ decoys) = macroBudgetCost ctx lib := by
  have hdec : ∀ d ∈ decoys,
      effectiveGate d (ctx.basalOf d.templateId) (ctx.promOf d.templateId) = 0 := by
    intro d hd
    cases hfail d hd with
    | inl hlofo => exact lofo_nonpositive_forces_methylation d _ _ hlofo
    | inr hsil => exact negative_methylation_auto_silences d _ _ hsil
  have hmain := library_scaling_zero_degradation_when_silenced baseScore ctx lib decoys primitives budget hdec
  exact ⟨hmain.2.2.1, hmain.2.2.2⟩


-- =============================================================================
-- BLOQUE 3 · Completitud Preservada con Compuerta Epigenética + Suelo Frío `ε`
-- =============================================================================

/-- Búsqueda combinada con cuota garantizada de suelo frío (`coldQuota`, MDL puro metilado)
    y cuota guiada epigenética (`guidedQuota`), con deduplicación exacta:
    devuelve el conjunto/lista de programas visitados dentro de `budget = coldQuota + guidedQuota`.
    Modelamos el orden intercalado mediante la unión deduplicada de:
      - el prefijo guiado de tamaño `≤ guidedQuota`, y
      - el prefijo frío puro (metilado) de tamaño `coldQuota` (descontando los ya visitados
        por el flujo guiado, que igualmente quedan visitados). -/
def combinedVisited {Prog : Type} [DecidableEq Prog]
    (coldStream guidedStream : List Prog) (coldQuota guidedQuota : Nat) : List Prog :=
  let gPrefix := guidedStream.take guidedQuota
  let cPrefix := coldStream.take coldQuota
  gPrefix ++ cPrefix.filter (fun p => !gPrefix.contains p)

/-- Lema 3.1 · Cota estricta de presupuesto: `combinedVisited` nunca supera `guidedQuota + coldQuota`. -/
theorem combinedVisited_length_le_budget {Prog : Type} [DecidableEq Prog]
    (coldStream guidedStream : List Prog) (coldQuota guidedQuota : Nat) :
    (combinedVisited coldStream guidedStream coldQuota guidedQuota).length ≤
      guidedQuota + coldQuota := by
  unfold combinedVisited
  rw [List.length_append]
  have hg : (guidedStream.take guidedQuota).length ≤ guidedQuota := by
    rw [List.length_take]
    exact Nat.min_le_left _ _
  have hc1 : ((coldStream.take coldQuota).filter (fun p => !(guidedStream.take guidedQuota).contains p)).length ≤
      (coldStream.take coldQuota).length := List.length_filter_le _ _
  have hc2 : (coldStream.take coldQuota).length ≤ coldQuota := by
    rw [List.length_take]
    exact Nat.min_le_left _ _
  omega

/-- Lema 3.2 · Todo elemento perteneciente al prefijo frío `coldStream.take coldQuota`
    es visitado garantizadamente por `combinedVisited`, sin importar el contenido de `guidedStream`. -/
theorem combinedVisited_covers_cold_prefix {Prog : Type} [DecidableEq Prog]
    (coldStream guidedStream : List Prog) (coldQuota guidedQuota : Nat) (p : Prog)
    (hmem : p ∈ coldStream.take coldQuota) :
    p ∈ combinedVisited coldStream guidedStream coldQuota guidedQuota := by
  unfold combinedVisited
  rw [List.mem_append]
  cases hc : (guidedStream.take guidedQuota).contains p with
  | true =>
    left
    exact List.contains_iff_mem.mp hc
  | false =>
    right
    rw [List.mem_filter]
    exact ⟨hmem, by rw [hc]; rfl⟩

/-- Acceso total y constructivo al elemento `r`-ésimo de una lista (`Option α`, 0 `Classical.choice`). -/
def nthOpt {α : Type} : List α → Nat → Option α
  | [], _ => none
  | x :: _, 0 => some x
  | _ :: rest, r + 1 => nthOpt rest r

/-- Lema auxiliar constructivo (0 `Classical.choice`): si `r < k` y `nthOpt xs r = some p`,
    entonces `p ∈ xs.take k`. -/
theorem nthOpt_mem_take {α : Type} (xs : List α) (k r : Nat) (p : α)
    (hrk : r < k) (hnth : nthOpt xs r = some p) :
    p ∈ xs.take k := by
  induction xs generalizing k r with
  | nil =>
    cases hnth
  | cons x rest ih =>
    cases k with
    | zero => exact False.elim (Nat.not_lt_zero r hrk)
    | succ k' =>
      cases r with
      | zero =>
        injection hnth with hxp
        subst hxp
        exact List.Mem.head (rest.take k')
      | succ r' =>
        have hrk' : r' < k' := Nat.lt_of_succ_lt_succ hrk
        exact List.Mem.tail x (ih k' r' hrk' hnth)

/-- Teorema 3.3 · Completitud Preservada con Compuerta Epigenética + Suelo Frío `ε`
    (`epigenetic_cold_floor_preserves_completeness`):
    Para CUALQUIER flujo guiado epigenético (incluso con macros demetiladas erróneas o
    brújula adversariamente envenenada!), si el programa objetivo `pStar` aparece en el
    rango `r < coldQuota` del flujo frío MDL puro (metilado `gate = 0`), entonces `pStar`
    es visitado garantizadamente dentro del presupuesto total `B = guidedQuota + coldQuota`. -/
theorem epigenetic_cold_floor_preserves_completeness {Prog : Type} [DecidableEq Prog]
    (coldStream guidedStream : List Prog) (coldQuota guidedQuota r : Nat) (pStar : Prog)
    (hrk : r < coldQuota) (hnth : nthOpt coldStream r = some pStar) :
    pStar ∈ combinedVisited coldStream guidedStream coldQuota guidedQuota ∧
    (combinedVisited coldStream guidedStream coldQuota guidedQuota).length ≤
      guidedQuota + coldQuota := by
  refine ⟨?_, combinedVisited_length_le_budget coldStream guidedStream coldQuota guidedQuota⟩
  exact combinedVisited_covers_cold_prefix coldStream guidedStream coldQuota guidedQuota
    pStar (nthOpt_mem_take coldStream coldQuota r pStar hrk hnth)


-- =============================================================================
-- BLOQUE 4 · Calibración Exacta `0 %` Error en OOG y Consenso Guardado
-- =============================================================================

/-- Filtro determinista de verificación exacta sobre `train + val`:
    solo sobreviven los programas visitados que obtienen `0` errores en `train` y `val`. -/
def collectSurvivors {Prog : Type} (passesTrainVal : Prog → Bool)
    (visited : List Prog) : List Prog :=
  visited.filter passesTrainVal

/-- Modelo guardado por consenso unánime (`ConsensusGuardedModel`):
    - si `rivals = []` devuelve `none` (`ABSTAIN`),
    - si todos los rivales coinciden en `y` sobre la consulta `q`, devuelve `some y`,
    - si algún rival discrepa, devuelve `none` (`ABSTAIN`). -/
def consensusPredict {Prog Query Out : Type} [DecidableEq Out]
    (evalProg : Prog → Query → Out) (rivals : List Prog) (q : Query) : Option Out :=
  match rivals with
  | [] => none
  | p0 :: rest =>
    let y0 := evalProg p0 q
    if rest.all (fun r => decide (evalProg r q = y0)) then some y0 else none

/-- Predicado de error selectivo en una consulta: se emitió respuesta `some y` distinta
    de la verdad `yTrue`. Abstenerse (`none`) NUNCA cuenta como error selectivo. -/
def isSelectiveError {Out : Type} [DecidableEq Out] (pred : Option Out) (yTrue : Out) : Bool :=
  match pred with
  | none => false
  | some y => decide (y ≠ yTrue)

/-- Conteo total de errores selectivos sobre un lote arbitrario de consultas `(q, yTrue)`. -/
def countSelectiveErrors {Prog Query Out : Type} [DecidableEq Out]
    (evalProg : Prog → Query → Out) (rivals : List Prog)
    (queries : List (Query × Out)) : Nat :=
  (queries.filter (fun qy => isSelectiveError (consensusPredict evalProg rivals qy.1) qy.2)).length

/-- Teorema 4.1 · Calibración Exacta `0 %` Error en OOG (`epigenetic_oog_zero_error_calibration`):
    Si un mundo está fuera de gramática (`OOG`: ningún programa del DSL satisface
    `passesTrainVal p = true`), entonces para CUALQUIER lista de programas visitados
    (independientemente de la biblioteca de macros `24` o `200`, sus compuertas epigenéticas,
    o un flujo guiado envenenado) y CUALQUIER lote de consultas `queries`:
      (1) `collectSurvivors = []`,
      (2) `consensusPredict = none` (`ABSTAIN`) en TODA consulta `q`, y
      (3) `countSelectiveErrors = 0` (`0` errores absolutos y `0 %` error selectivo!). -/
theorem epigenetic_oog_zero_error_calibration {Prog Query Out : Type} [DecidableEq Out]
    (passesTrainVal : Prog → Bool) (evalProg : Prog → Query → Out)
    (visited : List Prog) (queries : List (Query × Out))
    (hoog : ∀ p : Prog, passesTrainVal p = false) :
    let rivals := collectSurvivors passesTrainVal visited
    rivals = [] ∧
    (∀ q : Query, consensusPredict evalProg rivals q = none) ∧
    countSelectiveErrors evalProg rivals queries = 0 := by
  have hriv : collectSurvivors passesTrainVal visited = [] := by
    unfold collectSurvivors
    exact filter_eq_nil_of_all_false passesTrainVal visited (fun p _ => hoog p)
  refine ⟨hriv, ?_, ?_⟩
  · intro q
    rw [hriv]
    rfl
  · unfold countSelectiveErrors
    rw [hriv]
    have hnil : queries.filter (fun qy => isSelectiveError (consensusPredict evalProg [] qy.1) qy.2) = [] := by
      apply filter_eq_nil_of_all_false
      intro qy _
      rfl
    rw [hnil]
    rfl

/-- Teorema 4.2 · Seguridad Exacta de Consenso cuando la Verdad Sobrevive
    (`consensus_predict_safe_when_truth_survives`):
    Si el programa verdadero `pTrue` sobrevive en `rivals`, entonces para TODA consulta `q`:
    `consensusPredict` es `none` (`ABSTAIN`) o `some (evalProg pTrue q)` (verdad exacta!),
    por lo que `isSelectiveError` es `false` y `countSelectiveErrors = 0` en cualquier lote! -/
theorem consensus_predict_safe_when_truth_survives {Prog Query Out : Type} [DecidableEq Out]
    (evalProg : Prog → Query → Out) (rivals : List Prog) (pTrue : Prog)
    (hmem : pTrue ∈ rivals) :
    (∀ q : Query,
      consensusPredict evalProg rivals q = none ∨
      consensusPredict evalProg rivals q = some (evalProg pTrue q)) ∧
    (∀ queries : List Query,
      countSelectiveErrors evalProg rivals (queries.map (fun q => (q, evalProg pTrue q))) = 0) := by
  have hpoint : ∀ q : Query,
      consensusPredict evalProg rivals q = none ∨
      consensusPredict evalProg rivals q = some (evalProg pTrue q) := by
    intro q
    cases rivals with
    | nil => cases hmem
    | cons p0 rest =>
      unfold consensusPredict
      dsimp only
      cases hall : rest.all (fun r => decide (evalProg r q = evalProg p0 q)) with
      | false =>
        left
        rfl
      | true =>
        right
        cases hmem with
        | head => rfl
        | tail _ htail =>
          have hall' := List.all_eq_true.mp hall
          have heq := of_decide_eq_true (hall' pTrue htail)
          exact congrArg some heq.symm
  refine ⟨hpoint, ?_⟩
  intro queries
  unfold countSelectiveErrors
  have hnil :
      (queries.map (fun q => (q, evalProg pTrue q))).filter
        (fun qy => isSelectiveError (consensusPredict evalProg rivals qy.1) qy.2) = [] := by
    apply filter_eq_nil_of_all_false
    intro qy hqy
    rw [List.mem_map] at hqy
    rcases hqy with ⟨q, _, rfl⟩
    cases hpoint q with
    | inl hnone =>
      rw [hnone]
      rfl
    | inr hsome =>
      rw [hsome]
      unfold isSelectiveError
      exact decide_eq_false (fun hne => hne rfl)
  rw [hnil]
  rfl

/-- Teorema 4.3 · Teorema Unificado Glypton 5.1 (`epigenetic_cold_floor_and_oog_preserved`):
    Con compuerta epigenética + suelo frío `coldQuota` (`ε > 0`) + consenso guardado:
      (A) En todo mundo OOG (`∀ p, passesTrainVal p = false`), los errores selectivos son `0`
          para cualquier biblioteca de macros y cualquier flujo guiado (incluso envenenado).
      (B) En todo mundo soluble cuyo programa verdadero `pTrue = coldStream[r]` está en el rango
          `r < coldQuota` y satisface `passesTrainVal pTrue = true`, el programa verdadero es
          descubierto dentro del presupuesto `guidedQuota + coldQuota`, sobrevive al filtro, y
          garantiza `0` errores selectivos sobre cualquier lote de consultas (incluso bajo
          envenenamiento adversarial de la brújula!). -/
theorem epigenetic_cold_floor_and_oog_preserved {Prog Query Out : Type}
    [DecidableEq Prog] [DecidableEq Out]
    (passesTrainVal : Prog → Bool) (evalProg : Prog → Query → Out)
    (coldStream guidedStream : List Prog) (coldQuota guidedQuota : Nat) :
    let visited := combinedVisited coldStream guidedStream coldQuota guidedQuota
    let rivals := collectSurvivors passesTrainVal visited
    visited.length ≤ guidedQuota + coldQuota ∧
    ((∀ p : Prog, passesTrainVal p = false) →
      ∀ queries : List (Query × Out),
        countSelectiveErrors evalProg rivals queries = 0) ∧
    (∀ (r : Nat) (pStar : Prog),
      r < coldQuota →
      nthOpt coldStream r = some pStar →
      passesTrainVal pStar = true →
      pStar ∈ rivals ∧
      ∀ queries : List Query,
        countSelectiveErrors evalProg rivals
          (queries.map (fun q => (q, evalProg pStar q))) = 0) := by
  refine ⟨combinedVisited_length_le_budget coldStream guidedStream coldQuota guidedQuota, ?_, ?_⟩
  · intro hoog queries
    exact (epigenetic_oog_zero_error_calibration passesTrainVal evalProg _ queries hoog).2.2
  · intro r pStar hrk hnth hpass
    have hvis : pStar ∈ combinedVisited coldStream guidedStream coldQuota guidedQuota :=
      (epigenetic_cold_floor_preserves_completeness coldStream guidedStream coldQuota guidedQuota r pStar hrk hnth).1
    have hriv : pStar ∈ collectSurvivors passesTrainVal
        (combinedVisited coldStream guidedStream coldQuota guidedQuota) := by
      unfold collectSurvivors
      rw [List.mem_filter]
      exact ⟨hvis, hpass⟩
    exact ⟨hriv, (consensus_predict_safe_when_truth_survives evalProg _ pStar hriv).2⟩

end Macros51

-- =============================================================================
-- Auditoría exhaustiva `#print axioms` sobre TODOS los teoremas y lemas
-- =============================================================================
#print axioms Macros51.born_methylated_zero_gate
#print axioms Macros51.lofo_nonpositive_forces_methylation
#print axioms Macros51.negative_methylation_auto_silences
#print axioms Macros51.zero_basal_blocks_apical_macro
#print axioms Macros51.promoter_below_threshold_stays_methylated
#print axioms Macros51.all_methylated_preserves_mdl
#print axioms Macros51.all_methylated_zero_boost
#print axioms Macros51.all_methylated_zero_macro_cost
#print axioms Macros51.filter_eq_nil_of_all_false
#print axioms Macros51.insertByScore_congr
#print axioms Macros51.rankPrimitives_congr
#print axioms Macros51.methylated_macro_zero_budget_cost
#print axioms Macros51.libraryBoost_append
#print axioms Macros51.macroBudgetCost_append
#print axioms Macros51.library_scaling_zero_degradation_when_silenced
#print axioms Macros51.lofo_filtered_decoys_zero_degradation
#print axioms Macros51.combinedVisited_length_le_budget
#print axioms Macros51.combinedVisited_covers_cold_prefix
#print axioms Macros51.nthOpt_mem_take
#print axioms Macros51.epigenetic_cold_floor_preserves_completeness
#print axioms Macros51.epigenetic_oog_zero_error_calibration
#print axioms Macros51.consensus_predict_safe_when_truth_survives
#print axioms Macros51.epigenetic_cold_floor_and_oog_preserved
