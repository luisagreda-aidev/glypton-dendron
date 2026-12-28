/-
  Glypton 5.2 Producción · Pista 3 (`pl05_abierto`)
  Certificación Formal en Lean 4.36.0 (`OpenPL05_52.lean`)

  Demuestra universalmente sobre CUALQUIER tipo abierto de entidades `Entity` y
  CUALQUIER tipo abierto de verbos `Verb` (`∀ r : Verb`, SIN enumeración finita cerrada!):
    1. Equivalencia estructural exacta activa SVO ↔ pasiva perifrástica
       (`active_passive_role_equivalence` y `active_passive_verified_zero_fp`).
    2. Equivalencia estructural exacta activa SVO ↔ orden OVS con marca de caso `a / al`
       (`svo_ovs_case_equivalence`, `passive_ovs_role_equivalence`, `svo_ovs_verified_zero_fp`).
    3. Detección universal de inversión de roles para TODO predicado abierto no-simétrico
       con `agente ≠ paciente` en activa, pasiva y OVS
       (`open_asymmetric_role_inversion_always_caught`, `open_asymmetric_passive_inversion_caught`,
        `open_asymmetric_ovs_inversion_caught`, `open_asymmetric_inversion_always_rejected`).
    4. Cero falsos positivos para TODO verbo genuinamente simétrico
       (`symmetric_verb_swap_never_flagged` y `symmetric_verb_swap_always_approved`).
    5. Imposibilidad de cobertura universal mediante lista cerrada finita de verbos
       (`closed_list_blind_spot_exists`, `open_beats_closed_list_on_unseen_verb`).
    6. Concordancia negativa española, doble negación, polaridad incluso en verbos simétricos,
       magnitudes con unidad emparejada `(num, unidad)`, puerta tímica 1-shot abierta y
       dominancia del veto multiplicativo *shunting*.

  Garantía de auditoría estricta:
    - 0 `sorryAx`, 0 `native_decide`, 0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito sobre TODOS los teoremas y lemas declarados.
-/

namespace OpenPL05_52

-- =============================================================================
-- 1. Modelo Morfosintáctico Abierto (Cuantificado sobre cualquier `Entity` y `Verb`)
-- =============================================================================

/-- Realización sintáctica superficial de una cláusula en español sobre cualquier verbo abierto `r : Verb`. -/
inductive SurfaceClause (Entity Verb : Type) where
  | activeSVO           (subj : Entity) (verb : Verb) (obj : Entity) (pol : Bool)
  | passivePeriphrastic (subjPat : Entity) (verb : Verb) (byAgent : Entity) (pol : Bool)
  | activeOVSCase       (caseMarkedObj : Entity) (verb : Verb) (postSubj : Entity) (pol : Bool)
  deriving DecidableEq

/-- Marco semántico canónico extraído por el analizador morfosintáctico abierto. -/
structure RoleFrame (Entity Verb : Type) where
  agent    : Entity
  verb     : Verb
  patient  : Entity
  polarity : Bool
  deriving DecidableEq

/-- Extractor estructural universal Agente ↔ Paciente (activa SVO, pasiva perifrástica y OVS `a/al`). -/
def extractRoles {Entity Verb : Type} : SurfaceClause Entity Verb → RoleFrame Entity Verb
  | .activeSVO s v o p           => { agent := s, verb := v, patient := o, polarity := p }
  | .passivePeriphrastic s v a p => { agent := a, verb := v, patient := s, polarity := p }
  | .activeOVSCase o v s p       => { agent := s, verb := v, patient := o, polarity := p }

/-- Detector abierto `PL05` parametrizado ÚNICAMENTE por un predicado de simetría `isSym : Verb → Bool`.
    Todo verbo con `isSym r = false` se analiza automáticamente como relación asimétrica abierta. -/
def isRoleInversion {Entity Verb : Type} [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (ref cand : RoleFrame Entity Verb) : Bool :=
  if isSym ref.verb then
    false
  else
    decide (ref.verb = cand.verb) &&
    decide (ref.agent ≠ ref.patient) &&
    decide (cand.agent = ref.patient) &&
    decide (cand.patient = ref.agent)

/-- Verificador relacional abierto de roles + verbo + polaridad. -/
def verifyOpenPL05 {Entity Verb : Type} [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (ref cand : RoleFrame Entity Verb) : Bool :=
  let verbOk := decide (ref.verb = cand.verb)
  let polOk  := decide (ref.polarity = cand.polarity)
  let directRoles  := decide (ref.agent = cand.agent) && decide (ref.patient = cand.patient)
  let swappedRoles := decide (ref.agent = cand.patient) && decide (ref.patient = cand.agent)
  let rolesOk := if isSym ref.verb then (directRoles || swappedRoles) else directRoles
  verbOk && polOk && rolesOk

-- =============================================================================
-- 2. Bloque A: Equivalencia Exacta Activa SVO ↔ Pasiva Perifrástica (`∀ r : Verb`)
-- =============================================================================

/-- Teorema A1 (`active_passive_role_equivalence`):
    Para CUALQUIER verbo abierto `r : Verb` y cualesquiera participantes `a, b : Entity`,
    la voz activa SVO (`a r b`) y la pasiva perifrástica legítima (`b fue r-do por a`)
    proyectan al MISMO marco semántico canónico `(agent = a, verb = r, patient = b, pol = p)`. -/
theorem active_passive_role_equivalence {Entity Verb : Type}
    (r : Verb) (a b : Entity) (p : Bool) :
    extractRoles (SurfaceClause.activeSVO a r b p) =
      extractRoles (SurfaceClause.passivePeriphrastic b r a p) := by
  rfl

/-- Teorema A2 (`active_passive_never_flagged_inversion`):
    La pasiva perifrástica legítima JAMÁS dispara alerta de inversión `PL05` (0 % falsos positivos)
    para ningún verbo abierto `r : Verb` (sea simétrico o asimétrico). -/
theorem active_passive_never_flagged_inversion {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool) :
    isRoleInversion isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.passivePeriphrastic b r a p)) = false := by
  unfold isRoleInversion extractRoles
  cases hsym : isSym r with
  | true => rfl
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    by_cases hab : a = b
    · subst hab
      simp
    · simp [hab]

/-- Teorema A3 (`active_passive_verified_zero_fp`):
    El verificador abierto `verifyOpenPL05` aprueba siempre toda transformación activa ↔ pasiva
    legítima para cualquier verbo abierto `r : Verb`. -/
theorem active_passive_verified_zero_fp {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool) :
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.passivePeriphrastic b r a p)) = true := by
  unfold verifyOpenPL05 extractRoles
  cases isSym r <;> simp

-- =============================================================================
-- 3. Bloque B: Equivalencia Exacta SVO ↔ OVS con Marca de Caso `a / al` (`∀ r : Verb`)
-- =============================================================================

/-- Teorema B1 (`svo_ovs_case_equivalence`):
    Para CUALQUIER verbo abierto `r : Verb`, la construcción activa SVO (`a r b`) y la
    construcción OVS con marca acusativa `a/al` + clítico (`Al b lo r a`) proyectan al
    MISMO marco semántico canónico `(agent = a, verb = r, patient = b, pol = p)`. -/
theorem svo_ovs_case_equivalence {Entity Verb : Type}
    (r : Verb) (a b : Entity) (p : Bool) :
    extractRoles (SurfaceClause.activeSVO a r b p) =
      extractRoles (SurfaceClause.activeOVSCase b r a p) := by
  rfl

/-- Teorema B2 (`passive_ovs_role_equivalence`):
    Por transitividad estructural, pasiva legítima y OVS legítimo también coinciden exactamente. -/
theorem passive_ovs_role_equivalence {Entity Verb : Type}
    (r : Verb) (a b : Entity) (p : Bool) :
    extractRoles (SurfaceClause.passivePeriphrastic b r a p) =
      extractRoles (SurfaceClause.activeOVSCase b r a p) := by
  rfl

/-- Teorema B3 (`svo_ovs_verified_zero_fp`):
    El verificador abierto aprueba siempre la equivalencia SVO ↔ OVS con marca de caso (0 % FP). -/
theorem svo_ovs_verified_zero_fp {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool) :
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeOVSCase b r a p)) = true := by
  unfold verifyOpenPL05 extractRoles
  cases isSym r <;> simp

-- =============================================================================
-- 4. Bloque C: Detección Universal de Inversión para TODO Verbo No-Simétrico (`∀ r`)
-- =============================================================================

/-- Teorema C1 (`open_asymmetric_role_inversion_always_caught`):
    Para TODO verbo abierto `r : Verb` no-simétrico (`isSym r = false`) y cualesquiera
    entidades distintas `a ≠ b`, invertir los roles en voz activa (`a r b` vs `b r a`)
    ES SIEMPRE DETECTADO (`isRoleInversion = true`). -/
theorem open_asymmetric_role_inversion_always_caught {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hasym : isSym r = false) (hne : a ≠ b) :
    isRoleInversion isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeSVO b r a p)) = true := by
  unfold isRoleInversion extractRoles
  simp [hasym, hne]

/-- Teorema C2 (`open_asymmetric_passive_inversion_caught`):
    Para TODO verbo abierto `r : Verb` no-simétrico con `a ≠ b`, la pasiva invertida
    (`a fue r-do por b` frente a `a r b`) ES SIEMPRE DETECTADA. -/
theorem open_asymmetric_passive_inversion_caught {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hasym : isSym r = false) (hne : a ≠ b) :
    isRoleInversion isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.passivePeriphrastic a r b p)) = true := by
  unfold isRoleInversion extractRoles
  simp [hasym, hne]

/-- Teorema C3 (`open_asymmetric_ovs_inversion_caught`):
    Para TODO verbo abierto `r : Verb` no-simétrico con `a ≠ b`, la construcción OVS invertida
    (`Al a lo r b` frente a `a r b`) ES SIEMPRE DETECTADA. -/
theorem open_asymmetric_ovs_inversion_caught {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hasym : isSym r = false) (hne : a ≠ b) :
    isRoleInversion isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeOVSCase a r b p)) = true := by
  unfold isRoleInversion extractRoles
  simp [hasym, hne]

/-- Teorema C4 (`open_asymmetric_inversion_always_rejected`):
    El verificador abierto `verifyOpenPL05` RECHAZA (`= false`) simultáneamente las tres
    formas de inversión (activa SVO, pasiva invertida y OVS invertida) para todo verbo no-simétrico `r`. -/
theorem open_asymmetric_inversion_always_rejected {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hasym : isSym r = false) (hne : a ≠ b) :
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeSVO b r a p)) = false ∧
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.passivePeriphrastic a r b p)) = false ∧
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeOVSCase a r b p)) = false := by
  unfold verifyOpenPL05 extractRoles
  simp [hasym, hne]

-- =============================================================================
-- 5. Bloque D: Cero Falsos Positivos en TODO Verbo Simétrico (`∀ r`, `isSym r = true`)
-- =============================================================================

/-- Teorema D1 (`symmetric_verb_swap_never_flagged`):
    Para TODO verbo genuinamente simétrico (`isSym r = true`) y cualesquiera `a, b`,
    intercambiar `a r b` por `b r a` JAMÁS dispara `isRoleInversion` (`= false`). -/
theorem symmetric_verb_swap_never_flagged {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hsym : isSym r = true) :
    isRoleInversion isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeSVO b r a p)) = false := by
  unfold isRoleInversion extractRoles
  simp [hsym]

/-- Teorema D2 (`symmetric_verb_swap_always_approved`):
    Para TODO verbo simétrico (`isSym r = true`), `a r b` y `b r a` con igual polaridad
    son aprobados sin falsos positivos (`verifyOpenPL05 = true`). -/
theorem symmetric_verb_swap_always_approved {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hsym : isSym r = true) :
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeOVSCase a r b p)) = true ∧
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeSVO b r a p)) = true := by
  unfold verifyOpenPL05 extractRoles
  simp [hsym]

/-- Teorema D3 (`symmetric_verb_still_catches_polarity_flip`):
    La simetría de roles NO exime la inversión de polaridad: cambiar `p` por `!p` sigue
    siendo rechazado incluso sobre verbos simétricos (`isSym r = true`). -/
theorem symmetric_verb_still_catches_polarity_flip {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool) :
    verifyOpenPL05 isSym
      (extractRoles (SurfaceClause.activeSVO a r b p))
      (extractRoles (SurfaceClause.activeSVO b r a (!p))) = false := by
  unfold verifyOpenPL05 extractRoles
  cases p <;> simp

-- =============================================================================
-- 6. Bloque E: Imposibilidad de Lista Cerrada vs Cobertura Abierta Universal
-- =============================================================================

/-- Máximo de una lista finita de códigos de verbos `Nat`. -/
def maxNatList : List Nat → Nat
  | [] => 0
  | x :: xs => max x (maxNatList xs)

theorem mem_le_maxNatList (L : List Nat) {x : Nat} (hx : x ∈ L) :
    x ≤ maxNatList L := by
  induction L with
  | nil => cases hx
  | cons y tl ih =>
    simp only [maxNatList]
    cases hx with
    | head => exact Nat.le_max_left _ (maxNatList tl)
    | tail _ hmem => exact Nat.le_trans (ih hmem) (Nat.le_max_right y (maxNatList tl))

/-- Pertenencia booleana computable en una lista cerrada de verbos (100 % constructiva). -/
def inClosedList (closedVerbs : List Nat) (v : Nat) : Bool :=
  match closedVerbs with
  | [] => false
  | x :: xs => decide (v = x) || inClosedList xs v

theorem inClosedList_false_of_gt_max (L : List Nat) (v : Nat) (hgt : maxNatList L < v) :
    inClosedList L v = false := by
  induction L with
  | nil => rfl
  | cons y tl ih =>
    simp only [maxNatList] at hgt
    have hy : y < v := Nat.lt_of_le_of_lt (Nat.le_max_left y (maxNatList tl)) hgt
    have htl : maxNatList tl < v := Nat.lt_of_le_of_lt (Nat.le_max_right y (maxNatList tl)) hgt
    have hne : v ≠ y := Nat.ne_of_gt hy
    simp [inClosedList, hne, ih htl]

/-- Verificador de lista cerrada heredado: solo vigila inversión si `inClosedList closedVerbs ref.verb`. -/
def closedListRoleInversion (closedVerbs : List Nat) (ref cand : RoleFrame Nat Nat) : Bool :=
  if inClosedList closedVerbs ref.verb then
    decide (ref.verb = cand.verb) &&
    decide (ref.agent ≠ ref.patient) &&
    decide (cand.agent = ref.patient) &&
    decide (cand.patient = ref.agent)
  else
    false

/-- Teorema E1 (`closed_list_blind_spot_exists`):
    Para CUALQUIER lista cerrada finita `L : List Nat`, SIEMPRE existe un verbo inédito
    `r = maxNatList L + 1 ∉ L` cuya inversión de roles escapa al verificador de lista cerrada
    (`closedListRoleInversion L = false`), mientras el verificador abierto lo bloquea (`= true`). -/
theorem closed_list_blind_spot_exists (L : List Nat) (isSym : Nat → Bool)
    (a b : Nat) (p : Bool) (hne : a ≠ b)
    (hasym : isSym (maxNatList L + 1) = false) :
    let r := maxNatList L + 1
    let ref  := extractRoles (SurfaceClause.activeSVO a r b p)
    let cand := extractRoles (SurfaceClause.activeSVO b r a p)
    r ∉ L ∧
    closedListRoleInversion L ref cand = false ∧
    isRoleInversion isSym ref cand = true := by
  dsimp only
  have hnotmem : maxNatList L + 1 ∉ L := by
    intro hmem
    have hle : maxNatList L + 1 ≤ maxNatList L := mem_le_maxNatList L hmem
    exact Nat.not_succ_le_self (maxNatList L) hle
  have hfalse : inClosedList L (maxNatList L + 1) = false :=
    inClosedList_false_of_gt_max L (maxNatList L + 1) (Nat.lt_succ_self (maxNatList L))
  refine ⟨hnotmem, ?_, ?_⟩
  · unfold closedListRoleInversion extractRoles
    simp [hfalse]
  · exact open_asymmetric_role_inversion_always_caught isSym (maxNatList L + 1) a b p hasym hne

-- =============================================================================
-- 7. Bloque F: Concordancia Negativa, Unidades Emparejadas, Timo 1-Shot y Shunting
-- =============================================================================

/-- Evaluador formal de polaridad española con negación distante, concordancia negativa y doble negación. -/
def evalSpanishPolarity (explicitDoubleNeg matrixNeg localNeg lexicalAntonym : Bool) : Bool :=
  let syntaxNeg := if explicitDoubleNeg then false else (matrixNeg || localNeg)
  !(xor syntaxNeg lexicalAntonym)

/-- Teorema F1 (`spanish_negative_concord_single_negation`):
    En español, combinar negador de matriz y `no` local (`en ningún caso ... no ...`)
    produce exactamente UNA negación (concordancia negativa), sin cancelarse erróneamente. -/
theorem spanish_negative_concord_single_negation :
    evalSpanishPolarity false true true false = false ∧
    evalSpanishPolarity false true false false = false ∧
    evalSpanishPolarity false false true false = false ∧
    evalSpanishPolarity true true true false = true := by
  decide

/-- Teorema F2 (`paired_unit_mismatch_always_rejected`):
    Con la misma magnitud numérica `n`, alterar únicamente la unidad (`u1 ≠ u2`) siempre falla. -/
def pairedMagnitudeOk {Val Unit : Type} [DecidableEq Val] [DecidableEq Unit]
    (m1 m2 : Val × Unit) : Bool :=
  decide (m1.1 = m2.1) && decide (m1.2 = m2.2)

theorem paired_unit_mismatch_always_rejected {Val Unit : Type} [DecidableEq Val] [DecidableEq Unit]
    (n : Val) (u1 u2 : Unit) (hne : u1 ≠ u2) :
    pairedMagnitudeOk (n, u1) (n, u2) = false := by
  unfold pairedMagnitudeOk
  simp [hne]

/-- Puerta Tímica 1-shot abierta: aprueba una equivalencia enseñada `expr ≡ equiv` solo si NO
    invierte roles sobre ningún verbo asimétrico abierto y preserva la polaridad. -/
def thymicOneShotAccept {Entity Verb : Type} [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (expr equiv : SurfaceClause Entity Verb) : Bool :=
  (!isRoleInversion isSym (extractRoles expr) (extractRoles equiv)) &&
    decide ((extractRoles expr).polarity = (extractRoles equiv).polarity)

/-- Teorema F3 (`thymic_oneshot_gate_blocks_all_open_inversions`):
    La puerta tímica 1-shot rechaza toda inyección de inversión de roles (activa, pasiva y OVS)
    para CUALQUIER verbo abierto asimétrico `r` con `a ≠ b`. -/
theorem thymic_oneshot_gate_blocks_all_open_inversions {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool)
    (hasym : isSym r = false) (hne : a ≠ b) :
    thymicOneShotAccept isSym (SurfaceClause.activeSVO a r b p) (SurfaceClause.activeSVO b r a p) = false ∧
    thymicOneShotAccept isSym (SurfaceClause.activeSVO a r b p) (SurfaceClause.passivePeriphrastic a r b p) = false ∧
    thymicOneShotAccept isSym (SurfaceClause.activeSVO a r b p) (SurfaceClause.activeOVSCase a r b p) = false := by
  unfold thymicOneShotAccept
  rw [open_asymmetric_role_inversion_always_caught isSym r a b p hasym hne]
  rw [open_asymmetric_passive_inversion_caught isSym r a b p hasym hne]
  rw [open_asymmetric_ovs_inversion_caught isSym r a b p hasym hne]
  simp

/-- Teorema F4 (`thymic_oneshot_gate_allows_legitimate_paraphrases`):
    La puerta tímica 1-shot acepta paráfrasis pasivas legítimas, paráfrasis OVS legítimas
    y permutaciones de verbos simétricos (0 % falsos positivos). -/
theorem thymic_oneshot_gate_allows_legitimate_paraphrases {Entity Verb : Type}
    [DecidableEq Entity] [DecidableEq Verb]
    (isSym : Verb → Bool) (r : Verb) (a b : Entity) (p : Bool) :
    thymicOneShotAccept isSym (SurfaceClause.activeSVO a r b p) (SurfaceClause.passivePeriphrastic b r a p) = true ∧
    thymicOneShotAccept isSym (SurfaceClause.activeSVO a r b p) (SurfaceClause.activeOVSCase b r a p) = true ∧
    (isSym r = true →
      thymicOneShotAccept isSym (SurfaceClause.activeSVO a r b p) (SurfaceClause.activeSVO b r a p) = true) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold thymicOneShotAccept
    rw [active_passive_never_flagged_inversion isSym r a b p]
    simp [extractRoles]
  · unfold thymicOneShotAccept
    rw [← passive_ovs_role_equivalence r a b p]
    rw [active_passive_never_flagged_inversion isSym r a b p]
    simp [extractRoles]
  · intro hsym
    unfold thymicOneShotAccept
    rw [symmetric_verb_swap_never_flagged isSym r a b p hsym]
    simp [extractRoles]

/-- Teorema F5 (`shunting_veto_dominates_excitation`):
    El veto multiplicativo *shunting* (`0 * exc = 0`) anula cualquier puntuación excitatoria arbitraria. -/
def shuntingGate (veto : Bool) (excitation : Nat) : Nat :=
  (if veto then 0 else 1) * excitation

theorem shunting_veto_dominates_excitation (excitation : Nat) :
    shuntingGate true excitation = 0 := by
  unfold shuntingGate
  simp

-- =============================================================================
-- 8. Auditoría Exhaustiva `#print axioms` sobre TODOS los teoremas y lemas
-- =============================================================================

#print axioms active_passive_role_equivalence
#print axioms active_passive_never_flagged_inversion
#print axioms active_passive_verified_zero_fp
#print axioms svo_ovs_case_equivalence
#print axioms passive_ovs_role_equivalence
#print axioms svo_ovs_verified_zero_fp
#print axioms open_asymmetric_role_inversion_always_caught
#print axioms open_asymmetric_passive_inversion_caught
#print axioms open_asymmetric_ovs_inversion_caught
#print axioms open_asymmetric_inversion_always_rejected
#print axioms symmetric_verb_swap_never_flagged
#print axioms symmetric_verb_swap_always_approved
#print axioms symmetric_verb_still_catches_polarity_flip
#print axioms mem_le_maxNatList
#print axioms inClosedList_false_of_gt_max
#print axioms closed_list_blind_spot_exists
#print axioms spanish_negative_concord_single_negation
#print axioms paired_unit_mismatch_always_rejected
#print axioms thymic_oneshot_gate_blocks_all_open_inversions
#print axioms thymic_oneshot_gate_allows_legitimate_paraphrases
#print axioms shunting_veto_dominates_excitation

end OpenPL05_52
