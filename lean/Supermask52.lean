/-
  Glypton 5.2 Producción — Pista 1 (`p52-continuo` / `Auto-Supermask-16`):
  Certificación Formal en Lean 4.36.0 (`Supermask52.lean`).

  Núcleo puro de Lean 4.36.0 (solo `Init`, 0 Mathlib):
    - 0 `sorryAx`, 0 `native_decide`, 0 `Lean.ofReduceBool`,
      0 `Classical.choice`, 0 axiomas propios.
    - `#print axioms` explícito en TODOS y CADA UNO de los teoremas y lemas.

  Estructura en 4 Bloques Matemáticos:
    Bloque 1 · Conservación Exacta / Cero Interferencia sobre `B = 16` Bases Congeladas,
               Selección `top-m` sin Deriva y Registros Disjuntos (`TaskSlot`).
    Bloque 2 · Cota Estricta de Memoria Lineal (`mem = B_base + T * c_mask`),
               Cruce y Ventaja Asintótica sobre Compartimentos Densos (`T = 100, 200`)
               y Presupuesto Estricto `≤ 2 KB` (`2048` bytes) por `TaskSlot`.
    Bloque 3 · Integridad de Persistencia Atómica `(primary, tmp, backup)` con Checksum
               `valid : Blob → Bool`, Recuperación Limpia ante Escrituras Truncadas y
               Borrado Verificable `/olvidar` con `0` Residuos en RAM y Disco.
    Bloque 4 · Veto *Shunting* Exacto Acoplado al Banco de Bases Congelado
               (`shunting_preserves_shared_and_overrides_conflict`).
-/

namespace Supermask52

-- =============================================================================
-- BLOQUE 1 · Conservación Exacta / Cero Interferencia (`B = 16`, `top-m`, `slots`)
-- =============================================================================

/-- Número fijo de módulos base congelables en `Auto-Supermask-16`. -/
def NUM_BASES : Nat := 16

/-- Banco de bases compartidas congelables. -/
structure BaseBank (Inp Feat : Type) where
  bases : List (Inp → Feat)
  frozen : Bool

/-- Actualización protegida del banco de bases: si `frozen = true`, toda mutación es un no-op exacto. -/
def updateBaseBank {Inp Feat : Type}
    (upd : List (Inp → Feat) → List (Inp → Feat))
    (bank : BaseBank Inp Feat) : BaseBank Inp Feat :=
  if bank.frozen then bank else { bank with bases := upd bank.bases }

/-- Evaluación segura de una base individual `b` en la entrada `x`. -/
def evalBase {Inp Feat : Type} (bank : BaseBank Inp Feat) (b : Nat) (x : Inp) : Option Feat :=
  match bank.bases[b]? with
  | some f => some (f x)
  | none => none

/-- Evaluación de los índices `top-m` seleccionados sobre el banco de bases. -/
def evalSelectedBases {Inp Feat : Type} (bank : BaseBank Inp Feat)
    (topM : List Nat) (x : Inp) : List (Option Feat) :=
  topM.map (fun b => evalBase bank b x)

/-- Paso de selección `top-m` sobre el banco de bases con propuesta opcional de actualización. -/
def selectTopMStep {Inp Feat : Type}
    (selector : List (Inp → Feat) → List Nat)
    (bankUpd : List (Inp → Feat) → List (Inp → Feat))
    (bank : BaseBank Inp Feat) : BaseBank Inp Feat × List Nat :=
  (updateBaseBank bankUpd bank, selector bank.bases)

/-- Registro disjunto de una tarea: índices `top-m`, supermáscara binaria y micro-adaptador. -/
structure TaskSlot (Feat : Type) where
  topM : List Nat
  maskBits : List Bool
  microAdapter : List Bool → List (Option Feat) → Int

/-- Estado completo del sistema `Auto-Supermask-16`: banco de bases + lista disjunta de `slots`. -/
structure SupermaskSystem (Inp Feat : Type) where
  bank : BaseBank Inp Feat
  slots : List (TaskSlot Feat)

/-- Evaluación exacta de un `TaskSlot` sobre un banco de bases. -/
def evalSlot {Inp Feat : Type} (bank : BaseBank Inp Feat)
    (slot : TaskSlot Feat) (x : Inp) : Int :=
  slot.microAdapter slot.maskBits (evalSelectedBases bank slot.topM x)

/-- Evaluación del sistema en la tarea `t` (devuelve `0` si `t` está fuera de rango). -/
def evalTask {Inp Feat : Type} (sys : SupermaskSystem Inp Feat) (t : Nat) (x : Inp) : Int :=
  match sys.slots[t]? with
  | some slot => evalSlot sys.bank slot x
  | none => 0

/-- Operaciones de aprendizaje sobre tareas nuevas: añadir un `TaskSlot` o entrenar uno existente. -/
inductive NewTaskOp (Inp Feat : Type) where
  | addSlot (newSlot : TaskSlot Feat) (bankUpd : List (Inp → Feat) → List (Inp → Feat))
  | trainSlot (idx : Nat) (updatedSlot : TaskSlot Feat) (bankUpd : List (Inp → Feat) → List (Inp → Feat))

/-- Aplicación de una operación de aprendizaje al sistema `Auto-Supermask-16`. -/
def applyNewTaskOp {Inp Feat : Type} (sys : SupermaskSystem Inp Feat)
    (op : NewTaskOp Inp Feat) : SupermaskSystem Inp Feat :=
  match op with
  | .addSlot newSlot bankUpd =>
      { bank := updateBaseBank bankUpd sys.bank
        slots := sys.slots ++ [newSlot] }
  | .trainSlot idx updatedSlot bankUpd =>
      { bank := updateBaseBank bankUpd sys.bank
        slots := sys.slots.set idx updatedSlot }

/-- Ejecución secuencial de una lista arbitraria de operaciones de aprendizaje. -/
def runNewTaskOps {Inp Feat : Type} (sys : SupermaskSystem Inp Feat) :
    List (NewTaskOp Inp Feat) → SupermaskSystem Inp Feat
  | [] => sys
  | op :: rest => runNewTaskOps (applyNewTaskOp sys op) rest

/-- Predicado de disjuntividad respecto a un prefijo de longitud `minIdx`:
    toda escritura `trainSlot` apunta a un índice `idx ≥ minIdx` y `addSlot` siempre añade al final. -/
def opTargetsAtLeast {Inp Feat : Type} (minIdx : Nat) : NewTaskOp Inp Feat → Prop
  | .addSlot _ _ => True
  | .trainSlot idx _ _ => minIdx ≤ idx

/-- Lema 1.1 · Un banco congelado ignora exactamente cualquier mutación propuesta. -/
theorem frozen_base_bank_update_noop {Inp Feat : Type}
    (upd : List (Inp → Feat) → List (Inp → Feat))
    (bank : BaseBank Inp Feat)
    (hfrozen : bank.frozen = true) :
    updateBaseBank upd bank = bank := by
  unfold updateBaseBank
  rw [hfrozen]
  rfl

/-- Lema 1.2 · Lema constructivo de lista: `List.set` en índice `idx ≠ t` deja intacto `[t]?`. -/
theorem list_getElem?_set_ne {α : Type} :
    ∀ (xs : List α) (idx t : Nat) (v : α), t ≠ idx → (xs.set idx v)[t]? = xs[t]?
  | [], _, _, _, _ => rfl
  | _ :: rest, 0, 0, _, hne => absurd rfl hne
  | _ :: _, 0, _ + 1, _, _ => rfl
  | _ :: _, _ + 1, 0, _, _ => rfl
  | _ :: rest, idx + 1, t + 1, v, hne => by
      have hne' : t ≠ idx := fun h => hne (congrArg Nat.succ h)
      exact list_getElem?_set_ne rest idx t v hne'

/-- Lema 1.3 · `applyNewTaskOp` nunca acorta la lista de `slots`. -/
theorem new_task_op_preserves_slot_len_ge {Inp Feat : Type}
    (sys : SupermaskSystem Inp Feat) (op : NewTaskOp Inp Feat) :
    sys.slots.length ≤ (applyNewTaskOp sys op).slots.length := by
  cases op with
  | addSlot newSlot bankUpd =>
      simp [applyNewTaskOp]
  | trainSlot idx updatedSlot bankUpd =>
      simp [applyNewTaskOp]

/-- Teorema 1.1 · Selección `top-m` sin deriva sobre las `16` bases congeladas:
    elegir índices `top-m` sobre el banco congelado de `NUM_BASES = 16` bases no altera
    el banco, conserva exactamente `16` bases y deja bit-a-bit idéntica toda base `b < 16`. -/
theorem top_m_frozen_selection_zero_drift {Inp Feat : Type}
    (selector : List (Inp → Feat) → List Nat)
    (bankUpd : List (Inp → Feat) → List (Inp → Feat))
    (bank : BaseBank Inp Feat)
    (hbase16 : bank.bases.length = NUM_BASES)
    (hfrozen : bank.frozen = true) :
    let bank' := (selectTopMStep selector bankUpd bank).1
    bank' = bank ∧
    bank'.bases.length = NUM_BASES ∧
    (∀ b : Nat, b < NUM_BASES → ∀ x : Inp, evalBase bank' b x = evalBase bank b x) := by
  have hbeq : (selectTopMStep selector bankUpd bank).1 = bank :=
    frozen_base_bank_update_noop bankUpd bank hfrozen
  refine ⟨hbeq, ?_, ?_⟩
  · rw [hbeq]
    exact hbase16
  · intro b _ x
    rw [hbeq]

/-- Lema 1.4 · Añadir un nuevo `TaskSlot` con banco congelado deja idéntica toda tarea previa. -/
theorem add_slot_preserves_prev_task_exact {Inp Feat : Type}
    (sys : SupermaskSystem Inp Feat)
    (newSlot : TaskSlot Feat)
    (bankUpd : List (Inp → Feat) → List (Inp → Feat))
    (hfrozen : sys.bank.frozen = true)
    (t_prev : Nat) (hprev : t_prev < sys.slots.length) (x : Inp) :
    evalTask (applyNewTaskOp sys (.addSlot newSlot bankUpd)) t_prev x =
      evalTask sys t_prev x := by
  simp only [evalTask, applyNewTaskOp]
  rw [frozen_base_bank_update_noop bankUpd sys.bank hfrozen]
  rw [List.getElem?_append_left hprev]

/-- Lema 1.5 · Entrenar un `TaskSlot` en índice `idx ≥ minIdx` con banco congelado deja
    idéntica toda tarea previa `t_prev < minIdx`. -/
theorem train_disjoint_slot_preserves_prev_task_exact {Inp Feat : Type}
    (sys : SupermaskSystem Inp Feat)
    (minIdx idx : Nat)
    (updatedSlot : TaskSlot Feat)
    (bankUpd : List (Inp → Feat) → List (Inp → Feat))
    (hfrozen : sys.bank.frozen = true)
    (hidx : minIdx ≤ idx)
    (t_prev : Nat) (hprev : t_prev < minIdx) (x : Inp) :
    evalTask (applyNewTaskOp sys (.trainSlot idx updatedSlot bankUpd)) t_prev x =
      evalTask sys t_prev x := by
  simp only [evalTask, applyNewTaskOp]
  rw [frozen_base_bank_update_noop bankUpd sys.bank hfrozen]
  have hne : t_prev ≠ idx := by omega
  rw [list_getElem?_set_ne sys.slots idx t_prev updatedSlot hne]

/-- Lema 1.6 · Invariante inductivo de secuencia arbitraria de operaciones sobre sufijo `≥ minIdx`. -/
theorem run_new_task_ops_prefix_invariant {Inp Feat : Type}
    (minIdx : Nat) (ops : List (NewTaskOp Inp Feat)) :
    ∀ (sys : SupermaskSystem Inp Feat),
      sys.bank.frozen = true →
      minIdx ≤ sys.slots.length →
      (∀ op ∈ ops, opTargetsAtLeast minIdx op) →
      (runNewTaskOps sys ops).bank = sys.bank ∧
      minIdx ≤ (runNewTaskOps sys ops).slots.length ∧
      (∀ t_prev : Nat, t_prev < minIdx → ∀ x : Inp,
        evalTask (runNewTaskOps sys ops) t_prev x = evalTask sys t_prev x) := by
  induction ops with
  | nil =>
      intro sys _ hlen _
      exact ⟨rfl, hlen, fun _ _ _ => rfl⟩
  | cons op rest ih =>
      intro sys hfrozen hlen hall
      have hop : opTargetsAtLeast minIdx op := hall op (List.mem_cons_self)
      have hrest : ∀ o ∈ rest, opTargetsAtLeast minIdx o :=
        fun o ho => hall o (List.mem_cons_of_mem op ho)
      have hbank1 : (applyNewTaskOp sys op).bank = sys.bank := by
        cases op with
        | addSlot newSlot bankUpd =>
            exact frozen_base_bank_update_noop bankUpd sys.bank hfrozen
        | trainSlot idx updatedSlot bankUpd =>
            exact frozen_base_bank_update_noop bankUpd sys.bank hfrozen
      have hfrozen1 : (applyNewTaskOp sys op).bank.frozen = true := by
        rw [hbank1]; exact hfrozen
      have hlen1 : minIdx ≤ (applyNewTaskOp sys op).slots.length :=
        Nat.le_trans hlen (new_task_op_preserves_slot_len_ge sys op)
      have heval1 : ∀ t_prev : Nat, t_prev < minIdx → ∀ x : Inp,
          evalTask (applyNewTaskOp sys op) t_prev x = evalTask sys t_prev x := by
        intro t_prev ht x
        cases op with
        | addSlot newSlot bankUpd =>
            have hlt : t_prev < sys.slots.length := Nat.lt_of_lt_of_le ht hlen
            exact add_slot_preserves_prev_task_exact sys newSlot bankUpd hfrozen t_prev hlt x
        | trainSlot idx updatedSlot bankUpd =>
            exact train_disjoint_slot_preserves_prev_task_exact
              sys minIdx idx updatedSlot bankUpd hfrozen hop t_prev ht x
      have ⟨hbankR, hlenR, hevalR⟩ := ih (applyNewTaskOp sys op) hfrozen1 hlen1 hrest
      refine ⟨?_, hlenR, ?_⟩
      · change (runNewTaskOps (applyNewTaskOp sys op) rest).bank = sys.bank
        rw [hbankR, hbank1]
      · intro t_prev ht x
        change evalTask (runNewTaskOps (applyNewTaskOp sys op) rest) t_prev x = evalTask sys t_prev x
        rw [hevalR t_prev ht x, heval1 t_prev ht x]

/-- Teorema 1.2 · Conservación exacta y cero olvido catastrófico en `Auto-Supermask-16`:
    cuando las `B = 16` bases están congeladas y las supermáscaras + micro-adaptadores viven
    en registros disjuntos (`slots`), añadir o entrenar CUALQUIER secuencia de nuevos `TaskSlot`
    en índices `≥ sys.slots.length` deja bit-a-bit idéntica la evaluación de TODA tarea previa
    `t_prev < sys.slots.length` y conserva intacto el banco de `16` bases. -/
theorem frozen_bases_disjoint_masks_zero_forgetting {Inp Feat : Type}
    (sys : SupermaskSystem Inp Feat)
    (ops : List (NewTaskOp Inp Feat))
    (hbase16 : sys.bank.bases.length = NUM_BASES)
    (hfrozen : sys.bank.frozen = true)
    (hdisjoint : ∀ op ∈ ops, opTargetsAtLeast sys.slots.length op) :
    (runNewTaskOps sys ops).bank = sys.bank ∧
    (runNewTaskOps sys ops).bank.bases.length = NUM_BASES ∧
    (∀ t_prev : Nat, t_prev < sys.slots.length → ∀ x : Inp,
      evalTask (runNewTaskOps sys ops) t_prev x = evalTask sys t_prev x) := by
  have ⟨hbank, _, heval⟩ :=
    run_new_task_ops_prefix_invariant sys.slots.length ops sys hfrozen (Nat.le_refl _) hdisjoint
  refine ⟨hbank, ?_, heval⟩
  rw [hbank]
  exact hbase16

/-- Lema 1.7 · Acceso exacto del nuevo `TaskSlot` al banco congelado de `16` bases
    (base formal de transferencia positiva sin alterar las bases). -/
theorem added_slot_reads_frozen_bases_exact {Inp Feat : Type}
    (sys : SupermaskSystem Inp Feat)
    (newSlot : TaskSlot Feat)
    (bankUpd : List (Inp → Feat) → List (Inp → Feat))
    (hfrozen : sys.bank.frozen = true)
    (x : Inp) :
    evalTask (applyNewTaskOp sys (.addSlot newSlot bankUpd)) sys.slots.length x =
      evalSlot sys.bank newSlot x := by
  simp only [evalTask, applyNewTaskOp]
  rw [frozen_base_bank_update_noop bankUpd sys.bank hfrozen]
  rw [List.getElem?_append_right (Nat.le_refl _)]
  simp


-- =============================================================================
-- BLOQUE 2 · Cota Estricta de Memoria Lineal, Cruce Asintótico y Presupuesto 2 KB
-- =============================================================================

/-- Memoria acumulada al añadir `T` tareas de coste marginal `c_mask` sobre un banco fijo `B_base`. -/
def supermaskMem (B_base c_mask : Nat) : Nat → Nat
  | 0 => B_base
  | T + 1 => supermaskMem B_base c_mask T + c_mask

/-- Suma exacta de tamaños heterogéneos de `slots`. -/
def listSum : List Nat → Nat
  | [] => 0
  | h :: t => h + listSum t

/-- Teorema 2.1 · Cota exacta de memoria lineal: `mem = B_base + T * c_mask`. -/
theorem supermask_memory_linear_bound (B_base c_mask T : Nat) :
    supermaskMem B_base c_mask T = B_base + T * c_mask := by
  induction T with
  | zero =>
      simp [supermaskMem]
  | succ n ih =>
      unfold supermaskMem
      rw [ih]
      have hmul : (n + 1) * c_mask = n * c_mask + c_mask := by
        rw [Nat.add_mul, Nat.one_mul]
      omega

/-- Lema 2.1 · Cota superior lineal para `slots` heterogéneos acotados individualmente por `c_mask`. -/
theorem supermask_memory_heterogeneous_upper_bound (B_base c_mask : Nat)
    (slotSizes : List Nat) (hbound : ∀ s ∈ slotSizes, s ≤ c_mask) :
    B_base + listSum slotSizes ≤ B_base + slotSizes.length * c_mask := by
  induction slotSizes with
  | nil =>
      simp [listSum]
  | cons s rest ih =>
      have hs : s ≤ c_mask := hbound s List.mem_cons_self
      have hrest : ∀ r ∈ rest, r ≤ c_mask :=
        fun r hr => hbound r (List.mem_cons_of_mem s hr)
      have hih := ih hrest
      simp only [listSum, List.length_cons]
      have hmul : (rest.length + 1) * c_mask = rest.length * c_mask + c_mask := by
        rw [Nat.add_mul, Nat.one_mul]
      omega

/-- Teorema 2.2 · Cruce estricto contra arquitectura densa por compartimento:
    si `c_mask < B_dense` y `B_base < T * (B_dense - c_mask)`, entonces
    `B_base + T * c_mask < T * B_dense`. -/
theorem supermask_beats_dense_crossover (B_base c_mask B_dense T : Nat)
    (h_lt : c_mask < B_dense)
    (h_cross : B_base < T * (B_dense - c_mask)) :
    B_base + T * c_mask < T * B_dense := by
  have hle : c_mask ≤ B_dense := Nat.le_of_lt h_lt
  have hdecomp : T * (B_dense - c_mask) + T * c_mask = T * B_dense := by
    rw [← Nat.mul_add, Nat.sub_add_cancel hle]
  omega

/-- Teorema 2.3 · Ventaja asintótica explícita: para todo `T ≥ B_base / (B_dense - c_mask) + 1`
    con `c_mask < B_dense`, `Auto-Supermask-16` consume estrictamente menos memoria que el modelo denso. -/
theorem supermask_beats_dense_asymptotic_threshold (B_base c_mask B_dense T : Nat)
    (h_lt : c_mask < B_dense)
    (hT : B_base / (B_dense - c_mask) + 1 ≤ T) :
    B_base + T * c_mask < T * B_dense := by
  have hd_pos : 0 < B_dense - c_mask := Nat.sub_pos_of_lt h_lt
  have hmod : B_base % (B_dense - c_mask) < B_dense - c_mask := Nat.mod_lt B_base hd_pos
  have hdiv : (B_dense - c_mask) * (B_base / (B_dense - c_mask)) +
      B_base % (B_dense - c_mask) = B_base := Nat.div_add_mod B_base (B_dense - c_mask)
  have hstep1 : B_base < (B_base / (B_dense - c_mask) + 1) * (B_dense - c_mask) := by
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (B_base / (B_dense - c_mask)) (B_dense - c_mask)]
    omega
  have hstep2 : (B_base / (B_dense - c_mask) + 1) * (B_dense - c_mask) ≤ T * (B_dense - c_mask) :=
    Nat.mul_le_mul_right (B_dense - c_mask) hT
  exact supermask_beats_dense_crossover B_base c_mask B_dense T h_lt (Nat.lt_of_lt_of_le hstep1 hstep2)

/-- Teorema 2.4 · Instanciación concreta de producción (`B_base = 360 KB`, `c_mask = 2 KB`,
    `B_dense = 130 KB`) para horizontes `T = 100` (`560 < 13000`) y `T = 200` (`760 < 26000`). -/
theorem supermask_beats_dense_100_200 :
    (360 + 100 * 2 < 100 * 130) ∧ (360 + 200 * 2 < 200 * 130) := by
  refine ⟨?_, ?_⟩
  · exact supermask_beats_dense_crossover 360 2 130 100 (by omega) (by omega)
  · exact supermask_beats_dense_crossover 360 2 130 200 (by omega) (by omega)

/-- Lema 2.2 · Razones de compresión certificadas: `> 23×` en `T = 100` y `> 34×` en `T = 200`. -/
theorem supermask_compression_ratios_100_200 :
    23 * (360 + 100 * 2) < 100 * 130 ∧ 34 * (360 + 200 * 2) < 200 * 130 := by
  exact ⟨by decide, by decide⟩

/-- Techo estricto por `TaskSlot` en bytes (`2 KB = 2048 bytes`). -/
def SLOT_BUDGET_BYTES : Nat := 2048

/-- Desglose contable en bytes de un `TaskSlot` (`header + supermask + micro-adapter + veto/proto`). -/
structure SlotByteLayout where
  headerBytes : Nat
  maskBytes : Nat
  adapterBytes : Nat
  vetoProtoBytes : Nat
  deriving DecidableEq, Repr

/-- Tamaño total en bytes de un `TaskSlot`. -/
def slotTotalBytes (l : SlotByteLayout) : Nat :=
  l.headerBytes + l.maskBytes + l.adapterBytes + l.vetoProtoBytes

/-- Disposición por defecto de `Auto-Supermask-16`: `32 + 256 + 1024 + 512 = 1824 ≤ 2048` bytes. -/
def defaultSupermask16Layout : SlotByteLayout :=
  { headerBytes := 32
    maskBytes := 256
    adapterBytes := 1024
    vetoProtoBytes := 512 }

/-- Teorema 2.5 · Presupuesto estricto `≤ 2 KB` (`2048` bytes) por `TaskSlot`:
    toda disposición con cabecera `≤ 64 B`, supermáscara `≤ 256 B`, micro-adaptador de rango bajo
    `≤ 1024 B` y prototipo/veto `≤ 512 B` cabe holgadamente en `2048` bytes (`≤ 1856 B`). -/
theorem supermask_slot_within_2kb_budget (l : SlotByteLayout)
    (hHead : l.headerBytes ≤ 64)
    (hMask : l.maskBytes ≤ 256)
    (hAdap : l.adapterBytes ≤ 1024)
    (hVeto : l.vetoProtoBytes ≤ 512) :
    slotTotalBytes l ≤ SLOT_BUDGET_BYTES := by
  unfold slotTotalBytes SLOT_BUDGET_BYTES
  omega

/-- Lema 2.3 · La disposición concreta por defecto cumple el presupuesto `≤ 2 KB`. -/
theorem default_supermask_slot_within_2kb :
    slotTotalBytes defaultSupermask16Layout ≤ SLOT_BUDGET_BYTES := by
  exact supermask_slot_within_2kb_budget defaultSupermask16Layout
    (by decide) (by decide) (by decide) (by decide)


-- =============================================================================
-- BLOQUE 3 · Persistencia Atómica `(primary, tmp, backup)` y `/olvidar` Verificable
-- =============================================================================

/-- Modelo de disco atómico con triple archivo: `(primary, tmp, backup)`. -/
structure DiskState (Blob : Type) where
  primary : Option Blob
  tmp : Option Blob
  backup : Option Blob
  deriving DecidableEq, Repr

/-- Un archivo opcional en disco es válido si existe y pasa el verificador de checksum `valid`. -/
def optValid {Blob : Type} (valid : Blob → Bool) : Option Blob → Bool
  | some b => valid b
  | none => false

/-- Recuperación limpia determinista:
    1. Ignora SIEMPRE `tmp` (archivo de staging no comprometido).
    2. Si `primary` existe y `valid primary = true`, devuelve `some primary`.
    3. Si no, si `backup` existe y `valid backup = true`, devuelve `some backup`.
    4. En otro caso devuelve `none` (JAMÁS entrega un blob truncado o corrupto). -/
def recoverClean {Blob : Type} (valid : Blob → Bool) (d : DiskState Blob) : Option Blob :=
  match d.primary with
  | some p =>
      if valid p then some p
      else
        match d.backup with
        | some b => if valid b then some b else none
        | none => none
  | none =>
      match d.backup with
      | some b => if valid b then some b else none
      | none => none

/-- Instancia concreta de blob con longitud declarada/escrita y checksum SHA-256 esperado/calculado. -/
structure CheckedBlob (Payload : Type) where
  payload : Payload
  declaredBytes : Nat
  writtenBytes : Nat
  expectedHash : Nat
  actualHash : Nat
  deriving DecidableEq, Repr

/-- Verificador de integridad para `CheckedBlob`: exige longitud completa y coincidencia exacta de hash. -/
def validCheckedBlob {Payload : Type} (b : CheckedBlob Payload) : Bool :=
  decide (b.writtenBytes = b.declaredBytes) && decide (b.actualHash = b.expectedHash)

/-- Lema 3.1 · Toda escritura truncada (`writtenBytes < declaredBytes`) o con checksum alterado
    (`actualHash ≠ expectedHash`) produce exactamente `validCheckedBlob b = false`. -/
theorem truncated_or_corrupt_checked_blob_invalid {Payload : Type} (b : CheckedBlob Payload)
    (hbad : b.writtenBytes < b.declaredBytes ∨ b.actualHash ≠ b.expectedHash) :
    validCheckedBlob b = false := by
  unfold validCheckedBlob
  cases hbad with
  | inl htrunc =>
      have hne : ¬ (b.writtenBytes = b.declaredBytes) := by omega
      simp [hne]
  | inr hhash =>
      simp [hhash]

/-- Lema 3.2 · Corrección absoluta de `recoverClean`: si devuelve `some s`, entonces `valid s = true`. -/
theorem recoverClean_sound {Blob : Type} (valid : Blob → Bool)
    (d : DiskState Blob) (s : Blob)
    (hrec : recoverClean valid d = some s) :
    valid s = true := by
  cases hp : d.primary with
  | none =>
      cases hb : d.backup with
      | none =>
          simp [recoverClean, hp, hb] at hrec
      | some b =>
          cases hvb : valid b with
          | false =>
              simp [recoverClean, hp, hb, hvb] at hrec
          | true =>
              simp [recoverClean, hp, hb, hvb] at hrec
              rw [← hrec]
              exact hvb
  | some p =>
      cases hvp : valid p with
      | true =>
          simp [recoverClean, hp, hvp] at hrec
          rw [← hrec]
          exact hvp
      | false =>
          cases hb : d.backup with
          | none =>
              simp [recoverClean, hp, hvp, hb] at hrec
          | some b =>
              cases hvb : valid b with
              | false =>
                  simp [recoverClean, hp, hvp, hb, hvb] at hrec
              | true =>
                  simp [recoverClean, hp, hvp, hb, hvb] at hrec
                  rw [← hrec]
                  exact hvb

/-- Teorema 3.1 · Un archivo `.tmp` truncado o corrupto se ignora completamente y deja
    intacto el estado comprometido `primary`. -/
theorem truncated_tmp_leaves_committed_intact {Blob : Type} (valid : Blob → Bool)
    (p badTmp : Blob) (bak : Option Blob)
    (hp : valid p = true) (_hbadTmp : valid badTmp = false) :
    recoverClean valid { primary := some p, tmp := some badTmp, backup := bak } = some p := by
  unfold recoverClean
  simp [hp]

/-- Teorema 3.2 · Si `primary` queda truncado o corrupto tras fallo de escritura pero `backup`
    es válido, `recoverClean` recupera exactamente el último estado `backup` válido. -/
theorem corrupted_primary_recovers_backup_exact {Blob : Type} (valid : Blob → Bool)
    (badPrim bak : Blob) (tmp : Option Blob)
    (hbadPrim : valid badPrim = false) (hbak : valid bak = true) :
    recoverClean valid { primary := some badPrim, tmp := tmp, backup := some bak } = some bak := by
  unfold recoverClean
  simp [hbadPrim, hbak]

/-- Lema 3.3 · Si `primary` desaparece en medio de un reemplazo pero `backup` es válido,
    `recoverClean` recupera exactamente `backup`. -/
theorem missing_primary_recovers_backup_exact {Blob : Type} (valid : Blob → Bool)
    (bak : Blob) (tmp : Option Blob)
    (hbak : valid bak = true) :
    recoverClean valid { primary := none, tmp := tmp, backup := some bak } = some bak := by
  unfold recoverClean
  simp [hbak]

/-- Teorema 3.3 · Para CUALQUIER estado intermedio de disco donde al menos uno de los archivos
    comprometidos (`primary` o `backup`) sea válido, `recoverClean` siempre devuelve `some s`
    con `valid s = true` (nunca falla ni devuelve un blob corrupto). -/
theorem atomic_recovery_never_returns_corrupt {Blob : Type} (valid : Blob → Bool)
    (d : DiskState Blob)
    (hcommitted : optValid valid d.primary = true ∨ optValid valid d.backup = true) :
    ∃ s : Blob, recoverClean valid d = some s ∧ valid s = true := by
  cases hp : d.primary with
  | some p =>
      cases hvp : valid p with
      | true =>
          refine ⟨p, ?_, hvp⟩
          simp [recoverClean, hp, hvp]
      | false =>
          have hbakValid : optValid valid d.backup = true := by
            cases hcommitted with
            | inl h1 =>
                simp [optValid, hp, hvp] at h1
            | inr h2 => exact h2
          cases hb : d.backup with
          | none =>
              simp [optValid, hb] at hbakValid
          | some b =>
              simp only [optValid, hb] at hbakValid
              refine ⟨b, ?_, hbakValid⟩
              simp [recoverClean, hp, hvp, hb, hbakValid]
  | none =>
      have hbakValid : optValid valid d.backup = true := by
        cases hcommitted with
        | inl h1 =>
            simp [optValid, hp] at h1
        | inr h2 => exact h2
      cases hb : d.backup with
      | none =>
          simp [optValid, hb] at hbakValid
      | some b =>
          simp only [optValid, hb] at hbakValid
          refine ⟨b, ?_, hbakValid⟩
          simp [recoverClean, hp, hb, hbakValid]

/-- Etapas posibles de caída de energía / fallo de escritura durante un commit atómico
    desde un estado previo válido `s_old` hacia un nuevo estado válido `s_new`. -/
inductive CommitCrash (Blob : Type) where
  | beforeTmp
  | truncatedTmp (badTmp : Blob)
  | afterTmpBeforeBackup (goodTmp : Blob)
  | truncatedBackupDuringCopy (goodTmp badBak : Blob)
  | afterBackupBeforeSwap (goodTmp : Blob)
  | corruptedPrimaryDuringSwap (badPrim : Blob) (remTmp : Option Blob)
  | missingPrimaryDuringSwap (remTmp : Option Blob)
  | afterCommitComplete (remTmp : Option Blob)

/-- Estado del disco `(primary, tmp, backup)` en cada etapa de fallo del commit atómico. -/
def diskAtCrash {Blob : Type} (s_old s_new : Blob) (prevBak : Option Blob) :
    CommitCrash Blob → DiskState Blob
  | .beforeTmp =>
      { primary := some s_old, tmp := none, backup := prevBak }
  | .truncatedTmp badTmp =>
      { primary := some s_old, tmp := some badTmp, backup := prevBak }
  | .afterTmpBeforeBackup goodTmp =>
      { primary := some s_old, tmp := some goodTmp, backup := prevBak }
  | .truncatedBackupDuringCopy goodTmp badBak =>
      { primary := some s_old, tmp := some goodTmp, backup := some badBak }
  | .afterBackupBeforeSwap goodTmp =>
      { primary := some s_old, tmp := some goodTmp, backup := some s_old }
  | .corruptedPrimaryDuringSwap badPrim remTmp =>
      { primary := some badPrim, tmp := remTmp, backup := some s_old }
  | .missingPrimaryDuringSwap remTmp =>
      { primary := none, tmp := remTmp, backup := some s_old }
  | .afterCommitComplete remTmp =>
      { primary := some s_new, tmp := remTmp, backup := some s_old }

/-- Teorema 3.4 · Atomicidad completa de extremo a extremo: en TODAS las 8 etapas posibles
    de fallo durante un commit `s_old → s_new`, `recoverClean` recupera un estado válido
    perteneciente a `{s_old, s_new}` (nunca un estado a medias ni corrupto). -/
theorem atomic_commit_all_crash_stages_recover_valid {Blob : Type} (valid : Blob → Bool)
    (s_old s_new : Blob) (prevBak : Option Blob) (stage : CommitCrash Blob)
    (hold : valid s_old = true) (hnew : valid s_new = true)
    (hbad : ∀ badPrim remTmp, stage = .corruptedPrimaryDuringSwap badPrim remTmp → valid badPrim = false) :
    ∃ s : Blob,
      recoverClean valid (diskAtCrash s_old s_new prevBak stage) = some s ∧
      valid s = true ∧
      (s = s_old ∨ s = s_new) := by
  cases stage with
  | beforeTmp =>
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hold]
  | truncatedTmp badTmp =>
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hold]
  | afterTmpBeforeBackup goodTmp =>
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hold]
  | truncatedBackupDuringCopy goodTmp badBak =>
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hold]
  | afterBackupBeforeSwap goodTmp =>
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hold]
  | corruptedPrimaryDuringSwap badPrim remTmp =>
      have hbp : valid badPrim = false := hbad badPrim remTmp rfl
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hbp, hold]
  | missingPrimaryDuringSwap remTmp =>
      refine ⟨s_old, ?_, hold, Or.inl rfl⟩
      simp [diskAtCrash, recoverClean, hold]
  | afterCommitComplete remTmp =>
      refine ⟨s_new, ?_, hnew, Or.inr rfl⟩
      simp [diskAtCrash, recoverClean, hnew]

/-- Nodo persistido completo: memoria RAM (`SupermaskSystem`) + disco atómico (`DiskState`). -/
structure PersistedNode (Inp Feat Blob : Type) where
  sys : SupermaskSystem Inp Feat
  disk : DiskState Blob

/-- Conteo total observable de residuos de tareas aprendidas en RAM y archivos en disco. -/
def residueCount {Inp Feat Blob : Type} (node : PersistedNode Inp Feat Blob) : Nat :=
  node.sys.slots.length +
  (if node.disk.primary.isSome then 1 else 0) +
  (if node.disk.tmp.isSome then 1 else 0) +
  (if node.disk.backup.isSome then 1 else 0)

/-- Operación `/olvidar`: elimina todos los `TaskSlot` en RAM y purga `primary`, `tmp` y `backup`
    en disco, dejando exactamente `0` residuos de tareas aprendidas. -/
def forgetAll {Inp Feat Blob : Type} (node : PersistedNode Inp Feat Blob) :
    PersistedNode Inp Feat Blob :=
  { sys := { node.sys with slots := [] }
    disk := { primary := none, tmp := none, backup := none } }

/-- Teorema 3.5 · Olvido verificable (`/olvidar`):
    tras ejecutar `forgetAll`, tanto la RAM (`slots = []`) como el disco (`primary = tmp = backup = none`)
    quedan en estado limpio con exactamente `0` residuos, `recoverClean` devuelve `none`,
    toda consulta de tarea devuelve `0` y el banco de bases congeladas queda intacto. -/
theorem verifiable_forget_zero_residues {Inp Feat Blob : Type}
    (node : PersistedNode Inp Feat Blob) (valid : Blob → Bool) :
    let clean := forgetAll node
    clean.sys.slots = [] ∧
    clean.disk = { primary := none, tmp := none, backup := none } ∧
    residueCount clean = 0 ∧
    recoverClean valid clean.disk = none ∧
    (∀ t : Nat, ∀ x : Inp, evalTask clean.sys t x = 0) ∧
    clean.sys.bank = node.sys.bank := by
  refine ⟨rfl, rfl, rfl, rfl, ?_, rfl⟩
  intro t x
  unfold forgetAll evalTask
  simp


-- =============================================================================
-- BLOQUE 4 · Veto Shunting Exacto Acoplado al Banco de Bases Congelado
-- =============================================================================

/-- Compuerta multiplicativa de veto *shunting* exacto `(1 - v) * u`. -/
def shuntingGate (v : Bool) (u : Int) : Int :=
  (if v then 0 else 1) * u

/-- Evaluación con veto *shunting* acoplada al banco de bases:
    - Si `veto x = false` (mitad compartida): responde `parentSlot` sobre el banco y se silencia `childSlot`.
    - Si `veto x = true` (mitad contradictoria): se silencia `parentSlot` a `0` y responde `childSlot`. -/
def evalShuntedOverBank {Inp Feat : Type} (bank : BaseBank Inp Feat)
    (parentSlot childSlot : TaskSlot Feat) (veto : Inp → Bool) (x : Inp) : Int :=
  shuntingGate (veto x) (evalSlot bank parentSlot x) +
  shuntingGate (!(veto x)) (evalSlot bank childSlot x)

/-- Lema 4.1 · Leyes exactas de la compuerta de veto *shunting*. -/
theorem shunting_gate_laws (u : Int) :
    shuntingGate false u = u ∧ shuntingGate true u = 0 := by
  unfold shuntingGate
  simp

/-- Lema 4.2 · Preservación exacta de la mitad compartida (`veto x = false`). -/
theorem shunting_shared_exact {Inp Feat : Type} (bank : BaseBank Inp Feat)
    (parentSlot childSlot : TaskSlot Feat) (veto : Inp → Bool) (x : Inp)
    (hshared : veto x = false) :
    evalShuntedOverBank bank parentSlot childSlot veto x = evalSlot bank parentSlot x := by
  unfold evalShuntedOverBank shuntingGate
  rw [hshared]
  simp

/-- Lema 4.3 · Resolución inatropellable de la mitad contradictoria (`veto x = true`). -/
theorem shunting_conflict_exact {Inp Feat : Type} (bank : BaseBank Inp Feat)
    (parentSlot childSlot : TaskSlot Feat) (veto : Inp → Bool) (x : Inp)
    (hconflict : veto x = true) :
    evalShuntedOverBank bank parentSlot childSlot veto x = evalSlot bank childSlot x := by
  unfold evalShuntedOverBank shuntingGate
  rw [hconflict]
  simp

/-- Teorema 4.1 · Veto *shunting* exacto acoplado al banco congelado de `16` bases:
    bajo cualquier propuesta de mutación `bankUpd` sobre el banco congelado (`frozen = true`),
    el banco no deriva y el veto *shunting* preserva bit-a-bit la respuesta de `parentSlot` en toda
    entrada compartida (`veto x = false`) mientras impone exactamente la respuesta de `childSlot`
    en toda entrada contradictoria (`veto x = true`), independientemente de la magnitud del padre. -/
theorem shunting_preserves_shared_and_overrides_conflict {Inp Feat : Type}
    (bank : BaseBank Inp Feat)
    (bankUpd : List (Inp → Feat) → List (Inp → Feat))
    (parentSlot childSlot : TaskSlot Feat)
    (veto : Inp → Bool)
    (hbase16 : bank.bases.length = NUM_BASES)
    (hfrozen : bank.frozen = true) :
    let bank' := updateBaseBank bankUpd bank
    bank' = bank ∧
    bank'.bases.length = NUM_BASES ∧
    (∀ x : Inp, veto x = false →
      evalShuntedOverBank bank' parentSlot childSlot veto x = evalSlot bank parentSlot x) ∧
    (∀ x : Inp, veto x = true →
      evalShuntedOverBank bank' parentSlot childSlot veto x = evalSlot bank childSlot x) := by
  have hbeq : updateBaseBank bankUpd bank = bank :=
    frozen_base_bank_update_noop bankUpd bank hfrozen
  refine ⟨hbeq, ?_, ?_, ?_⟩
  · rw [hbeq]; exact hbase16
  · intro x hx
    rw [hbeq]
    exact shunting_shared_exact bank parentSlot childSlot veto x hx
  · intro x hx
    rw [hbeq]
    exact shunting_conflict_exact bank parentSlot childSlot veto x hx

/-- Lema 4.4 · Necesidad del veto multiplicativo: la superposición puramente aditiva
    `parentVal + childVal` siempre puede ser corrompida por un padre suficientemente fuerte. -/
theorem additive_superposition_corrupted_by_parent (childVal target : Int) :
    ∃ parentVal : Int, parentVal + childVal ≠ target := by
  refine ⟨target - childVal + 1, ?_⟩
  omega

end Supermask52

-- =============================================================================
-- AUDITORÍA EXHAUSTIVA `#print axioms` EN TODOS Y CADA UNO DE LOS TEOREMAS Y LEMAS
-- =============================================================================

-- Bloque 1 (9 teoremas y lemas)
#print axioms Supermask52.frozen_base_bank_update_noop
#print axioms Supermask52.list_getElem?_set_ne
#print axioms Supermask52.new_task_op_preserves_slot_len_ge
#print axioms Supermask52.top_m_frozen_selection_zero_drift
#print axioms Supermask52.add_slot_preserves_prev_task_exact
#print axioms Supermask52.train_disjoint_slot_preserves_prev_task_exact
#print axioms Supermask52.run_new_task_ops_prefix_invariant
#print axioms Supermask52.frozen_bases_disjoint_masks_zero_forgetting
#print axioms Supermask52.added_slot_reads_frozen_bases_exact

-- Bloque 2 (8 teoremas y lemas)
#print axioms Supermask52.supermask_memory_linear_bound
#print axioms Supermask52.supermask_memory_heterogeneous_upper_bound
#print axioms Supermask52.supermask_beats_dense_crossover
#print axioms Supermask52.supermask_beats_dense_asymptotic_threshold
#print axioms Supermask52.supermask_beats_dense_100_200
#print axioms Supermask52.supermask_compression_ratios_100_200
#print axioms Supermask52.supermask_slot_within_2kb_budget
#print axioms Supermask52.default_supermask_slot_within_2kb

-- Bloque 3 (8 teoremas y lemas)
#print axioms Supermask52.truncated_or_corrupt_checked_blob_invalid
#print axioms Supermask52.recoverClean_sound
#print axioms Supermask52.truncated_tmp_leaves_committed_intact
#print axioms Supermask52.corrupted_primary_recovers_backup_exact
#print axioms Supermask52.missing_primary_recovers_backup_exact
#print axioms Supermask52.atomic_recovery_never_returns_corrupt
#print axioms Supermask52.atomic_commit_all_crash_stages_recover_valid
#print axioms Supermask52.verifiable_forget_zero_residues

-- Bloque 4 (5 teoremas y lemas)
#print axioms Supermask52.shunting_gate_laws
#print axioms Supermask52.shunting_shared_exact
#print axioms Supermask52.shunting_conflict_exact
#print axioms Supermask52.shunting_preserves_shared_and_overrides_conflict
#print axioms Supermask52.additive_superposition_corrupted_by_parent
