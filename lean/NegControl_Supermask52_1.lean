/-
  Control Negativo 1 (`NegControl1.lean`) — Glypton 5.2 Producción (`p52-continuo`):
  Intenta demostrar FALSAMENTE cero olvido catastrófico SIN bases congeladas (`frozen = false`)
  al entrenar una nueva tarea que muta las bases compartidas.
  Lean 4.36.0 DEBE rechazar este teorema con error lógico real (`exit != 0`), NO por sintaxis.
-/

namespace NegControl1

structure UnfrozenBank where
  base0 : Int
  frozen : Bool

def updateBank (bank : UnfrozenBank) (delta : Int) : UnfrozenBank :=
  if bank.frozen then bank else { bank with base0 := bank.base0 + delta }

def evalPrevSlot (bank : UnfrozenBank) (slotBias : Int) : Int :=
  bank.base0 + slotBias

/-- Afirmación FALSA: sin bases congeladas (`frozen = false`), mutar el banco al aprender
    un nuevo `TaskSlot` deja intacta la evaluación de la tarea previa `t_prev = 0`.
    Contraejemplo real: cualquier `delta ≠ 0` (por ej. `base0 = 0, delta = 1, slotBias = 0`). -/
theorem false_zero_forgetting_without_frozen_bases :
    ∀ (base0 delta slotBias : Int),
      let bank : UnfrozenBank := { base0 := base0, frozen := false }
      let bank' := updateBank bank delta
      evalPrevSlot bank' slotBias = evalPrevSlot bank slotBias := by
  intro base0 delta slotBias
  simp only [updateBank, evalPrevSlot, Bool.false_eq_true, ↓reduceIte]
  omega

end NegControl1
