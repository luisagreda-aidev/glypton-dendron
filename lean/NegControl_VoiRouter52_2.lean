-- Control Negativo 2 (`VoiRouter52`): una actualización Warm-Start + Early-Stop SIN guardia
-- monótona NO garantiza `E(h_next) ≤ E(h_0)`, ni escalar con ganancia ≤ coste puede dar
-- utilidad neta estrictamente positiva.
-- Lean 4 DEBE rechazar este teorema con error lógico.

theorem neg_control_2_unguarded_warmstart_cannot_guarantee_monotone_descent :
    ∀ (E : Int → Int) (warmStartStep : Int → Int) (h0 : Int),
      E (warmStartStep h0) ≤ E h0 := by
  intro E warmStartStep h0
  omega
