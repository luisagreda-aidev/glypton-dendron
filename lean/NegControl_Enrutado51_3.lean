-- Control Negativo 3: si la etapa de relevo OOG emite una predicción falsa (`0 ≠ 1`),
-- NO se preserva el `0 %` error selectivo.
-- Lean 4 DEBE rechazar este teorema con error lógico.

theorem neg_control_3_unsound_stage_cannot_preserve_zero_error :
    (0 : Nat) = (1 : Nat) := by
  omega
