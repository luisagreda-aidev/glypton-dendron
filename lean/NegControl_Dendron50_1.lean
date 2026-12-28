-- Control Negativo 1 (Bloque 1): intenta probar que un perceptrón lineal
-- (`w1*x1 + w2*x2 >= t`) resuelve XOR sobre `{false, true}²`.
-- Contradice `Dendron50.perceptron_cannot_compute_xor` (en `(true, true)` falla).
-- DEBE fallar al compilar en Lean 4 (`exit != 0`).
def boolToInt (b : Bool) : Int := if b then 1 else 0

def perceptron2 (w1 w2 t : Int) (x1 x2 : Bool) : Bool :=
  decide (w1 * boolToInt x1 + w2 * boolToInt x2 ≥ t)

theorem neg_control_1_perceptron_solves_xor :
    ∃ (w1 w2 t : Int), ∀ (x1 x2 : Bool),
      perceptron2 w1 w2 t x1 x2 = (x1 != x2) := by
  refine ⟨1, 1, 1, ?_⟩
  intro x1 x2
  cases x1 <;> cases x2 <;> decide
