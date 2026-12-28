-- Control Negativo 3 (Bloque 3): afirma que una excitación `u` suficientemente grande
-- rompe un veto *shunting* activo (`v = true`) superando un umbral positivo `θ > 0`.
-- Contradice `Dendron50.shunting_veto_unoverridable` (`(if true then 0 else 1) * u = 0 < θ`).
-- DEBE fallar al compilar en Lean 4 (`exit != 0`).
def shuntingGate (v : Bool) (u : Int) : Int := (if v then 0 else 1) * u

theorem neg_control_3_large_excitation_breaks_shunting_veto :
    ∀ (θ : Int), 0 < θ →
      ∃ (u : Int), shuntingGate true u ≥ θ := by
  intro θ hθ
  refine ⟨θ + 1000000, ?_⟩
  unfold shuntingGate
  simp only [↓reduceIte, Int.zero_mul]
  omega
