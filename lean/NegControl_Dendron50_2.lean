-- Control Negativo 2 (Bloque 2): afirma que una modulación apical arbitrariamente grande `a`
-- puede hacer disparar (`potencial >= θ > 0`) a una neurona con señal basal efectiva `0`.
-- Contradice `Dendron50.zero_basal_implies_zero_soma_any_apical` (`0 * (baseGain + a) = 0 < θ`).
-- DEBE fallar al compilar en Lean 4 (`exit != 0`).
def soma1 (baseGain b a : Nat) : Nat := b * (baseGain + a)

theorem neg_control_2_apical_fires_with_zero_basal :
    ∀ (baseGain θ : Nat), 0 < θ →
      ∃ (a : Nat), soma1 baseGain 0 a ≥ θ := by
  intro baseGain θ hθ
  refine ⟨θ + 1000, ?_⟩
  unfold soma1
  omega
