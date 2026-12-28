-- Control Negativo 4 (Bloque 4): afirma que una rama con ganancia empírica `<= 0` y
-- coste descriptivo positivo `L(b) > 0` aprueba el criterio MDL (`empGain - descCost > 0`).
-- Contradice `Dendron50.mdl_rejects_zero_gain_branch`.
-- DEBE fallar al compilar en Lean 4 (`exit != 0`).
def mdlNetBalance (empGain descCost : Int) : Int := empGain - descCost

theorem neg_control_4_zero_gain_passes_mdl :
    ∀ (empGain descCost : Int),
      empGain ≤ 0 → 0 < descCost →
      mdlNetBalance empGain descCost > 0 := by
  intro empGain descCost hgain hcost
  unfold mdlNetBalance
  omega
