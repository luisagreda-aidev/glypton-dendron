/- Control Negativo 2 (DEBE SER RECHAZADO POR LEAN 4.36.0):
   Intenta demostrar que un verificador basado en una lista cerrada finita `L : List Nat`
   detecta la inversión de roles para TODO verbo abierto `r : Nat`. -/

def closedListCheck (L : List Nat) (r a b : Nat) : Bool :=
  if r ∈ L then decide (a ≠ b) else false

theorem neg_control_2_false_closed_list_universal :
    ∃ (L : List Nat), ∀ (r : Nat), closedListCheck L r 1 2 = true := by
  refine ⟨[0, 1, 2, 3, 4, 5], ?_⟩
  intro r
  unfold closedListCheck
  simp
