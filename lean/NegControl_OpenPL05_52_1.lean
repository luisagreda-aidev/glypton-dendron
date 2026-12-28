/- Control Negativo 1 (DEBE SER RECHAZADO POR LEAN 4.36.0):
   Intenta demostrar que una inversión de roles sobre un verbo asimétrico abierto
   (`isSym r = false`, `a ≠ b`) puede ser aprobada como válida (`verifyOpenPL05 = true`). -/

structure RoleFrame where
  agent : Nat
  verb : Nat
  patient : Nat
  polarity : Bool
  deriving DecidableEq

def verifyOpen (isSym : Nat → Bool) (ref cand : RoleFrame) : Bool :=
  let vOk := decide (ref.verb = cand.verb)
  let pOk := decide (ref.polarity = cand.polarity)
  let dir := decide (ref.agent = cand.agent) && decide (ref.patient = cand.patient)
  let swp := decide (ref.agent = cand.patient) && decide (ref.patient = cand.agent)
  vOk && pOk && (if isSym ref.verb then (dir || swp) else dir)

theorem neg_control_1_false_asymmetric_swap_approved :
    ∀ (isSym : Nat → Bool) (r a b : Nat) (p : Bool),
      isSym r = false → a ≠ b →
      verifyOpen isSym { agent := a, verb := r, patient := b, polarity := p }
                       { agent := b, verb := r, patient := a, polarity := p } = true := by
  intro isSym r a b p hasym hne
  unfold verifyOpen
  simp [hasym, hne]
