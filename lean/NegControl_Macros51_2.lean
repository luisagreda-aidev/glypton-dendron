/-
  Control Negativo 2 (`NegControl2.lean`):
  Intenta demostrar FALSAMENTE que con `coldQuota = 0` (`ε = 0`, sin suelo frío) un programa
  en rango `0` del flujo frío sigue estando en el prefijo visitado bajo un flujo guiado
  envenenado disjunto.
  Lean 4 DEBE rechazar este archivo con exit != 0.
-/

def negCtrl2Visited (coldStream guidedStream : List Nat) (coldQuota guidedQuota : Nat) : List Nat :=
  let gPrefix := guidedStream.take guidedQuota
  let cPrefix := coldStream.take coldQuota
  gPrefix ++ cPrefix.filter (fun p => !gPrefix.contains p)

theorem false_completeness_without_cold_floor :
    (1 : Nat) ∈ negCtrl2Visited [1, 2, 3] [99, 98, 97] 0 3 := by
  decide
