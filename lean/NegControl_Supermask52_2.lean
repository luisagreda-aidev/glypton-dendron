/-
  Control Negativo 2 (`NegControl2.lean`) — Glypton 5.2 Producción (`p52-continuo`):
  Intenta demostrar FALSAMENTE recuperación íntegra SIN validación de checksum sobre un disco
  cuyo archivo `primary` quedó truncado (`writtenBytes < declaredBytes`, `actualHash ≠ expectedHash`).
  Lean 4.36.0 DEBE rechazar este teorema con error lógico real (`exit != 0`), NO por sintaxis.
-/

namespace NegControl2

structure CheckedBlob where
  declaredBytes : Nat
  writtenBytes : Nat
  expectedHash : Nat
  actualHash : Nat
  deriving DecidableEq

structure DiskState where
  primary : Option CheckedBlob
  tmp : Option CheckedBlob
  backup : Option CheckedBlob
  deriving DecidableEq

def validBlob (b : CheckedBlob) : Bool :=
  decide (b.writtenBytes = b.declaredBytes) && decide (b.actualHash = b.expectedHash)

def optValid : Option CheckedBlob → Bool
  | some b => validBlob b
  | none => false

/-- Recuperación ingenua SIN verificación de checksum: devuelve `primary` a ciegas si existe. -/
def recoverWithoutChecksum (d : DiskState) : Option CheckedBlob :=
  match d.primary with
  | some p => some p
  | none => d.backup

def truncatedPrimary : CheckedBlob :=
  { declaredBytes := 2048, writtenBytes := 512, expectedHash := 9001, actualHash := 1234 }

def validBackup : CheckedBlob :=
  { declaredBytes := 2048, writtenBytes := 2048, expectedHash := 7777, actualHash := 7777 }

/-- Afirmación FALSA: sin validación de checksum, recuperar desde un disco con `primary` truncado
    y `backup` válido devuelve un estado íntegro (`optValid = true`).
    Lean 4.36.0 refuta directamente esta afirmación con `decide`. -/
theorem false_integrity_without_checksum_validation :
    optValid (recoverWithoutChecksum
      { primary := some truncatedPrimary, tmp := none, backup := some validBackup }) = true := by
  decide

end NegControl2
