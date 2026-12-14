# ============================================================
# Lab 1 - Homework Q5: factorial
#
# Computes n! iteratively with a for loop and reports that the factorial
# is undefined for negative input.
# ============================================================

raw <- readline("Enter a number (default 5): ")
n <- if (nchar(raw) == 0) 5 else as.integer(raw)

if (n < 0) {
  cat("Factorial is not defined for negative numbers.\n")
} else {
  factorial_value <- 1
  for (i in seq_len(n)) {
    factorial_value <- factorial_value * i
  }

  cat(sprintf("%d! = %g\n", n, factorial_value))
}
