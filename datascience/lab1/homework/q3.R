# ============================================================
# Lab 1 - Homework Q3: leap-year check
#
# Applies the Gregorian rule (divisible by 4, not by 100 unless also
# divisible by 400) to a hard-coded vector of years.
# ============================================================

years <- c(2020, 2021, 2024, 2100, 2000)

for (year in years) {
  if ((year %% 4 == 0 && year %% 100 != 0) || year %% 400 == 0) {
    status <- "Leap year"
  } else {
    status <- "Not a leap year"
  }

  cat(sprintf("%d: %s\n", year, status))
}
