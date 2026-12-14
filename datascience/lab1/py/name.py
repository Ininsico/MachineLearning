"""Lab 1: weighted final score and letter grade.

Combines assignment (15%), midterm (25%) and final exam (60%) marks and
maps the result to a letter grade with a small if/elif ladder.
"""

assignment = 80
midterm = 70
final_exam = 75

final_score = (assignment * 0.15) + (midterm * 0.25) + (final_exam * 0.60)

print(f"Final Score: {final_score:.2f}")

if final_score >= 90:
    grade = "A"
elif final_score >= 80:
    grade = "B"
elif final_score >= 70:
    grade = "C"
elif final_score >= 60:
    grade = "D"
else:
    grade = "F"

print(f"Grade: {grade}")