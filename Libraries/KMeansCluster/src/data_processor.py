"""Cleaning and semester-level aggregation of the student grade data.

The raw export contains one row per course a student took. This module
turns that into one row per (student, semester) with the aggregate
features the predictor consumes: average marks, credit-weighted GPA,
cumulative GPA, GPA change, credits, retake count and the share of
programming courses.
"""

import pandas as pd
import numpy as np
import os

class DataProcessor:
    """Clean the raw grade export and aggregate it into semester-level features."""
    @staticmethod
    def clean_raw_data(file_path):
        """Read the raw CSV and keep only the rows that can be aggregated.

        Rows whose student_id is not numeric are dropped, the numeric columns are
        coerced with to_numeric (invalid text becomes NaN) and rows missing any of
        student_id, semester, gp or marks are discarded. A missing is_retake flag
        means the course was not retaken, so it is filled with 0. The frame is
        returned sorted by student and semester.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} not found.")
        df = pd.read_csv(file_path)
        # Drop header repeats or junk rows: the id must be numeric.
        df = df[pd.to_numeric(df['student_id'], errors='coerce').notnull()]
        cols = ['student_id', 'semester', 'credits', 'marks', 'gp', 'is_retake']
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        # A missing retake flag means the course was not retaken.
        df['is_retake'] = df['is_retake'].fillna(0).astype(int)
        df = df.dropna(subset=['student_id', 'semester', 'gp', 'marks'])
        return df.sort_values(['student_id', 'semester'])

    @staticmethod
    def aggregate_to_semesters(df):
        """Collapse the per-course rows into one row per (student, semester).

        Adds average marks, credit-weighted GPA, total credits, course count,
        retake count and the share of programming courses, then derives the
        cumulative GPA and the GPA change from the previous semester.
        """
        def weighted_average(group):
            """Credit-weighted GPA: sum(gp * credits) / sum(credits), 0 if no credits."""
            return (group['gp'] * group['credits']).sum() / group['credits'].sum() if group['credits'].sum() > 0 else 0
        sem_data = df.groupby(['student_id', 'semester']).apply(
            lambda x: pd.Series({
                'avg_marks': x['marks'].mean(),
                'gpa': weighted_average(x),
                'total_credits': x['credits'].sum(),
                'courses': len(x),
                'retakes': x['is_retake'].sum(),
                'prog_ratio': (x['course_type'] == 'prog').mean()
            })
        ).reset_index()
        
        # Add Cumulative GPA and Change
        sem_data = sem_data.sort_values(['student_id', 'semester'])
        # Running (expanding) mean of GPA within each student.
        sem_data['cum_gpa'] = sem_data.groupby('student_id')['gpa'].expanding().mean().reset_index(level=0, drop=True)
        # First semester of a student has no previous GPA, so the change is 0.
        sem_data['gpa_change'] = sem_data.groupby('student_id')['gpa'].diff().fillna(0)
        
        return sem_data
