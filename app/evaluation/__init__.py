"""Evaluation harness pieces: gold-set loading, rubric scoring, metrics and failure triage.

Kept separate from scripts/run_eval.py so the rubric itself is unit-tested: a scoring bug
would silently distort every number in the evaluation report.
"""
