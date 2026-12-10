"""Experiment runner, failure analysis, and reporting."""

from rag_eval.evaluation.failure_analysis import FailureCase, analyze_failures
from rag_eval.evaluation.report import render_markdown_report, save_comparison_report
from rag_eval.evaluation.runner import ExperimentRunner

__all__ = [
    "ExperimentRunner",
    "FailureCase",
    "analyze_failures",
    "render_markdown_report",
    "save_comparison_report",
]
