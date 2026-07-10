"""Loader hasil evaluasi (CSV) untuk halaman Dashboard Hasil Penelitian."""

import pandas as pd
import streamlit as st

from utils import config as cfg


@st.cache_data(show_spinner=False)
def _load_csv_safe(path):
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def load_test_comparison():
    return _load_csv_safe(cfg.TEST_COMPARISON_PATH)


def load_efficiency_comparison():
    return _load_csv_safe(cfg.EFFICIENCY_COMPARISON_PATH)


def load_final_summary():
    return _load_csv_safe(cfg.FINAL_SUMMARY_PATH)


def load_recommendation_table():
    return _load_csv_safe(cfg.RECOMMENDATION_TABLE_PATH)


def load_robustness_comparison():
    return _load_csv_safe(cfg.ROBUSTNESS_COMPARISON_PATH)


def load_robustness_breakdown():
    return _load_csv_safe(cfg.ROBUSTNESS_BREAKDOWN_PATH)


def list_confusion_matrix_figures():
    if not cfg.FIGURES_DIR.exists():
        return []
    return sorted(cfg.FIGURES_DIR.glob("*confusion_matrix*"))


def any_result_available():
    return any(
        df is not None
        for df in [
            load_test_comparison(),
            load_efficiency_comparison(),
            load_final_summary(),
            load_recommendation_table(),
        ]
    )
