"""CSS kustom untuk tampilan modern (tema putih / biru / abu-abu)."""

import streamlit as st

PRIMARY = "#1E5FBF"
PRIMARY_DARK = "#123E7F"
SURFACE = "#F3F5F8"
BORDER = "#E2E6EC"
TEXT_MUTED = "#5B6572"


def inject_global_css():
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #FFFFFF;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {SURFACE};
            border-right: 1px solid {BORDER};
        }}
        h1, h2, h3 {{
            color: #16223A;
            letter-spacing: -0.01em;
        }}
        div[data-testid="stMetric"] {{
            background-color: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 14px 16px;
        }}
        .ppkm-hero {{
            background: linear-gradient(135deg, {PRIMARY_DARK} 0%, {PRIMARY} 100%);
            color: #FFFFFF;
            border-radius: 16px;
            padding: 36px 40px;
            margin-bottom: 24px;
        }}
        .ppkm-hero h1 {{
            color: #FFFFFF;
            margin-bottom: 4px;
            font-size: 1.9rem;
        }}
        .ppkm-hero p {{
            color: #DCE6FA;
            margin: 0;
            font-size: 1.02rem;
        }}
        .ppkm-card {{
            background-color: {SURFACE};
            border: 1px solid {BORDER};
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 12px;
        }}
        .ppkm-card h4 {{
            margin-top: 0;
            margin-bottom: 6px;
            color: {PRIMARY_DARK};
        }}
        .ppkm-badge {{
            display: inline-block;
            padding: 3px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 6px;
        }}
        .badge-positif {{ background-color: #E4F5E9; color: #1E8E3E; }}
        .badge-netral  {{ background-color: #EDEFF2; color: #5B6572; }}
        .badge-negatif {{ background-color: #FBE6E4; color: #D93025; }}
        .ppkm-pipeline-step {{
            border-left: 3px solid {PRIMARY};
            padding: 6px 0 6px 16px;
            margin-bottom: 6px;
        }}
        .ppkm-pipeline-step .step-title {{
            font-weight: 600;
            color: {PRIMARY_DARK};
        }}
        .ppkm-pipeline-step .step-value {{
            font-family: "Source Code Pro", monospace;
            font-size: 0.85rem;
            color: #16223A;
            word-break: break-word;
        }}
        .ppkm-footer-note {{
            color: {TEXT_MUTED};
            font-size: 0.82rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def label_badge_html(label):
    css_class = {
        "Positif": "badge-positif",
        "Netral": "badge-netral",
        "Negatif": "badge-negatif",
    }.get(label, "badge-netral")
    return f'<span class="ppkm-badge {css_class}">{label}</span>'
