"""
AutoML Studio — Centralized Premium Theme & Animation System

Provides inject_theme() to apply a unified animated dark theme across all pages.
Inspired by advisorscada.com — particles, scroll animations, glowing effects.
"""

import streamlit as st
import streamlit.components.v1 as components


def inject_theme():
    """Inject the complete premium CSS + JS animation system."""
    st.markdown(get_css(), unsafe_allow_html=True)
    components.html(get_js(), height=0, scrolling=False)


def get_css():
    return """
<style>
/* ============================================
   IMPORTS & RESET
   ============================================ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&display=swap');

* { font-family: 'Inter', sans-serif !important; }

/* ============================================
   ANIMATED BACKGROUND
   ============================================ */
.stApp {
    background: #080B14 !important;
    overflow-x: hidden;
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background:
        radial-gradient(ellipse 80% 50% at 20% 40%, rgba(102,126,234,0.08) 0%, transparent 70%),
        radial-gradient(ellipse 60% 40% at 80% 20%, rgba(118,75,162,0.06) 0%, transparent 70%),
        radial-gradient(ellipse 50% 60% at 50% 80%, rgba(0,212,170,0.04) 0%, transparent 70%);
    animation: bgMorph 20s ease-in-out infinite alternate;
    pointer-events: none;
    z-index: 0;
}

@keyframes bgMorph {
    0% { opacity: 0.6; filter: hue-rotate(0deg); }
    50% { opacity: 1; filter: hue-rotate(15deg); }
    100% { opacity: 0.7; filter: hue-rotate(-10deg); }
}

/* Floating Orbs */
.stApp::after {
    content: '';
    position: fixed;
    width: 300px; height: 300px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(102,126,234,0.12), transparent 70%);
    top: 10%; right: -5%;
    animation: floatOrb1 15s ease-in-out infinite;
    pointer-events: none;
    z-index: 0;
}

@keyframes floatOrb1 {
    0%, 100% { transform: translate(0, 0) scale(1); }
    33% { transform: translate(-40px, 60px) scale(1.1); }
    66% { transform: translate(20px, -30px) scale(0.9); }
}

/* ============================================
   SIDEBAR
   ============================================ */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1117 0%, #0A0E1A 50%, #080B14 100%) !important;
    border-right: 1px solid rgba(102,126,234,0.12) !important;
}

section[data-testid="stSidebar"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #667EEA, #764BA2, #00D4AA, #667EEA);
    background-size: 300% 100%;
    animation: gradientSlide 4s linear infinite;
}

@keyframes gradientSlide {
    0% { background-position: 0% 50%; }
    100% { background-position: 300% 50%; }
}

section[data-testid="stSidebar"] .stRadio label {
    padding: 8px 12px;
    border-radius: 8px;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}

section[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(102,126,234,0.12);
    transform: translateX(4px);
}

/* ============================================
   GLASS CARD (Enhanced)
   ============================================ */
.glass-card {
    background: rgba(13, 17, 30, 0.65);
    backdrop-filter: blur(24px);
    -webkit-backdrop-filter: blur(24px);
    border: 1px solid rgba(102,126,234,0.1);
    border-radius: 20px;
    padding: 28px;
    margin: 14px 0;
    box-shadow:
        0 8px 32px rgba(0,0,0,0.4),
        inset 0 1px 0 rgba(255,255,255,0.03);
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative;
    overflow: hidden;
    opacity: 0;
    transform: translateY(20px);
    animation: cardEntrance 0.6s cubic-bezier(0.4, 0, 0.2, 1) forwards;
}

.glass-card::before {
    content: '';
    position: absolute;
    top: 0; left: -100%;
    width: 100%; height: 100%;
    background: linear-gradient(90deg, transparent, rgba(102,126,234,0.03), transparent);
    transition: left 0.8s ease;
}

.glass-card:hover {
    transform: translateY(-4px);
    border-color: rgba(102,126,234,0.25);
    box-shadow:
        0 16px 48px rgba(102,126,234,0.12),
        0 8px 24px rgba(0,0,0,0.4),
        inset 0 1px 0 rgba(255,255,255,0.05);
}

.glass-card:hover::before {
    left: 100%;
}

@keyframes cardEntrance {
    to { opacity: 1; transform: translateY(0); }
}

/* ============================================
   METRIC CARDS (Animated)
   ============================================ */
.metric-card {
    background: linear-gradient(145deg, rgba(13,17,30,0.8), rgba(20,25,40,0.6));
    border: 1px solid rgba(102,126,234,0.12);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    position: relative;
    overflow: hidden;
    opacity: 0;
    animation: metricPop 0.5s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
}

.metric-card:nth-child(1) { animation-delay: 0.1s; }
.metric-card:nth-child(2) { animation-delay: 0.2s; }
.metric-card:nth-child(3) { animation-delay: 0.3s; }
.metric-card:nth-child(4) { animation-delay: 0.4s; }

@keyframes metricPop {
    to { opacity: 1; transform: scale(1); }
    from { opacity: 0; transform: scale(0.9); }
}

.metric-card::after {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: conic-gradient(from 0deg, transparent, rgba(102,126,234,0.06), transparent 30%);
    animation: cardRotate 8s linear infinite;
    z-index: -1;
}

@keyframes cardRotate {
    to { transform: rotate(360deg); }
}

.metric-card:hover {
    border-color: rgba(102,126,234,0.35);
    transform: translateY(-6px) scale(1.02);
    box-shadow: 0 12px 36px rgba(102,126,234,0.15);
}

.metric-value {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667EEA 0%, #764BA2 50%, #00D4AA 100%);
    background-size: 200% 200%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: shimmerText 3s ease-in-out infinite;
    margin: 8px 0;
    letter-spacing: -0.5px;
}

@keyframes shimmerText {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

.metric-label {
    font-size: 0.8rem;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 2px;
    font-weight: 600;
}

/* ============================================
   SECTION HEADERS (Glowing)
   ============================================ */
.section-header {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667EEA, #A78BFA, #764BA2);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 28px 0 12px 0;
    position: relative;
    display: inline-block;
    letter-spacing: -0.5px;
    opacity: 0;
    animation: headerSlide 0.7s cubic-bezier(0.4, 0, 0.2, 1) forwards;
}

.section-header::after {
    content: '';
    position: absolute;
    bottom: -6px; left: 0;
    width: 60px; height: 3px;
    background: linear-gradient(90deg, #667EEA, #764BA2);
    border-radius: 2px;
    animation: lineExpand 0.8s 0.5s cubic-bezier(0.4, 0, 0.2, 1) forwards;
    transform-origin: left;
    transform: scaleX(0);
}

@keyframes headerSlide {
    from { opacity: 0; transform: translateX(-20px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes lineExpand {
    to { transform: scaleX(1); }
}

.section-subtitle {
    color: #6B7280;
    font-size: 0.95rem;
    margin-bottom: 24px;
    opacity: 0;
    animation: fadeUp 0.6s 0.3s ease forwards;
}

/* ============================================
   HERO BANNER (Dramatic)
   ============================================ */
.hero-banner {
    background: linear-gradient(160deg, rgba(102,126,234,0.08), rgba(118,75,162,0.06), rgba(0,212,170,0.04));
    border: 1px solid rgba(102,126,234,0.15);
    border-radius: 24px;
    padding: 60px 40px;
    text-align: center;
    margin-bottom: 40px;
    position: relative;
    overflow: hidden;
}

.hero-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background:
        radial-gradient(circle at 20% 50%, rgba(102,126,234,0.1) 0%, transparent 50%),
        radial-gradient(circle at 80% 50%, rgba(118,75,162,0.08) 0%, transparent 50%),
        radial-gradient(circle at 50% 100%, rgba(0,212,170,0.06) 0%, transparent 50%);
    animation: heroPulse 6s ease-in-out infinite;
}

@keyframes heroPulse {
    0%, 100% { opacity: 0.5; transform: scale(1); }
    50% { opacity: 1; transform: scale(1.02); }
}

.hero-banner::after {
    content: '';
    position: absolute;
    top: -2px; left: -2px; right: -2px; bottom: -2px;
    border-radius: 25px;
    background: linear-gradient(45deg, #667EEA, #764BA2, #00D4AA, #667EEA);
    background-size: 400% 400%;
    animation: borderGlow 6s ease infinite;
    z-index: -1;
    opacity: 0.3;
}

@keyframes borderGlow {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

.hero-title {
    font-size: 3.5rem;
    font-weight: 900;
    background: linear-gradient(135deg, #667EEA 0%, #A78BFA 25%, #764BA2 50%, #00D4AA 75%, #667EEA 100%);
    background-size: 300% 300%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    animation: heroShimmer 4s ease-in-out infinite;
    margin-bottom: 16px;
    position: relative;
    z-index: 1;
    letter-spacing: -1px;
}

@keyframes heroShimmer {
    0%, 100% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
}

.hero-subtitle {
    font-size: 1.15rem;
    color: #9CA3AF;
    position: relative;
    z-index: 1;
    line-height: 1.7;
    max-width: 600px;
    margin: 0 auto;
}

/* ============================================
   BADGES
   ============================================ */
.badge {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    transition: all 0.3s ease;
}

.badge-success {
    background: rgba(0,212,170,0.12);
    color: #00D4AA;
    border: 1px solid rgba(0,212,170,0.25);
    box-shadow: 0 0 12px rgba(0,212,170,0.08);
}

.badge-warning {
    background: rgba(255,183,77,0.12);
    color: #FFB74D;
    border: 1px solid rgba(255,183,77,0.25);
}

.badge-info {
    background: rgba(66,165,245,0.12);
    color: #42A5F5;
    border: 1px solid rgba(66,165,245,0.25);
}

/* ============================================
   BUTTONS (Ripple + Glow)
   ============================================ */
.stButton > button {
    background: linear-gradient(135deg, #667EEA 0%, #764BA2 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 12px 28px !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.3px !important;
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 20px rgba(102,126,234,0.3) !important;
    position: relative;
    overflow: hidden;
}

.stButton > button:hover {
    transform: translateY(-3px) !important;
    box-shadow: 0 8px 30px rgba(102,126,234,0.45) !important;
}

.stButton > button:active {
    transform: translateY(-1px) !important;
}

/* ============================================
   PIPELINE STEPS (Animated Timeline)
   ============================================ */
.pipeline-step {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 14px 18px;
    background: rgba(13,17,30,0.5);
    border-radius: 12px;
    margin: 8px 0;
    border-left: 3px solid rgba(102,126,234,0.3);
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    opacity: 0;
    animation: stepSlide 0.5s ease forwards;
    position: relative;
}

.pipeline-step:nth-child(1) { animation-delay: 0.1s; }
.pipeline-step:nth-child(2) { animation-delay: 0.2s; }
.pipeline-step:nth-child(3) { animation-delay: 0.3s; }
.pipeline-step:nth-child(4) { animation-delay: 0.4s; }
.pipeline-step:nth-child(5) { animation-delay: 0.5s; }

@keyframes stepSlide {
    from { opacity: 0; transform: translateX(-15px); }
    to { opacity: 1; transform: translateX(0); }
}

.pipeline-step:hover {
    background: rgba(102,126,234,0.08);
    border-left-color: #667EEA;
    transform: translateX(6px);
}

.pipeline-step.active {
    border-left-color: #00D4AA;
    background: rgba(0,212,170,0.06);
}

.pipeline-step.completed {
    border-left-color: #00D4AA;
}

/* ============================================
   TABS (Sleek)
   ============================================ */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(13,17,30,0.4);
    border-radius: 12px;
    padding: 4px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 10px 24px;
    background: transparent;
    border: 1px solid transparent;
    transition: all 0.3s ease;
    font-weight: 500;
}

.stTabs [data-baseweb="tab"]:hover {
    background: rgba(102,126,234,0.08);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.15)) !important;
    border-color: rgba(102,126,234,0.3) !important;
    box-shadow: 0 0 16px rgba(102,126,234,0.1);
}

/* ============================================
   PROGRESS BAR (Glowing Trail)
   ============================================ */
.stProgress > div > div {
    background: linear-gradient(90deg, #667EEA, #764BA2, #00D4AA) !important;
    background-size: 200% 100%;
    animation: progressGlow 2s linear infinite;
    box-shadow: 0 0 12px rgba(102,126,234,0.4);
    border-radius: 8px;
}

@keyframes progressGlow {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}

/* ============================================
   FILE UPLOADER
   ============================================ */
.stFileUploader {
    border: 2px dashed rgba(102,126,234,0.25) !important;
    border-radius: 16px !important;
    padding: 24px !important;
    transition: all 0.4s ease;
    animation: uploadPulse 3s ease-in-out infinite;
}

@keyframes uploadPulse {
    0%, 100% { border-color: rgba(102,126,234,0.2); }
    50% { border-color: rgba(102,126,234,0.45); }
}

.stFileUploader:hover {
    border-color: rgba(102,126,234,0.5) !important;
    background: rgba(102,126,234,0.03);
}

/* ============================================
   INPUTS (Focus Glow)
   ============================================ */
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input,
.stTextArea textarea {
    border-radius: 10px !important;
    border-color: rgba(102,126,234,0.2) !important;
    transition: all 0.3s ease !important;
    background: rgba(13,17,30,0.6) !important;
}

.stNumberInput > div > div > input:focus,
.stTextInput > div > div > input:focus,
.stTextArea textarea:focus {
    border-color: rgba(102,126,234,0.5) !important;
    box-shadow: 0 0 16px rgba(102,126,234,0.15) !important;
}

/* ============================================
   DATAFRAMES
   ============================================ */
.stDataFrame {
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

/* ============================================
   EXPANDER
   ============================================ */
.streamlit-expanderHeader {
    background: rgba(13,17,30,0.5) !important;
    border-radius: 10px !important;
    transition: all 0.3s ease;
}

.streamlit-expanderHeader:hover {
    background: rgba(102,126,234,0.08) !important;
}

/* ============================================
   DIVIDERS
   ============================================ */
hr {
    border-color: rgba(102,126,234,0.1) !important;
    margin: 28px 0 !important;
}

/* ============================================
   ALERTS (Premium Dark Theme)
   ============================================ */
.stAlert > div {
    border-radius: 14px !important;
    backdrop-filter: blur(12px);
    border-left-width: 4px !important;
    padding: 16px 20px !important;
    animation: fadeUp 0.4s ease forwards;
}

/* Success alert */
div[data-testid="stAlert"][data-baseweb] div[role="alert"]:has(> div > svg[data-testid="stIconSuccess"]),
.element-container:has(.stSuccess) .stSuccess {
    background: rgba(0,212,170,0.06) !important;
    border-color: rgba(0,212,170,0.4) !important;
    color: #B0E0D6 !important;
}

/* Info alert */
.element-container:has(.stInfo) .stInfo {
    background: rgba(102,126,234,0.06) !important;
    border-color: rgba(102,126,234,0.4) !important;
    color: #B0BEE8 !important;
}

/* Warning alert */
.element-container:has(.stWarning) .stWarning {
    background: rgba(255,183,77,0.06) !important;
    border-color: rgba(255,183,77,0.4) !important;
    color: #F0D8B0 !important;
}

/* Error alert */
.element-container:has(.stError) .stError {
    background: rgba(239,83,80,0.06) !important;
    border-color: rgba(239,83,80,0.4) !important;
    color: #F0B8B6 !important;
}

/* ============================================
   DOWNLOAD BUTTON
   ============================================ */
.stDownloadButton > button {
    background: linear-gradient(135deg, rgba(0,212,170,0.15), rgba(0,212,170,0.08)) !important;
    border: 1px solid rgba(0,212,170,0.3) !important;
    color: #00D4AA !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}

.stDownloadButton > button:hover {
    background: linear-gradient(135deg, rgba(0,212,170,0.25), rgba(0,212,170,0.15)) !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(0,212,170,0.2) !important;
}

/* ============================================
   CODE BLOCKS
   ============================================ */
.stCodeBlock, pre, code {
    border-radius: 12px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

pre {
    background: rgba(8,11,20,0.8) !important;
    border: 1px solid rgba(102,126,234,0.15) !important;
}

/* ============================================
   CHECKBOX & RADIO
   ============================================ */
.stCheckbox label, .stRadio label {
    transition: all 0.2s ease;
}

.stCheckbox label:hover, .stRadio label:hover {
    color: #C4B5FD !important;
}

/* ============================================
   SLIDER
   ============================================ */
div[data-baseweb="slider"] div[role="slider"] {
    background: linear-gradient(135deg, #667EEA, #764BA2) !important;
    border: 2px solid rgba(255,255,255,0.2) !important;
    box-shadow: 0 0 12px rgba(102,126,234,0.4);
}

div[data-baseweb="slider"] div[data-testid="stTickBar"] > div {
    background: linear-gradient(90deg, #667EEA, #764BA2) !important;
}

/* ============================================
   SPINNER (Loading)
   ============================================ */
.stSpinner > div {
    border-top-color: #667EEA !important;
}

/* ============================================
   TOAST / NOTIFICATION
   ============================================ */
div[data-testid="stToast"] {
    background: rgba(13,17,30,0.95) !important;
    border: 1px solid rgba(102,126,234,0.2) !important;
    border-radius: 12px !important;
    backdrop-filter: blur(20px);
}

/* ============================================
   PREDICTION RESULT (Dramatic Reveal)
   ============================================ */
.prediction-result {
    background: linear-gradient(160deg, rgba(0,212,170,0.1), rgba(0,212,170,0.02));
    border: 2px solid rgba(0,212,170,0.3);
    border-radius: 20px;
    padding: 36px;
    text-align: center;
    margin: 24px 0;
    position: relative;
    overflow: hidden;
    animation: resultReveal 0.8s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
}

@keyframes resultReveal {
    from { opacity: 0; transform: scale(0.8); }
    to { opacity: 1; transform: scale(1); }
}

.prediction-result::before {
    content: '';
    position: absolute;
    top: -50%; left: -50%;
    width: 200%; height: 200%;
    background: radial-gradient(circle, rgba(0,212,170,0.06), transparent 60%);
    animation: resultPulse 3s ease-in-out infinite;
}

@keyframes resultPulse {
    0%, 100% { transform: scale(1); opacity: 0.5; }
    50% { transform: scale(1.1); opacity: 1; }
}

.prediction-value {
    font-size: 3.5rem;
    font-weight: 900;
    color: #00D4AA;
    margin: 12px 0;
    text-shadow: 0 0 30px rgba(0,212,170,0.3);
    letter-spacing: -1px;
}

/* ============================================
   SQL BOX
   ============================================ */
.sql-box {
    background: rgba(13,17,30,0.9);
    border: 1px solid rgba(102,126,234,0.2);
    border-radius: 12px;
    padding: 18px;
    font-family: 'JetBrains Mono', monospace !important;
}

/* ============================================
   EXPANDER (Enhanced)
   ============================================ */
details[data-testid="stExpander"] {
    background: rgba(13,17,30,0.4) !important;
    border: 1px solid rgba(102,126,234,0.1) !important;
    border-radius: 14px !important;
    overflow: hidden;
    transition: all 0.3s ease;
}

details[data-testid="stExpander"]:hover {
    border-color: rgba(102,126,234,0.25) !important;
}

details[data-testid="stExpander"] summary {
    padding: 14px 18px !important;
    font-weight: 600;
}

/* ============================================
   EMPTY STATE CARD
   ============================================ */
.empty-state {
    text-align: center;
    padding: 60px 20px;
    background: rgba(13,17,30,0.4);
    border: 1px dashed rgba(102,126,234,0.2);
    border-radius: 20px;
    margin: 20px 0;
}

.empty-state-icon {
    font-size: 4rem;
    margin-bottom: 16px;
    filter: drop-shadow(0 0 20px rgba(102,126,234,0.3));
    animation: floatIcon 3s ease-in-out infinite;
}

@keyframes floatIcon {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-8px); }
}

/* ============================================
   SCROLLBAR
   ============================================ */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}

::-webkit-scrollbar-track {
    background: rgba(13,17,30,0.5);
}

::-webkit-scrollbar-thumb {
    background: linear-gradient(180deg, #667EEA, #764BA2);
    border-radius: 3px;
}

::-webkit-scrollbar-thumb:hover {
    background: linear-gradient(180deg, #7B93F0, #8B5CB8);
}

/* ============================================
   UTILITY ANIMATIONS
   ============================================ */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(15px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

.fade-in { animation: fadeUp 0.6s ease forwards; }

.stagger-1 { animation-delay: 0.1s; }
.stagger-2 { animation-delay: 0.2s; }
.stagger-3 { animation-delay: 0.3s; }
.stagger-4 { animation-delay: 0.4s; }
.stagger-5 { animation-delay: 0.5s; }

/* ============================================
   MULTISELECT TAGS
   ============================================ */
span[data-baseweb="tag"] {
    background: linear-gradient(135deg, rgba(102,126,234,0.2), rgba(118,75,162,0.15)) !important;
    border: 1px solid rgba(102,126,234,0.3) !important;
    border-radius: 8px !important;
}

/* ============================================
   HIDE DEFAULTS
   ============================================ */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
</style>
"""


def get_js():
    """Inject JS for particle background and scroll animations."""
    return """
<script>
(function() {
    // Only inject once
    if (window.__automl_theme_injected) return;
    window.__automl_theme_injected = true;

    // === PARTICLE SYSTEM ===
    function createParticles() {
        const container = window.parent.document.querySelector('.stApp');
        if (!container || container.querySelector('.particle-canvas')) return;

        const canvas = document.createElement('canvas');
        canvas.className = 'particle-canvas';
        canvas.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:0;opacity:0.4;';
        container.insertBefore(canvas, container.firstChild);

        const ctx = canvas.getContext('2d');
        let particles = [];
        const PARTICLE_COUNT = 35;

        function resize() {
            canvas.width = window.parent.innerWidth;
            canvas.height = window.parent.innerHeight;
        }
        resize();
        window.parent.addEventListener('resize', resize);

        class Particle {
            constructor() { this.reset(); }
            reset() {
                this.x = Math.random() * canvas.width;
                this.y = Math.random() * canvas.height;
                this.vx = (Math.random() - 0.5) * 0.3;
                this.vy = (Math.random() - 0.5) * 0.3;
                this.radius = Math.random() * 2 + 0.5;
                this.opacity = Math.random() * 0.5 + 0.1;
                this.color = ['102,126,234', '118,75,162', '0,212,170'][Math.floor(Math.random() * 3)];
            }
            update() {
                this.x += this.vx;
                this.y += this.vy;
                if (this.x < 0 || this.x > canvas.width) this.vx *= -1;
                if (this.y < 0 || this.y > canvas.height) this.vy *= -1;
            }
            draw() {
                ctx.beginPath();
                ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
                ctx.fillStyle = `rgba(${this.color},${this.opacity})`;
                ctx.fill();
            }
        }

        for (let i = 0; i < PARTICLE_COUNT; i++) particles.push(new Particle());

        function drawLines() {
            for (let i = 0; i < particles.length; i++) {
                for (let j = i + 1; j < particles.length; j++) {
                    const dx = particles[i].x - particles[j].x;
                    const dy = particles[i].y - particles[j].y;
                    const dist = Math.sqrt(dx * dx + dy * dy);
                    if (dist < 150) {
                        ctx.beginPath();
                        ctx.moveTo(particles[i].x, particles[i].y);
                        ctx.lineTo(particles[j].x, particles[j].y);
                        ctx.strokeStyle = `rgba(102,126,234,${0.06 * (1 - dist / 150)})`;
                        ctx.lineWidth = 0.5;
                        ctx.stroke();
                    }
                }
            }
        }

        function animate() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            particles.forEach(p => { p.update(); p.draw(); });
            drawLines();
            requestAnimationFrame(animate);
        }
        animate();
    }

    // Run after slight delay to ensure DOM is ready
    setTimeout(createParticles, 500);
})();
</script>
"""
