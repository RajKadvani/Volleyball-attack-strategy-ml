"""
Volleyball Attack Strategy Simulator & Tactical Rule Explorer
Interactive Streamlit Application
CMPE 257 - Machine Learning
Author: Raj Dharmendra Kadvani (Student ID: 018283798)
"""

import streamlit as st
import numpy as np

st.set_page_config(
    page_title="Volleyball Attack Strategy Simulator",
    page_icon="🏐",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F3F4F6;
        border-radius: 8px;
        padding: 1rem;
        border-left: 5px solid #3B82F6;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🏐 Volleyball Attack Strategy Simulator & Tactical Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">CMPE 257 Machine Learning Final Project | Student: <b>Raj Dharmendra Kadvani (018283798)</b> | San Jose State University</div>', unsafe_allow_html=True)

# Layout: 2 Columns
col_input, col_output = st.columns([1, 1.3])

with col_input:
    st.subheader("📋 Offensive Possession Configuration")
    
    st.markdown("**1. First Contact (Pass / Dig)**")
    pass_rating = st.select_slider(
        "Pass Rating (System Quality)",
        options=[1, 2, 3],
        value=3,
        format_func=lambda x: {1: "1 - Poor (Out of System)", 2: "2 - Medium", 3: "3 - Perfect (In-System)"}[x]
    )
    
    rally_round = st.selectbox(
        "Rally Phase",
        options=[1, 2, 3],
        format_func=lambda x: {1: "Round 1 (Serve Reception Attack)", 2: "Round 2 (First Transition Counter-Attack)", 3: "Round 3+ (Scramble / Extended Rally)"}[x]
    )
    
    st.markdown("**2. Second Contact (Set Selection)**")
    col_set1, col_set2 = st.columns(2)
    with col_set1:
        set_type = st.selectbox(
            "Set Type",
            options=["Quick", "Outside", "Slide", "Pipe", "High_Ball", "Opposite"],
            index=0
        )
    with col_set2:
        set_zone = st.selectbox(
            "Set Net Zone",
            options=["Zone_3 (Middle)", "Zone_4 (Left / Outside)", "Zone_2 (Right / Opposite)"],
            index=0
        )
        
    st.markdown("**3. Third Contact (Attack Execution)**")
    col_att1, col_att2 = st.columns(2)
    with col_att1:
        attack_type = st.selectbox(
            "Attack Stroke Type",
            options=["Hard_Spike", "Tip", "Roll_Shot", "Tool_Block", "Off_Speed"],
            index=0
        )
    with col_att2:
        attack_zone = st.selectbox(
            "Attack Court Zone",
            options=["Zone_4 (Front Left)", "Zone_3 (Front Middle)", "Zone_2 (Front Right)", "Zone_6 (Back Middle / Pipe)"],
            index=1
        )
        
    st.markdown("**4. Opponent Defensive Setup**")
    col_def1, col_def2 = st.columns(2)
    with col_def1:
        num_blockers = st.radio("Opposing Blockers Contesting", options=[0, 1, 2, 3], index=1, horizontal=True)
    with col_def2:
        block_touch = st.checkbox("Block Deflection / Touch Occurred", value=False)

# Predictive Model Scoring Function (manual illustrative logit weights)
def estimate_attack_probability(p_rating, s_type, s_zone, a_type, a_zone, n_block, b_touch, r_round):
    logit = 0.0
    logit += 0.55 * (p_rating - 2.0)
    logit -= 0.72 * (n_block - 1.5)
    
    if s_type in ["Quick", "Slide"] and n_block <= 1:
        logit += 0.85
    elif s_type == "High_Ball":
        logit -= 0.50
        
    if "Zone_3" in s_zone and s_type == "Quick":
        logit += 0.10
    if "Zone_6" in a_zone:
        logit -= 0.08  # back-row pipe attacks face longer flight time
    elif "Zone_2" in a_zone and s_type == "Slide":
        logit += 0.08
        
    if a_type == "Hard_Spike" and n_block <= 1:
        logit += 0.65
    elif a_type == "Hard_Spike" and n_block >= 3:
        logit -= 0.55
    elif a_type == "Tool_Block" and n_block >= 2:
        logit += 0.40
    elif a_type == "Tip" and n_block >= 2:
        logit += 0.25
        
    if b_touch and a_type != "Tool_Block":
        logit -= 0.40
        
    if r_round > 1:
        logit -= 0.15 # transition balls have slightly lower kill rates
        
    prob = 1.0 / (1.0 + np.exp(-logit))
    return float(np.clip(prob, 0.05, 0.95))

win_prob = estimate_attack_probability(pass_rating, set_type, set_zone, attack_type, attack_zone, num_blockers, block_touch, rally_round)

with col_output:
    st.subheader("🎯 Tactical Estimate Based on Verified Dataset Patterns")
    st.caption("Illustrative tactical simulator using manual logit weights aligned with observed dataset patterns (not a saved production model artifact).")
    
    # Probability metric
    prob_pct = win_prob * 100
    if prob_pct >= 65:
        badge_color = "#10B981"
        verdict = "🔥 High-Advantage Scoring Opportunity (Kill Expected)"
    elif prob_pct >= 48:
        badge_color = "#F59E0B"
        verdict = "⚖️ Balanced Contest (Contested Possession)"
    else:
        badge_color = "#EF4444"
        verdict = "⚠️ High-Risk Attack (Defensive Advantage / Re-dig Likely)"
        
    st.markdown(f"""
    <div style="background-color: {badge_color}15; border-left: 6px solid {badge_color}; padding: 1.2rem; border-radius: 8px;">
        <h4 style="margin: 0; color: #1F2937;">Estimated Attack Win Probability:</h4>
        <h1 style="margin: 0.2rem 0; color: {badge_color}; font-size: 3rem;">{prob_pct:.1f}%</h1>
        <p style="margin: 0; font-weight: 600; color: #374151;">{verdict}</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.progress(win_prob)
    
    st.markdown("### 💡 Tactical Coaching Recommendations")
    insights = []
    if pass_rating == 3 and num_blockers <= 1:
        insights.append("✅ **Ideal Offensive Execution**: Perfect in-system pass combined with single or split block provides optimal finishing conditions.")
    if num_blockers >= 3 and attack_type == "Hard_Spike":
        insights.append("⚠️ **Tactical Warning**: Hard spikes directly into a formed 3-player block result in high block-stuff frequency. Recommend tooling off hands or off-speed tipping.")
    if set_type in ["Quick", "Slide"]:
        insights.append("⚡ **Tempo Edge**: Middle quick/slide attacks reduce opponent middle blocker reaction window by ~0.35s.")
    if pass_rating == 1:
        insights.append("🛡️ **Out-of-System Management**: Setter forced to deliver high outside ball; prioritize court depth over brute power.")
        
    for ins in insights:
        st.write(ins)
        
    st.markdown("---")
    st.markdown("### 📊 Verified Model Performance Comparison (5-Fold GroupKFold CV)")
    
    perf_data = {
        "Model / Enhancement": [
            "Majority-Class Baseline (Always 0)",
            "Logistic Regression (Base, 31 feat.)",
            "Decision Tree (CART, depth=4)",
            "Random Forest (100 Trees)",
            "XGBoost (Default)",
            "+ Interactions: Logistic Reg. (37 feat.)",
            "+ Tuned Random Forest",
            "+ Tuned XGBoost",
            "+ Soft-Voting Ensemble",
            "+ Stacking Classifier (τ=0.50)",
            "+ Calibrated Stacking (τ=0.448)"
        ],
        "Accuracy": ["54.1%", "72.1%", "70.6%", "71.9%", "71.3%", "72.5%", "72.1%", "69.6%", "71.6%", "72.1%", "72.5%"],
        "Precision": ["0.0%", "71.4%", "71.8%", "72.6%", "73.4%", "71.6%", "73.4%", "70.4%", "74.4%", "74.6%", "71.8%"],
        "Recall": ["0.0%", "65.4%", "60.1%", "62.6%", "58.8%", "66.3%", "61.6%", "58.7%", "58.2%", "59.5%", "66.0%"],
        "F1-Score": ["0.0%", "68.3%", "65.1%", "67.1%", "65.2%", "68.8%", "66.9%", "63.9%", "65.2%", "66.1%", "68.8%"],
        "ROC-AUC": ["0.500", "0.786", "0.764", "0.780", "0.770", "0.783", "0.778", "0.763", "0.779", "0.782", "0.778"]
    }
    st.dataframe(perf_data, width="stretch")

st.markdown("---")
st.markdown("### 🔍 Discovered Strategy Rules on the Synthetic VREN-Schema Benchmark")

rules_table = [
    {
        "Rule ID": "STRAT-01",
        "Tactical Condition": "Pass Rating = 3 (In-System) AND Quick/Slide Set AND Opposing Blockers ≤ 1",
        "Kill Precision": "93.0%",
        "Dataset Support": "13.2%",
        "Coaching Takeaway": "Primary scoring play. Isolates opposing middle blocker into a 1-on-1 mismatch."
    },
    {
        "Rule ID": "STRAT-02",
        "Tactical Condition": "Opposing Blockers = 3 AND Attack Type = Tool_Block (vs. Hard_Spike 10.5%)",
        "Kill Precision": "29.8%",
        "Dataset Support": "3.5%",
        "Coaching Takeaway": "Nearly 3x higher scoring rate than hard-spiking into a formed triple block."
    },
    {
        "Rule ID": "STRAT-03",
        "Tactical Condition": "Pass Rating = 1 (Out-of-System) AND Set Type = High_Ball AND Blockers = 3",
        "Kill Precision": "10.0%",
        "Dataset Support": "4.9%",
        "Coaching Takeaway": "Lowest-yield offensive situation. Prioritize tip (22.9%) or reset rather than swinging hard."
    },
    {
        "Rule ID": "STRAT-04",
        "Tactical Condition": "Opposing Blockers ≥ 2 AND Attack Type = Tool_Block (Best Multi-Block Option)",
        "Kill Precision": "38.0%",
        "Dataset Support": "9.2%",
        "Coaching Takeaway": "Outperforms Hard_Spike (32.6%), Roll_Shot (35.3%), and Tip (34.8%) against 2+ blockers."
    }
]

st.table(rules_table)

st.caption(
    "Reference: Van Haaren et al., 'Analyzing Volleyball Match Data from the 2014 World Championships Using Machine Learning Techniques', "
    "ACM SIGKDD 2016. The included dataset is a synthetic benchmark structured after the VREN schema."
)
