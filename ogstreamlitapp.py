"""
Streamlit Dashboard for Causal Decision System

This is the DEPLOYMENT ARTIFACT - an internal tool for decision-makers to:
1. Run causal inference analysis
2. Compare treatment policies
3. Generate treatment decisions
4. Export decision tables

This is NOT a real-time API - it's a batch decision-support system.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.data_generator import generate_data, BusinessConfig as DataConfig
from models.causal_inference import CausalInferencePipeline
from models.decision_optimizer import (
    DecisionOptimizer, BusinessConfig, create_policy_summary
)
from evaluation.diagnostics import CausalDiagnostics

# Page config
st.set_page_config(
    page_title="Causal Decision System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-top: 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #ffc107;
    }
    .success-box {
        background-color: #d4edda;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #28a745;
    }
</style>
""", unsafe_allow_html=True)


def load_data():
    """Load or generate data"""
    if 'train_df' not in st.session_state:
        with st.spinner("Generating synthetic subscription data..."):
            train_df, test_df = generate_data(n_samples=50000, random_seed=42)
            st.session_state.train_df = train_df
            st.session_state.test_df = test_df
    
    return st.session_state.train_df, st.session_state.test_df


def fit_causal_models(train_df, feature_cols):
    """Fit causal inference models"""
    if 'pipeline' not in st.session_state:
        with st.spinner("Fitting causal inference models... (this may take a minute)"):
            pipeline = CausalInferencePipeline()
            pipeline.fit(train_df, feature_cols)
            st.session_state.pipeline = pipeline
    
    return st.session_state.pipeline


def main():
    # Header
    st.markdown('<p class="main-header">🎯 Causal Decision System</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Subscription Retention Optimization via Targeted Discounts</p>', 
                unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar - Configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Business parameters
    st.sidebar.subheader("Business Parameters")
    revenue_per_user = st.sidebar.number_input(
        "Revenue per retained user ($)",
        min_value=10.0, max_value=200.0, value=50.0, step=5.0
    )
    discount_cost = st.sidebar.number_input(
        "Discount cost per user ($)",
        min_value=1.0, max_value=50.0, value=10.0, step=1.0
    )
    max_treatment_rate = st.sidebar.slider(
        "Max treatment rate",
        min_value=0.05, max_value=0.50, value=0.30, step=0.05
    )
    
    config = BusinessConfig(
        revenue_per_retained_user=revenue_per_user,
        discount_cost=discount_cost,
        max_treatment_rate=max_treatment_rate
    )
    
    # Load data
    train_df, test_df = load_data()
    
    # Feature columns
    feature_cols = [
        'engagement_score', 'tenure_months', 'usage_last_30d',
        'support_tickets', 'payment_failures', 'churn_risk_score'
    ]
    
    # Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Overview",
        "🔬 Causal Analysis", 
        "🎯 Policy Optimization",
        "📋 Decision Table",
        "✅ Diagnostics"
    ])
    
    # ========================================
    # TAB 1: OVERVIEW
    # ========================================
    with tab1:
        st.header("System Overview")
        
        st.markdown("""
        ### What is this system?
        
        This is an **offline decision-support system** for optimizing subscription retention 
        through targeted discount offers. It uses **causal inference** to estimate which users 
        will benefit most from discounts, then converts those estimates into an optimal 
        treatment policy under business constraints.
        
        ### How it works:
        
        1. **Causal Inference**: Estimate treatment effects while controlling for selection bias
        2. **Heterogeneity Estimation**: Identify which user segments respond best to discounts
        3. **Policy Optimization**: Maximize expected value under budget constraints
        4. **Deployment**: Generate actionable decision table for business teams
        
        ### Why causal inference?
        
        - ❌ **Prediction alone is insufficient**: Predicting churn ≠ knowing what interventions work
        - ✅ **Causal inference answers**: "What happens if we intervene?"
        - ✅ **Counterfactual reasoning**: Compare Y(treat) vs Y(no treat) for same user
        - ✅ **Heterogeneity**: Effect varies by user - we need personalized decisions
        """)
        
        # Data summary
        st.subheader("📊 Data Summary")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Training Users", f"{len(train_df):,}")
        with col2:
            st.metric("Test Users", f"{len(test_df):,}")
        with col3:
            st.metric("Treatment Rate", f"{train_df['treatment'].mean():.1%}")
        with col4:
            st.metric("Base Retention", f"{train_df['retention'].mean():.1%}")
        
        # Show selection bias
        st.subheader("⚠️ Selection Bias in Data")
        st.markdown("""
        **Key Challenge**: Treatment is NOT randomly assigned! Higher-risk users 
        are more likely to receive discounts (observational data).
        """)
        
        treated = train_df[train_df['treatment'] == 1]
        control = train_df[train_df['treatment'] == 0]
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                "Churn Risk - Treated", 
                f"{treated['churn_risk_score'].mean():.3f}",
                delta=f"+{(treated['churn_risk_score'].mean() - control['churn_risk_score'].mean()):.3f}",
                delta_color="inverse"
            )
        with col2:
            st.metric(
                "Churn Risk - Control",
                f"{control['churn_risk_score'].mean():.3f}"
            )
        
        st.markdown("""
        👆 **This is why we need causal inference!** Naive comparison would be biased.
        """)
    
    # ========================================
    # TAB 2: CAUSAL ANALYSIS
    # ========================================
    with tab2:
        st.header("Causal Inference Results")
        
        # Fit models
        if st.button("🚀 Run Causal Analysis", type="primary"):
            pipeline = fit_causal_models(train_df, feature_cols)
            
            # Estimate effects on test set
            with st.spinner("Estimating treatment effects..."):
                results = pipeline.estimate_effects(test_df)
                st.session_state.causal_results = results
        
        if 'causal_results' in st.session_state:
            results = st.session_state.causal_results
            
            # ATE Results
            st.subheader("📈 Average Treatment Effect (ATE)")
            
            ate = results['ate']
            true_ate = test_df['true_cate'].mean()
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Estimated ATE",
                    f"{ate['ate']:.3f}",
                    help="Expected percentage point increase in retention from discount"
                )
            with col2:
                st.metric(
                    "95% CI",
                    f"[{ate['ci_lower']:.3f}, {ate['ci_upper']:.3f}]"
                )
            with col3:
                st.metric(
                    "True ATE",
                    f"{true_ate:.3f}",
                    delta=f"Error: {abs(ate['ate'] - true_ate):.4f}"
                )
            
            # Interpretation
            coverage = ate['ci_lower'] <= true_ate <= ate['ci_upper']
            if coverage:
                st.markdown("""
                <div class="success-box">
                ✅ <b>Confidence interval contains true effect</b> - our estimation is working correctly!
                </div>
                """, unsafe_allow_html=True)
            
            # CATE Distribution
            st.subheader("📊 Treatment Effect Heterogeneity (CATE)")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(results['cate_predictions'], bins=50, alpha=0.6, label='Estimated CATE', color='blue')
                ax.hist(test_df['true_cate'], bins=50, alpha=0.6, label='True CATE', color='red')
                ax.axvline(results['cate_predictions'].mean(), color='blue', 
                          linestyle='--', label=f'Estimated Mean: {results["cate_predictions"].mean():.3f}')
                ax.axvline(true_ate, color='red', linestyle='--', 
                          label=f'True Mean: {true_ate:.3f}')
                ax.set_xlabel('Treatment Effect (CATE)')
                ax.set_ylabel('Frequency')
                ax.set_title('Distribution of Heterogeneous Treatment Effects')
                ax.legend()
                st.pyplot(fig)
            
            with col2:
                st.markdown("**Key Insights:**")
                st.metric("CATE Range", 
                         f"[{results['cate_min']:.3f}, {results['cate_max']:.3f}]")
                st.metric("CATE Std Dev", f"{results['cate_std']:.3f}")
                st.markdown(f"""
                - **Heterogeneity**: {results['cate_max'] - results['cate_min']:.3f} spread
                - **Targeting opportunity**: Top users respond {results['cate_max']/results['cate_min']:.1f}x better
                """)
            
            # Correlation with ground truth
            correlation = np.corrcoef(
                results['cate_predictions'], 
                test_df['true_cate']
            )[0, 1]
            
            st.markdown(f"""
            **Validation**: Correlation with true CATE = {correlation:.3f} 
            (closer to 1.0 = better targeting)
            """)
            
        else:
            st.info("👆 Click 'Run Causal Analysis' to see results")
    
    # ========================================
    # TAB 3: POLICY OPTIMIZATION
    # ========================================
    with tab3:
        st.header("Treatment Policy Optimization")
        
        if 'causal_results' not in st.session_state:
            st.warning("⚠️ Please run causal analysis first (see 'Causal Analysis' tab)")
        else:
            results = st.session_state.causal_results
            
            st.markdown("""
            ### Objective
            Maximize **expected net value** = (incremental retention × revenue) - treatment cost
            
            ### Policies Evaluated
            We compare multiple treatment assignment strategies:
            """)
            
            if st.button("🎯 Optimize Policy", type="primary"):
                with st.spinner("Evaluating treatment policies..."):
                    optimizer = DecisionOptimizer(config)
                    
                    best_policy, comparison_df, policy_results = optimizer.optimize(
                        cate_estimates=results['cate_predictions'],
                        cate_std=results['cate_uncertainty'],
                        true_cate=test_df['true_cate'].values
                    )
                    
                    st.session_state.best_policy = best_policy
                    st.session_state.policy_comparison = comparison_df
                    st.session_state.policy_results = policy_results
                    st.session_state.optimizer = optimizer
            
            if 'policy_comparison' in st.session_state:
                st.subheader("📊 Policy Comparison")
                st.dataframe(
                    st.session_state.policy_comparison,
                    use_container_width=True,
                    hide_index=True
                )
                
                # Highlight best policy
                best_policy = st.session_state.best_policy
                st.markdown(f"""
                <div class="success-box">
                🏆 <b>Recommended Policy: {best_policy.name}</b>
                </div>
                """, unsafe_allow_html=True)
                
                # Visualize policy comparison
                st.subheader("💰 Expected Net Value by Policy")
                
                policy_results = st.session_state.policy_results
                policies = [r['policy_name'] for r in policy_results]
                values = [r['expected_net_value'] for r in policy_results]
                
                fig, ax = plt.subplots(figsize=(12, 6))
                colors = ['green' if p == best_policy.name else 'gray' for p in policies]
                ax.barh(policies, values, color=colors, alpha=0.7)
                ax.set_xlabel('Expected Net Value ($)')
                ax.set_title('Treatment Policy Performance')
                ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
                
                for i, (policy, value) in enumerate(zip(policies, values)):
                    ax.text(value, i, f' ${value:,.0f}', va='center')
                
                st.pyplot(fig)
                
            else:
                st.info("👆 Click 'Optimize Policy' to compare strategies")
    
    # ========================================
    # TAB 4: DECISION TABLE
    # ========================================
    with tab4:
        st.header("Decision Table for Deployment")
        
        if 'best_policy' not in st.session_state:
            st.warning("⚠️ Please optimize policy first (see 'Policy Optimization' tab)")
        else:
            results = st.session_state.causal_results
            optimizer = st.session_state.optimizer
            best_policy = st.session_state.best_policy
            
            st.markdown("""
            This table contains the **actionable treatment decisions** for deployment.
            
            - **Export to CSV** for CRM/email marketing tools
            - **Treat=1** means offer discount to this user
            - **Priority** determines rollout order if phasing treatment
            """)
            
            if st.button("📋 Generate Decision Table", type="primary"):
                with st.spinner("Generating decision table..."):
                    decision_table = optimizer.generate_decision_table(
                        user_df=test_df,
                        cate_estimates=results['cate_predictions'],
                        cate_std=results['cate_uncertainty'],
                        policy=best_policy
                    )
                    
                    st.session_state.decision_table = decision_table
            
            if 'decision_table' in st.session_state:
                decision_table = st.session_state.decision_table
                
                # Summary
                st.subheader("📊 Summary")
                summary = create_policy_summary(decision_table, config)
                st.text(summary)
                
                # Show table
                st.subheader("📋 Decision Table")
                
                # Filter options
                col1, col2 = st.columns(2)
                with col1:
                    filter_treat = st.selectbox(
                        "Filter by treatment",
                        ["All", "Treat", "Don't Treat"]
                    )
                with col2:
                    n_show = st.slider("Rows to display", 10, 100, 20)
                
                # Apply filter
                display_df = decision_table.copy()
                if filter_treat == "Treat":
                    display_df = display_df[display_df['treat'] == 1]
                elif filter_treat == "Don't Treat":
                    display_df = display_df[display_df['treat'] == 0]
                
                # Format for display
                display_df['treat'] = display_df['treat'].map({1: '✅ Treat', 0: '❌ No'})
                display_df['estimated_cate'] = display_df['estimated_cate'].apply(lambda x: f"{x:.4f}")
                display_df['expected_value'] = display_df['expected_value'].apply(lambda x: f"${x:.2f}")
                
                st.dataframe(
                    display_df.head(n_show),
                    use_container_width=True,
                    hide_index=True
                )
                
                # Download button
                st.download_button(
                    label="📥 Download Full Decision Table (CSV)",
                    data=decision_table.to_csv(index=False),
                    file_name="treatment_decisions.csv",
                    mime="text/csv"
                )
            else:
                st.info("👆 Click 'Generate Decision Table' to create deployment file")
    
    # ========================================
    # TAB 5: DIAGNOSTICS
    # ========================================
    with tab5:
        st.header("Causal Inference Diagnostics")
        
        if 'causal_results' not in st.session_state:
            st.warning("⚠️ Please run causal analysis first")
        else:
            results = st.session_state.causal_results
            
            st.markdown("""
            ### Why diagnostics matter
            
            Causal inference relies on **untestable assumptions**. We can't prove they hold,
            but we can check for red flags:
            
            1. **Overlap**: Do we have both treated and control units across the feature space?
            2. **Balance**: Are covariates balanced after adjustment?
            3. **Sensitivity**: How fragile are results to unmeasured confounding?
            """)
            
            if st.button("✅ Run Diagnostics", type="primary"):
                with st.spinner("Running diagnostic checks..."):
                    diagnostics = CausalDiagnostics()
                    
                    diag_results = diagnostics.run_all_diagnostics(
                        X=test_df[feature_cols],
                        treatment=test_df['treatment'].values,
                        propensity_scores=results['propensity_scores'],
                        estimated_cate=results['cate_predictions'],
                        estimated_ate=results['ate']['ate'],
                        true_cate=test_df['true_cate'].values
                    )
                    
                    st.session_state.diagnostics = diag_results
            
            if 'diagnostics' in st.session_state:
                diag = st.session_state.diagnostics
                
                # Overlap check
                st.subheader("1️⃣ Overlap / Positivity")
                overlap = diag['overlap']
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    status = "✅ GOOD" if overlap['overlap_ok'] else "⚠️ WARNING"
                    st.metric("Overlap Status", status)
                with col2:
                    st.metric("Poor Overlap", f"{overlap['pct_poor_overlap']:.1%}")
                with col3:
                    st.metric("Propensity Range", 
                             f"[{overlap['min_propensity']:.2f}, {overlap['max_propensity']:.2f}]")
                
                # Propensity distribution
                fig, ax = plt.subplots(figsize=(10, 4))
                treated = overlap['treatment'] == 1
                ax.hist(overlap['propensity_scores'][treated], bins=30, alpha=0.5, 
                       label='Treated', color='blue')
                ax.hist(overlap['propensity_scores'][~treated], bins=30, alpha=0.5, 
                       label='Control', color='red')
                ax.set_xlabel('Propensity Score')
                ax.set_ylabel('Frequency')
                ax.set_title('Propensity Score Distribution (should overlap well)')
                ax.legend()
                st.pyplot(fig)
                
                # Balance check
                st.subheader("2️⃣ Covariate Balance")
                balance = diag['balance']
                
                n_balanced = balance['balanced'].sum()
                n_total = len(balance)
                st.metric("Balanced Variables", f"{n_balanced}/{n_total}")
                
                # Show balance table
                balance_display = balance.copy()
                balance_display['smd_unweighted'] = balance_display['smd_unweighted'].apply(lambda x: f"{x:.3f}")
                balance_display['smd_weighted'] = balance_display['smd_weighted'].apply(lambda x: f"{x:.3f}")
                balance_display['balanced'] = balance_display['balanced'].map({True: '✅', False: '⚠️'})
                
                st.dataframe(balance_display, use_container_width=True, hide_index=True)
                
                # Sensitivity analysis
                st.subheader("3️⃣ Sensitivity to Unmeasured Confounding")
                sens = diag['sensitivity']
                
                st.metric("E-value", f"{sens['e_value']:.2f}")
                st.markdown(f"**Interpretation**: {sens['interpretation']}")
                
                st.markdown("""
                **What this means**: An unmeasured confounder would need to have 
                at least this strong an association with both treatment and outcome 
                to explain away the observed effect.
                """)
                
                # Validation
                if diag['validation'] is not None:
                    st.subheader("4️⃣ Validation Against Ground Truth")
                    val = diag['validation']
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Correlation", f"{val['correlation']:.3f}")
                    with col2:
                        st.metric("Rank Correlation", f"{val['rank_correlation']:.3f}")
                    with col3:
                        st.metric("RMSE", f"{val['rmse']:.4f}")
                    with col4:
                        st.metric("ATE Error", f"{val['ate_pct_error']:.1%}")
                    
                    st.markdown("""
                    **Note**: This validation is only possible because we're using 
                    synthetic data with known ground truth. In production, you 
                    wouldn't have access to true CATE.
                    """)
            
            else:
                st.info("👆 Click 'Run Diagnostics' to check assumptions")


if __name__ == "__main__":
    main()
