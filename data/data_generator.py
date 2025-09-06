"""
Data Generation Module for Subscription Retention Causal Inference

This module generates synthetic data with a known causal structure, including:
- Realistic confounding
- Selection bias in treatment assignment
- Heterogeneous treatment effects (CATE varies by user segment)
- Business-realistic features

The ground truth allows us to validate our causal inference methods.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
from dataclasses import dataclass


@dataclass
class DataGenerationConfig:
    """Configuration for data generation process"""
    n_samples: int = 50000
    treatment_propensity_bias: float = 0.3  # How much confounding affects treatment
    random_seed: int = 42
    test_size: float = 0.3
    
    # Business parameters
    base_retention_rate: float = 0.65
    discount_cost: float = 10.0  # Cost per discount offered
    revenue_per_retained_user: float = 50.0


class SubscriptionDataGenerator:
    """
    Generates synthetic subscription data with causal structure.
    
    Data Generating Process (DGP):
    --------------------------------
    1. User features (confounders):
       - engagement_score: How active the user is (0-100)
       - tenure_months: How long they've been subscribed
       - support_tickets: Number of support interactions
       - payment_failures: Previous payment issues
       - usage_last_30d: Usage in last 30 days
       
    2. Treatment assignment (biased):
       - NOT random! Higher churn risk users more likely to receive discount
       - This creates confounding we must address
       
    3. Outcome (retention):
       - Base retention probability depends on user features
       - Treatment effect is HETEROGENEOUS:
         * High engagement users: small positive effect
         * Low engagement users: large positive effect
         * This represents realistic business dynamics
    """
    
    def __init__(self, config: DataGenerationConfig):
        self.config = config
        np.random.seed(config.random_seed)
        
    def generate(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate train and test datasets with known causal structure.
        
        Returns:
            train_df, test_df with true CATE included for validation
        """
        n = self.config.n_samples
        
        # ============================================
        # 1. GENERATE CONFOUNDERS (User Features)
        # ============================================
        
        # Engagement score (0-100): correlated features
        engagement_base = np.random.beta(2, 2, n) * 100
        
        # Tenure in months (0-36): longer tenure = higher retention
        tenure_months = np.random.gamma(shape=2, scale=6, size=n)
        tenure_months = np.clip(tenure_months, 0, 36)
        
        # Usage last 30 days (hours): correlated with engagement
        usage_last_30d = engagement_base * 0.3 + np.random.normal(0, 5, n)
        usage_last_30d = np.clip(usage_last_30d, 0, 100)
        
        # Support tickets (count): inversely correlated with satisfaction
        support_tickets = np.random.poisson(lam=2, size=n)
        
        # Payment failures (count): risk indicator
        payment_failures = np.random.binomial(n=3, p=0.15, size=n)
        
        # Previous churn score (0-1): composite risk
        churn_risk = self._calculate_churn_risk(
            engagement_base, tenure_months, support_tickets, payment_failures
        )
        
        # ============================================
        # 2. TREATMENT ASSIGNMENT (BIASED)
        # ============================================
        # Key: Treatment is NOT random!
        # Higher churn risk users are MORE likely to get discount
        # This creates confounding that naive methods will fail to handle
        
        treatment_propensity = self._calculate_treatment_propensity(
            churn_risk, engagement_base, tenure_months
        )
        
        treatment = np.random.binomial(1, treatment_propensity, n)
        
        # ============================================
        # 3. TRUE CAUSAL EFFECT (HETEROGENEOUS)
        # ============================================
        # The TRUE treatment effect varies by user segment
        # This is what we want to estimate with CATE models
        
        true_cate = self._calculate_true_cate(engagement_base, tenure_months)
        
        # ============================================
        # 4. OUTCOME GENERATION
        # ============================================
        # Y(0): Potential outcome under control
        # Y(1): Potential outcome under treatment
        
        base_retention_prob = self._calculate_base_retention(
            engagement_base, tenure_months, support_tickets, payment_failures
        )
        
        # Potential outcomes
        y0_prob = base_retention_prob  # Control
        y1_prob = np.clip(base_retention_prob + true_cate, 0, 1)  # Treatment
        
        # Observed outcome (only observe one potential outcome)
        y_prob = treatment * y1_prob + (1 - treatment) * y0_prob
        retention = np.random.binomial(1, y_prob, n)
        
        # ============================================
        # 5. CREATE DATAFRAME
        # ============================================
        
        df = pd.DataFrame({
            'user_id': range(n),
            'engagement_score': engagement_base,
            'tenure_months': tenure_months,
            'usage_last_30d': usage_last_30d,
            'support_tickets': support_tickets,
            'payment_failures': payment_failures,
            'churn_risk_score': churn_risk,
            'treatment': treatment,
            'retention': retention,
            'treatment_propensity': treatment_propensity,
            'true_cate': true_cate,  # Ground truth for validation
            'base_retention_prob': base_retention_prob
        })
        
        # Add some noise features (irrelevant variables)
        df['noise_1'] = np.random.normal(0, 1, n)
        df['noise_2'] = np.random.uniform(0, 1, n)
        
        # Time-based split (more realistic than random split)
        split_idx = int(n * (1 - self.config.test_size))
        train_df = df.iloc[:split_idx].copy()
        test_df = df.iloc[split_idx:].copy()
        
        return train_df, test_df
    
    def _calculate_churn_risk(
        self, engagement, tenure, support_tickets, payment_failures
    ) -> np.ndarray:
        """Calculate baseline churn risk from observables"""
        risk = (
            0.4 * (100 - engagement) / 100 +  # Low engagement = high risk
            0.3 * np.exp(-tenure / 12) +       # New users = high risk
            0.2 * np.minimum(support_tickets / 5, 1) +  # Many tickets = high risk
            0.1 * np.minimum(payment_failures / 3, 1)   # Payment issues = high risk
        )
        return np.clip(risk, 0, 1)
    
    def _calculate_treatment_propensity(
        self, churn_risk, engagement, tenure
    ) -> np.ndarray:
        """
        Calculate propensity to receive treatment.
        
        KEY: This creates selection bias!
        Higher risk users are MORE likely to get discounts.
        """
        # Base propensity from churn risk
        propensity = 0.2 + 0.5 * churn_risk
        
        # Add some randomness (overlap assumption)
        propensity += np.random.normal(0, 0.1, len(churn_risk))
        
        return np.clip(propensity, 0.05, 0.95)  # Ensure overlap
    
    def _calculate_true_cate(self, engagement, tenure) -> np.ndarray:
        """
        Calculate TRUE causal effect (heterogeneous).
        
        Business Logic:
        - Low engagement users: Discount helps a lot (+15-25% retention)
        - High engagement users: Discount helps less (+2-5% retention)
        - New users: More responsive to discounts
        - Tenured users: Less responsive (already loyal)
        """
        n = len(engagement)
        
        # Engagement effect (inverse relationship)
        engagement_effect = 0.25 * (100 - engagement) / 100
        
        # Tenure effect (diminishing returns)
        tenure_effect = np.exp(-tenure / 12) * 0.15
        
        # Combined effect with noise
        cate = engagement_effect * 0.6 + tenure_effect * 0.4
        cate += np.random.normal(0, 0.02, n)  # Add realistic noise
        
        return np.clip(cate, 0, 0.3)  # Max 30% lift
    
    def _calculate_base_retention(
        self, engagement, tenure, support_tickets, payment_failures
    ) -> np.ndarray:
        """Calculate baseline retention probability (without treatment)"""
        retention = (
            self.config.base_retention_rate +
            0.15 * (engagement / 100) +
            0.10 * np.minimum(tenure / 24, 1) -
            0.08 * np.minimum(support_tickets / 5, 1) -
            0.12 * np.minimum(payment_failures / 3, 1)
        )
        return np.clip(retention, 0.1, 0.95)
    
    def get_feature_columns(self) -> list:
        """Return list of feature columns (excluding treatment, outcome, ground truth)"""
        return [
            'engagement_score',
            'tenure_months', 
            'usage_last_30d',
            'support_tickets',
            'payment_failures',
            'churn_risk_score',
            'noise_1',
            'noise_2'
        ]


def generate_data(
    n_samples: int = 50000,
    random_seed: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to generate train/test data.
    
    Returns:
        train_df, test_df
    """
    config = DataGenerationConfig(n_samples=n_samples, random_seed=random_seed)
    generator = SubscriptionDataGenerator(config)
    return generator.generate()


if __name__ == "__main__":
    # Test data generation
    train_df, test_df = generate_data()
    
    print("=" * 80)
    print("DATA GENERATION SUMMARY")
    print("=" * 80)
    print(f"\nTrain size: {len(train_df):,}")
    print(f"Test size: {len(test_df):,}")
    print(f"\nTreatment rate: {train_df['treatment'].mean():.1%}")
    print(f"Retention rate: {train_df['retention'].mean():.1%}")
    print(f"\nTrue ATE: {train_df['true_cate'].mean():.3f}")
    print(f"CATE std dev: {train_df['true_cate'].std():.3f}")
    print(f"CATE range: [{train_df['true_cate'].min():.3f}, {train_df['true_cate'].max():.3f}]")
    
    print("\n" + "=" * 80)
    print("CONFOUNDING CHECK")
    print("=" * 80)
    treated = train_df[train_df['treatment'] == 1]
    control = train_df[train_df['treatment'] == 0]
    print(f"\nChurn risk - Treated: {treated['churn_risk_score'].mean():.3f}")
    print(f"Churn risk - Control: {control['churn_risk_score'].mean():.3f}")
    print(f"Difference: {treated['churn_risk_score'].mean() - control['churn_risk_score'].mean():.3f}")
    print("\n👆 This shows selection bias: treated users have higher churn risk!")
